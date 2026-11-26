"""Élève dans infer.py (#19) : ses colonnes doivent être remises dans l'ordre du vocabulaire du professeur."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_infer():
    spec = importlib.util.spec_from_file_location("infer", ROOT / "infer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tiny_student(path, n_out, seed=0):
    """x (1, T, 80) → log_softmax(x @ W) (1, T, n_out), out_lens = x_lens."""
    w = np.random.default_rng(seed).normal(size=(80, n_out)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["z"]),
         helper.make_node("LogSoftmax", ["z"], ["log_probs"], axis=-1),
         helper.make_node("Identity", ["x_lens"], ["out_lens"])],
        "student",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, None, 80]),
         helper.make_tensor_value_info("x_lens", TensorProto.INT64, [1])],
        [helper.make_tensor_value_info("log_probs", TensorProto.FLOAT, [1, None, n_out]),
         helper.make_tensor_value_info("out_lens", TensorProto.INT64, [1])],
        [numpy_helper.from_array(w, "W")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return w


def test_student_columns_follow_teacher_vocab(tmp_path, monkeypatch):
    vocab = json.loads((ROOT / "configs/vocab.json").read_text(encoding="utf-8"))
    # ordre de l'élève (CharTokenizer) : blank, puis caractères triés avec `|` pour l'espace
    student_syms = ["<blk>"] + sorted(set(vocab[2:]) | {"|"})
    (tmp_path / "tokens.txt").write_text("".join(f"{s} {i}\n" for i, s in enumerate(student_syms)), encoding="utf-8")
    w = tiny_student(tmp_path / "student.onnx", len(student_syms))

    feats = np.random.default_rng(1).normal(size=(40, 80)).astype(np.float32)
    fake = types.ModuleType("fongbe_asr.features")
    fake.fbank = lambda x: feats
    monkeypatch.setitem(sys.modules, "fongbe_asr.features", fake)

    infer = load_infer()
    st = infer.Student({"model": "student.onnx", "tokens": "tokens.txt"}, tmp_path, vocab)
    out = st(np.zeros(16000, np.float32))

    z = feats @ w
    raw = z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)
    for j, t in enumerate(vocab):
        k = 0 if j == 0 else student_syms.index("|" if t == " " else t)
        np.testing.assert_allclose(out[:, j], raw[:, k], atol=1e-4)
    assert out.shape == (40, len(vocab))


def test_student_vocab_mismatch_is_rejected(tmp_path):
    vocab = json.loads((ROOT / "configs/vocab.json").read_text(encoding="utf-8"))
    syms = ["<blk>"] + sorted(set(vocab[2:]))                  # pas de `|` : incompatible
    (tmp_path / "tokens.txt").write_text("".join(f"{s} {i}\n" for i, s in enumerate(syms)), encoding="utf-8")
    tiny_student(tmp_path / "student.onnx", len(syms))
    infer = load_infer()
    with pytest.raises(ValueError):
        infer.Student({"model": "student.onnx", "tokens": "tokens.txt"}, tmp_path, vocab)
