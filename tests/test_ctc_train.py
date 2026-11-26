"""Boucle d'entraînement sur un Omnilingual CTC miniature aléatoire et de faux WAV (CPU, ~10 s). Sauté sans torch."""
import sys
import types
import unicodedata as ud
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sf = pytest.importorskip("soundfile")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fongbe_asr import ctc_train, omni  # noqa: E402


def tiny_setup(tmp_path, n=16):
    rng = np.random.default_rng(0)
    (tmp_path / "audio").mkdir()
    texts = ["nɔ́ ɖu nǔ", "mɛ ná yi", "gbɛ̀ ń xwé"]
    rows = []
    for i in range(n):
        dur = float(rng.uniform(1, 2.5))
        p = f"audio/{i}.wav"
        sf.write(tmp_path / p, (rng.standard_normal(int(16000 * dur)) * 0.1).astype("float32"), 16000)
        rows.append({"id": str(i), "audio_path": p, "duration": dur, "target": ud.normalize("NFD", texts[i % 3])})
    vocab = omni.build_vocab(r["target"] for r in rows)
    cfg = transformers.OmniASRCTCConfig(vocab_size=60, audio_config=dict(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64, conv_dim=[32] * 7,
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2))
    torch.manual_seed(0)
    model = transformers.OmniASRForCTC(cfg)
    tok = types.SimpleNamespace(get_vocab=lambda: {c: i + 3 for i, c in enumerate(vocab[1:])})
    proc = types.SimpleNamespace(feature_extractor=transformers.OmniASRFeatureExtractor(), tokenizer=tok,
                                 save_pretrained=lambda p: Path(p).mkdir(parents=True, exist_ok=True))
    return rows, vocab, model, proc


def test_duration_batches_respect_budget():
    d = np.array([1.0, 5.0, 2.0, 9.0, 3.0, 3.0])
    batches = ctc_train.duration_batches(d, 10.0, 3, shuffle=False)
    assert sorted(i for b in batches for i in b) == list(range(6))
    assert all(len(b) * d[b].max() <= 10.0 or len(b) == 1 for b in batches)
    assert ctc_train.duration_batches(d, 10.0, 3, True, seed=1) == ctc_train.duration_batches(d, 10.0, 3, True, seed=1)


def test_freeze_train_and_transcribe(tmp_path):
    rows, vocab, model, proc = tiny_setup(tmp_path)
    cfg = ctc_train.TrainConfig(steps=4, batch_seconds=8, max_batch=4, warmup=1, freeze_layers=2, log_every=2,
                                num_workers=0, lr=1e-3)
    m, p, info = ctc_train.load_model(cfg, vocab, "cpu", model=model, processor=proc)
    assert info["encoder_layers"] == 4 and info["frozen_layers"] == 2 and not info["random"]
    layers = ctc_train.encoder_layers(m)
    assert not any(q.requires_grad for q in layers[1].parameters())
    assert all(q.requires_grad for q in layers[2].parameters())
    before = layers[3].fc1.weight.detach().clone() if hasattr(layers[3], "fc1") else next(layers[3].parameters()).detach().clone()
    frozen_before = next(layers[0].parameters()).detach().clone()
    summary = ctc_train.train(cfg, m, p, rows, tmp_path, tmp_path / "run", vocab, "cpu")
    assert summary["train_utterances"] == len(rows)
    after = layers[3].fc1.weight if hasattr(layers[3], "fc1") else next(layers[3].parameters())
    assert not torch.equal(before, after.detach())
    assert torch.equal(frozen_before, next(layers[0].parameters()).detach())
    assert (tmp_path / "run" / "train_log.csv").read_text().count("\n") == 3
    preds = ctc_train.transcribe(m, p, rows[:3], tmp_path, vocab, "cpu", num_workers=0)
    assert len(preds) == 3 and all(isinstance(x, str) for x in preds)


def test_epoch_subset_caps_the_uncertain_share():
    import numpy as np

    rows = [{"source": "reliable", "duration": 2.0}] * 10 + [{"source": "uncertain", "duration": 1.0}] * 30
    sub = ctc_train.epoch_subset(rows, 0.2, seed=0)
    unc = [i for i in sub if rows[i]["source"] == "uncertain"]
    assert len(sub) - len(unc) == 10                                   # tout le fiable
    assert sum(rows[i]["duration"] for i in unc) == 5.0                # 20 % de 25 s
    assert set(ctc_train.epoch_subset(rows, 0.2, seed=1)) != set(sub)  # autre tirage à l'époque suivante
    assert np.array_equal(ctc_train.epoch_subset(rows, 0.0, seed=0), np.arange(40))
