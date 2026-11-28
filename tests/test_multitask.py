"""Tête auxiliaire sans tons (#14) sur un Omnilingual CTC miniature (CPU, quelques secondes). Sauté sans torch."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from test_ctc_train import tiny_setup  # noqa: E402

from fongbe_asr import ctc_train, multitask  # noqa: E402
from fongbe_asr.ctc_train import Collator  # noqa: E402


def test_toneless_strips_every_tone_mark():
    assert multitask.toneless("nɔ́ ɖu nǔ ń gbɛ̀") == "nɔ ɖu nu n gbɛ"
    vocab = ["<blank>", " ", "a", "n", "́", "̌", "ɔ"]
    assert multitask.toneless_vocab(vocab) == ["<blank>", " ", "a", "n", "ɔ"]


def _batch(tmp_path, sources):
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows, vocab, model, proc = tiny_setup(tmp_path, n=len(sources))
    for r, s in zip(rows, sources):
        r["source"] = s
    cfg = ctc_train.TrainConfig(num_workers=0)
    model, proc, _ = ctc_train.load_model(cfg, vocab, "cpu", model=model, processor=proc)
    plain = multitask.toneless_vocab(vocab)
    data = multitask.MultiTaskSet(rows, tmp_path, vocab, plain)
    batch = multitask.MultiTaskCollator(Collator(proc.feature_extractor))([data[i] for i in range(len(rows))])
    return model, multitask.AuxHead(model.ctc_head, vocab, plain), batch


def test_tonal_loss_matches_the_model_ctc_loss(tmp_path):
    model, aux, batch = _batch(tmp_path, ["reliable"] * 4)
    model.eval()
    with torch.no_grad():
        ref = model(input_values=batch["input_values"], padding_mask=batch["padding_mask"],
                    labels=batch["labels"]).loss
        total, parts = multitask.multitask_loss(model, aux, batch, aux_weight=0.0)
    assert parts["n_tonal"] == 4
    assert torch.allclose(total, ref, rtol=1e-4), (float(total), float(ref))


def test_uncertain_rows_only_feed_the_plain_head(tmp_path):
    model, aux, batch = _batch(tmp_path, ["reliable", "uncertain", "religious", "uncertain"])
    assert batch["tonal"].tolist() == [True, False, True, False]
    model.eval()
    total, parts = multitask.multitask_loss(model, aux, batch, aux_weight=0.5)
    assert parts["n_tonal"] == 2
    total.backward()
    assert model.ctc_head.weight.grad is not None and aux.linear.weight.grad is not None
    # sans extrait aux tons fiables, la tête tonale ne reçoit aucun gradient
    model2, aux2, batch2 = _batch(tmp_path / "b", ["uncertain"] * 3)
    multitask.multitask_loss(model2, aux2, batch2, aux_weight=0.5)[0].backward()
    assert model2.ctc_head.weight.grad is None or not model2.ctc_head.weight.grad.any()


def test_aux_head_starts_as_the_tonal_head_without_tones(tmp_path):
    rows, vocab, model, proc = tiny_setup(tmp_path, n=3)
    model, proc, _ = ctc_train.load_model(ctc_train.TrainConfig(), vocab, "cpu", model=model, processor=proc)
    plain = multitask.toneless_vocab(vocab)
    assert plain[0] == vocab[0] and len(plain) < len(vocab)      # le blank reste à l'index 0
    aux = multitask.AuxHead(model.ctc_head, vocab, plain)
    for j, tok in enumerate(plain):
        assert torch.equal(aux.linear.weight[j], model.ctc_head.weight[vocab.index(tok)]), tok


def test_train_with_aux_head_saves_it_apart(tmp_path):
    rows, vocab, model, proc = tiny_setup(tmp_path)
    for i, r in enumerate(rows):
        r["source"] = "uncertain" if i % 2 else "reliable"
    cfg = ctc_train.TrainConfig(steps=3, batch_seconds=8, max_batch=4, warmup=1, log_every=1, num_workers=0,
                                lr=1e-3, aux_weight=0.3)
    m, p, _ = ctc_train.load_model(cfg, vocab, "cpu", model=model, processor=proc)
    ctc_train.train(cfg, m, p, rows, tmp_path, tmp_path / "run", vocab, "cpu")
    saved = torch.load(tmp_path / "run" / "aux_head.pt")
    assert saved["vocab"] == multitask.toneless_vocab(vocab)
    assert not any(k.startswith("aux") for k in m.state_dict())   # la tête auxiliaire n'est pas dans le modèle
