import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("kaldi_native_fbank")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "official"))
from syllabify import syllabify  # noqa: E402

from fongbe_asr.student import (  # noqa: E402
    CharTokenizer, ZipformerCTC, ctc_frames_needed, fbank, greedy_decode, num_output_frames)
from fongbe_asr.zipformer import _compat  # noqa: E402

TEXTS = ["Un nɔ́ ɖu nǔ", "Kɔ́xojí, ɖ'é mɛ !", "Mǐ ná yi gbɛ̀ ń", "Azɔ̌mɛ 2026"]


def test_tokenizer_roundtrip(tmp_path):
    tok = CharTokenizer.build(TEXTS)
    assert tok.symbols[0] == "<blk>" and tok.blank_id == 0
    for t in TEXTS:
        assert syllabify(tok.decode(tok.encode(t))) == syllabify(t)
    tok.save(tmp_path / "tokens.txt")
    assert CharTokenizer.load(tmp_path / "tokens.txt").symbols == tok.symbols


def test_ctc_frames_needed():
    assert ctc_frames_needed([1, 2, 2, 3]) == 5


def test_fbank_shape():
    feats = fbank(np.zeros(16000, dtype=np.float32))
    assert feats.shape == (100, 80) and feats.dtype == np.float32


def test_swoosh_derivatives():
    x = torch.linspace(-8, 8, 101, dtype=torch.float64, requires_grad=True)
    for f, fd in [(_compat.swoosh_l, _compat.swoosh_l_forward_and_deriv),
                  (_compat.swoosh_r, _compat.swoosh_r_forward_and_deriv)]:
        (g,) = torch.autograd.grad(f(x).sum(), x)
        assert torch.allclose(g, fd(x)[1], atol=1e-6)


def test_model_forward_and_ctc():
    torch.manual_seed(0)
    tok = CharTokenizer.build(TEXTS)
    model = ZipformerCTC(len(tok), "small")
    x, lens = torch.randn(2, 400, 80), torch.tensor([400, 300])
    lp, out_lens = model(x, lens)
    assert out_lens.tolist() == [num_output_frames(400), num_output_frames(300)]
    assert lp.shape == (2, num_output_frames(400), len(tok))
    targets = [tok.encode(TEXTS[0]), tok.encode(TEXTS[2])]
    loss = torch.nn.functional.ctc_loss(
        lp.permute(1, 0, 2), torch.tensor(sum(targets, [])), out_lens, torch.tensor([len(t) for t in targets]),
        reduction="sum", zero_infinity=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert len(greedy_decode(lp, out_lens)) == 2
