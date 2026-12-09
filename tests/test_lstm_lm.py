import numpy as np
import pytest

from fongbe_asr.lstm_lm import SPECIALS, LstmLM, save_npz
from fongbe_asr.rescore import rescore

VOCAB = SPECIALS + ["a", "bɛ", "xó", "nǔ"]


def _random_lm(tmp_path, hidden=8, layers=2, dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    V = len(VOCAB)
    lay = [(rng.normal(0, 0.5, (4 * hidden, hidden)), rng.normal(0, 0.5, (4 * hidden, hidden)),
            rng.normal(0, 0.5, 4 * hidden)) for _ in range(layers)]
    emb, out_b = rng.normal(0, 0.5, (V, hidden)), rng.normal(0, 0.5, V)
    path = tmp_path / "lm.npz"
    save_npz(path, VOCAB, emb, out_b, lay, dtype=dtype)
    return path, emb, out_b, lay


def test_numpy_egale_torch(tmp_path):
    torch = pytest.importorskip("torch")
    path, emb, out_b, lay = _random_lm(tmp_path)
    H = emb.shape[1]
    rnn = torch.nn.LSTM(H, H, len(lay), batch_first=True)
    with torch.no_grad():
        for k, (w_ih, w_hh, b) in enumerate(lay):
            getattr(rnn, f"weight_ih_l{k}").copy_(torch.tensor(w_ih))
            getattr(rnn, f"weight_hh_l{k}").copy_(torch.tensor(w_hh))
            getattr(rnn, f"bias_ih_l{k}").copy_(torch.tensor(b))
            getattr(rnn, f"bias_hh_l{k}").zero_()
    texts = ["a bɛ", "xó", "", "nǔ inconnu a a bɛ xó"]
    lm = LstmLM(path)
    expect = []
    with torch.no_grad():
        E, B = torch.tensor(emb, dtype=torch.float32), torch.tensor(out_b, dtype=torch.float32)
        for t in texts:
            ids = torch.tensor([lm.encode(t)])
            h, _ = rnn(E[ids[:, :-1]])
            lp = torch.log_softmax(h @ E.T + B, -1).gather(-1, ids[:, 1:, None])
            expect.append(float(lp.sum()))
    assert lm.score(texts) == pytest.approx(expect, abs=1e-4)


def test_score_independant_du_lot_et_mots_inconnus(tmp_path):
    lm = LstmLM(_random_lm(tmp_path)[0])
    texts = ["a bɛ xó", "nǔ", "mot_inconnu a"]
    together = lm.score(texts)
    alone = np.array([lm.score([t])[0] for t in texts])
    assert together == pytest.approx(alone, abs=1e-5)
    assert lm.encode("mot_inconnu a") == [1, 3, 4, 2]       # <s> <unk> a </s>
    assert lm.score([]).shape == (0,)


def test_fp16_proche_de_fp32(tmp_path):
    p32 = _random_lm(tmp_path)[0]
    s32 = LstmLM(p32).score(["a bɛ xó nǔ"])
    (tmp_path / "f16").mkdir()
    s16 = LstmLM(_random_lm(tmp_path / "f16", dtype=np.float16)[0]).score(["a bɛ xó nǔ"])
    assert s16 == pytest.approx(s32, abs=0.05)


def test_extra_change_le_choix_du_rescorage():
    index = {" ": 1, "a": 2, "b": 3}
    lp = np.full((4, 4), np.log(0.25))                       # modèle sans avis : les deux hypothèses se valent
    beams = [("a", None, None, -1.0, -1.0), ("b", None, None, -1.0, -1.0)]
    assert rescore(beams, [lp], [1.0], index) == "a"         # égalité : la première hypothèse
    assert rescore(beams, [lp], [1.0], index, extra=[0.0, 1.0]) == "b"
