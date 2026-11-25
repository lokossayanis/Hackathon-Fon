import json
import pickle

import numpy as np
import pytest
import torch

from fongbe_asr.distill import TeacherLogprobs, kd_loss, pool_ctc_posteriors, resample_frames


def test_resample_ratio_2_is_pair_mean():
    p = torch.rand(1, 8, 3)
    out = resample_frames(p, torch.tensor([8]), torch.tensor([4]), 4)
    assert torch.allclose(out[0], p[0].reshape(4, 2, 3).mean(1), atol=1e-6)


def test_resample_identity_and_padding():
    p = torch.rand(2, 6, 4)
    out = resample_frames(p, torch.tensor([6, 3]), torch.tensor([6, 3]), 6)
    assert torch.allclose(out[0], p[0], atol=1e-6)
    assert torch.allclose(out[1, :3], p[1, :3], atol=1e-6)
    assert out[1, 3:].abs().sum() == 0


def test_resample_preserves_distributions():
    p = torch.softmax(torch.randn(3, 23, 5), -1)
    out = resample_frames(p, torch.tensor([23, 20, 11]), torch.tensor([10, 9, 7]), 10)
    for i, n in enumerate([10, 9, 7]):
        assert torch.allclose(out[i, :n].sum(-1), torch.ones(n), atol=1e-5)


def _teacher_50hz(student_lp):
    """Professeur réaliste à 2× la cadence : la trame de l'élève, puis un blanc pur."""
    blank = torch.full_like(student_lp, -30.0)
    blank[..., 0] = 0.0
    return torch.stack((student_lp, blank), dim=-2).reshape(student_lp.size(0) * 2, -1)


def test_kd_loss_zero_when_identical_and_skips_missing():
    lp = torch.log_softmax(torch.randn(2, 5, 4) * 3, -1)
    teacher = torch.full((2, 10, 4), -30.0)
    teacher[0] = _teacher_50hz(lp[0])
    loss, frames = kd_loss(lp, torch.tensor([5, 5]), teacher, torch.tensor([10, 0]))
    assert frames == 5 and abs(float(loss)) < 1e-4
    loss2, _ = kd_loss(torch.log_softmax(torch.randn(2, 5, 4), -1), torch.tensor([5, 5]), teacher,
                       torch.tensor([10, 0]))
    assert float(loss2) > 0


def test_pool_keeps_ctc_spikes():
    # pic de la lettre 2 sur une seule trame à 50 Hz, blancs autour : il doit rester un pic à 25 Hz
    p = torch.zeros(1, 8, 3)
    p[..., 0] = 1.0
    p[0, 3] = torch.tensor([0.0, 0.0, 1.0])
    mean = resample_frames(p, torch.tensor([8]), torch.tensor([4]), 4)
    assert abs(float(mean[0, 1, 2]) - 0.5) < 1e-6               # la moyenne simple coupe le pic en deux
    pooled = pool_ctc_posteriors(p, torch.tensor([8]), torch.tensor([4]), 4)
    assert abs(float(pooled[0, 1, 2]) - 1.0) < 1e-6
    assert torch.allclose(pooled[0].sum(-1), torch.ones(4))
    # 1,1 × plus court (variation de vitesse) : distributions valides, pic toujours majoritaire
    pooled = pool_ctc_posteriors(p, torch.tensor([8]), torch.tensor([3]), 3)
    assert torch.allclose(pooled[0].sum(-1), torch.ones(3), atol=1e-6)
    assert float(pooled[0, :, 2].max()) > 0.6


def test_teacher_store_maps_columns(tmp_path):
    teacher_vocab = ["<blank>", " ", "a", "b"]
    (tmp_path / "vocab.json").write_text(json.dumps(teacher_vocab))
    x = np.log(np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float16))
    np.savez(tmp_path / "train.npz", u1=x)
    store = TeacherLogprobs(tmp_path, ["<blk>", "a", "b", "|"])
    assert "u1" in store and "u2" not in store and store.get("u2") is None
    got = store.get("u1").float().exp().numpy()[0]
    assert np.allclose(got, [0.1, 0.3, 0.4, 0.2], atol=1e-3)
    clone = pickle.loads(pickle.dumps(store))                # comme l'envoi aux workers
    assert np.allclose(clone.get("u1").float().exp().numpy()[0], got)


def test_teacher_store_rejects_unknown_symbols(tmp_path):
    (tmp_path / "vocab.json").write_text(json.dumps(["<blank>", " ", "a", "q"]))
    np.savez(tmp_path / "t.npz", u=np.zeros((1, 4), dtype=np.float16))
    with pytest.raises(ValueError):
        TeacherLogprobs(tmp_path, ["<blk>", "a", "|"])
