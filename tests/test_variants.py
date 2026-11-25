import io
import json
import sys
import tarfile
import unicodedata as ud
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from download_audio import extract, read_wanted  # noqa: E402

from fongbe_asr.variants import build_variants, mask_tones, sample_hours, summary  # noqa: E402

NFD = lambda s: ud.normalize("NFD", s)  # noqa: E731


def _utts(n, source, **extra):
    return [{"id": f"{source}{i}", "audio_path": f"audio/{source}/{i}.wav", "source": source, "speaker": str(i % 7),
             "duration": 10.0, "target": NFD("nɔ́ ɖu nǔ ń"), **({k: v(i) for k, v in extra.items()})}
            for i in range(n)]


def test_sample_hours_is_seeded_and_respects_budget():
    items = _utts(1000, "reliable")
    a, b = sample_hours(items, 1.0, 42), sample_hours(items, 1.0, 42)
    assert [u["id"] for u in a] == [u["id"] for u in b]
    assert 3600 <= sum(u["duration"] for u in a) < 3600 + 10
    assert [u["id"] for u in sample_hours(items, 1.0, 43)] != [u["id"] for u in a]


def test_stratified_keeps_protocol_shares():
    items = _utts(1000, "uncertain", protocol=lambda i: "p1" if i < 600 else ("p2" if i < 900 else "p3"))
    s = summary(sample_hours(items, 1.0, 0, stratify="protocol"))["hours_by_part"]
    assert abs(s["uncertain_p1"] / sum(s.values()) - 0.6) < 0.02
    assert abs(s["uncertain_p3"] / sum(s.values()) - 0.1) < 0.02


def test_mask_keeps_consonant_tones_and_segments():
    m = mask_tones(_utts(1, "uncertain")[0])
    assert m["target"] == NFD("nɔ ɖu nu ń") and m["tones_masked"]


def test_variants_share_the_same_subsets():
    train = _utts(500, "reliable") + _utts(500, "religious")
    unc = _utts(500, "uncertain", protocol=lambda i: f"p{i % 3 + 1}")
    v = build_variants(train, unc, 0.5, 0.5, seed=1, per_protocol=True)
    a_ids = [u["id"] for u in v["A_fiable"]]
    assert all(u["source"] == "reliable" for u in v["A_fiable"])
    for name in ("B_incertain", "C_incertain_masque", "B_p1", "B_p2", "B_p3"):
        assert [u["id"] for u in v[name][:len(a_ids)]] == a_ids, name
    b_unc = [u["id"] for u in v["B_incertain"][len(a_ids):]]
    c_unc = v["C_incertain_masque"][len(a_ids):]
    assert b_unc == [u["id"] for u in c_unc] and all(u["tones_masked"] for u in c_unc)
    assert all(u["protocol"] == "p2" for u in v["B_p2"][len(a_ids):])
    assert not any(u.get("tones_masked") for u in v["B_incertain"])


def test_selective_extraction(tmp_path):
    tar_path = tmp_path / "a.tar"
    with tarfile.open(tar_path, "w") as tar:
        for name in ("audio/x/1.wav", "audio/x/2.wav", "audio/y/3.wav"):
            data = name.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    man = tmp_path / "m.jsonl"
    man.write_text("\n".join(json.dumps({"audio_path": p}) for p in ("audio/x/2.wav", "audio/y/3.wav", "audio/z/9.wav")))
    wanted = read_wanted([man])
    assert wanted == {"audio/x/2.wav", "audio/y/3.wav", "audio/z/9.wav"}
    dest = tmp_path / "out"
    assert extract(tar_path, dest, wanted) == 2
    assert (dest / "audio/x/2.wav").exists() and not (dest / "audio/x/1.wav").exists()
