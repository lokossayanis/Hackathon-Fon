"""Tests des splits ; sautés si les CSV du concours ne sont pas dans data/."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fongbe_asr.data import build_splits, tonal_target  # noqa: E402

DATA = ROOT / "data"
needs_data = pytest.mark.skipif(not (DATA / "Train_reliable.csv").exists(), reason="CSV du concours absents")


def test_target_keeps_tones_drops_punctuation():
    assert tonal_target("Un nɔ́ ɖu nǔ.") == tonal_target("un nɔ́ ɖu nǔ")
    assert "́" in tonal_target("nɔ́")


@needs_data
def test_splits_are_disjoint_and_imitate_test():
    splits, stats = build_splits(DATA)
    ids = {name: {u.id for u in items} for name, items in splits.items()}
    assert not ids["train"] & ids["val_general"]
    assert not ids["train"] & ids["val_bible"]
    assert {u.speaker for u in splits["val_general"]}.isdisjoint({u.speaker for u in splits["train"]})
    assert all(u.extra["book"] == "JDG" for u in splits["val_bible"])
    assert all(u.duration <= 25 for u in splits["train"] + splits["train_uncertain"])
    assert stats["val_general"]["speakers"] == 14
