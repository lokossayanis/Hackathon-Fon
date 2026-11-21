import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fongbe_asr.metric import edit_distance, score  # noqa: E402


def test_edit_distance():
    assert edit_distance("a b c".split(), "a x c".split()) == 1
    assert edit_distance([], "a b".split()) == 2


def test_perfect_and_empty():
    assert score([("un nɔ1 ɖu nu3", "un nɔ1 ɖu nu3")])["weighted_wer"] == 0
    assert score([("un nɔ1 ɖu nu3", "")])["weighted_wer"] == 1


def test_tone_error_costs_one_syllable():
    assert score([("un nɔ1 ɖu nu3", "un nɔ ɖu nu3")])["corpus_wer"] == 0.25


def test_long_utterances_weigh_more():
    # 1 erreur sur un extrait de 1 syllabe, 0 sur un extrait de 9 : poids 1 et 3
    res = score([("a", "b"), ("a " * 9, "a " * 9)])
    assert abs(res["weighted_wer"] - 1 / 4) < 1e-9
