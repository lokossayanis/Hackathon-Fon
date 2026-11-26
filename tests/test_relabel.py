"""Ré-étiquetage des tons à segments imposés (#13) : le Viterbi sur le treillis doit trouver exactement la meilleure
attribution de tons, comparée à une recherche exhaustive. CPU, sans modèle."""
import itertools
import sys
import unicodedata as ud
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fongbe_asr import omni, relabel  # noqa: E402

VOCAB = ["<blank>", " ", "a", "n", "u", "ɖ", "ɔ", *relabel.TONE_MARKS]


def best_path_score(lp: torch.Tensor, target: list[int]) -> float:
    """Score du meilleur alignement CTC d'une cible fixée (référence naïve)."""
    ext = [0]
    for c in target:
        ext += [c, 0]
    T, S = lp.shape[0], len(ext)
    d = [[-1e30] * S for _ in range(T)]
    d[0][0] = float(lp[0, ext[0]])
    if S > 1:
        d[0][1] = float(lp[0, ext[1]])
    for t in range(1, T):
        for s in range(S):
            cands = [d[t - 1][s]]
            if s >= 1:
                cands.append(d[t - 1][s - 1])
            if s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2]:
                cands.append(d[t - 1][s - 2])
            d[t][s] = max(cands) + float(lp[t, ext[s]])
    return max(d[T - 1][S - 1], d[T - 1][S - 2] if S > 1 else -1e30)


def all_tonings(target: str) -> list[str]:
    """Toutes les cibles atteignables : ∅ ou une marque après chaque voyelle, une marque sur une consonne tonale."""
    lat = relabel.build_lattice(target, VOCAB)
    choices = []
    for k, tone in enumerate(lat.is_tone):
        if tone:
            choices.append(([""] if lat.optional[k] else []) + list(relabel.TONE_MARKS))
    out = []
    for combo in itertools.product(*choices):
        it = iter(combo)
        out.append("".join(next(it) if lat.is_tone[k] else lat.letters[k] for k in range(len(lat.slots))))
    return out


def test_lattice_puts_a_tone_slot_after_vowels_and_toned_consonants():
    lat = relabel.build_lattice(ud.normalize("NFD", "nǔ ń ɖa"), VOCAB)
    kinds = [("T" if t else lat.letters[k]) + ("?" if lat.optional[k] else "") for k, t in enumerate(lat.is_tone)]
    assert kinds == ["n", "u", "T?", " ", "n", "T", " ", "ɖ", "a", "T?"]
    assert lat.orig_tone[2] == "̌" and lat.orig_tone[5] == "́"


@pytest.mark.parametrize("seed,target", [(0, "ana"), (1, "nu ɖɔ"), (2, "ń a"), (3, "aa"), (4, "u")])
def test_viterbi_finds_the_best_toning(seed, target):
    g = torch.Generator().manual_seed(seed)
    T = 14
    lp = torch.randn(1, T, len(VOCAB), generator=g).mul(3).log_softmax(-1)
    target = ud.normalize("NFD", target)
    st = relabel.lattice_states(relabel.build_lattice(target, VOCAB))
    paths, scores = relabel.viterbi(lp, torch.tensor([T]), [st])
    brute = {t: best_path_score(lp[0], omni.encode(t, VOCAB)) for t in all_tonings(target)}
    best = max(brute, key=brute.get)
    assert scores[0] == pytest.approx(brute[best], abs=1e-3)
    got = relabel.read_path(relabel.build_lattice(target, VOCAB), st, paths[0], lp[0].exp(), VOCAB)
    assert brute[got["target_relabel"]] == pytest.approx(brute[best], abs=1e-3)


def _emit(text: str, frames_per_symbol: int = 3) -> torch.Tensor:
    """Log-probabilités qui « disent » text (NFD) : chaque symbole sur quelques trames, séparé par des blanks."""
    ids = omni.encode(ud.normalize("NFD", text), VOCAB)
    rows = []
    for i in ids:
        rows += [i] * frames_per_symbol + [0]
    lp = torch.full((len(rows), len(VOCAB)), -8.0)
    lp[torch.arange(len(rows)), torch.tensor(rows)] = 0.0
    return lp.log_softmax(-1)


def test_relabel_takes_the_tones_from_the_audio_and_keeps_the_letters():
    audio = _emit("nú ɖɔ̀ ńa")                     # ce que « dit » le professeur
    rows = relabel.relabel_logprobs(audio[None], torch.tensor([audio.shape[0]]),
                                    [ud.normalize("NFD", "nù ɖɔ ńa")], VOCAB)   # transcription aux tons faux
    r = rows[0]
    assert r["target_relabel"] == ud.normalize("NFD", "nú ɖɔ̀ ńa")
    assert r["no_path"] is False and r["n_tone_slots"] == 4 and r["tone_changed"] == 0.5
    assert r["conf_min"] > 0.9 and r["loss_relabel"] < r["loss_orig"]
    assert r["ser_free"] == 0


def test_relabel_never_changes_segments_even_if_the_teacher_hears_others():
    audio = _emit("ɖú")
    r = relabel.relabel_logprobs(audio[None], torch.tensor([audio.shape[0]]), ["nu"], VOCAB)[0]
    assert [c for c in r["target_relabel"] if c not in relabel.TONE_MARKS] == ["n", "u"]
    assert r["ser_free"] > 0


def test_too_short_audio_is_flagged():
    audio = _emit("a", frames_per_symbol=1)[:1]
    r = relabel.relabel_logprobs(audio[None], torch.tensor([1]), ["nuɖa"], VOCAB)[0]
    assert r["no_path"] is True and r["target_relabel"] == "nuɖa"


def test_batch_with_different_lengths_matches_single_runs():
    a, b = _emit("nú ɖɔ̀"), _emit("ánà")
    T = max(a.shape[0], b.shape[0])
    pad = torch.full((2, T, len(VOCAB)), -8.0)
    pad[0, :a.shape[0]], pad[1, :b.shape[0]] = a, b
    batch = relabel.relabel_logprobs(pad, torch.tensor([a.shape[0], b.shape[0]]), ["nu ɖɔ", "ana"], VOCAB)
    single = [relabel.relabel_logprobs(x[None], torch.tensor([x.shape[0]]), [t], VOCAB)[0]
              for x, t in [(a, "nu ɖɔ"), (b, "ana")]]
    assert [r["target_relabel"] for r in batch] == [r["target_relabel"] for r in single]
