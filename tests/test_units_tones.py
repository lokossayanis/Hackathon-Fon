import random
import sys
import unicodedata as ud
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "official"))
from score import measure  # noqa: E402
from syllabify import syllabify, syllables  # noqa: E402

from fongbe_asr.tone_analysis import analyse  # noqa: E402
from fongbe_asr.units import SCHEMES, desyllabify, get_scheme, render_syllable  # noqa: E402

SAMPLES = [
    "Un nɔ́ ɖu nǔ", "Kɔ́xojí, ɖ'é mɛ !", "Azɔ̌mɛ 2026", "Mǐ ná yi gbɛ̀ ń", "anà", "ana", "bureau", "kpkp",
    "É cí nú mì ɖɔ", "gbɛ̂n ɔ̄", "", "?!", "Hwɛ́ndo ɔ, mɛ̌ɖé lɛ́ɛ", "nnyi", "ɖò xwé mɛ̀",
]


def _random_text(rng: random.Random) -> str:
    letters = "abcdefghijklmnopqrstuvwxyzɔɖɛ" + "aeiouɔɛ" * 3
    tones = ["", "", "", "́", "̀", "̌", "̂", "̄"]
    words = []
    for _ in range(rng.randint(0, 6)):
        w = "".join(rng.choice(letters) + rng.choice(tones) for _ in range(rng.randint(1, 7)))
        words.append(w)
    return " ".join(words)


def test_roundtrip_samples():
    for name, s in SCHEMES.items():
        for t in SAMPLES:
            assert syllabify(s.decode(s.encode(t))) == syllabify(t), (name, t, s.encode(t))


def test_roundtrip_random():
    rng = random.Random(0)
    for _ in range(3000):
        t = _random_text(rng)
        for name, s in SCHEMES.items():
            assert syllabify(s.decode(s.encode(t))) == syllabify(t), (name, t, s.encode(t))


def test_encodings():
    t = "Un nɔ́ ɖu nǔ"
    assert get_scheme("syllable").encode(t) == ["un", "|", "nɔ1", "|", "ɖu", "|", "nu3"]
    assert get_scheme("base_tone").encode(t) == ["un", "|", "nɔ", "1", "|", "ɖu", "|", "nu", "3"]
    chars = get_scheme("char").encode(t)
    assert "́" in chars and "̌" in chars and chars.count("|") == 3


def test_decode_is_robust_to_ctc_garbage():
    bt = get_scheme("base_tone")
    assert syllabify(bt.decode(["1", "nɔ", "1", "|", "|", "3"])) == "nɔ1"   # tons orphelins ignorés
    assert get_scheme("syllable").decode(["|", "|"]) == ""
    assert get_scheme("char").decode(["́", "a", "|"]) in ("a", "́a")


def test_roundtrip_doubled_tone_marks():
    # cas réels (141 références, surtout l'incertain) : une marque de ton doublée, que la métrique compte
    # mots tirés des CSV (écrits en \u pour garder la marque doublée telle quelle)
    doubled = ["p\u025b\u0301p\u025b\u0301p\u025b\u0301\u0301.", "m\u0254\u030clik\u00fa\u0301n",
               "ny\u01d4\u030cnu", "kokl\u00f3\u0301j\u00f3n\u0254"]
    for t in doubled:
        assert "11" in syllabify(t) or "33" in syllabify(t), t
        for name, s in SCHEMES.items():
            assert syllabify(s.decode(s.encode(t))) == syllabify(t), (name, t, s.encode(t))


def test_implausible_rate():
    from fongbe_asr.units import implausible, vocab_stats

    assert not implausible("Un nɔ́ ɖu nǔ", 1.0)
    assert implausible("bó ɖidó tɔ́ tɔn gɔ́n. Jakɔ́bu se ɖɔ vǐ tɔn Jozɛ́fu ɔ́ jǎwe gbɔn", 0.58)
    st = vocab_stats(get_scheme("char"), [("Un nɔ́ ɖu nǔ", 1.0), ("Un nɔ́ ɖu nǔ " * 20, 0.5)], [])
    assert st["implausible_utts"] == 1 and st["max_tokens_per_s"] < 30


def test_render_and_desyllabify():
    for b, t in [("nɔ", "́"), ("an", "̀"), ("n", "́"), ("gbɛn", "̌"), ("kp", "")]:
        assert syllables(render_syllable(b, t)) == [(ud.normalize("NFD", b), t)]
    for t in SAMPLES:
        assert syllabify(desyllabify(syllabify(t))) == syllabify(t)


def test_analysis_matches_official_score():
    rng = random.Random(1)
    pairs = [(_random_text(rng), _random_text(rng)) for _ in range(200)]
    pairs += [(t, t.replace("́", "")) for t in SAMPLES]
    ours, off = analyse(pairs), measure(pairs)
    assert ours["counts"]["wrong_tone"] == off["counts"]["wrong_tone"]
    assert ours["counts"]["matched"] == off["counts"]["matched"]
    assert abs(ours["TER_conditional"] - off["TER_conditional"]) < 1e-12
    assert abs(ours["SER_segmental"] - off["segmental_SER_without_tones"]) < 1e-12
    assert sum(sum(row.values()) for row in ours["confusion"].values()) == ours["counts"]["matched"]


def test_decomposition_tone_only_errors():
    rep = analyse([("Un nɔ́ ɖu nǔ", "Un nɔ ɖu nú")])      # 2 erreurs de ton sur 4 syllabes, segments parfaits
    assert rep["SER_segmental"] == 0 and rep["TSER"] == 0.5 and rep["tone_share_of_TSER"] == 1
    assert rep["confusion"]["haut"]["sans"] == 1 and rep["confusion"]["montant"]["haut"] == 1
    assert rep["tone_error_types"] == {"tone_missing": 0.5, "tone_added": 0.0, "tone_confused": 0.5}
    rep = analyse([("Un nɔ́ ɖu nǔ", "Un nɔ́ ɖu")])           # 1 syllabe manquante : erreur segmentale
    assert rep["tone_cost"] == 0 and rep["SER_segmental"] == 0.25


def test_tone_conventions_flags_a_different_spelling():
    sys.path.insert(0, str(ROOT / "scripts"))
    from tone_conventions import run
    fiable = ["ɖò xwé mɛ"] * 30
    bible = ["ɖo xwé mɛ"] * 30
    out = run({"fiable": fiable, "bible": bible}, min_count=20, top=5)
    assert "`ɖo` : `ɖò` (100%) → `ɖo` (100%)" in out.replace(ud.normalize("NFD", "ɖò"), "ɖò")
