"""Unités de sortie du CTC (issue #8) : trois schémas comparables, même interface.

| Schéma      | Exemple (`Un nɔ́ ɖu nǔ`)                  | Vocabulaire            |
|-------------|------------------------------------------|------------------------|
| `char`      | u n │ n ɔ ◌́ │ ɖ u │ n u ◌̌               | ≈ 35 (NFD, tons à part)|
| `syllable`  | un │ nɔ1 │ ɖu │ nu3                     | ≈ 3 700 syllabes tonales|
| `base_tone` | un │ nɔ 1 │ ɖu │ nu 3                   | bases + 5 tons         |

`│` = séparateur de mots (`|`). Il n'influe pas sur la métrique, mais sert au LM et à la lisibilité.

Garantie testée : `syllabify(scheme.decode(scheme.encode(t))) == syllabify(t)` pour tout texte. Le décodage est
robuste aux séquences mal formées qu'un CTC peut produire (ton orphelin, mot vide…).

    from fongbe_asr.units import get_scheme
    s = get_scheme("base_tone")
    s.encode("Un nɔ́ ɖu nǔ")   # ['un', '|', 'nɔ', '1', '|', 'ɖu', '|', 'nu', '3']
"""
from __future__ import annotations

import collections
import re
import sys
import unicodedata as ud
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))
from syllabify import TONE_DIGIT, VOWELS, syllables, tonal_target  # noqa: E402

WORD = "|"
DIGIT_TONE = {d: m for m, d in TONE_DIGIT.items()}
_SYLLABLE_TOKEN = re.compile(r"^(\D+)(\d*)$")


def nfd(s: str) -> str:
    return ud.normalize("NFD", s)


def nfc(s: str) -> str:
    return ud.normalize("NFC", s)


def render_syllable(base: str, tone: str) -> str:
    """(base, marques de ton) → texte NFD : le ton se pose après la dernière voyelle, sinon sur la dernière lettre
    (consonne syllabique `ń`). Ainsi `syllables(render_syllable(b, t)) == [(b, t)]`."""
    base = nfd(base)
    if not tone:
        return base
    pos = max((i for i, ch in enumerate(base) if ch in VOWELS), default=len(base) - 1)
    return base[:pos + 1] + tone + base[pos + 1:]


def tone_from_digits(digits: str) -> str:
    return "".join(sorted(DIGIT_TONE[d] for d in digits if d in DIGIT_TONE))


def desyllabify(text: str) -> str:
    """Format de soumission (`un nɔ1 ɖu nu3`) → texte (une syllabe par mot). `syllabify(desyllabify(s)) == s`."""
    out = []
    for tok in text.split():
        m = _SYLLABLE_TOKEN.match(tok)
        if m:
            out.append(render_syllable(m.group(1), tone_from_digits(m.group(2))))
    return " ".join(out)


def _join_word(sylls: list[tuple[str, str]]) -> str:
    """Recolle les syllabes d'un mot ; si le recollage se resegmente autrement (`an`+`a` → `a na`), les sépare."""
    word = "".join(render_syllable(b, t) for b, t in sylls)
    if syllables(word) == [(nfd(b), t) for b, t in sylls]:
        return word
    return " ".join(render_syllable(b, t) for b, t in sylls)


def _words(tokens: list[str]) -> list[list[str]]:
    words, cur = [], []
    for t in tokens:
        if t == WORD:
            if cur:
                words.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        words.append(cur)
    return words


@dataclass(frozen=True)
class Scheme:
    name: str

    def encode(self, text: str) -> list[str]:
        raise NotImplementedError

    def decode(self, tokens: list[str]) -> str:
        raise NotImplementedError


class CharScheme(Scheme):
    """Caractères NFD de `tonal_target` : chaque marque de ton est un token à part."""

    def encode(self, text: str) -> list[str]:
        return [WORD if ch == " " else ch for ch in tonal_target(text)]

    def decode(self, tokens: list[str]) -> str:
        return " ".join("".join(w) for w in _words(tokens))


class SyllableScheme(Scheme):
    """Une syllabe tonale = un token, écrit comme `syllabify` (`nɔ1`)."""

    def encode(self, text: str) -> list[str]:
        out: list[str] = []
        for word in tonal_target(text).split():
            if out:
                out.append(WORD)
            out += [nfc(b) + "".join(TONE_DIGIT[t] for t in tone) for b, tone in syllables(word)]
        return out

    def decode(self, tokens: list[str]) -> str:
        words = []
        for w in _words(tokens):
            sylls = []
            for tok in w:
                m = _SYLLABLE_TOKEN.match(tok)
                if m:
                    sylls.append((m.group(1), tone_from_digits(m.group(2))))
            if sylls:
                words.append(_join_word(sylls))
        return " ".join(words)


class BaseToneScheme(Scheme):
    """Base syllabique sans ton, suivie d'un token de ton (`1`…`5`) seulement si la syllabe est marquée."""

    def encode(self, text: str) -> list[str]:
        out: list[str] = []
        for word in tonal_target(text).split():
            if out:
                out.append(WORD)
            for b, tone in syllables(word):
                out.append(nfc(b))
                out += [TONE_DIGIT[t] for t in tone]
        return out

    def decode(self, tokens: list[str]) -> str:
        words = []
        for w in _words(tokens):
            sylls: list[list[str]] = []
            for tok in w:
                if tok in DIGIT_TONE:
                    # ton orphelin (sans syllabe avant) : ignoré. Ton répété : gardé, comme `char` et `syllable` ;
                    # 141 références en ont un (`nyu33`, `klo11`, surtout dans l'incertain) et la métrique le compte.
                    if sylls:
                        sylls[-1][1] = "".join(sorted(sylls[-1][1] + DIGIT_TONE[tok]))
                else:
                    sylls.append([tok, ""])
            if sylls:
                words.append(_join_word([(b, t) for b, t in sylls]))
        return " ".join(words)


SCHEMES = {s.name: s for s in (CharScheme("char"), SyllableScheme("syllable"), BaseToneScheme("base_tone"))}


def get_scheme(name: str) -> Scheme:
    return SCHEMES[name]


def build_vocab(scheme: Scheme, texts: list[str]) -> collections.Counter:
    vocab: collections.Counter = collections.Counter()
    for t in texts:
        vocab.update(scheme.encode(t))
    return vocab


MAX_CHARS_PER_S = 30.0
"""Au-delà, l'extrait est mal découpé ou sa transcription boucle (« yi yi yi… »). Le 99,9ᵉ centile du corpus est
≈ 20 caractères/s ; 19 extraits sur 136 000 dépassent 30 (ex. `bib_013007` : 70 caractères en 0,58 s)."""


def chars_per_s(text: str, duration: float) -> float:
    """Débit en caractères NFD (tons compris), indépendant du schéma : sert à repérer les extraits invraisemblables."""
    return len(tonal_target(text)) / duration if duration > 0 else float("inf")


def implausible(text: str, duration: float, max_chars_per_s: float = MAX_CHARS_PER_S) -> bool:
    return chars_per_s(text, duration) > max_chars_per_s


def vocab_stats(scheme: Scheme, train: list[tuple[str, float]], evaluation: list[tuple[str, float]]) -> dict:
    """train / evaluation = [(texte, durée en s)]. Taille du vocabulaire, débit de tokens, couverture.

    `max_tokens_per_s` / `p99_tokens_per_s` comptent aussi les blancs obligatoires du CTC entre deux tokens
    identiques : au-delà de ~50 tokens/s (trame de 20 ms) ou ~25 (40 ms), l'alignement CTC devient impossible.
    Ils sont calculés sans les extraits invraisemblables (`implausible`), comptés à part dans `implausible_utts`."""
    vocab = build_vocab(scheme, [t for t, _ in train])
    n_tok = sum(vocab.values())
    dur = sum(d for _, d in train) or 1.0
    rates, bad = [], 0
    for t, d in train:
        if implausible(t, d):
            bad += 1
            continue
        toks = scheme.encode(t)
        rates.append((len(toks) + sum(a == b for a, b in zip(toks, toks[1:]))) / d)
    rates.sort()
    worst = rates[-1] if rates else 0.0
    p99 = rates[min(len(rates) - 1, int(0.99 * len(rates)))] if rates else 0.0
    oov = oov_utts = ev_tok = 0
    for t, _ in evaluation:
        toks = scheme.encode(t)
        miss = sum(tok not in vocab for tok in toks)
        ev_tok += len(toks)
        oov += miss
        oov_utts += miss > 0
    singletons = sum(1 for v in vocab.values() if v == 1)
    return {
        "scheme": scheme.name,
        "vocab_size": len(vocab),
        "singletons": singletons,
        "tokens_per_s": n_tok / dur,
        "max_tokens_per_s": worst,
        "p99_tokens_per_s": p99,
        "implausible_utts": bad,
        "eval_oov_token_rate": oov / ev_tok if ev_tok else 0.0,
        "eval_utts_with_oov": oov_utts / len(evaluation) if evaluation else 0.0,
    }
