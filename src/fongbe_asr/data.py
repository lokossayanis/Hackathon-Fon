"""Chargement des CSV du concours, splits de validation et manifestes JSONL.

Splits (imitent le test : voix jamais vues + livre biblique jamais vu) :
  - val_general : Train_reliable avec recommended_validation == 1 (14 voix, 5,3 h)
  - val_bible   : un livre entier de Train_religious retiré du train (JDG par défaut, 2,8 h)
  - train       : le reste du fiable + le reste de la Bible
  - train_uncertain : Train_uncertain, à part (son usage est une décision d'expérience)
  - test        : Test.csv (pas de texte)

Chaque ligne de manifeste : id, audio_path (relatif à la racine des données), text (brut), target (texte normalisé
NFD, lettres + tons + espaces, via `syllabify.tonal_target`), duration, source, speaker, et book / protocol si présents.
"""
from __future__ import annotations

import csv
import json
import sys
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))
from syllabify import syllabify, tonal_target  # noqa: E402

SOURCES = {"reliable": "Train_reliable.csv", "uncertain": "Train_uncertain.csv", "religious": "Train_religious.csv"}
SAMPLE_RATE = 16_000
DEFAULT_VAL_BOOK = "JDG"  # livre biblique retiré du train pour val_bible


@dataclass
class Utterance:
    id: str
    audio_path: str
    source: str
    text: str = ""
    target: str = ""
    duration: float = 0.0
    speaker: str = ""
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        d = asdict(self)
        d.update(d.pop("extra"))
        return json.dumps(d, ensure_ascii=False)


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_source(data_dir: Path, source: str) -> list[Utterance]:
    out = []
    for row in _read_csv(data_dir / SOURCES[source]):
        extra = {k: row[k] for k in ("book", "chapter", "protocol", "recommended_validation") if k in row}
        text = row["transcription"] or ""
        out.append(Utterance(
            id=row["id"], audio_path=row["audio_path"], source=source, text=text, target=tonal_target(text),
            duration=float(row["duration"]), speaker=row["speaker_id"], extra=extra,
        ))
    return out


def load_test(data_dir: Path) -> list[Utterance]:
    return [Utterance(id=r["id"], audio_path=r["audio_path"], source="test") for r in _read_csv(data_dir / "Test.csv")]


def check_wav(path: Path) -> str | None:
    """None si le WAV est conforme (mono, 16 kHz, 16 bits), sinon la raison."""
    if not path.exists():
        return "absent"
    try:
        with wave.open(str(path)) as w:
            if w.getnchannels() != 1 or w.getframerate() != SAMPLE_RATE or w.getsampwidth() != 2:
                return f"format {w.getnchannels()}ch/{w.getframerate()}Hz/{8 * w.getsampwidth()}bits"
    except (wave.Error, EOFError) as exc:
        return f"illisible ({exc})"
    return None


def build_splits(data_dir: Path, val_book: str = DEFAULT_VAL_BOOK, max_train_duration: float = 25.0,
                 max_chars_per_s: float = 30.0) -> tuple[dict, dict]:
    """Renvoie (splits, stats). Exclus du train seulement : texte vide, durée > max_train_duration, ou débit
    > max_chars_per_s caractères (NFD) par seconde. Ce dernier cas est une transcription fausse ou un audio tronqué
    (ex. bib_013007 : 70 symboles en 0,58 s) : la perte CTC y est infinie et met des NaN dans les poids en bf16."""
    reliable = load_source(data_dir, "reliable")
    religious = load_source(data_dir, "religious")
    uncertain = load_source(data_dir, "uncertain")

    books = {u.extra["book"] for u in religious}
    if val_book not in books:
        raise ValueError(f"livre {val_book!r} inconnu, choix : {sorted(books)}")

    is_val = lambda u: u.extra.get("recommended_validation") == "1"  # noqa: E731
    val_general = [u for u in reliable if is_val(u)]
    val_bible = [u for u in religious if u.extra["book"] == val_book]
    train_all = [u for u in reliable if not is_val(u)] + [u for u in religious if u.extra["book"] != val_book]

    keep = lambda u: (u.target.strip() and u.duration <= max_train_duration  # noqa: E731
                      and len(u.target) <= max_chars_per_s * max(u.duration, 1e-3))
    train = [u for u in train_all if keep(u)]
    train_unc = [u for u in uncertain if keep(u)]

    val_speakers = {u.speaker for u in val_general}
    leak = val_speakers & {u.speaker for u in train + train_unc}
    if leak:
        raise RuntimeError(f"voix de validation présentes dans le train : {sorted(leak)}")

    splits = {"train": train, "train_uncertain": train_unc, "val_general": val_general, "val_bible": val_bible,
              "test": load_test(data_dir)}
    stats = {name: _stats(items) for name, items in splits.items()}
    stats["excluded"] = {
        "train": _stats([u for u in train_all if not keep(u)]),
        "train_uncertain": _stats([u for u in uncertain if not keep(u)]),
        "rule": f"texte vide, durée > {max_train_duration} s ou débit > {max_chars_per_s} caractères/s",
    }
    stats["val_book"] = val_book
    return splits, stats


def _stats(items: list[Utterance]) -> dict:
    hours = sum(u.duration for u in items) / 3600
    return {"utterances": len(items), "hours": round(hours, 2), "speakers": len({u.speaker for u in items if u.speaker}),
            "syllables": sum(len(syllabify(u.text).split()) for u in items if u.text)}


def write_manifest(items: list[Utterance], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for u in items:
            f.write(u.to_json() + "\n")


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
