"""Manifestes de l'A/B de l'issue #9 (fiable seul / + incertain / + incertain sans tons).

    PYTHONPATH=src python scripts/prepare_data.py                                   # d'abord : data/manifests/
    PYTHONPATH=src python scripts/make_ab_uncertain.py [--hours 20] [--seed 42] [--per-protocol]
    python scripts/download_audio.py --parts reliable religious uncertain \\
        --only data/manifests/ab9/*.jsonl data/manifests/val_general.jsonl data/manifests/val_bible.jsonl

Sorties dans data/manifests/ab9/ : un JSONL par variante (même format que train.jsonl) et summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fongbe_asr.data import read_manifest  # noqa: E402
from fongbe_asr.variants import build_variants, summary  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", type=Path, default=ROOT / "data" / "manifests")
    ap.add_argument("--out", type=Path, help="défaut : <manifests>/ab9")
    ap.add_argument("--hours", type=float, default=20.0, help="heures de fiable ET d'incertain")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-protocol", action="store_true", help="ajoute B_p1, B_p2, B_p3")
    a = ap.parse_args()
    out = a.out or a.manifests / "ab9"
    out.mkdir(parents=True, exist_ok=True)

    variants = build_variants(read_manifest(a.manifests / "train.jsonl"),
                              read_manifest(a.manifests / "train_uncertain.jsonl"),
                              a.hours, a.hours, a.seed, a.per_protocol)
    stats = {"seed": a.seed, "hours": a.hours}
    for name, items in variants.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for u in items:
                f.write(json.dumps(u, ensure_ascii=False) + "\n")
        stats[name] = summary(items)
        print(f"{name:20s} {stats[name]['utterances']:6d} extraits  {stats[name]['hours']:5.1f} h  "
              f"{stats[name]['hours_by_part']}")
    (out / "summary.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
