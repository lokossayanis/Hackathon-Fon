#!/usr/bin/env python
"""Construit les corpus texte des LM n-gram (issue #10) à partir des splits de `fongbe_asr.data`.

Règlement : uniquement les transcriptions du concours, aucun texte externe, aucune autre Bible. Les voix de
validation (`val_general`) et le livre de validation (`val_bible`) sont exclus pour ne pas tricher à la mesure.

    PYTHONPATH=src python scripts/lm/build_corpus.py [--with-uncertain] [--out data/lm]
    PYTHONPATH=src python scripts/lm/build_corpus.py --final --out data/lm_final   # LM de soumission (#20)

`--final` remet la validation dans les corpus (voix val_general → LM général, livre de validation → LM Bible) : plus
de texte pour décoder le test, avec les réglages trouvés sur la validation. Ces LM ne servent plus à mesurer.

Sorties (une phrase par ligne, texte normalisé `target` = celui que le modèle acoustique apprend) :
  general.words.txt / bible.words.txt     mots tonals            → LM de mots (décodage CTC caractères)
  general.syl.txt   / bible.syl.txt       syllabes `syllabify()` → LM de syllabes (unité de la métrique)
  val_general.* / val_bible.*             mêmes formats, pour mesurer la perplexité
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fongbe_asr.data import build_splits  # noqa: E402
from syllabify import syllabify  # noqa: E402  (chemin official/ ajouté par fongbe_asr.data)


def write(lines, path):
    lines = [l for l in lines if l]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    toks = sum(len(l.split()) for l in lines)
    return {"lines": len(lines), "tokens": toks, "vocab": len({t for l in lines for t in l.split()})}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/lm"))
    ap.add_argument("--val-book", default="JDG")
    ap.add_argument("--with-uncertain", action="store_true", help="ajoute le texte de Train_uncertain au LM général")
    ap.add_argument("--final", action="store_true", help="ajoute la validation aux corpus (LM de soumission)")
    a = ap.parse_args()

    splits, _ = build_splits(a.data, a.val_book, max_train_duration=1e9)   # le LM n'a pas de limite de durée
    general = [u for u in splits["train"] if u.source == "reliable"]
    if a.with_uncertain:
        general += splits["train_uncertain"]
    bible = [u for u in splits["train"] if u.source == "religious"]
    if a.final:
        general += splits["val_general"]
        bible += splits["val_bible"]
    sets = {"general": general, "bible": bible, "val_general": splits["val_general"], "val_bible": splits["val_bible"]}

    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, items in sets.items():
        words = [" ".join(u.target.split()) for u in items]
        syls = [syllabify(u.text) for u in items]
        report[name] = {"words": write(words, a.out / f"{name}.words.txt"),
                        "syl": write(syls, a.out / f"{name}.syl.txt")}
        if not name.startswith("val"):      # liste de mots (unigrammes) pour le décodeur pyctcdecode
            (a.out / f"{name}.unigrams.txt").write_text("\n".join(sorted({w for l in words for w in l.split()})),
                                                       encoding="utf-8")
    # recouvrement : part des phrases de validation déjà vues mot pour mot dans le corpus LM
    seen = set((a.out / "general.words.txt").read_text(encoding="utf-8").splitlines()) | \
        set((a.out / "bible.words.txt").read_text(encoding="utf-8").splitlines())
    for v in ("val_general", "val_bible"):
        lines = (a.out / f"{v}.words.txt").read_text(encoding="utf-8").splitlines()
        report[v]["exact_overlap"] = round(sum(l in seen for l in lines) / max(len(lines), 1), 4)
    report["with_uncertain"] = a.with_uncertain
    report["final"] = a.final
    (a.out / "corpus_stats.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
