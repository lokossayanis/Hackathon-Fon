#!/usr/bin/env python
"""Construit les LM KenLM et mesure leur perplexité sur la validation (issue #10).

Prérequis : `python scripts/lm/build_corpus.py`, et `lmplz` / `build_binary` de KenLM dans le PATH (compilés depuis
https://github.com/kpu/kenlm, Boost requis).

    python scripts/lm/build_lm.py                                   # grille par défaut
    python scripts/lm/build_lm.py --corpus general --unit syl --orders 5 --prune "0 0 1"

Pour chaque (corpus, unité, ordre) : ARPA → binaire mmap (trie, quantifié 8 bits), taille, perplexité sur
val_general et val_bible, et temps de requête. Résultats : data/lm/results.json (+ tableau à l'écran).
"""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import kenlm


def perplexity(model, path):
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l]
    logp, n, oov = 0.0, 0, 0
    t0 = time.perf_counter()
    for l in lines:
        for prob, _, is_oov in model.full_scores(l, bos=True, eos=True):
            logp += prob; n += 1; oov += is_oov
    dt = time.perf_counter() - t0
    return {"ppl": round(10 ** (-logp / n), 2), "oov": round(oov / n, 4), "us_per_token": round(dt / n * 1e6, 2)}


def build(corpus, order, out_arpa, prune):
    cmd = ["lmplz", "-o", str(order), "--text", str(corpus), "--arpa", str(out_arpa), "--discount_fallback", "-S", "20%"]
    if prune:
        cmd += ["--prune", *prune.split()]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=Path("data/lm"))
    ap.add_argument("--corpus", nargs="+", default=["general", "bible"])
    ap.add_argument("--unit", nargs="+", default=["words", "syl"])
    ap.add_argument("--orders", nargs="+", type=int, help="défaut : 2 3 4 pour les mots, 3 4 5 6 pour les syllabes")
    ap.add_argument("--prune", default="", help="seuils d'élagage par ordre, ex. \"0 0 1\"")
    a = ap.parse_args()

    out_dir = a.dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for corpus in a.corpus:
        for unit in a.unit:
            orders = a.orders or ([2, 3, 4] if unit == "words" else [3, 4, 5, 6])
            for order in orders:
                name = f"{corpus}.{unit}.{order}gram" + (".pruned" if a.prune else "")
                arpa, binary = out_dir / f"{name}.arpa", out_dir / f"{name}.bin"
                build(a.dir / f"{corpus}.{unit}.txt", order, arpa, a.prune)
                subprocess.run(["build_binary", "-q", "8", "-b", "8", "trie", str(arpa), str(binary)], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                arpa.unlink()
                m = kenlm.Model(str(binary))
                r = {"name": name, "corpus": corpus, "unit": unit, "order": order, "size_mb": round(binary.stat().st_size / 1e6, 2)}
                for v in ("val_general", "val_bible"):
                    r[v] = perplexity(m, a.dir / f"{v}.{unit}.txt")
                results.append(r)
                print(f"{name:32s} {r['size_mb']:7.2f} Mo  ppl val_general {r['val_general']['ppl']:8.2f} "
                      f"(oov {r['val_general']['oov']:.3f})  val_bible {r['val_bible']['ppl']:8.2f} "
                      f"(oov {r['val_bible']['oov']:.3f})  {r['val_general']['us_per_token']} µs/token", flush=True)
    path = a.dir / "results.json"
    old = json.loads(path.read_text()) if path.exists() else []
    keep = [o for o in old if o["name"] not in {r["name"] for r in results}]
    path.write_text(json.dumps(keep + results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
