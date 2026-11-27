"""Analyse des erreurs par voix sur une validation (#8) : erreurs, acoustique, confiance, emprunts français.

    python scripts/voice_analysis.py --predictions outputs/relabel2/val_predictions.csv \
        [--logprobs outputs/relabel2/val_logprobs.npz] [--manifest data/manifests/val_general.jsonl] \
        [--focus JML_S125 JML_S057] [--out outputs/voice_analysis]

Écrit `utterances.csv` (une ligne par extrait) et `voices.csv` (une ligne par voix), affiche le tableau par voix,
puis les confusions de syllabes des voix de `--focus`. Les prédictions sont au format `id, transcription`.
"""
import argparse
import collections
import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "official"))
from score import measure, syllables  # noqa: E402

FRENCH = re.compile(r"r|q|eu|ou|au|oi|ch|th|ph|tion|ç")   # graphies absentes de l'orthographe du fon


def is_french(word):
    return bool(FRENCH.search(word)) and not re.search("[ɖɛɔ]", word)


def acoustic(path):
    """Niveau, plafond spectral, débit de parole utile et variabilité de F0 (autocorrélation) d'un fichier."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    fl, hop = int(0.025 * sr), int(0.010 * sr)
    n = 1 + max(0, (len(x) - fl) // hop)
    fr = np.lib.stride_tricks.as_strided(x, (n, fl), (x.strides[0] * hop, x.strides[0])).copy()
    fr -= fr.mean(1, keepdims=True)
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    speech = e > np.percentile(e, 95) - 20
    S = (np.abs(np.fft.rfft(fr[speech] * np.hanning(fl), axis=1)) ** 2).sum(0) + 1e-12
    f = np.fft.rfftfreq(fl, 1 / sr)
    ceiling = float(f[10 * np.log10(S / S.max()) > -50].max())   # plus haute fréquence à moins de 50 dB du max
    f0, w = [], int(0.040 * sr)
    lo, hi = int(sr / 400), int(sr / 60)
    for i in np.where(speech)[0][::2]:
        s = x[i * hop:i * hop + w]
        if len(s) < w:
            continue
        s = s - s.mean()
        ac = np.correlate(s, s, "full")[w - 1:]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi] / ac[0]
        k = int(np.argmax(seg))
        if seg[k] > 0.5:
            f0.append(sr / (k + lo))
    f0 = np.array(f0)
    return {"level_db": float(np.percentile(e, 90)), "clip": float(np.mean(np.abs(x) > 0.99)),
            "ceiling_hz": ceiling, "speech_frac": float(speech.mean()),
            "f0_median": float(np.median(f0)) if len(f0) > 5 else np.nan,
            "f0_sd_semitones": float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) > 5 else np.nan}


def confidence(lp):
    """Probabilité moyenne du symbole choisi sur les trames non blanches (sortie CTC en log-probabilités)."""
    lp = lp.astype("float32")
    keep = lp.argmax(1) != 0
    return float(np.exp(lp.max(1)[keep]).mean()) if keep.any() else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", default="data/manifests/val_general.jsonl")
    ap.add_argument("--data", default="data", help="dossier racine des chemins audio du manifeste")
    ap.add_argument("--logprobs", help="npz {id: log-probabilités CTC} pour la confiance du modèle")
    ap.add_argument("--focus", nargs="*", default=[], help="voix dont on affiche les confusions de syllabes")
    ap.add_argument("--out", default="outputs/voice_analysis")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    man = [json.loads(line) for line in open(a.manifest, encoding="utf-8")]
    with open(a.predictions, encoding="utf-8-sig", newline="") as f:
        hyp = {r.get("id") or r["ID"]: r.get("transcription") or r.get("Target") or "" for r in csv.DictReader(f)}
    with ProcessPoolExecutor(a.workers) as ex:
        ac = list(ex.map(acoustic, [str(Path(a.data) / r["audio_path"]) for r in man], chunksize=20))
    lps = np.load(a.logprobs) if a.logprobs else None

    rows = []
    for r, feats in zip(man, ac):
        h = hyp.get(r["id"], "")
        R, H = [b for b, _ in syllables(r["target"])], [b for b, _ in syllables(h)]
        ops = collections.Counter(op for op, _, _ in Levenshtein.editops(R, H))
        sub = {i: j for op, i, j in Levenshtein.editops(R, H) if op == "replace"}
        retro = [i for i, s in enumerate(R) if s.startswith("ɖ")]
        m = measure([(r["target"], h)])
        rows.append({"id": r["id"], "speaker": r["speaker"], "duration": r["duration"], "ref_syl": len(R),
                     "hyp_syl": len(H), "TSER": m["TSER"], "SER": m["segmental_SER_without_tones"],
                     "insertions": ops["insert"], "deletions": ops["delete"], "substitutions": ops["replace"],
                     "retroflex": len(retro), "retroflex_as_d": sum(i in sub and H[sub[i]] == "d" + R[i][1:] for i in retro),
                     "french_words": sum(map(is_french, r["target"].split())),
                     "confidence": confidence(lps[r["id"]]) if lps is not None and r["id"] in lps else np.nan,
                     "ref": r["target"], "hyp": h, **feats})
    d = pd.DataFrame(rows)
    ratio = d.hyp_syl / d.ref_syl.clip(lower=1)
    d["length_mismatch"] = (ratio > 1.4) | (ratio < 0.7)          # signe d'un désaccord audio / transcription

    voices = []
    for spk, x in d.groupby("speaker"):
        pairs = list(zip(x.ref, x.hyp))
        m = measure(pairs)
        clean = x[~x.length_mismatch]
        n = x.ref_syl.sum()
        voices.append({"speaker": spk, "utterances": len(x), "minutes": x.duration.sum() / 60,
                       "TSER": 100 * m["TSER"], "SER": 100 * m["segmental_SER_without_tones"],
                       "TER": 100 * m["TER_conditional"],
                       "ins": 100 * x.insertions.sum() / n, "del": 100 * x.deletions.sum() / n,
                       "sub": 100 * x.substitutions.sum() / n,
                       "TSER_median_utt": 100 * x.TSER.median(),
                       "mismatch_utt": int(x.length_mismatch.sum()),
                       "TSER_without_mismatch": 100 * measure(list(zip(clean.ref, clean.hyp)))["TSER"],
                       "syl_per_s": n / x.duration.sum(), "ceiling_hz": x.ceiling_hz.median(),
                       "level_db": x.level_db.median(), "f0_sd_semitones": x.f0_sd_semitones.median(),
                       "retroflex_as_d_pct": 100 * x.retroflex_as_d.sum() / max(1, x.retroflex.sum()),
                       "french_utt_pct": 100 * (x.french_words > 0).mean(), "confidence": x.confidence.median()})
    v = pd.DataFrame(voices).sort_values("TSER", ascending=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "utterances.csv", index=False)
    v.to_csv(out / "voices.csv", index=False)
    pd.set_option("display.width", 250)
    print(v.round(2).to_string(index=False))

    fr = d.french_words > 0
    t_fr = measure(list(zip(d[fr].ref, d[fr].hyp)))["TSER"]
    t_no = measure(list(zip(d[~fr].ref, d[~fr].hyp)))["TSER"]
    tot = (d.TSER * d.ref_syl).sum()
    print(f"\nextraits avec mot français : {fr.sum()} / {len(d)} ; TSER {100 * t_fr:.1f} % contre {100 * t_no:.1f} %")
    print(f"désaccords de longueur : {d.length_mismatch.sum()} extraits, "
          f"{100 * (d.TSER * d.ref_syl)[d.length_mismatch].sum() / tot:.1f} % des erreurs")
    if d.confidence.notna().any():
        print(f"corrélation de Spearman confiance / TSER par extrait : "
              f"{d[['confidence', 'TSER']].corr('spearman').iloc[0, 1]:.2f}")

    for spk in a.focus:
        c, ins, dl = collections.Counter(), collections.Counter(), collections.Counter()
        for ref, h in zip(d[d.speaker == spk].ref, d[d.speaker == spk].hyp):
            R, H = [b for b, _ in syllables(ref)], [b for b, _ in syllables(h)]
            for op, i, j in Levenshtein.editops(R, H):
                if op == "replace":
                    c[(R[i], H[j])] += 1
                elif op == "insert":
                    ins[H[j]] += 1
                else:
                    dl[R[i]] += 1
        print(f"\n== {spk}")
        print("substitutions :", ", ".join(f"{x}→{y} {k}" for (x, y), k in c.most_common(15)))
        print("insertions    :", ", ".join(f"{x} {k}" for x, k in ins.most_common(10)))
        print("suppressions  :", ", ".join(f"{x} {k}" for x, k in dl.most_common(10)))


if __name__ == "__main__":
    main()
