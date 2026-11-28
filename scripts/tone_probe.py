"""Sondage du ton par couche d'un encodeur Omnilingual (#21, analyse des tons du papier de synthèse).

    PYTHONPATH=src python scripts/tone_probe.py --logprobs outputs/relabel2/val_logprobs.npz \
        --vocab outputs/relabel2/model/fongbe_vocab.json \
        --encoder pre-entraine=hf-audio/omniasr-ctc-300m-v2 --encoder fine-tune=system/encoder \
        [--manifest data/manifests/val_general.jsonl] [--out outputs/tone_probe]

1. Alignement forcé (Viterbi CTC) de la référence sur les log-probabilités d'un modèle fine-tuné : chaque caractère
   reçoit ses trames. Chaque syllabe (découpage de `official/score.py`) est ancrée sur la première trame de sa
   voyelle (ou de sa consonne syllabique).
2. Pour chaque encodeur, états cachés des 25 niveaux (sortie du front-end + 24 couches) moyennés sur une fenêtre
   fixe de ±`--half-window` trames (2 → 5 trames, 100 ms) autour de cette ancre. La fenêtre a la même longueur pour
   tous les tons : le CTC est piqué (une voyelle sans ton tient souvent sur une trame, son diacritique en ajoute une),
   une fenêtre « syllabe entière » laisserait la sonde lire la longueur au lieu du ton.
3. Sonde linéaire (régression logistique multinomiale, classes pondérées) qui prédit le ton de la syllabe :
   sans marque, haut, bas, montant. Validation croisée à 2 plis **par voix** (on teste sur des voix jamais vues).
   Mesure : exactitude équilibrée (moyenne des rappels ; le hasard vaut 25 %).
Les syllabes sans marque et hautes sont sous-échantillonnées (`--keep-frequent`) ; les tons bas et montants,
plus rares, sont tous gardés.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata as ud
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "official")]

from score import TONES, VOWELS, syllables  # noqa: E402

LABELS = {"": 0, "́": 1, "̀": 2, "̌": 3}
NAMES = ["sans marque", "haut", "bas", "montant"]


def syllable_spans(text: str) -> list[tuple[str, list[int], int]]:
    """(ton, positions des caractères, position de la voyelle) de chaque syllabe, dans le texte sans espaces de bord. Même découpage que
    `official/score.py:syllables` (vérifié par l'appelant)."""
    out, pos = [], 0
    for word in text.split(" "):
        units = []                                            # [base, [marques], [positions]]
        for k, c in enumerate(word):
            if ud.category(c).startswith("M") and units:
                units[-1][1].append(c); units[-1][2].append(pos + k)
            elif not ud.category(c).startswith("M"):
                units.append([c, [], [pos + k]])
        i, onset = 0, []
        while i < len(units):
            b, m, p = units[i]
            tone = "".join(sorted(x for x in m if x in TONES))
            if b in VOWELS:
                span = onset + p; onset = []
                if i + 1 < len(units) and units[i + 1][0] == "n" and not units[i + 1][1] and (
                        i + 2 >= len(units) or units[i + 2][0] not in VOWELS):
                    span += units[i + 1][2]; i += 1
                out.append((tone, span, p[0])); i += 1
            elif tone:
                out.append((tone, onset + p, p[0])); onset = []; i += 1
            else:
                onset += p; i += 1
        if onset:
            out.append(("", onset, -1))
        pos += len(word) + 1
    return out


def ctc_align(lp: np.ndarray, ids: list[int]) -> np.ndarray:
    """Viterbi CTC : pour chaque symbole de `ids`, [première trame, dernière trame] (blank = 0)."""
    T, S = len(lp), 2 * len(ids) + 1
    ext = np.zeros(S, dtype=int); ext[1::2] = ids
    NEG = -1e30
    dp = np.full((T, S), NEG); bp = np.zeros((T, S), dtype=np.int8)
    dp[0, 0] = lp[0, 0]
    if S > 1:
        dp[0, 1] = lp[0, ext[1]]
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    for t in range(1, T):
        prev = dp[t - 1]
        c0 = prev
        c1 = np.concatenate([[NEG], prev[:-1]])
        c2 = np.where(skip, np.concatenate([[NEG, NEG], prev[:-2]]), NEG)
        stack = np.stack([c0, c1, c2])
        bp[t] = stack.argmax(0)
        dp[t] = stack.max(0) + lp[t, ext]
    s = S - 1 if S == 1 or dp[-1, S - 1] >= dp[-1, S - 2] else S - 2
    spans = np.full((len(ids), 2), -1)
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            k = s // 2
            spans[k, 0] = t
            if spans[k, 1] < 0:
                spans[k, 1] = t
        s -= int(bp[t, s])
    return spans


def collect(rows, lps, vocab, keep_frequent, seed, half):
    """Syllabes retenues : (indice de l'extrait, première trame, dernière trame, ton, voix)."""
    index = {c: i for i, c in enumerate(vocab)}
    rng = np.random.default_rng(seed)
    items, mismatched = [], 0
    for u, r in enumerate(rows):
        text = " ".join(ud.normalize("NFD", r["target"]).split())
        if any(c not in index for c in text):
            continue
        spans = syllable_spans(text)
        if [s[0] for s in spans] != [t for _, t in syllables(text)]:
            mismatched += 1
            continue
        frames = ctc_align(lps[r["id"]].astype(np.float32), [index[c] for c in text])
        T = len(lps[r["id"]])
        for tone, _, anchor in spans:
            if anchor < 0 or tone not in LABELS or (LABELS[tone] < 2 and rng.random() > keep_frequent):
                continue
            c = int(frames[anchor, 0])
            items.append((u, max(0, c - half), min(T - 1, c + half), LABELS[tone], r["speaker"]))
    return items, mismatched


@torch.no_grad()
def pooled_states(name, rows, items, data_root, device):
    from transformers import AutoConfig, AutoProcessor, OmniASRForCTC
    from transformers.models.omniasr.modeling_omniasr import OmniASRAudioModel
    processor = AutoProcessor.from_pretrained(name)
    # charger OmniASRAudioModel depuis un checkpoint complet laisserait des poids aléatoires : on lit l'architecture
    if "OmniASRForCTC" in (AutoConfig.from_pretrained(name).architectures or []):
        enc = OmniASRForCTC.from_pretrained(name).model.audio_tower
    else:
        enc = OmniASRAudioModel.from_pretrained(name)
    enc = enc.to(device).eval()
    by_utt = {}
    for j, it in enumerate(items):
        by_utt.setdefault(it[0], []).append(j)
    feats = None
    for u, js in by_utt.items():
        x, _ = sf.read(Path(data_root) / rows[u]["audio_path"], dtype="float32")
        inp = processor.feature_extractor([x], sampling_rate=16000, return_tensors="pt")
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            hs = enc(input_values=inp["input_values"].to(device), output_hidden_states=True).hidden_states
        hs = torch.stack(hs)[:, 0].float()                    # (25, T, D)
        if feats is None:
            feats = np.zeros((len(items), hs.shape[0], hs.shape[2]), dtype=np.float16)
        for j in js:
            _, a, b, _, _ = items[j]
            b = min(b, hs.shape[1] - 1)
            feats[j] = hs[:, a:b + 1].mean(1).cpu().numpy()
    return feats


def probe(X_tr, y_tr, X_te, y_te, device, l2=1e-3, iters=200):
    """Régression logistique multinomiale (LBFGS), classes pondérées ; renvoie l'exactitude équilibrée et les rappels."""
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-5
    Xtr = torch.tensor((X_tr - mu) / sd, device=device); Xte = torch.tensor((X_te - mu) / sd, device=device)
    ytr = torch.tensor(y_tr, device=device)
    counts = torch.bincount(ytr, minlength=4).float()
    weight = counts.sum() / (4 * counts.clamp(min=1))
    W = torch.zeros(Xtr.shape[1], 4, device=device, requires_grad=True)
    b = torch.zeros(4, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr, weight=weight) + l2 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    pred = (Xte @ W + b).argmax(1).cpu().numpy()
    rec = [float((pred[y_te == k] == k).mean()) if (y_te == k).any() else float("nan") for k in range(4)]
    return float(np.nanmean(rec)), rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logprobs", type=Path, required=True, help="npz {id: log-probs CTC} d'un modèle fine-tuné")
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--encoder", action="append", required=True, help="nom=chemin ou identifiant du Hub")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "val_general.jsonl")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--keep-frequent", type=float, default=0.3)
    ap.add_argument("--half-window", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "tone_probe")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.loads(a.vocab.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in a.manifest.open(encoding="utf-8")]
    lps = np.load(a.logprobs)
    rows = [r for r in rows if r["id"] in lps]
    items, mismatched = collect(rows, lps, vocab, a.keep_frequent, a.seed, a.half_window)
    y = np.array([it[3] for it in items]); spk = np.array([it[4] for it in items])
    # 2 plis de voix équilibrés en nombre de syllabes
    voices = sorted(set(spk), key=lambda s: -(spk == s).sum())
    fold = {}
    load = [0, 0]
    for s in voices:
        k = int(load[1] < load[0]); fold[s] = k; load[k] += int((spk == s).sum())
    f = np.array([fold[s] for s in spk])
    print(f"{len(items)} syllabes ({', '.join(f'{NAMES[k]} {(y == k).sum()}' for k in range(4))}), "
          f"{len(set(spk))} voix, plis {load} ; {mismatched} extraits écartés (découpage différent)", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    report = {"syllables": {NAMES[k]: int((y == k).sum()) for k in range(4)}, "voices": len(set(spk)),
              "folds": {s: int(k) for s, k in fold.items()}, "encoders": {}}
    for spec in a.encoder:
        name, path = spec.split("=", 1)
        X = pooled_states(path, rows, items, a.data, device)
        layers = []
        for layer in range(X.shape[1]):
            scores, recalls = [], []
            for k in (0, 1):
                tr, te = f != k, f == k
                s, rec = probe(X[tr, layer].astype(np.float32), y[tr], X[te, layer].astype(np.float32), y[te], device)
                scores.append(s); recalls.append(rec)
            layers.append({"layer": layer, "balanced_accuracy": float(np.mean(scores)),
                           "recall": dict(zip(NAMES, np.nanmean(recalls, 0).round(4).tolist()))})
            print(f"{name:>12} couche {layer:2d} : {100 * layers[-1]['balanced_accuracy']:.1f} %", flush=True)
        report["encoders"][name] = {"path": path, "layers": layers}
        del X
    (a.out / "tone_probe.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    names = list(report["encoders"])
    lines = ["| Couche | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for layer in range(len(report["encoders"][names[0]]["layers"])):
        cells = [f"{100 * report['encoders'][n]['layers'][layer]['balanced_accuracy']:.1f}" for n in names]
        lines.append(f"| {layer} | " + " | ".join(cells) + " |")
    (a.out / "tone_probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
