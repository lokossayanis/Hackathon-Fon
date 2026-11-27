"""Exporte les log-probs CTC de l'élève Zipformer (log_softmax, avant décodage) pour la fusion / la distillation.

Un .npz par ensemble, une entrée par id, float16 (T, 36), T à 25 trames/s (40 ms, sous-échantillonnage ×4 des fbank).
Les colonnes sont remises dans l'ordre du vocabulaire du professeur (`fongbe_asr.omni`, configs/vocab.json :
blank, espace, a…z, ɔ ɖ ɛ, tons) : les tableaux se lisent avec le même vocab.json que ceux du professeur. Le
`tokens.txt` de l'élève (ordre d'origine, `|` = espace) est copié à côté pour référence.

    PYTHONPATH=src python scripts/dump_student_logprobs.py --ckpt runs/student-small/averaged.pt \\
        --out runs/student-small/logprobs --splits val_general val_bible test
    # → <out>/{val_general,val_bible,test}.npz, vocab.json, tokens.txt, report.json

Contrôle : décodage glouton des log-probs exportées sur la validation → WER syllabique pondéré (doit retrouver
celui de average_student.py). Inférence fp32 (pas de bf16) ; lancer dans une unité systemd plafonnée sur le laptop.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_student as ts  # noqa: E402  (fixe aussi PYTORCH_CUDA_ALLOC_CONF avant torch)
from train_student import torch  # noqa: E402
from fongbe_asr.student import BLANK  # noqa: E402

# Ordre du professeur (omni.build_vocab) : le séparateur de mots est « » en position 1, `|` chez l'élève.
TEACHER_BLANK, TEACHER_SPACE = "<blank>", " "


def teacher_order(tok: ts.CharTokenizer, teacher_vocab: list[str]) -> np.ndarray:
    """Indices des colonnes de l'élève à prendre, dans l'ordre du vocabulaire du professeur."""
    rename = {BLANK: TEACHER_BLANK, "|": TEACHER_SPACE}
    student = [rename.get(s, s) for s in tok.symbols]
    if sorted(student) != sorted(teacher_vocab):
        sys.exit(f"vocabulaires différents : {set(student) ^ set(teacher_vocab)}")
    return np.array([student.index(s) for s in teacher_vocab])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=ts.ROOT / "runs/student-small/averaged.pt")
    ap.add_argument("--tokens", type=Path, default=None, help="défaut : tokens.txt à côté de --ckpt")
    ap.add_argument("--teacher-vocab", type=Path, default=ts.ROOT / "configs/vocab.json",
                    help="ordre des colonnes ; absent → liste intégrée (identique à omni.build_vocab)")
    ap.add_argument("--data", type=Path, default=ts.ROOT / "data")
    ap.add_argument("--splits", nargs="+", default=["val_general", "val_bible", "test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-duration", type=float, default=300.0)
    ap.add_argument("--num-workers", type=int, default=2)
    a = ap.parse_args()

    tok = ts.CharTokenizer.load(a.tokens or a.ckpt.parent / "tokens.txt")
    if a.teacher_vocab.exists():
        vocab = json.loads(a.teacher_vocab.read_text(encoding="utf-8"))
    else:
        vocab = [TEACHER_BLANK, TEACHER_SPACE] + sorted(s for s in tok.symbols if s not in (BLANK, "|"))
    perm = teacher_order(tok, vocab)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ts.ZipformerCTC(len(tok), ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    shutil.copy(a.tokens or a.ckpt.parent / "tokens.txt", a.out / "tokens.txt")
    report = {"ckpt": str(a.ckpt), "source": ck.get("source"), "frame_rate_hz": 25, "dtype": "float16",
              "precision": "fp32", "column_order": "configs/vocab.json (professeur)", "splits": {}}

    for split in a.splits:
        items = ts.load_items(a.data / "manifests" / f"{split}.jsonl", None)
        for u in items:                                  # le manifeste test n'a pas de durées
            if not u.get("duration"):
                u["duration"] = sf.info(a.data / u["audio_path"]).duration
        ds = ts.UtteranceSet(items, a.data, speed_perturb=False)
        bs = ts.DurationBatchSampler([u["duration"] for u in items], a.max_duration, shuffle=False, seed=0)
        loader = torch.utils.data.DataLoader(ds, batch_sampler=bs, collate_fn=ts.collate,
                                             num_workers=a.num_workers, worker_init_fn=ts.worker_init)
        lps = {}
        with torch.inference_mode():
            for batch in loader:
                lp, lens = model(batch["x"].to(device), batch["x_lens"].to(device))
                lp = lp.float().cpu().numpy()[:, :, perm]
                for k, (i, n) in enumerate(zip(batch["index"], lens.tolist())):
                    lps[items[i]["id"]] = lp[k, :n].astype(np.float16)
        missing = [u["id"] for u in items if u["id"] not in lps]
        if missing:
            sys.exit(f"{split} : {len(missing)} extraits sans log-probs, ex. {missing[:3]}")
        np.savez(a.out / f"{split}.npz", **{u["id"]: lps[u["id"]] for u in items})
        info = {"utterances": len(lps), "frames": int(sum(len(v) for v in lps.values()))}
        if any(u.get("text") for u in items):            # contrôle : glouton sur les log-probs fp16 exportées
            hyp = {}
            for uid, lp in lps.items():
                best = lp.argmax(-1)
                keep = np.r_[True, best[1:] != best[:-1]]
                hyp[uid] = unicodedata.normalize("NFC", " ".join("".join(vocab[t] for t in best[keep] if t != 0).split()))
            res = ts.score([(ts.syllabify(u["text"]), ts.syllabify(hyp[u["id"]])) for u in items])
            info["greedy_weighted_wer"] = round(res["weighted_wer"], 4)
        report["splits"][split] = info
        print(split, json.dumps(info), flush=True)

    if all(s in report["splits"] and "greedy_weighted_wer" in report["splits"][s] for s in ts.MIX):
        report["greedy_val_mix"] = round(sum(w * report["splits"][s]["greedy_weighted_wer"]
                                             for s, w in ts.MIX.items()), 4)
        print("val_mix", report["greedy_val_mix"])
    (a.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
