"""Moyenne des poids de l'élève Zipformer-CTC entre plusieurs epochs, puis évaluation sur la validation.

Deux façons de moyenner les epochs a..b (inclus) :
  - `icefall` : à partir du `model_avg` cumulé (moyenne des instantanés tous les `--avg-period` lots depuis le début),
    avg(a..b) = (avg_b · n_b − avg_{a−1} · n_{a−1}) / (n_b − n_{a−1}), n = nombre de lots (champ `batch_idx`).
    C'est la moyenne de tous les instantanés pris pendant les epochs a..b (icefall, `--use-averaged-model`).
  - `plain` : moyenne simple des poids `model` de fin d'epoch a, a+1, …, b.

Les points de reprise sont cherchés dans `<exp>/keep/` puis `<exp>/` (train_student.py n'en garde que 2).

    PYTHONPATH=src python scripts/average_student.py --exp runs/student-small --ranges 31-40 34-40 36-40
    # → preds-avgN-<mode>-<a>-<b>.csv par candidat, averaging.jsonl, et le meilleur dans <exp>/averaged.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_student as ts  # noqa: E402  (fixe aussi PYTORCH_CUDA_ALLOC_CONF avant torch)
from train_student import torch  # noqa: E402


def find_ckpt(exp: Path, epoch: int) -> Path:
    for d in (exp / "keep", exp):
        if (p := d / f"epoch-{epoch}.pt").exists():
            return p
    sys.exit(f"epoch-{epoch}.pt introuvable dans {exp}/keep ni {exp}")


def load(exp: Path, epoch: int) -> dict:
    return torch.load(find_ckpt(exp, epoch), map_location="cpu", weights_only=False)


def average_icefall(exp: Path, a: int, b: int) -> dict:
    end, start = load(exp, b), load(exp, a - 1)
    n_end, n_start = end["batch_idx"], start["batch_idx"]
    out = {}
    for k, v_end in end["model_avg"].items():
        if v_end.is_floating_point():
            v = (v_end.double() * n_end - start["model_avg"][k].double() * n_start) / (n_end - n_start)
            out[k] = v.float()
        else:
            out[k] = end["model"][k]
    return out


def average_plain(exp: Path, a: int, b: int) -> dict:
    acc, last = None, None
    for e in range(a, b + 1):
        last = load(exp, e)["model"]
        if acc is None:
            acc = {k: v.double().clone() for k, v in last.items() if v.is_floating_point()}
        else:
            for k in acc:
                acc[k] += last[k].double()
    n = b - a + 1
    return {k: (acc[k] / n).float() if k in acc else v for k, v in last.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ts.ROOT / "data")
    ap.add_argument("--ranges", nargs="+", required=True, help="epochs a-b inclus, ex. 31-40 34-40")
    ap.add_argument("--modes", nargs="+", choices=["icefall", "plain"], default=["icefall", "plain"])
    ap.add_argument("--max-duration", type=float, default=300.0)
    ap.add_argument("--num-workers", type=int, default=2)
    a = ap.parse_args()

    cfg = json.loads((a.exp / "config.json").read_text())
    tok = ts.CharTokenizer.load(a.exp / "tokens.txt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ts.ZipformerCTC(len(tok), cfg["config"]).to(device)

    val_loaders = {}
    for split in ("val_general", "val_bible"):
        items = ts.load_items(a.data / "manifests" / f"{split}.jsonl", None)
        ds = ts.UtteranceSet(items, a.data, speed_perturb=False)
        bs = ts.DurationBatchSampler([u["duration"] for u in items], a.max_duration, shuffle=False, seed=0)
        val_loaders[split] = (torch.utils.data.DataLoader(ds, batch_sampler=bs, collate_fn=ts.collate,
                                                          num_workers=a.num_workers,
                                                          worker_init_fn=ts.worker_init), items)

    best = None
    for rng in a.ranges:
        lo, hi = map(int, rng.split("-"))
        for mode in a.modes:
            weights = (average_icefall if mode == "icefall" else average_plain)(a.exp, lo, hi)
            model.load_state_dict(weights)
            tag = f"avg-{mode}-{lo}-{hi}"
            r = ts.evaluate(model, val_loaders, tok, device, a.exp, tag)
            print(f"{tag:22s} val_general {r['val_general']['weighted_wer']:.4f}  "
                  f"val_bible {r['val_bible']['weighted_wer']:.4f}  val_mix {r['val_mix']:.4f}", flush=True)
            with (a.exp / "averaging.jsonl").open("a") as f:
                f.write(json.dumps({"tag": tag, **r}) + "\n")
            if best is None or r["val_mix"] < best[1]["val_mix"]:
                best = (tag, r)
                torch.save({"model": weights, "config": cfg["config"], "encoder": cfg["encoder"], "epoch": hi,
                            "source": tag, "val": r}, a.exp / "averaged.pt")
    print(f"meilleur : {best[0]} val_mix {best[1]['val_mix']:.4f} → {a.exp / 'averaged.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
