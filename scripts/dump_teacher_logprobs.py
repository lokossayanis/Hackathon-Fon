"""Exporte les log-probs CTC du professeur Omnilingual fine-tuné (sortie `model/` d'un notebook Kaggle, ex.
`fongbe-omni300m-aug`, #34) sur nos manifestes locaux, pour distiller l'élève (#15).

Même inférence que la cellule `dump_logprobs` des notebooks : feature extractor du modèle, autocast fp16,
log_softmax en fp32, trames valides via `_get_output_attention_mask`, audio à vitesse 1,0 et sans SpecAugment
(`model.eval()`). Sortie au format lu par `fongbe_asr.distill.TeacherLogprobs` :

    <out>/<split>.npz   (ou <split>-000.npz, -001… au-delà de --shard-size extraits) une entrée par id, (T_prof ≈ 50 trames/s, 36) float16, colonnes dans l'ordre de vocab.json
    <out>/vocab.json    vocabulaire du professeur (copie de fongbe_vocab.json)
    <out>/report.json   extraits, trames, glouton sur la validation (contrôle : doit retrouver le notebook)

    systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 \\
        .venv/bin/python scripts/dump_teacher_logprobs.py --model <dossier model/> \\
        --out runs/teacher-aug/logprobs --splits val_general val_bible train
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "official")]
from fongbe_asr import omni  # noqa: E402
from fongbe_asr.data import read_manifest  # noqa: E402
from fongbe_asr.metric import score  # noqa: E402
from syllabify import syllabify  # noqa: E402  (official/)

MIX = {"val_general": 6382 / 9407, "val_bible": 3025 / 9407}      # comme scripts/evaluate.py


class AudioSet(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        audio, sr = sf.read(self.paths[i], dtype="float32")
        assert sr == 16000, self.paths[i]
        return i, audio if audio.ndim == 1 else audio.mean(axis=1)


def duration_batches(durations, max_duration, max_batch):
    """Lots triés par durée, plafonnés en secondes d'audio cumulées (padding compris) et en nombre d'extraits."""
    batches, cur = [], []
    for i in np.argsort(durations):
        if cur and (len(cur) + 1) * durations[i] > max_duration or len(cur) == max_batch:
            batches.append(cur)
            cur = []
        cur.append(int(i))
    return batches + [cur] if cur else batches


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="dossier model/ (config, poids, préprocesseur, vocab)")
    ap.add_argument("--vocab", type=Path, help="défaut : fongbe_vocab.json ou vocab.json dans --model ou son parent")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--splits", nargs="+", default=["val_general", "val_bible", "train"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-duration", type=float, default=200.0, help="secondes d'audio par lot (GPU 6 Go)")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--shard-size", type=int, default=8000, help="extraits par .npz (RAM ≈ 230 Mo pour 8000)")
    a = ap.parse_args()

    from transformers import AutoProcessor, OmniASRForCTC

    vocab_path = a.vocab or next((d / n for d in (a.model, a.model.parent) for n in ("fongbe_vocab.json", "vocab.json")
                                  if (d / n).exists()), None)
    if vocab_path is None:
        sys.exit("vocabulaire du professeur introuvable : passer --vocab")
    vocab = omni.load_vocab(vocab_path)
    fe = AutoProcessor.from_pretrained(a.model).feature_extractor
    model = OmniASRForCTC.from_pretrained(a.model)
    assert model.config.vocab_size == len(vocab), (model.config.vocab_size, len(vocab))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copy(vocab_path, a.out / "vocab.json")
    report = {"model": str(a.model), "frame_rate_hz": 50, "dtype": "float16", "speed": 1.0, "spec_augment": False,
              "splits": {}}

    def collate(items):
        idx, audio = zip(*items)
        return list(idx), dict(fe(list(audio), sampling_rate=16000, padding=True, return_tensors="pt"))

    for split in a.splits:
        items = read_manifest(a.data / "manifests" / f"{split}.jsonl")
        paths = [str(a.data / u["audio_path"]) for u in items]
        durations = np.array([u.get("duration") or sf.info(p).duration for u, p in zip(items, paths)])
        loader = torch.utils.data.DataLoader(AudioSet(paths), collate_fn=collate, num_workers=a.num_workers,
                                             batch_sampler=duration_batches(durations, a.max_duration, a.max_batch))
        res, hyp, seen, frames, shard = {}, {}, set(), 0, 0
        t0, done = time.time(), 0.0
        multi = len(items) > a.shard_size

        def flush():                       # morceaux de --shard-size extraits : la RAM ne garde pas tout le train
            nonlocal res, shard
            if res:
                name = f"{split}-{shard:03d}.npz" if multi else f"{split}.npz"
                np.savez(a.out / name, **res)
                res, shard = {}, shard + 1
        with torch.inference_mode():
            for b, (idx, batch) in enumerate(loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    logits = model(**batch).logits
                lp = torch.log_softmax(logits.float(), -1)
                mask = model._get_output_attention_mask(batch["padding_mask"], target_length=lp.shape[1])
                for i, row, m in zip(idx, lp.cpu(), mask.cpu()):
                    uid, v = items[i]["id"], row[m].numpy().astype(np.float16)
                    res[uid] = v
                    seen.add(uid)
                    frames += len(v)
                    if split in MIX:
                        hyp[uid] = omni.greedy_decode(v.argmax(-1), vocab)
                if len(res) >= a.shard_size:
                    flush()
                done += float(durations[idx].sum())
                if b % 200 == 0:
                    el = time.time() - t0
                    print(f"{split} {len(seen)}/{len(items)}  {done / 3600:.1f}/{durations.sum() / 3600:.1f} h audio  "
                          f"{el / 60:.1f} min  (×{done / max(el, 1e-6):.0f} temps réel)", flush=True)
        flush()
        missing = [u["id"] for u in items if u["id"] not in seen]
        if missing:
            sys.exit(f"{split} : {len(missing)} extraits sans log-probs, ex. {missing[:3]}")
        info = {"utterances": len(seen), "frames": frames, "frames_per_s": round(frames / durations.sum(), 2),
                "shards": shard, "minutes": round((time.time() - t0) / 60, 1)}
        if split in MIX:                     # contrôle : glouton → WER syllabique pondéré (comme evaluate.py)
            info["greedy_weighted_wer"] = round(score([(syllabify(u["text"]), syllabify(hyp[u["id"]]))
                                                       for u in items])["weighted_wer"], 4)
        report["splits"][split] = info
        print(split, json.dumps(info), flush=True)
        (a.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    if all("greedy_weighted_wer" in report["splits"].get(s, {}) for s in MIX):
        report["greedy_val_mix"] = round(sum(w * report["splits"][s]["greedy_weighted_wer"] for s, w in MIX.items()), 4)
        print("val_mix", report["greedy_val_mix"])
    (a.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
