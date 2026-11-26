"""Fine-tuning CTC d'Omnilingual (hf-audio/omniasr-ctc-*-v2) sur un manifeste : même recette que le notebook
`notebooks/kaggle_omni/omni300m.ipynb` (#7), en module réutilisable, en local comme sur Kaggle.

Ajouts par rapport au notebook, pour tenir sur un GPU de laptop (6 Go) :
- batches par **durée totale d'audio** (`batch_seconds`) plutôt que par nombre d'extraits ;
- `freeze_layers` : gèle le front-end convolutif (toujours) et les N premières couches du Transformer ;
- `optim="adamw8bit"` (bitsandbytes, optionnel) ; bf16 si le GPU le supporte, sinon fp16 + GradScaler.

Utilisé par `scripts/train_ctc.py`.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from fongbe_asr import omni


@dataclass
class TrainConfig:
    base_model: str = "hf-audio/omniasr-ctc-300m-v2"
    steps: int = 3000
    batch_seconds: float = 160.0        # audio par micro-batch (somme des durées, padding compris)
    max_batch: int = 16
    grad_accum: int = 1
    lr: float = 5e-5
    warmup: int = 300
    max_seconds: float = 20.0           # extraits plus longs exclus du train
    freeze_layers: int = 0
    optim: str = "adamw"                # adamw | adamw8bit
    precision: str = "auto"             # auto | bf16 | fp16 | fp32
    gradient_checkpointing: bool = True
    log_every: int = 50
    save_every: int = 0                 # 0 = seulement à la fin
    seed: int = 42
    num_workers: int = 4
    aux_weight: float = 0.0             # > 0 : tête auxiliaire sans tons (#14, fongbe_asr.multitask)
    tonal_sources: str = "reliable,religious"   # avec aux_weight : seules ces sources nourrissent la tête tonale
    uncertain_share: float = 0.0        # > 0 : à chaque époque, tirage de l'incertain à cette part de l'audio (#14)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def duration_batches(durations, batch_seconds: float, max_batch: int, shuffle: bool, seed: int = 0) -> list[list[int]]:
    """Regroupe des extraits de durées voisines ; taille d'un batch = n × durée max ≤ batch_seconds."""
    order = np.argsort(durations, kind="stable")
    batches, cur = [], []
    for i in order:
        longest = durations[i]                       # trié croissant : le dernier ajouté est le plus long
        if cur and ((len(cur) + 1) * longest > batch_seconds or len(cur) >= max_batch):
            batches.append(cur)
            cur = []
        cur.append(int(i))
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches


def epoch_subset(rows: list[dict], share: float, seed: int) -> np.ndarray:
    """Indices d'une époque : tout le non-incertain + un tirage d'incertain tel qu'il fasse `share` de l'audio.
    Un tirage différent à chaque époque : on parcourt tout l'incertain au fil des époques sans qu'il prenne la
    place du fiable dans chaque batch. share ≤ 0 (ou ≥ part naturelle) : tout le monde."""
    idx = np.arange(len(rows))
    unc = np.array([r.get("source") == "uncertain" for r in rows])
    dur = np.array([r["duration"] for r in rows])
    if share <= 0 or not unc.any() or unc.all():
        return idx
    budget = share / (1 - share) * dur[~unc].sum()
    if budget >= dur[unc].sum():
        return idx
    perm = np.random.default_rng(seed).permutation(idx[unc])
    take = perm[np.cumsum(dur[perm]) <= budget]
    return np.sort(np.concatenate([idx[~unc], take]))


def load_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if sr != 16000:
        raise ValueError(f"{path} : {sr} Hz (16 kHz attendu)")
    return audio if audio.ndim == 1 else audio.mean(axis=1)


class SpeechSet(Dataset):
    def __init__(self, rows: list[dict], data_root: Path, vocab: list[str] | None):
        self.paths = [str(Path(data_root) / r["audio_path"]) for r in rows]
        self.labels = [omni.encode(r["target"], vocab) for r in rows] if vocab else None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        item = {"audio": load_audio(self.paths[i])}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


class Collator:
    def __init__(self, feature_extractor):
        self.fe = feature_extractor

    def __call__(self, items: list[dict]) -> dict:
        batch = dict(self.fe([x["audio"] for x in items], sampling_rate=16000, padding=True, return_tensors="pt"))
        if "labels" in items[0]:
            n = max(len(x["labels"]) for x in items)
            labels = torch.full((len(items), n), -100, dtype=torch.long)
            for i, x in enumerate(items):
                labels[i, :len(x["labels"])] = torch.tensor(x["labels"], dtype=torch.long)
            batch["labels"] = labels
        return batch


def autocast_dtype(precision: str, device: str):
    if device != "cuda" or precision == "fp32":
        return None
    if precision == "bf16" or (precision == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16


def encoder_layers(model) -> torch.nn.ModuleList:
    """Couches Transformer de l'encodeur (`model.audio_tower.layers`, pas les convolutions du front-end)."""
    layers = getattr(model.model.audio_tower, "layers", None)
    if not isinstance(layers, torch.nn.ModuleList):
        raise RuntimeError("couches de l'encodeur introuvables (model.model.audio_tower.layers)")
    return layers


def load_model(cfg: TrainConfig, vocab: list[str], device: str, model=None, processor=None):
    """Charge le modèle pré-entraîné (ou utilise `model`/`processor` fournis, pour les tests) et réduit la tête."""
    from transformers import AutoProcessor, OmniASRForCTC

    processor = processor or AutoProcessor.from_pretrained(cfg.base_model)
    model = model or OmniASRForCTC.from_pretrained(cfg.base_model)
    info = omni.shrink_ctc_head(model, omni.omni_vocab_from_tokenizer(processor.tokenizer), vocab)
    model.config.ctc_zero_infinity = True     # extrait trop court pour sa cible : perte 0 plutôt qu'infinie
    for p in model.model.audio_tower.subsampling.parameters():
        p.requires_grad = False
    layers = encoder_layers(model)
    for layer in list(layers)[:cfg.freeze_layers]:
        for p in layer.parameters():
            p.requires_grad = False
    if cfg.gradient_checkpointing and device == "cuda":
        model.gradient_checkpointing_enable()
    model.to(device)
    info.update({"params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                 "trainable_M": round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 1),
                 "encoder_layers": len(layers), "frozen_layers": min(cfg.freeze_layers, len(layers))})
    return model, processor, info


def make_optimizer(cfg: TrainConfig, params):
    if cfg.optim == "adamw8bit":
        import bitsandbytes as bnb  # optionnel : pip install bitsandbytes
        return bnb.optim.AdamW8bit(params, lr=cfg.lr, weight_decay=0.0)
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)


@torch.no_grad()
def transcribe(model, processor, rows: list[dict], data_root: Path, vocab: list[str], device: str,
               batch_seconds: float = 240.0, precision: str = "auto", num_workers: int = 4) -> list[str]:
    model.eval()
    durations = np.array([float(r.get("duration") or 0.0) for r in rows])
    batches = duration_batches(durations, batch_seconds, 32, shuffle=False)
    loader = DataLoader(SpeechSet(rows, data_root, None), batch_sampler=batches,
                        collate_fn=Collator(processor.feature_extractor), num_workers=num_workers)
    dtype = autocast_dtype(precision, device)
    out = [""] * len(rows)
    for idx, batch in zip(batches, loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None):
            logits = model(**batch).logits
        mask = model._get_output_attention_mask(batch["padding_mask"], target_length=logits.shape[1])
        for i, row, m in zip(idx, logits.argmax(-1).cpu(), mask.cpu()):
            out[i] = omni.greedy_decode(row[m], vocab)
    model.train()
    return out


def train(cfg: TrainConfig, model, processor, rows: list[dict], data_root: Path, out_dir: Path, vocab: list[str],
          device: str) -> dict:
    """Boucle d'entraînement (seedée). Écrit out_dir/train_log.csv et out_dir/model/. Renvoie un résumé."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if r["duration"] <= cfg.max_seconds and r["target"].strip()]
    durations = np.array([r["duration"] for r in rows])
    collate = Collator(processor.feature_extractor)
    aux = None
    if cfg.aux_weight > 0:
        from fongbe_asr import multitask

        plain_vocab = multitask.toneless_vocab(vocab)
        aux = multitask.AuxHead(model.ctc_head, vocab, plain_vocab).to(device)
        data = multitask.MultiTaskSet(rows, data_root, vocab, plain_vocab, tuple(cfg.tonal_sources.split(",")))
        collate = multitask.MultiTaskCollator(collate)
        print(f"tête sans tons : {len(plain_vocab)} symboles, poids {cfg.aux_weight} · tête tonale sur "
              f"{sum(data.tonal)}/{len(rows)} extraits ({cfg.tonal_sources})", flush=True)
    else:
        data = SpeechSet(rows, data_root, vocab)
    params = [p for p in model.parameters() if p.requires_grad] + (list(aux.parameters()) if aux else [])
    optimizer = make_optimizer(cfg, params)
    warm, steps = max(1, cfg.warmup), cfg.steps        # warmup linéaire puis décroissance linéaire (comme #7)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    dtype = autocast_dtype(cfg.precision, device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    log = (out_dir / "train_log.csv").open("w")
    log.write("step,loss,lr,minutes,max_mem_gb\n")
    step = micro = epoch = 0
    running: list[float] = []
    running_parts: list[dict] = []
    start = time.time()
    model.train()
    while step < cfg.steps:
        sub = epoch_subset(rows, cfg.uncertain_share, cfg.seed + epoch)
        batches = [[int(sub[j]) for j in b] for b in
                   duration_batches(durations[sub], cfg.batch_seconds, cfg.max_batch, shuffle=True, seed=cfg.seed + epoch)]
        if epoch == 0 and len(sub) < len(rows):
            print(f"incertain tiré à {cfg.uncertain_share:.0%} de l'audio : {len(sub)}/{len(rows)} extraits par époque",
                  flush=True)
        g = torch.Generator()
        g.manual_seed(cfg.seed + epoch)
        loader = DataLoader(data, batch_sampler=batches, collate_fn=collate, num_workers=cfg.num_workers,
                            worker_init_fn=lambda w: np.random.seed(cfg.seed + epoch * 100 + w), generator=g)
        epoch += 1
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None):
                if aux is not None:
                    loss, parts = multitask.multitask_loss(model, aux, batch, cfg.aux_weight)
                    running_parts.append(parts)
                    loss = loss / cfg.grad_accum
                else:
                    loss = model(**batch).loss / cfg.grad_accum
            if not torch.isfinite(loss):           # extrait trop court pour sa cible (CTC infini) : ignoré
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            running.append(loss.item() * cfg.grad_accum)
            micro += 1
            if micro % cfg.grad_accum:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % cfg.log_every == 0 or step == cfg.steps:
                mins = (time.time() - start) / 60
                mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
                loss_avg = float(np.mean(running)) if running else math.nan
                detail = ""
                if running_parts:
                    detail = (f"  (tonale {np.mean([p['tonal'] for p in running_parts]):.3f}, "
                              f"sans tons {np.mean([p['plain'] for p in running_parts]):.3f})")
                    running_parts = []
                print(f"step {step:5d}/{cfg.steps}  loss {loss_avg:.3f}{detail}  {mins:6.1f} min  {mem:.1f} Go",
                      flush=True)
                log.write(f"{step},{loss_avg:.4f},{sched.get_last_lr()[0]:.2e},{mins:.1f},{mem:.2f}\n")
                log.flush()
                running = []
            if (cfg.save_every and step % cfg.save_every == 0) or step >= cfg.steps:
                model.save_pretrained(out_dir / "model")
                processor.save_pretrained(out_dir / "model")
                omni.save_vocab(vocab, out_dir / "model" / "fongbe_vocab.json")
                if aux is not None:   # hors de model/ : l'inférence et l'export n'utilisent que la tête tonale
                    torch.save({"state_dict": aux.state_dict(), "vocab": plain_vocab}, out_dir / "aux_head.pt")
            if step >= cfg.steps:
                break
    log.close()
    summary = {"config": asdict(cfg), "train_utterances": len(rows), "train_hours": round(float(durations.sum()) / 3600, 2),
               "epochs": round(micro / max(1, len(batches)), 2), "minutes": round((time.time() - start) / 60, 1)}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
