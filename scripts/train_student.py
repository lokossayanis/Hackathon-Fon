"""Entraîne l'élève Zipformer-CTC (#15) sur les manifestes, sur un GPU local.

    PYTHONPATH=src python scripts/train_student.py --exp runs/student-small            # entraînement complet
    PYTHONPATH=src python scripts/train_student.py --exp runs/smoke --max-train-utts 2000 --epochs 1 --limit-val 200
    PYTHONPATH=src python scripts/train_student.py --exp runs/student-small --resume    # reprend au dernier epoch

Sur un laptop (RAM partagée avec le bureau), lancer dans une unité systemd plafonnée : en cas de manque de mémoire,
seul l'entraînement est tué, pas la session (systemd-oomd a déjà fermé une session avec 8 workers). ≈ 3 Go en pratique.

    systemd-run --user --unit=fongbe-student --working-directory=$PWD -p MemoryMax=5G -p MemoryHigh=4500M \\
        -p MemorySwapMax=0 -E PYTHONPATH=src .venv/bin/python scripts/train_student.py --exp runs/student-small
    journalctl --user -u fongbe-student -f        # suivre ;  systemctl --user stop fongbe-student   # arrêter

Recette d'icefall (zipformer, CTC seul) : ScaledAdam + Eden, SpecAugment, perturbation de vitesse 0,9/1,1, moyenne
glissante des poids (`model_avg`), bf16. Features fbank 80 calculées à la volée par les workers (kaldi-native-fbank).

Distillation (#15) depuis les log-probs du professeur (`fongbe_asr.distill`) : perte = CTC + kd_weight × KL, sur les
extraits couverts par le professeur, à vitesse 1 seulement par défaut. Affinage d'un élève déjà entraîné :

    PYTHONPATH=src python scripts/train_student.py --exp runs/student-kd50 --init runs/student-small/averaged.pt \
        --output-rate 50 --teacher <dossier *.npz + vocab.json> --kd-weight 0.5 --base-lr 0.01 --epochs 10

Élève à 50 trames/s (`--output-rate 50`, dernier sous-échantillonnage de l'encodeur sauté, mêmes poids : val_mix 0.1268
sans réentraînement contre 0.1265 à 25) : il suit le professeur trame à trame. À 25 trames/s, le professeur regroupé ne
se décode plus qu'à 46,5 % de WER (tons et lettres doublées perdus) et la distillation dégrade l'élève (0.1265 → 0.1361).

CR-CTC (`--cr-ctc`, Yao et al., ICLR 2025, recette d'icefall) : chaque lot passe deux fois avec deux SpecAugment
différents, masquage temporel ×2,5 (jusqu'à 25 masques, 37,5 % de l'extrait). Perte = ½ (CTC_a + CTC_b) + 0,2 × ½ KL
symétrique trame à trame entre les deux vues (cible détachée, montée linéaire sur 2 000 lots). Même calcul que l'élève
de référence avec la moitié de la durée des lots et la moitié des epochs :

    PYTHONPATH=src python scripts/train_student.py --exp runs/student-crctc --cr-ctc --max-duration 150 --epochs 30 \
        --keep-from 20 --stop-check 15 0.1644

`--stop-check E S` arrête après l'epoch E si le modèle courant y dépasse S de val_mix (point d'arrêt fixé d'avance).

`--init` avance les planifications d'icefall (dropout, saut de couches) à leurs valeurs de fin d'entraînement.

À chaque epoch : décodage glouton de val_general / val_bible avec le modèle courant et le modèle moyenné, WER syllabique
pondéré (métrique Zindi reproduite) et val_mix ; prédictions écrites en `id, transcription` pour scripts/evaluate.py.

Sorties dans --exp : tokens.txt, config.json, train.log, metrics.jsonl, epoch-N.pt (reprise), best.pt (meilleur
val_mix, poids seuls), preds-epoch-N-{cur,avg}.csv.
"""
from __future__ import annotations

import argparse
import os
import copy
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
# avant le premier usage de CUDA : limite la fragmentation entre entraînement et validation (OOM sur 6 Go sinon)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "official"))
from fongbe_asr.data import read_manifest  # noqa: E402
from fongbe_asr.distill import TeacherLogprobs, kd_loss  # noqa: E402
from fongbe_asr.metric import score  # noqa: E402
from fongbe_asr.student import (  # noqa: E402
    CONFIGS, CharTokenizer, ZipformerCTC, count_parameters, ctc_frames_needed, fbank, greedy_decode, make_pad_mask,
    num_output_frames)
from fongbe_asr.zipformer.optim import Eden, ScaledAdam  # noqa: E402
from syllabify import syllabify  # noqa: E402

LOG_EPS = math.log(1e-10)          # valeur de padding des features (comme lhotse)
MIX = {"val_general": 6382 / 9407, "val_bible": 3025 / 9407}
SPEEDS = (0.9, 1.0, 1.1)


# ---------------------------------------------------------------- données
class UtteranceSet(torch.utils.data.Dataset):
    """Un item = (features (T, 80), ids). Lecture + perturbation de vitesse + fbank, dans le worker."""

    def __init__(self, items: list[dict], data_dir: Path, speed_perturb: bool, teacher: TeacherLogprobs | None = None,
                 kd_all_speeds: bool = False):
        self.items, self.data_dir, self.speed_perturb, self.teacher = items, data_dir, speed_perturb, teacher
        self.kd_all_speeds = kd_all_speeds

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        u = self.items[i]
        wav, sr = sf.read(self.data_dir / u["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        speed = 1.0
        if self.speed_perturb:
            speed = random.choice(SPEEDS)
            if speed != 1.0:
                import torchaudio.functional as AF

                wav = AF.resample(torch.from_numpy(wav), int(sr * speed), sr).numpy()
        # le professeur a vu l'audio à vitesse 1 : par défaut, pas de KL sur les extraits accélérés/ralentis
        # (les pics CTC s'y décalent d'une trame et la KL trame à trame les punit sans que le texte change)
        use_teacher = self.teacher is not None and (speed == 1.0 or self.kd_all_speeds)
        teacher = self.teacher.get(u["id"]) if use_teacher else None
        return torch.from_numpy(fbank(wav)), u.get("ids", []), i, teacher


def collate(batch):
    feats = [b[0] for b in batch]
    lens = torch.tensor([f.size(0) for f in feats])
    x = torch.full((len(feats), int(lens.max()), feats[0].size(1)), LOG_EPS)
    for k, f in enumerate(feats):
        x[k, : f.size(0)] = f
    ids = [b[1] for b in batch]
    out = {"x": x, "x_lens": lens, "targets": torch.tensor(sum(ids, []), dtype=torch.long),
           "target_lens": torch.tensor([len(t) for t in ids]), "index": [b[2] for b in batch]}
    teachers = [b[3] for b in batch]
    if any(t is not None for t in teachers):
        t_lens = torch.tensor([0 if t is None else t.size(0) for t in teachers])
        tp = torch.zeros(len(teachers), int(t_lens.max()), next(t for t in teachers if t is not None).size(1),
                         dtype=torch.float16)
        for k, t in enumerate(teachers):
            if t is not None:
                tp[k, : t.size(0)] = t
        out["teacher"], out["teacher_lens"] = tp, t_lens
    return out


class DurationBatchSampler(torch.utils.data.Sampler):
    """Lots de durée « paddée » ≤ max_duration : on mélange, on trie par pools, on remplit, on mélange les lots."""

    def __init__(self, durations: list[float], max_duration: float, shuffle: bool, seed: int, pool: int = 4000):
        self.durations, self.max_duration, self.shuffle, self.seed, self.pool = durations, max_duration, shuffle, \
            seed, pool
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        idx = list(range(len(self.durations)))
        if self.shuffle:
            rng.shuffle(idx)
        else:
            idx.sort(key=lambda i: self.durations[i])
        batches = []
        for start in range(0, len(idx), self.pool if self.shuffle else len(idx)):
            pool = sorted(idx[start:start + (self.pool if self.shuffle else len(idx))], key=lambda i: self.durations[i])
            cur, longest = [], 0.0
            for i in pool:
                d = self.durations[i]
                if cur and max(longest, d) * (len(cur) + 1) > self.max_duration:
                    batches.append(cur)
                    cur, longest = [], 0.0
                cur.append(i)
                longest = max(longest, d)
            if cur:
                batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())


def load_items(manifest: Path, tok: CharTokenizer | None, limit: int = 0, seed: int = 0) -> list[dict]:
    items = read_manifest(manifest)
    if limit and len(items) > limit:
        items = random.Random(seed).sample(items, limit)
    if tok is not None:
        for u in items:
            u["ids"] = tok.encode(u["text"])
    return items


def keep_for_training(u: dict, output_rate: int = 25) -> bool:
    """Exclut les cibles vides et celles qu'aucun alignement CTC ne peut couvrir (même accéléré à 1,1)."""
    if not u["ids"]:
        return False
    frames = num_output_frames(int(u["duration"] * 100 / max(SPEEDS)), output_rate)
    return ctc_frames_needed(u["ids"]) <= frames


def worker_init(worker_id: int):
    torch.set_num_threads(1)
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------- augmentation
def spec_augment(x: torch.Tensor, lens: torch.Tensor, gen: torch.Generator, time_ratio: float = 1.0) -> torch.Tensor:
    """SpecAugment de lhotse (sans time warp) : 2 masques de fréquence ≤ 27 bins, jusqu'à 10 masques de temps
    ≤ 100 trames, au plus 15 % de l'extrait masqué en temps. x (N, T, F) sur GPU, modifié sur place.
    `time_ratio` multiplie le nombre maximal de masques de temps et la part masquée (CR-CTC : 2,5, comme icefall)."""
    n, _, nf = x.shape
    fill = x.mean()
    for k in range(n):
        t = int(lens[k])
        for _ in range(2):
            w = int(torch.randint(0, 28, (1,), generator=gen))
            f0 = int(torch.randint(0, max(1, nf - w), (1,), generator=gen))
            x[k, :t, f0:f0 + w] = fill
        max_total = 0.15 * time_ratio * t
        num = min(int(10 * time_ratio), math.ceil(max_total / 100))
        max_w = int(min(100, max_total // max(num, 1)))
        for _ in range(num):
            if max_w < 1:
                break
            w = int(torch.randint(0, max_w + 1, (1,), generator=gen))
            t0 = int(torch.randint(0, max(1, t - w), (1,), generator=gen))
            x[k, t0:t0 + w] = fill
    return x


def cr_loss(lp: torch.Tensor, out_lens: torch.Tensor) -> torch.Tensor:
    """KL de cohérence de CR-CTC (icefall `forward_cr_ctc`) : lp (2N, T, V), les deux vues de chaque extrait à N
    d'écart. Chaque vue prend l'autre, détachée, pour cible : somme de KL(vue b ‖ vue a) + KL(vue a ‖ vue b) sur les
    trames valides."""
    target = torch.roll(lp.detach(), lp.size(0) // 2, dims=0)
    kl = F.kl_div(lp, target, reduction="none", log_target=True)
    return kl.masked_fill(make_pad_mask(out_lens, lp.size(1)).to(lp.device).unsqueeze(-1), 0.0).sum()


# ---------------------------------------------------------------- outils icefall
def set_batch_count(model: torch.nn.Module, batch_count: float) -> None:
    """Les modules de scaling.py (dropout planifié, balancers…) suivent l'avancement via `batch_count`."""
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = batch_count
        if hasattr(module, "name"):
            module.name = name


def parameter_groups(model: torch.nn.Module, lr: float) -> list[dict]:
    """Équivalent de icefall.utils.get_parameter_groups_with_lrs(include_names=True), sans lr_scale par module."""
    return [{"named_params": list(model.named_parameters()), "lr": lr}]


@torch.no_grad()
def update_average(model_avg: torch.nn.Module, model: torch.nn.Module, weight_cur: float) -> None:
    """model_avg ← (1 − w) · model_avg + w · model, sur les paramètres et buffers flottants (float64, CPU)."""
    cur = model.state_dict()
    for k, v in model_avg.state_dict().items():
        if v.is_floating_point():
            v.mul_(1 - weight_cur).add_(cur[k].detach().to(v.device, v.dtype), alpha=weight_cur)


# ---------------------------------------------------------------- évaluation
@torch.no_grad()
def transcribe(model, loader, tok: CharTokenizer, items: list[dict], device) -> dict[str, str]:
    model.eval()
    out = {}
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp, lens = model(batch["x"].to(device), batch["x_lens"].to(device))
        for i, ids in zip(batch["index"], greedy_decode(lp.float(), lens)):
            out[items[i]["id"]] = tok.decode(ids)
    return out


def evaluate(model, val_loaders, tok, device, exp: Path, tag: str) -> dict:
    report, preds_all = {}, {}
    for split, (loader, items) in val_loaders.items():
        preds = transcribe(model, loader, tok, items, device)
        preds_all.update(preds)
        res = score([(syllabify(u["text"]), syllabify(preds.get(u["id"], ""))) for u in items])
        report[split] = {"weighted_wer": res["weighted_wer"], "corpus_wer": res["corpus_wer"]}
    report["val_mix"] = sum(MIX[s] * report[s]["weighted_wer"] for s in MIX if s in report)
    with (exp / f"preds-{tag}.csv").open("w", encoding="utf-8") as f:
        f.write("id,transcription\n")
        for k, v in preds_all.items():
            f.write(f"{k},{v}\n")
    return report


# ---------------------------------------------------------------- entraînement
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--manifests", type=Path, default=None, help="défaut : <data>/manifests")
    ap.add_argument("--train-splits", nargs="+", default=["train"])
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--config", choices=sorted(CONFIGS), default="small")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--max-duration", type=float, default=300.0, help="secondes d'audio (paddé) par lot")
    ap.add_argument("--base-lr", type=float, default=0.045)
    ap.add_argument("--lr-batches", type=float, default=7500)
    ap.add_argument("--lr-epochs", type=float, default=3.5)
    ap.add_argument("--ref-duration", type=float, default=600.0)
    ap.add_argument("--avg-period", type=int, default=200)
    ap.add_argument("--no-speed-perturb", action="store_true")
    ap.add_argument("--no-spec-augment", action="store_true")
    ap.add_argument("--num-workers", type=int, default=3,
                    help="workers de chargement audio (2 suffisent à saturer la 4050 ; 8 ont saturé la RAM du laptop)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train-utts", type=int, default=0, help="sous-échantillon (tests rapides)")
    ap.add_argument("--limit-val", type=int, default=0, help="extraits de validation par split (tests rapides)")
    ap.add_argument("--max-batches", type=int, default=0, help="arrête l'epoch après N lots (tests rapides)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", action="store_true", help="reprend au dernier epoch-N.pt de --exp")
    ap.add_argument("--keep-from", type=int, default=0,
                    help="garde tous les epoch-N.pt à partir de N (pour scripts/average_student.py) ; 0 = les 2 derniers")
    ap.add_argument("--init", type=Path, help="part des poids d'un best.pt / averaged.pt (affinage) au lieu de zéro")
    ap.add_argument("--teacher", type=Path, help="dossier des log-probs du professeur (*.npz + vocab.json) : distillation")
    ap.add_argument("--batch-count-offset", type=float, default=None,
                    help="avance des planifications d'icefall (dropout, saut de couches…) ; défaut 100000 avec --init "
                         "pour reprendre aux valeurs de fin d'entraînement, 0 sinon")
    ap.add_argument("--kd-weight", type=float, default=0.5, help="perte = CTC + kd_weight × KL(professeur ‖ élève)")
    ap.add_argument("--output-rate", type=int, choices=(25, 50), default=25,
                    help="trames/s en sortie ; 50 pour distiller trame à trame un professeur à 50 trames/s")
    ap.add_argument("--kd-offset", type=int, default=6,
                    help="élève à 50 trames/s : la trame i imite la trame i + offset du professeur (mesuré : ≈ 6)")
    ap.add_argument("--cr-ctc", action="store_true", help="CR-CTC : deux vues SpecAugment par lot + KL de cohérence")
    ap.add_argument("--cr-loss-scale", type=float, default=0.2, help="poids de la KL de cohérence (icefall : 0,2)")
    ap.add_argument("--time-mask-ratio", type=float, default=2.5, help="avec --cr-ctc : masquage temporel ×ratio")
    ap.add_argument("--cr-warm-step", type=int, default=2000, help="montée linéaire du poids de la KL (lots)")
    ap.add_argument("--stop-check", nargs=2, metavar=("EPOCH", "VAL_MIX"),
                    help="arrête après EPOCH si le modèle courant y fait plus que VAL_MIX (point d'arrêt fixé d'avance)")
    ap.add_argument("--kd-all-speeds", action="store_true",
                    help="KL aussi sur les extraits à vitesse 0,9 / 1,1 (défaut : vitesse 1 seulement)")
    a = ap.parse_args()
    if a.cr_ctc and (a.teacher or a.no_spec_augment):
        ap.error("--cr-ctc : incompatible avec --teacher et --no-spec-augment")

    manifests = a.manifests or a.data / "manifests"
    a.exp.mkdir(parents=True, exist_ok=True)
    # racine en WARNING : masque les diagnostics INFO d'icefall (Whitening, ScheduledFloat, Clipping…)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(a.exp / "train.log"), logging.StreamHandler()])
    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # tokens : construits sur le train une fois, puis relus (même vocabulaire à la reprise et à l'export)
    tok_path = a.exp / "tokens.txt"
    train_items = sum((load_items(manifests / f"{s}.jsonl", None, a.max_train_utts, a.seed) for s in a.train_splits),
                      [])
    if tok_path.exists():
        tok = CharTokenizer.load(tok_path)
    else:
        tok = CharTokenizer.build([u["text"] for u in read_manifest(manifests / "train.jsonl")])
        tok.save(tok_path)
    for u in train_items:
        u["ids"] = tok.encode(u["text"])
    n0 = len(train_items)
    train_items = [u for u in train_items if keep_for_training(u, a.output_rate)]
    log.info(f"train : {len(train_items)} extraits ({n0 - len(train_items)} exclus), "
             f"{sum(u['duration'] for u in train_items) / 3600:.1f} h, vocabulaire {len(tok)}")

    teacher = None
    if a.teacher:
        teacher = TeacherLogprobs(a.teacher, tok.symbols)
        covered = sum(u["id"] in teacher for u in train_items)
        log.info(f"professeur {a.teacher} : {len(teacher)} extraits, {covered}/{len(train_items)} du train couverts, "
                 f"kd_weight {a.kd_weight}")
    train_set = UtteranceSet(train_items, a.data, speed_perturb=not a.no_speed_perturb, teacher=teacher,
                             kd_all_speeds=a.kd_all_speeds)
    sampler = DurationBatchSampler([u["duration"] for u in train_items], a.max_duration, shuffle=True, seed=a.seed)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_sampler=sampler, collate_fn=collate, num_workers=a.num_workers, worker_init_fn=worker_init,
        persistent_workers=a.num_workers > 0, prefetch_factor=2 if a.num_workers else None, pin_memory=True)
    val_loaders = {}
    for split in ("val_general", "val_bible"):
        items = load_items(manifests / f"{split}.jsonl", None, a.limit_val, a.seed)
        ds = UtteranceSet(items, a.data, speed_perturb=False)
        bs = DurationBatchSampler([u["duration"] for u in items], a.max_duration, shuffle=False, seed=0)
        val_loaders[split] = (torch.utils.data.DataLoader(ds, batch_sampler=bs, collate_fn=collate,
                                                          num_workers=min(2, a.num_workers),
                                                          worker_init_fn=worker_init), items)

    model = ZipformerCTC(len(tok), dict(CONFIGS[a.config], output_rate=a.output_rate)).to(device)
    model_avg = copy.deepcopy(model).to("cpu", torch.float64)
    (a.exp / "config.json").write_text(json.dumps({"config": a.config, "encoder": model.config, "vocab_size": len(tok),
                                                   "args": {k: str(v) for k, v in vars(a).items()}}, indent=1))
    log.info(f"modèle {a.config} : {count_parameters(model) / 1e6:.1f} M paramètres, device {device}")

    optimizer = ScaledAdam(parameter_groups(model, a.base_lr), lr=a.base_lr, clipping_scale=2.0)
    scheduler = Eden(optimizer, a.lr_batches, a.lr_epochs, warmup_start=0.1)

    start_epoch, batch_idx, best = 1, 0, math.inf
    if a.init and not a.resume:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        own = model.state_dict()
        init = {k: v for k, v in ck["model"].items() if k in own}        # 25 → 50 trames/s : sans downsample_output
        model.load_state_dict(init)
        model_avg.load_state_dict({k: v.to(torch.float64) if v.is_floating_point() else v for k, v in init.items()})
        dropped = sorted(set(ck["model"]) - set(init))
        log.info(f"poids initiaux : {a.init} ({ck.get('source', '?')}, epoch {ck.get('epoch', '?')})"
                 + (f", ignorés : {dropped}" if dropped else ""))
    if a.resume:
        ckpts = sorted(a.exp.glob("epoch-*.pt"), key=lambda p: int(p.stem.split("-")[1]))
        if ckpts:
            ck = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            model_avg.load_state_dict(ck["model_avg"])
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            start_epoch, batch_idx, best = ck["epoch"] + 1, ck["batch_idx"], ck.get("best", math.inf)
            log.info(f"reprise depuis {ckpts[-1].name} (batch {batch_idx})")

    bc_offset = a.batch_count_offset if a.batch_count_offset is not None else (100000.0 if a.init else 0.0)
    gen = torch.Generator().manual_seed(a.seed)
    for epoch in range(start_epoch, a.epochs + 1):
        sampler.set_epoch(epoch)
        scheduler.step_epoch(epoch - 1)
        model.train()
        t0, tot_loss, tot_frames, tot_audio = time.time(), 0.0, 0, 0.0
        tot_kd, tot_kd_frames = 0.0, 0
        tot_cr = 0.0
        for k, batch in enumerate(train_loader):
            if a.max_batches and k >= a.max_batches:
                break
            batch_idx += 1
            if batch_idx % 10 == 1:
                set_batch_count(model, bc_offset + batch_idx * a.max_duration / a.ref_duration)
            x, x_lens = batch["x"].to(device, non_blocking=True), batch["x_lens"].to(device)
            targets, target_lens = batch["targets"], batch["target_lens"]
            if a.cr_ctc:           # deux copies, masquées indépendamment (vitesse identique : perturbée avant)
                x, x_lens = x.repeat(2, 1, 1), x_lens.repeat(2)
                targets, target_lens = torch.cat([targets, targets]), target_lens.repeat(2)
            if not a.no_spec_augment:
                x = spec_augment(x, x_lens, gen, a.time_mask_ratio if a.cr_ctc else 1.0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lp, out_lens = model(x, x_lens)
            loss = F.ctc_loss(lp.float().permute(1, 0, 2), targets, out_lens.cpu(), target_lens,
                              blank=tok.blank_id, reduction="sum", zero_infinity=True)
            ctc = loss
            if a.cr_ctc:
                cr = cr_loss(lp.float(), out_lens)
                scale = min(batch_idx / a.cr_warm_step, 1.0) * a.cr_loss_scale
                loss = 0.5 * ctc + scale * 0.5 * cr
                tot_cr += float(cr)
            if "teacher" in batch:
                kd, kd_frames = kd_loss(lp.float(), out_lens, batch["teacher"].to(device, non_blocking=True),
                                        batch["teacher_lens"].to(device), offset=a.kd_offset)
                loss = loss + a.kd_weight * kd
                tot_kd += float(kd)
                tot_kd_frames += kd_frames
            if not torch.isfinite(loss):
                log.warning(f"perte non finie au lot {batch_idx}, ignoré")
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            scheduler.step_batch(batch_idx)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            frames = int(out_lens.sum())
            tot_loss += float(ctc)
            tot_frames += frames
            tot_audio += float(x_lens.sum()) / 100 / (2 if a.cr_ctc else 1)
            if batch_idx % a.avg_period == 0:
                update_average(model_avg, model, a.avg_period / batch_idx)
            if batch_idx % a.log_every == 0:
                el = time.time() - t0
                mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0
                log.info(f"epoch {epoch} lot {k + 1}/{len(sampler)} (global {batch_idx}) "
                         f"perte/trame {tot_loss / max(tot_frames, 1):.4f}"
                         + (f" KL/trame {tot_kd / max(tot_kd_frames, 1):.4f}" if teacher is not None else "")
                         + (f" CR/trame {tot_cr / max(tot_frames, 1):.4f}" if a.cr_ctc else "")
                         + f" lr {scheduler.get_last_lr()[0]:.2e} "
                         f"{tot_audio / el:.0f} s d'audio/s, mémoire GPU max {mem:.2f} Go")

        el = time.time() - t0
        log.info(f"fin epoch {epoch} : {el / 60:.1f} min, perte/trame {tot_loss / max(tot_frames, 1):.4f}")

        avg_eval = copy.deepcopy(model_avg).to(device, torch.float32)
        metrics = {"epoch": epoch, "batch_idx": batch_idx, "minutes": round(el / 60, 1),
                   "train_loss_per_frame": tot_loss / max(tot_frames, 1)}
        if teacher is not None:
            metrics["train_kd_per_frame"] = tot_kd / max(tot_kd_frames, 1)
        if a.cr_ctc:
            metrics["train_cr_per_frame"] = tot_cr / max(tot_frames, 1)
        for tag, m in (("cur", model), ("avg", avg_eval)):
            r = evaluate(m, val_loaders, tok, device, a.exp, f"epoch-{epoch}-{tag}")
            metrics[tag] = r
            log.info(f"  [{tag}] val_general {r['val_general']['weighted_wer']:.4f}  "
                     f"val_bible {r['val_bible']['weighted_wer']:.4f}  val_mix {r['val_mix']:.4f}")
        with (a.exp / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")

        tag, r = min((("cur", metrics["cur"]), ("avg", metrics["avg"])), key=lambda t: t[1]["val_mix"])
        if r["val_mix"] < best:
            best = r["val_mix"]
            weights = (model if tag == "cur" else avg_eval).state_dict()
            torch.save({"model": weights, "config": a.config, "encoder": model.config, "epoch": epoch, "source": tag,
                        "val": r}, a.exp / "best.pt")
            log.info(f"  nouveau meilleur val_mix {best:.4f} ({tag}, epoch {epoch}) → best.pt")
        del avg_eval
        if device.type == "cuda":
            torch.cuda.empty_cache()          # rend la mémoire de la validation avant de reprendre l'entraînement
        torch.save({"model": model.state_dict(), "model_avg": model_avg.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch,
                    "batch_idx": batch_idx, "best": best}, a.exp / f"epoch-{epoch}.pt")
        for old in a.exp.glob("epoch-*.pt"):          # on ne garde que les 2 derniers points de reprise…
            n = int(old.stem.split("-")[1])
            if n < epoch - 1 and not (a.keep_from and n >= a.keep_from):   # … sauf ceux à moyenner ensuite
                old.unlink()
        if a.stop_check and epoch == int(a.stop_check[0]) and metrics["cur"]["val_mix"] > float(a.stop_check[1]):
            log.info(f"point d'arrêt : val_mix courant {metrics['cur']['val_mix']:.4f} > {float(a.stop_check[1]):.4f} "
                     f"à l'epoch {epoch}, arrêt")
            break
        model.train()
    log.info(f"terminé, meilleur val_mix {best:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
