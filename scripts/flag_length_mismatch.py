"""Repère les extraits dont la transcription ne couvre pas l'audio (phrase répétée dans l'audio, transcrite une
fois : cf. S057 dans #8). Deux signaux, règle fixée sur val_general (#8, #53) avant de l'appliquer au train :
- hypothèse du professeur bien plus longue que la référence (rapport des syllabes > `--long`, 1,4) ;
- débit de la référence trop bas pour l'audio : syllabes / secondes de parole < `--min-rate` (2,5).
Sur val_general, le débit sous 2,5 ne signale que des désaccords (4 sur 4), et il ne dépend pas du modèle.

Audio déjà sur le disque :
    PYTHONPATH=src python scripts/flag_length_mismatch.py --model outputs/relabel2/model \
        --manifest data/manifests/ab9/A_fiable.jsonl --out A_mismatch.csv [--clean A_clean.jsonl]

Tout le train, archive par archive (télécharger → extraire les fichiers du manifeste → analyser → supprimer) :
il ne faut qu'environ 2 × la taille d'une archive (≈ 4,5 Go) de disque libre, et la passe reprend où elle s'était
arrêtée (archives finies listées dans `<out>.done`). Source : bucket ou Hugging Face, comme `download_audio.py`.
    PYTHONPATH=src python scripts/flag_length_mismatch.py --model outputs/relabel2/model \
        --manifest data/manifests/train.jsonl --parts reliable religious --work /tmp/fongbe_flag \
        --out train_mismatch.csv --clean train_clean.jsonl --batch-seconds 80

`--out` : une ligne par extrait (secondes de parole, syllabes de la référence et de l'hypothèse, rapport, débit,
motif `long` / `slow` / `short`, hypothèse). `--clean` : le manifeste sans les extraits signalés (avec `--short`,
aussi ceux dont le rapport est sous ce seuil).
Attention : sur le train, le professeur a été entraîné sur ces extraits et a pu apprendre leur transcription. Le
rapport y sous-estime les désaccords (0,11 % signalés sur 20 h de train contre 0,58 % en validation). C'est pour
ça qu'on ajoute le débit, qui ne dépend pas du modèle.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "official"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from fongbe_asr import ctc_train, omni  # noqa: E402
from fongbe_asr.data import read_manifest  # noqa: E402
from score import syllables  # noqa: E402

FIELDS = ["id", "speaker", "duration", "speech_s", "ref_syl", "hyp_syl", "ratio", "syl_per_speech_s", "flag",
          "hypothesis"]


def speech_seconds(path: str) -> float:
    """Secondes de parole : trames de 25 ms (pas de 10 ms) à moins de 20 dB du 95e centile d'énergie."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    fl, hop = int(0.025 * sr), int(0.010 * sr)
    n = 1 + max(0, (len(x) - fl) // hop)
    fr = np.lib.stride_tricks.as_strided(x, (n, fl), (x.strides[0] * hop, x.strides[0]))
    e = 10 * np.log10(fr.var(1) + 1e-12)
    return float((e > np.percentile(e, 95) - 20).mean() * len(x) / sr)


def analyse(rows, data_root: Path, model, processor, vocab, device, a) -> list[dict]:
    """Une ligne de résultat par extrait de `rows` (audio sous `data_root`)."""
    hyps = ctc_train.transcribe(model, processor, rows, data_root, vocab, device, batch_seconds=a.batch_seconds)
    with ProcessPoolExecutor(a.workers) as ex:
        speech = list(ex.map(speech_seconds, [str(data_root / u["audio_path"]) for u in rows], chunksize=32))
    out = []
    for u, h, sp in zip(rows, hyps, speech):
        r, n = len(syllables(u["target"])), len(syllables(h))
        ratio, rate = n / max(1, r), r / max(sp, 1e-3)
        flag = ("long" if ratio > a.long else "slow" if rate < a.min_rate
                else "short" if a.short is not None and ratio < a.short else "")
        out.append({"id": u["id"], "speaker": u.get("speaker", ""), "duration": u["duration"], "speech_s": f"{sp:.2f}",
                    "ref_syl": r, "hyp_syl": n, "ratio": f"{ratio:.3f}", "syl_per_speech_s": f"{rate:.2f}",
                    "flag": flag, "hypothesis": h})
    return out


def append_csv(path: Path, results: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(results)


def by_archive(a, rows, model, processor, vocab, device) -> None:
    """Passe archive par archive : seul le contenu d'une archive est sur le disque à la fois."""
    import download_audio as dl

    files, headers = dl.list_sources(a.source)
    prefixes = tuple(dl.PREFIXES[p] for p in a.parts)
    files = sorted((f for f in files if f["key"].startswith(prefixes)), key=lambda f: f["key"])
    done_path = a.out.with_name(a.out.name + ".done")
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    seen = set()
    if a.out.exists():
        with a.out.open(encoding="utf-8", newline="") as f:
            seen = {r["id"] for r in csv.DictReader(f)}
    by_path = {u["audio_path"].lstrip("./"): u for u in rows}
    a.work.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} archives, {sum(f['size'] for f in files) / 1e9:.1f} Go ; déjà faites : {len(done)} ; "
          f"libre : {shutil.disk_usage(a.work).free / 1e9:.1f} Go", flush=True)
    for f in files:
        if f["key"] in done:
            continue
        tar_path = a.work / f["key"]
        dl.download(f["url"], tar_path, f["size"], headers=headers)
        bad = (f.get("md5") and dl.md5sum(tar_path) != f["md5"]) or (f.get("sha256") and dl.sha256sum(tar_path) != f["sha256"])
        if bad:
            tar_path.unlink()
            sys.exit(f"✗ {f['key']} : somme de contrôle incorrecte, archive supprimée (relancer)")
        extracted = a.work / "audio"
        n = dl.extract(tar_path, a.work, set(by_path))
        tar_path.unlink()
        todo = [u for p, u in by_path.items() if (a.work / p).exists() and u["id"] not in seen]
        if todo:
            results = analyse(todo, a.work, model, processor, vocab, device, a)
            append_csv(a.out, results)
            seen |= {r["id"] for r in results}
            k = sum(bool(r["flag"]) for r in results)
            print(f"✓ {f['key']} : {len(todo)} extraits analysés, {k} signalés", flush=True)
        else:
            print(f"✓ {f['key']} : {n} fichiers, aucun extrait du manifeste", flush=True)
        shutil.rmtree(extracted, ignore_errors=True)
        with done_path.open("a") as fh:
            fh.write(f["key"] + "\n")
        done.add(f["key"])
    missing = [u["id"] for u in rows if u["id"] not in seen]
    if missing:
        print(f"⚠️  {len(missing)} extraits du manifeste introuvables dans les archives (ex. {missing[0]})", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="dossier d'un modèle fine-tuné (avec fongbe_vocab.json)")
    ap.add_argument("--manifest", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="racine de l'audio déjà présent (sans --parts)")
    ap.add_argument("--parts", nargs="+", choices=["reliable", "religious", "uncertain"],
                    help="analyse archive par archive, en téléchargeant ces parties")
    ap.add_argument("--work", type=Path, default=Path("/tmp/fongbe_flag"), help="dossier temporaire (--parts)")
    ap.add_argument("--source", choices=["auto", "gcs", "hf"], default="auto")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, help="manifeste JSONL sans les extraits signalés")
    ap.add_argument("--long", type=float, default=1.4, help="seuil du rapport hypothèse / référence (syllabes)")
    ap.add_argument("--min-rate", type=float, default=2.5, help="seuil bas du débit (syllabes / s de parole)")
    ap.add_argument("--short", type=float, help="seuil bas optionnel (hypothèse bien plus courte)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-seconds", type=float, default=240.0)
    a = ap.parse_args()

    from transformers import AutoProcessor, OmniASRForCTC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(a.model)
    model = OmniASRForCTC.from_pretrained(a.model).to(device)
    vocab = omni.load_vocab(a.model / "fongbe_vocab.json")
    rows = [u for p in a.manifest for u in read_manifest(p)]
    print(f"{len(rows)} extraits, {sum(u['duration'] for u in rows) / 3600:.1f} h · {device}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.parts:
        by_archive(a, rows, model, processor, vocab, device)
    else:
        a.out.unlink(missing_ok=True)
        append_csv(a.out, analyse(rows, a.data, model, processor, vocab, device, a))

    with a.out.open(encoding="utf-8", newline="") as f:
        flagged = {r["id"] for r in csv.DictReader(f) if r["flag"]}
    hours = sum(u["duration"] for u in rows if u["id"] in flagged) / 3600
    print(f"signalés : {len(flagged)} extraits ({100 * len(flagged) / len(rows):.2f} %, {hours:.2f} h) → {a.out}")
    if a.clean:
        with a.clean.open("w", encoding="utf-8") as f:
            for u in rows:
                if u["id"] not in flagged:
                    f.write(json.dumps(u, ensure_ascii=False) + "\n")
        print(f"manifeste nettoyé : {len(rows) - len(flagged)} extraits → {a.clean}")


if __name__ == "__main__":
    main()
