"""Télécharge, vérifie (MD5) et extrait l'audio du concours depuis le bucket public des organisateurs.

Bibliothèque standard uniquement : marche en local comme sur Kaggle.

    python scripts/download_audio.py --parts test reliable --dest data
    python scripts/download_audio.py --parts all --dest /kaggle/temp/fongbe
    python scripts/download_audio.py --parts uncertain --only uncertain_used.jsonl --dest /tmp/fongbe

`--only` (manifestes JSONL ou CSV avec une colonne `audio_path`) : n'extrait que ces fichiers, et arrête de
télécharger dès qu'ils sont tous présents (sous-ensemble de l'incertain qui tient sur le disque, #13).

Parties : test, reliable, religious, uncertain (ou all). Les archives déjà extraites sont sautées,
chaque archive est supprimée après extraction pour ne pas occuper deux fois l'espace.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import shutil
import sys
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "https://storage.googleapis.com/fongbe/"
PREFIXES = {
    "test": "audio_test_",
    "reliable": "audio_train_reliable_",
    "religious": "audio_train_religious_",
    "uncertain": "audio_train_uncertain_",
}


def list_bucket() -> list[dict]:
    with urllib.request.urlopen(BUCKET, timeout=60) as resp:
        root = ET.fromstring(resp.read())
    files = []
    for node in root.iter():
        if not node.tag.endswith("Contents"):
            continue
        fields = {child.tag.split("}")[-1]: child.text for child in node}
        files.append({
            "key": fields["Key"],
            "size": int(fields["Size"]),
            "md5": (fields.get("ETag") or "").strip('"'),
        })
    return files


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, size: int, attempts: int = 30) -> None:
    """Téléchargement reprenable : en cas de coupure ou de timeout, on reprend où on en était (en-tête Range)."""
    for attempt in range(1, attempts + 1):
        try:
            return _download_once(url, target, size)
        except (OSError, http.client.HTTPException) as e:   # TimeoutError, ConnectionResetError, IncompleteRead…
            if attempt == attempts:
                raise
            wait = min(60, 5 * attempt)
            print(f"\n  coupure ({type(e).__name__}: {e}), reprise dans {wait} s ({attempt}/{attempts})", flush=True)
            time.sleep(wait)


def _download_once(url: str, target: Path, size: int) -> None:
    done = target.stat().st_size if target.exists() else 0
    if done == size:
        return
    if done > size:
        target.unlink()
        done = 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, timeout=120) as resp, target.open("ab" if done else "wb") as out:
        if done and resp.status != 206:  # le serveur ignore Range : on repart de zéro
            out.seek(0)
            out.truncate()
            done = 0
        while chunk := resp.read(1 << 22):
            out.write(chunk)
            done += len(chunk)
            print(f"\r  {target.name}: {done / 1e9:5.2f} / {size / 1e9:.2f} Go", end="", flush=True)
    print()


def read_wanted(paths: list[Path]) -> set[str]:
    """Chemins audio (relatifs à --dest) listés dans des manifestes JSONL ou des CSV avec une colonne audio_path."""
    wanted = set()
    for p in paths:
        with p.open(encoding="utf-8-sig", newline="") as fh:
            rows = [json.loads(line) for line in fh if line.strip()] if p.suffix == ".jsonl" else csv.DictReader(fh)
            wanted |= {r["audio_path"].lstrip("./") for r in rows if r.get("audio_path")}
    return wanted


def extract(tar_path: Path, dest: Path, wanted: set[str] | None) -> int:
    with tarfile.open(tar_path) as tar:
        members = None
        if wanted is not None:
            members = [m for m in tar.getmembers() if m.isfile() and m.name.lstrip("./") in wanted]
        try:
            tar.extractall(dest, members=members, filter="data")
        except TypeError:  # Python < 3.11.4
            tar.extractall(dest, members=members)
        return len(members) if members is not None else -1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", default=["test"], choices=[*PREFIXES, "all"])
    parser.add_argument("--dest", type=Path, default=Path("data"))
    parser.add_argument("--keep-tar", action="store_true", help="ne pas supprimer les archives après extraction")
    parser.add_argument("--only", nargs="+", type=Path, help="manifestes : n'extraire que leurs fichiers audio")
    args = parser.parse_args()
    wanted = read_wanted(args.only) if args.only else None

    parts = list(PREFIXES) if "all" in args.parts else args.parts
    prefixes = tuple(PREFIXES[p] for p in parts)
    files = [f for f in list_bucket() if f["key"].startswith(prefixes)]
    total = sum(f["size"] for f in files)
    args.dest.mkdir(parents=True, exist_ok=True)

    free = shutil.disk_usage(args.dest).free
    print(f"{len(files)} archives, {total / 1e9:.1f} Go à télécharger ; libre : {free / 1e9:.1f} Go")
    if wanted is None and free < max(f["size"] for f in files) * 1.1 + total:
        print("⚠️  Espace probablement insuffisant (archive + contenu extrait).", file=sys.stderr)

    done_dir = args.dest / ".extracted"
    done_dir.mkdir(exist_ok=True)
    failures = []
    if wanted is not None:
        print(f"--only : {len(wanted)} fichiers voulus, extraction sélective (archive vérifiée puis supprimée)")
    for f in files:
        if wanted is not None:
            missing = {w for w in wanted if not (args.dest / w).exists()}
            if not missing:
                print("✓ tous les fichiers voulus sont présents, arrêt")
                break
        marker = done_dir / f["key"]
        if marker.exists():
            print(f"✓ {f['key']} déjà extrait")
            continue
        tar_path = args.dest / f["key"]
        download(BUCKET + f["key"], tar_path, f["size"])
        if f["md5"] and md5sum(tar_path) != f["md5"]:
            print(f"✗ {f['key']} : MD5 incorrect, archive supprimée (relancer)", file=sys.stderr)
            tar_path.unlink()
            failures.append(f["key"])
            continue
        n = extract(tar_path, args.dest, missing if wanted is not None else None)
        if wanted is None:
            marker.touch()  # extraction partielle (--only) : pas de marqueur, l'archive reste à extraire en entier
        if not args.keep_tar:
            tar_path.unlink()
        print(f"✓ {f['key']} vérifié et extrait" + (f" ({n} fichiers voulus)" if wanted is not None else ""))

    if failures:
        print(f"{len(failures)} archive(s) en échec : {', '.join(failures)}", file=sys.stderr)
        return 1
    if wanted is not None:
        left = sum(not (args.dest / w).exists() for w in wanted)
        if left:
            print(f"⚠️  {left} fichiers voulus introuvables dans les archives demandées", file=sys.stderr)
            return 1
    print(f"Terminé. Audio dans {args.dest.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
