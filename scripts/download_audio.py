"""Télécharge, vérifie (MD5 ou SHA-256) et extrait l'audio du concours.

Deux sources officielles, choisies automatiquement (`--source auto`) :
  - le bucket public des organisateurs (https://storage.googleapis.com/fongbe/) ;
  - s'il refuse l'accès (403, fermé le 27/11), le dataset Hugging Face du concours
    `JaimeMaLangue/JML-Hackathon-fon-asr-data` (accès « gated » : accepter les conditions une fois sur sa page).
    Il faut un token HF : variable HF_TOKEN, fichier ~/.cache/huggingface/token (`hf auth login`), ou secret
    Kaggle nommé HF_TOKEN (Add-ons → Secrets dans le notebook). Le token n'est jamais affiché.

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
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "https://storage.googleapis.com/fongbe/"
HF_REPO = "JaimeMaLangue/JML-Hackathon-fon-asr-data"
HF_API = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main"
HF_FILES = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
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
            "url": BUCKET + fields["Key"],
        })
    return files


def hf_token() -> str | None:
    """Token HF : variable d'environnement, puis cache de `hf auth login`, puis secret Kaggle « HF_TOKEN »."""
    import os
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var].strip()
    cached = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    if cached.exists():
        return cached.read_text().strip()
    try:
        from kaggle_secrets import UserSecretsClient  # disponible seulement dans un notebook Kaggle
        return UserSecretsClient().get_secret("HF_TOKEN").strip()
    except Exception:
        return None


def list_hf(token: str) -> list[dict]:
    request = urllib.request.Request(HF_API, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=60) as resp:
        entries = json.loads(resp.read())
    files = []
    for e in entries:
        if e.get("type") != "file" or not e["path"].endswith(".tar"):
            continue
        lfs = e.get("lfs") or {}
        files.append({"key": e["path"], "size": int(lfs.get("size") or e["size"]),
                      "sha256": lfs.get("oid", ""), "url": HF_FILES + e["path"]})
    return files


def list_sources(source: str) -> tuple[list[dict], dict]:
    """(archives, en-têtes HTTP) depuis le bucket, ou depuis Hugging Face si le bucket refuse l'accès."""
    if source in ("auto", "gcs"):
        try:
            return list_bucket(), {}
        except urllib.error.HTTPError as e:
            if source == "gcs":
                raise
            print(f"Bucket des organisateurs inaccessible (HTTP {e.code}) : bascule sur Hugging Face ({HF_REPO})")
    token = hf_token()
    if not token:
        sys.exit("Pas de token Hugging Face : `hf auth login`, variable HF_TOKEN, ou secret Kaggle HF_TOKEN.")
    try:
        return list_hf(token), {"Authorization": f"Bearer {token}"}
    except urllib.error.HTTPError as e:
        sys.exit(f"Hugging Face refuse l'accès (HTTP {e.code}) : accepter les conditions sur "
                 f"https://huggingface.co/datasets/{HF_REPO} avec le compte du token.")


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, size: int, attempts: int = 30, headers: dict | None = None) -> None:
    """Téléchargement reprenable : en cas de coupure ou de timeout, on reprend où on en était (en-tête Range)."""
    for attempt in range(1, attempts + 1):
        try:
            return _download_once(url, target, size, headers or {})
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):          # accès refusé : inutile d'insister
                raise
        except (OSError, http.client.HTTPException) as e:   # TimeoutError, ConnectionResetError, IncompleteRead…
            if attempt == attempts:
                raise
            wait = min(60, 5 * attempt)
            print(f"\n  coupure ({type(e).__name__}: {e}), reprise dans {wait} s ({attempt}/{attempts})", flush=True)
            time.sleep(wait)


def _download_once(url: str, target: Path, size: int, headers: dict) -> None:
    done = target.stat().st_size if target.exists() else 0
    if done == size:
        return
    if done > size:
        target.unlink()
        done = 0
    request = urllib.request.Request(url, headers={**headers, **({"Range": f"bytes={done}-"} if done else {})})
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
    parser.add_argument("--source", choices=["auto", "gcs", "hf"], default="auto",
                        help="auto : bucket des organisateurs, Hugging Face s'il refuse l'accès")
    args = parser.parse_args()
    wanted = read_wanted(args.only) if args.only else None

    parts = list(PREFIXES) if "all" in args.parts else args.parts
    prefixes = tuple(PREFIXES[p] for p in parts)
    all_files, headers = list_sources(args.source)
    files = sorted((f for f in all_files if f["key"].startswith(prefixes)), key=lambda f: f["key"])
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
        try:
            download(f["url"], tar_path, f["size"], headers=headers)
        except urllib.error.HTTPError as e:
            hint = (f" : accepter les conditions sur https://huggingface.co/datasets/{HF_REPO} avec le compte du token"
                    if headers else "")
            sys.exit(f"✗ {f['key']} : accès refusé (HTTP {e.code}){hint}")
        bad = (f.get("md5") and md5sum(tar_path) != f["md5"]) or (f.get("sha256") and sha256sum(tar_path) != f["sha256"])
        if bad:
            print(f"✗ {f['key']} : somme de contrôle incorrecte, archive supprimée (relancer)", file=sys.stderr)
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
