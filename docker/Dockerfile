# Inférence livrée (#21) : audio → soumission, CPU, hors ligne, sans torch.
#
#   python scripts/export/build_system.py ... --out system      # assemble les poids
#   docker build -f docker/Dockerfile -t fongbe-asr .
#   docker run --rm --network none --cpus 1 -v "$PWD/data:/data" fongbe-asr \
#       --csv /data/Test.csv --root /data --output /data/submission.csv --format submission
#
# Image de base figée par son digest (python:3.12-slim au 2026-11-25) : la build reste identique si le tag bouge.
FROM python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY requirements-infer.txt .
# kenlm se compile depuis ses sources (commit figé) ; les outils de compilation sont retirés ensuite
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake zlib1g-dev libbz2-dev liblzma-dev \
 && pip install --no-cache-dir --no-deps -r requirements-infer.txt \
 && apt-get purge -y build-essential cmake && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

COPY infer.py .
COPY official/syllabify.py official/
# features.py (fbank de l'élève) arrive avec la PR #28 : l'ajouter ici quand elle est fusionnée
COPY src/fongbe_asr/__init__.py src/fongbe_asr/router.py src/fongbe_asr/rescore.py src/fongbe_asr/
COPY system/ system/

ENTRYPOINT ["python", "infer.py", "--config", "system/config.json"]
