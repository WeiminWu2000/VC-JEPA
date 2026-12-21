#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/followup:$PWD/followup/development"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-../.venv/bin/python}"
mkdir -p wilk/cache wilk/results
if [[ ! -e wilk/cache/data.h5ad ]]; then
 curl -fsSL --retry 3 https://datasets.cellxgene.cziscience.com/b99d7006-3c5f-4c80-bbd9-3bd4b842b782.h5ad -o wilk/cache/temp.h5ad
 mv wilk/cache/{temp,data}.h5ad
fi
if [[ ! -e wilk/results/lock.json ]]; then
 "$py" wilk/prepare_external.py
 "$py" wilk/transfer.py
 "$py" wilk/prepare_external.py native
 "$py" wilk/prepare_external.py shared
fi
"$py" wilk/score_external.py
cp wilk/cache/audit.json wilk/results/
"$py" wilk/check.py wilk/results
