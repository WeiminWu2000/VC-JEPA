#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/followup:$PWD/followup/development"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-../.venv/bin/python}"
mkdir -p kang/cache kang/results
if [[ ! -e kang/cache/data.h5ad ]]; then
 curl -fsSL --retry 3 https://ndownloader.figshare.com/files/34464122 -o kang/cache/temp.h5ad
 mv kang/cache/{temp,data}.h5ad
fi
if [[ ! -e kang/results/lock.json ]]; then
 "$py" kang/prepare_external.py
 "$py" kang/transfer.py
 "$py" kang/prepare_external.py native
 "$py" kang/prepare_external.py shared
fi
"$py" kang/score_external.py
cp kang/cache/audit.json kang/results/
"$py" kang/check.py kang/results
