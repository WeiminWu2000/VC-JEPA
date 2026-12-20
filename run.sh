#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
py="$PYTHON"
cd pipeline
mkdir -p logs
stage(){ "$py" "$@" 2>&1 | tee -a "logs/${1%.py}.log"; }
prepare(){ bash fetch.sh; stage prepare.py; }
profile(){ if [[ ! -f logs/profile.json ]];then stage train.py smoke;fi; }
train(){ stage lock.py; stage train.py full; }
evaluate(){ stage evaluate.py; }
render(){ stage render.py; stage verify.py; }
case ${1:-} in
 data) prepare;;
 smoke) prepare; stage tests.py; stage train.py smoke;;
 train) profile; train;;
 eval) evaluate;;
 render) render;;
 compare) bash comparison/run.sh;;
 full) prepare; stage tests.py; profile; train; evaluate; render;;
 *) echo "Usage: bash run.sh {data|smoke|train|eval|render|compare|full}"; exit 2;;
esac
