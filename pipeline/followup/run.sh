#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/followup"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p followup/{cache,logs}
run(){ .venv/bin/python -u "followup/$1.py" "${@:2}" 2>&1 | tee -a "followup/logs/$1"; }
case "${1:-}" in
 prepare) run cohort; run fitdata; run rna fit train fresh test;;
 original|external) run "$1";;
 features) run features fit fresh train;;
 train) run adapt fit train;;
 verify) run tests;;
 eval) if [[ ! -f followup/fixed.json ]]; then
   run tests
   .venv/bin/python -c "from adapt import inference; inference('fit','fresh'); inference('train','test')"
  fi
  run evaluate_once;;
 *) echo 'Use prepare, original, external, features, train, verify, eval in sequence.'; exit 2;;
esac
