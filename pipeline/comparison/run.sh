#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p comparison/{cache,vendor}
if [[ ! -f comparison/vendor/scFoundation-main/model/get_embedding.py ]]; then
 mkdir -p comparison/vendor/scFoundation-main
 curl -fsSL --retry 3 https://codeload.github.com/biomap-research/scFoundation/tar.gz/397631c495eddf9ad6644fc00c6ea8139e651245 |tar xz --strip-components=1 -C comparison/vendor/scFoundation-main
fi
if [[ ! -f comparison/vendor/models.ckpt ]]; then
 curl -fsSL --retry 3 https://huggingface.co/genbio-ai/scFoundation/resolve/cb434153a1acfacd215eefc956ea445f7cc39cc3/models.ckpt -o comparison/vendor/temp
 mv comparison/vendor/{temp,models.ckpt}
fi
"${PYTHON:-../.venv/bin/python}" -u comparison/encode.py
"${PYTHON:-../.venv/bin/python}" -u comparison/score.py
"${PYTHON:-../.venv/bin/python}" -u comparison/check.py
"${PYTHON:-../.venv/bin/python}" -u comparison/publish.py
