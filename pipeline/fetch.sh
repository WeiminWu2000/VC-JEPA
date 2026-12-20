#!/bin/bash
set -eu
mkdir -p raw source logs data runs demo
get(){
    if [[ ! -s $2 ]];then curl -fLsS --retry 4 "$1" -o "$2.part"; mv "$2.part" "$2"; fi
}
get https://zenodo.org/api/records/22883697/files/hao_citeseq_pbmc_rna.h5ad/content raw/rna.h5ad
for f in args.json vocab.json best_model.pt; do
    get "https://huggingface.co/wanglab/scGPT-human/resolve/a24c237737a40f3720f75abb555489e9fe753be6/$f" "raw/$f"
done
if [[ ! -f source/scGPT-main/scgpt/model/model.py ]]; then
    get https://codeload.github.com/bowang-lab/scGPT/tar.gz/cebd6fae655b9c585a4807daa3ac31bb764f06b4 source/scgpt.tar.gz
    mkdir -p source/scGPT-main
    tar xzf source/scgpt.tar.gz -C source/scGPT-main --strip-components=1
fi
sha256sum -c raw.sha256
