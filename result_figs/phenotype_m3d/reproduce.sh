#!/usr/bin/env bash
set -euo pipefail
cd /data/qijun/path-ct
PYTHON=/home/qijunchen/miniconda3/envs/agent/bin/python
# Downloads are public and deliberately contain no Hugging Face authentication headers.
"$PYTHON" result_figs/phenotype_m3d/download_official.py
"$PYTHON" -m pip install --target /tmp/pathct-m3d-deps --no-deps transformers==4.41.2 tokenizers==0.19.1 monai==1.3.0 einops==0.8.0 accelerate==0.30.1 sentencepiece==0.2.0
CUDA_VISIBLE_DEVICES=GPU-46e69db2-98e6-8a74-6221-0eeb915302a8 PYTHONPATH=/tmp/pathct-m3d-deps HF_HOME=/tmp/pathct-m3d-hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=/tmp/pathct-m3d-mpl "$PYTHON" result_figs/phenotype_m3d/run_official_example.py
