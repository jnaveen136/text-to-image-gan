#!/usr/bin/env bash
# Reproduces every number in the README (CPU, ~4-5 h on 4 cores).
# Runs one job at a time so the wall-clock timings are not disturbed.
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
mkdir -p logs
python -m src.precompute --data_dir data/flowers                       2>&1 | tee logs/precompute.log
python -m src.train --config configs/flowers_stage1.yaml \
       --set eval_n_per_image=1                                         2>&1 | tee logs/stage1_source.log
python scripts/transfer_experiment.py --epochs 120 --eval_every 10 \
       --seeds 0 1 2                                                    2>&1 | tee logs/transfer.log
python -m src.train --config configs/flowers_stage2.yaml \
       --set eval_n_per_image=1                                         2>&1 | tee logs/stage2_source.log
python -m src.train --config configs/flowers_dcgan64.yaml \
       --set eval_n_per_image=1                                         2>&1 | tee logs/dcgan64_source.log
