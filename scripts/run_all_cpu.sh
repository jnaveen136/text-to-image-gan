#!/usr/bin/env bash
# Reproduces every number in the README (CPU, ~4-5 h on 4 cores).
# Runs one job at a time so the wall-clock timings are not disturbed.
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
mkdir -p logs
python -m src.precompute --data_dir data/flowers                       2>&1 | tee logs/precompute.log
python -m src.train --config configs/flowers_stage1.yaml \
       --set eval_n_per_image=1                                         2>&1 | tee logs/stage1_source.log
python scripts/transfer_experiment.py --epochs 120 --eval_every 10 --skip_done \
       --seeds 0 1 2                                                    2>&1 | tee logs/transfer.log
python scripts/transfer_experiment.py --epochs 360 --eval_every 20 --seeds 0 \
       --conditions scratch --out_root outputs/transfer_long --no_summary 2>&1 | tee logs/transfer_long.log
python -m src.train --config configs/flowers_stage2.yaml \
       --set eval_n_per_image=1                                         2>&1 | tee logs/stage2_source.log
python -m src.train --config configs/flowers_dcgan64.yaml \
       --set eval_n_per_image=1                                         2>&1 | tee logs/dcgan64_source.log
python scripts/final_eval.py --ckpt stage1=outputs/stage1_source/checkpoints/last.pt \
       --ckpt stage2=outputs/stage2_source/checkpoints/last.pt \
       --ckpt dcgan64=outputs/dcgan64_source/checkpoints/last.pt     2>&1 | tee logs/final_eval.log
