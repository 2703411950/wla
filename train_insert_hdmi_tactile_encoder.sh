#!/usr/bin/env bash
set -euo pipefail

mkdir -p log

CONFIG_NAME="insert_hdmi_tactile_encoder_lerobot_image_action.yaml"
RUN_CONFIG="$(mktemp configs/insert_hdmi_tactile_encoder_run_XXXXXX.yaml)"
trap 'rm -f "$RUN_CONFIG"' EXIT

conda run -n "${CONDA_ENV:-wla}" python -c '
import os
import sys
import yaml

src, dst = sys.argv[1], sys.argv[2]
with open(os.path.join("configs", src), "r") as f:
    cfg = yaml.safe_load(f)

if "TACTILE_ENCODER_CKPT" in os.environ:
    ckpt = os.environ["TACTILE_ENCODER_CKPT"].strip()
    cfg["tactile_encoder_ckpt"] = ckpt or None

if os.environ.get("SMOKE_TEST") == "1":
    cfg["max_steps"] = 1
    cfg["num_train_epochs"] = 1
    cfg["per_device_train_batch_size"] = 1
    cfg["gradient_accumulation_steps"] = 1
    cfg["dataloader_num_workers"] = 0
    cfg["dataloader_persistent_workers"] = False
    cfg["eval_on_start"] = False
    cfg["eval_strategy"] = "no"
    cfg["save_strategy"] = "no"
    cfg["report_to"] = "none"

with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
' "$CONFIG_NAME" "$RUN_CONFIG"

conda run -n "${CONDA_ENV:-wla}" torchrun --nproc-per-node="${NPROC_PER_NODE:-4}" train.py \
    --run_name insert_hdmi_tactile_encoder_image_action \
    --config_file "$(basename "$RUN_CONFIG")" \
    --base_dir ./ \
    --logging_dir log \
    "$@" \
    > log/insert_hdmi_tactile_encoder_image_action.log 2>&1
