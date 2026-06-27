#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/netdata/Team/Personal/chenyiyang/Mantis_flow_depth_use_metaqury"
PYTHON="/mnt/netdata/Team/Personal/chenyiyang/envs/wla/bin/python"
TORCHRUN="/mnt/netdata/Team/Personal/chenyiyang/envs/wla/bin/torchrun"
LOG_DIR="${ROOT}/log"
SMOKE_DIR="${ROOT}/configs/smoke"

mkdir -p "${LOG_DIR}" "${SMOKE_DIR}"

export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MASTER_PORT="${MASTER_PORT:-$((29500 + RANDOM % 1000))}"

declare -a CONFIGS=(
  "univtac_3task_image_action.yaml:smoke_test_vision"
  "univtac_3task_dual_expert_both_tactile.yaml:smoke_test_dual_expert"
  "univtac_3task_tactile_earlyfusion.yaml:smoke_test_earlyfusion"
)

for entry in "${CONFIGS[@]}"; do
  IFS=':' read -r src_cfg run_name <<< "${entry}"
  smoke_cfg="${SMOKE_DIR}/${src_cfg}"

  "${PYTHON}" - <<PY
import yaml
from pathlib import Path

src = Path("${ROOT}/configs/${src_cfg}")
dst = Path("${smoke_cfg}")
dst.parent.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(src.read_text())
cfg.update({
    "max_steps": 2,
    "warmup_steps": 0,
    "eval_on_start": False,
    "eval_strategy": "no",
    "per_device_train_batch_size": 1,
    "dataloader_num_workers": 0,
    "save_steps": 99999,
    "logging_steps": 1,
    "report_to": "none",
    "overwrite_output_dir": True,
    "output_dir": f"output_smoke_{cfg.get('output_dir', 'run').replace('output_', '')}",
})
dst.write_text(yaml.dump(cfg, sort_keys=False, allow_unicode=True))
print(f"Wrote smoke config: {dst}")
PY

  log_file="${LOG_DIR}/smoke_${run_name}.log"
  echo "===== Running ${run_name} ====="
  cd "${ROOT}"
  if "${TORCHRUN}" --nproc-per-node=1 train.py \
      --config_file "smoke/${src_cfg}" \
      --run_name "${run_name}" \
      --base_dir ./ \
      --logging_dir log \
      > "${log_file}" 2>&1; then
    echo "[PASS] ${run_name}"
  else
    echo "[FAIL] ${run_name} (see ${log_file})"
    tail -n 40 "${log_file}"
    exit 1
  fi
done

echo "All smoke tests passed."
