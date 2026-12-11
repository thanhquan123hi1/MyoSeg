#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

TAG="${1:?Usage: run_arch_wave.sh <TAG> <YAML_PATH> [EPOCHS=300] [RUN_ROOT=outputs/myopspp_unet2d_roi128_1mm/arch_ablation] [SEEDS='1234 1098 1024 2026 6868']}"
YAML_PATH="${2:?Usage: run_arch_wave.sh <TAG> <YAML_PATH>}"
EPOCHS="${3:-300}"
RUN_ROOT="${4:-outputs/myopspp_unet2d_roi128_1mm/arch_ablation}"
SEEDS_STR="${5:-1234 1098 1024 2026 6868}"
read -r -a SEEDS <<< "${SEEDS_STR}"

mkdir -p "${RUN_ROOT}"

echo "=================================================================="
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting Architecture Wave: ${TAG}"
echo "  Config   : ${YAML_PATH}"
echo "  Epochs   : ${EPOCHS}"
echo "  Run Root : ${RUN_ROOT}"
echo "  Seeds    : ${SEEDS[*]}"
echo "=================================================================="

declare -a PIDS=()
declare -a PID_SEEDS=()

check_ckpt_status() {
  local ckpt_path="$1"
  local target_epochs="$2"
  python3 - "$ckpt_path" "$target_epochs" <<'PY'
import sys
from pathlib import Path
import torch

p = Path(sys.argv[1])
target = int(sys.argv[2])
if not p.is_file():
    print("MISSING")
    sys.exit(0)
try:
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
except Exception:
    print("CORRUPT")
    sys.exit(0)
done = bool(ckpt.get("training_complete", False)) and int(ckpt.get("epoch", -1)) + 1 == target
if done:
    print("COMPLETE")
else:
    print(f"PARTIAL:{int(ckpt.get('epoch', -1)) + 1}")
PY
}

for SEED in "${SEEDS[@]}"; do
  RUN_ID="SplitFuse_${TAG}_seed${SEED}"
  RUN_DIR="${RUN_ROOT}/${RUN_ID}"
  CKPT="${RUN_DIR}/checkpoints/splitfuse_seed${SEED}.pt"
  STDOUT_LOG="${RUN_ROOT}/launcher_${TAG}_seed${SEED}.log"

  STATUS="$(check_ckpt_status "${CKPT}" "${EPOCHS}")"
  if [[ "${STATUS}" == "COMPLETE" ]]; then
    echo "[$(date -u '+%H:%M:%S')] Seed ${SEED}: already COMPLETE (${CKPT}), skipping train."
    continue
  elif [[ "${STATUS}" == PARTIAL:* ]]; then
    echo "[$(date -u '+%H:%M:%S')] Seed ${SEED}: ${STATUS}, resuming from ${CKPT}..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      python3 train.py \
        --base-config training/config/splitfuse.yaml \
        --config "${YAML_PATH}" \
        --dataset myopspp_unet2d_roi128_1mm \
        --data-root data/myopspp_unet2d_roi128_1mm/cache \
        --resume "${CKPT}" \
        --epochs "${EPOCHS}" \
        --batch-size 16 \
        --img-size 128 \
        --no-val \
        --amp bf16 \
        --num-workers 2 \
        --cpu-threads 1 \
        --no-tensorboard \
        > "${STDOUT_LOG}" 2>&1 &
    PIDS+=("$!")
    PID_SEEDS+=("${SEED}")
  else
    if [[ -d "${RUN_DIR}" ]]; then
      echo "[$(date -u '+%H:%M:%S')] Seed ${SEED}: cleaning incomplete directory ${RUN_DIR} (${STATUS})"
      rm -rf "${RUN_DIR}"
    fi
    echo "[$(date -u '+%H:%M:%S')] Seed ${SEED}: launching fresh training -> ${RUN_DIR}"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      python3 train.py \
        --base-config training/config/splitfuse.yaml \
        --config "${YAML_PATH}" \
        --dataset myopspp_unet2d_roi128_1mm \
        --data-root data/myopspp_unet2d_roi128_1mm/cache \
        --pretrained weights/R50-ViT-B_16.npz \
        --run-root "${RUN_ROOT}" \
        --run-id "${RUN_ID}" \
        --seed "${SEED}" \
        --epochs "${EPOCHS}" \
        --batch-size 16 \
        --img-size 128 \
        --no-val \
        --amp bf16 \
        --num-workers 2 \
        --cpu-threads 1 \
        --no-tensorboard \
        > "${STDOUT_LOG}" 2>&1 &
    PIDS+=("$!")
    PID_SEEDS+=("${SEED}")
  fi
done

FAILED=0
for idx in "${!PIDS[@]}"; do
  PID="${PIDS[$idx]}"
  SEED="${PID_SEEDS[$idx]}"
  if wait "${PID}"; then
    echo "[$(date -u '+%H:%M:%S')] Seed ${SEED} (PID ${PID}) training exited 0."
  else
    RC=$?
    echo "[$(date -u '+%H:%M:%S')] ERROR: Seed ${SEED} (PID ${PID}) failed with exit code ${RC}!"
    echo "--- Tail of ${RUN_ROOT}/launcher_${TAG}_seed${SEED}.log ---"
    tail -n 40 "${RUN_ROOT}/launcher_${TAG}_seed${SEED}.log" || true
    FAILED=1
  fi
done

if [[ "${FAILED}" -ne 0 ]]; then
  echo "Wave ${TAG} had training failures. Aborting before evaluation."
  exit 1
fi

echo "[$(date -u '+%H:%M:%S')] Verifying checkpoints & evaluating test_vol (16 3D cases) for ${TAG}..."
for SEED in "${SEEDS[@]}"; do
  RUN_ID="SplitFuse_${TAG}_seed${SEED}"
  RUN_DIR="${RUN_ROOT}/${RUN_ID}"
  CKPT="${RUN_DIR}/checkpoints/splitfuse_seed${SEED}.pt"
  TEST_DIR="${RUN_DIR}/logs_SplitFuse_seed${SEED}/test_results"
  METRICS_JSON="${TEST_DIR}/metrics.json"

  STATUS="$(check_ckpt_status "${CKPT}" "${EPOCHS}")"
  if [[ "${STATUS}" != "COMPLETE" ]]; then
    echo "ERROR: Seed ${SEED} checkpoint status is ${STATUS} after training!"
    exit 1
  fi

  if [[ -f "${METRICS_JSON}" ]]; then
    echo "[$(date -u '+%H:%M:%S')] Seed ${SEED}: test_results/metrics.json already exists, skipping test.py."
  else
    if [[ -d "${TEST_DIR}" ]]; then
      rm -rf "${TEST_DIR}"
    fi
    echo "[$(date -u '+%H:%M:%S')] Seed ${SEED}: running test.py on test_vol..."
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      python3 test.py \
        --checkpoint "${CKPT}" \
        --data-root data/myopspp_unet2d_roi128_1mm/cache \
        --dataset myopspp_unet2d_roi128_1mm \
        --split test_vol \
        --batch-size 8 \
        --amp bf16 \
        --cpu-threads 2 \
        --save-predictions
  fi
done

if [[ -f scripts/summarize_arch_ablation.py ]]; then
  python3 scripts/summarize_arch_ablation.py --run-root "${RUN_ROOT}" --focus-tag "${TAG}"
fi

echo "=================================================================="
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Architecture Wave ${TAG} FINISHED SUCCESSFULLY!"
echo "=================================================================="
