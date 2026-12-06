#!/usr/bin/env bash
set -euo pipefail

cd /content/MyoSeg

RUN_ROOT="${1:-outputs/myopspp_unet2d_roi128_1mm/loss_ablation}"
EPOCHS="${2:-300}"
mkdir -p "${RUN_ROOT}"

PAIRS=(
  "L9_Pair_HierDice_ProtoContrast|training/config/ablation_loss/l9_pair_hier_proto.yaml"
  "L10_Pair_HierDice_ModAux|training/config/ablation_loss/l10_pair_hier_mod_aux.yaml"
  "L11_Pair_ModAux_ProtoContrast|training/config/ablation_loss/l11_pair_mod_aux_proto.yaml"
  "L12_Pair_HierDice_BoundaryDT|training/config/ablation_loss/l12_pair_hier_boundary_dt.yaml"
  "L13_Pair_BoundaryDT_ProtoContrast|training/config/ablation_loss/l13_pair_boundary_dt_proto.yaml"
  "L14_Pair_BoundaryDT_ModAux|training/config/ablation_loss/l14_pair_boundary_dt_mod_aux.yaml"
)

echo "=================================================================="
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting L9-L14 Pairwise Loss Ablation Pipeline"
echo "  Run Root : ${RUN_ROOT}"
echo "  Epochs   : ${EPOCHS}"
echo "=================================================================="

for entry in "${PAIRS[@]}"; do
  TAG="${entry%%|*}"
  YAML_PATH="${entry##*|}"
  SYNC_DONE="${RUN_ROOT}/.synced_${TAG}"

  echo ""
  echo "------------------------------------------------------------------"
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] >>> PAIR: ${TAG}"
  echo "------------------------------------------------------------------"

  bash scripts/run_wave.sh "${TAG}" "${YAML_PATH}" "${EPOCHS}" "${RUN_ROOT}"

  if [[ -f "${SYNC_DONE}" ]]; then
    echo "[$(date -u '+%H:%M:%S')] ${TAG} already synced to Drive (${SYNC_DONE}), updating summaries only."
  else
    echo "[$(date -u '+%H:%M:%S')] Syncing ${TAG} (checkpoints, logs, metrics, summary) to Google Drive..."
    python3 scripts/sync_to_drive.py --run-root "${RUN_ROOT}" --tags "${TAG}"
    date -u '+%Y-%m-%dT%H:%M:%SZ' > "${SYNC_DONE}"
    echo "[$(date -u '+%H:%M:%S')] Synced ${TAG} to Drive successfully!"
  fi
done

echo ""
echo "=================================================================="
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] ALL 6 PAIRS (L9-L14) COMPLETED & SYNCED!"
echo "=================================================================="
