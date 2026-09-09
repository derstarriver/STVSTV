#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p outputs/amp_mechanism/logs
LOG_DIR="outputs/amp_mechanism/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
FAILED=0

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_step() {
  local name="$1"
  shift
  echo
  echo "========== ${name} =========="
  echo "$*"
  "$@" 2>&1 | tee "${LOG_DIR}/${STAMP}_${name}.log"
  local code=${PIPESTATUS[0]}
  if [[ ${code} -ne 0 ]]; then
    echo "STEP_FAILED ${name} code=${code}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
    FAILED=1
  else
    echo "STEP_OK ${name}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  fi
  return ${code}
}

run_step "predicted_proxy_sst_eval" \
  python scripts/evaluate_sst_with_predicted_proxy.py \
    --sst-config experiments/amp_mechanism/configs/archive_proxy_ablation/amp_proxy_oracle_speed_cum_stress_direction_vector_day1_5_noamp_2001.yaml \
    --sst-checkpoint outputs/amp_mechanism/amp_proxy_oracle_speed_cum_stress_direction_vector_day1_5_noamp_2001/best.pt \
    --proxy-config experiments/amp_mechanism/configs/archive_proxy_ablation/future_proxy_predictor_abc_day1_5_2001.yaml \
    --proxy-checkpoint outputs/amp_mechanism/future_proxy_predictor_abc_day1_5_2001/best.pt \
    --split test \
    --threshold 0.5 \
    --batch-size 1 \
    --amp \
    --output outputs/amp_mechanism/amp_proxy_oracle_speed_cum_stress_direction_vector_day1_5_noamp_2001/predicted_proxy_sst_eval

echo
if [[ "${FAILED}" -ne 0 ]]; then
  echo "========== PREDICTED PROXY SST EVAL FAILED =========="
else
  echo "========== PREDICTED PROXY SST EVAL FINISHED =========="
fi
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
exit "${FAILED}"
