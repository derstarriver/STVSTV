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

SST_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/amp_proxy_oracle_speed_cum_stress_vector_cooling_gate_day1_5_noamp_2001.yaml"
SST_OUT="outputs/amp_mechanism/amp_proxy_oracle_speed_cum_stress_vector_cooling_gate_day1_5_noamp_2001"
SST_CKPT="${SST_OUT}/best.pt"

BASE_PROXY_CONFIG="experiments/amp_mechanism/configs/future_proxy_predictor_c_day1_5_2001.yaml"
BASE_PROXY_OUT="outputs/amp_mechanism/future_proxy_predictor_c_day1_5_2001"
BASE_PROXY_CKPT="${BASE_PROXY_OUT}/best.pt"

TARGET_PROXY_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/future_proxy_predictor_c_day1_5_targeted_2001.yaml"
TARGET_PROXY_OUT="outputs/amp_mechanism/future_proxy_predictor_c_day1_5_targeted_2001"
TARGET_PROXY_CKPT="${TARGET_PROXY_OUT}/best.pt"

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

if [[ ! -f "/home/gmm/zjj/gxy/DATA/Wind_cropped.nc" || ! -f "/home/gmm/zjj/gxy/DATA/SST_cropped_celsius.nc" ]]; then
  echo "Missing 2001-2025 SST/Wind files; please check data paths in configs." | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  exit 1
fi

if [[ ! -f "${SST_CKPT}" ]]; then
  echo "Missing cooling-gate SST checkpoint: ${SST_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  echo "Run the cooling-gate C proxy oracle experiment first, then rerun this script." | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  exit 1
fi

train_args=()
if [[ -f "${TARGET_PROXY_OUT}/last.pt" ]]; then
  train_args=(--resume "${TARGET_PROXY_OUT}/last.pt")
elif [[ -f "${BASE_PROXY_CKPT}" ]]; then
  train_args=(--init-from "${BASE_PROXY_CKPT}")
fi

run_step "future_proxy_predictor_c_day1_5_targeted_train_eval" \
  python experiments/amp_mechanism/train_future_proxy_predictor.py \
    --config "${TARGET_PROXY_CONFIG}" \
    "${train_args[@]}"

if [[ ! -f "${TARGET_PROXY_CKPT}" ]]; then
  echo "Missing targeted C proxy predictor checkpoint after training: ${TARGET_PROXY_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  FAILED=1
else
  run_step "targeted_predicted_c_proxy_sst_eval" \
    python scripts/evaluate_sst_with_predicted_proxy.py \
      --sst-config "${SST_CONFIG}" \
      --sst-checkpoint "${SST_CKPT}" \
      --proxy-config "${TARGET_PROXY_CONFIG}" \
      --proxy-checkpoint "${TARGET_PROXY_CKPT}" \
      --split test \
      --threshold 0.5 \
      --batch-size 1 \
      --amp \
      --output "${SST_OUT}/predicted_c_proxy_targeted_sst_eval"

  run_step "targeted_predicted_c_proxy_gate_diagnosis" \
    python scripts/diagnose_cooling_gate.py \
      --config "${SST_CONFIG}" \
      --checkpoint "${SST_CKPT}" \
      --proxy-config "${TARGET_PROXY_CONFIG}" \
      --proxy-checkpoint "${TARGET_PROXY_CKPT}" \
      --split test \
      --threshold 0.5 \
      --batch-size 1 \
      --amp \
      --output "${SST_OUT}/cooling_gate_diagnosis_targeted_c_proxy"
fi

echo
if [[ "${FAILED}" -ne 0 ]]; then
  echo "========== TARGETED C PROXY STOPLOSS EXPERIMENT FAILED =========="
else
  echo "========== TARGETED C PROXY STOPLOSS EXPERIMENT FINISHED =========="
fi
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
exit "${FAILED}"
