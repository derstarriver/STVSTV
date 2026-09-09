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

C_ORACLE_CONFIG="experiments/amp_mechanism/configs/amp_proxy_oracle_speed_cum_stress_vector_day1_5_noamp_2001.yaml"
C_ORACLE_OUT="outputs/amp_mechanism/amp_proxy_oracle_speed_cum_stress_vector_day1_5_noamp_2001"
C_ORACLE_CKPT="${C_ORACLE_OUT}/best.pt"
C_PROXY_CONFIG="experiments/amp_mechanism/configs/future_proxy_predictor_c_day1_5_2001.yaml"
C_PROXY_OUT="outputs/amp_mechanism/future_proxy_predictor_c_day1_5_2001"
C_PROXY_CKPT="${C_PROXY_OUT}/best.pt"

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

if [[ ! -f "${C_ORACLE_CKPT}" ]]; then
  echo "Missing C-oracle checkpoint: ${C_ORACLE_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  echo "Run the C-oracle experiment first, then rerun this script." | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  exit 1
fi

resume_args=()
if [[ -f "${C_PROXY_OUT}/last.pt" ]]; then
  resume_args=(--resume "${C_PROXY_OUT}/last.pt")
fi

run_step "future_proxy_predictor_c_day1_5_train_eval" \
  python experiments/amp_mechanism/train_future_proxy_predictor.py \
    --config "${C_PROXY_CONFIG}" \
    "${resume_args[@]}"

if [[ ! -f "${C_PROXY_CKPT}" ]]; then
  echo "Missing C proxy predictor checkpoint after training: ${C_PROXY_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  FAILED=1
else
  run_step "predicted_c_proxy_sst_eval" \
    python scripts/evaluate_sst_with_predicted_proxy.py \
      --sst-config "${C_ORACLE_CONFIG}" \
      --sst-checkpoint "${C_ORACLE_CKPT}" \
      --proxy-config "${C_PROXY_CONFIG}" \
      --proxy-checkpoint "${C_PROXY_CKPT}" \
      --split test \
      --threshold 0.5 \
      --batch-size 1 \
      --amp \
      --output "${C_ORACLE_OUT}/predicted_c_proxy_sst_eval"
fi

echo
if [[ "${FAILED}" -ne 0 ]]; then
  echo "========== C PROXY PREDICTION + SST EVAL FAILED =========="
else
  echo "========== C PROXY PREDICTION + SST EVAL FINISHED =========="
fi
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
exit "${FAILED}"
