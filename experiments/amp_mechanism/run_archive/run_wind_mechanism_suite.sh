#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p outputs/amp_mechanism/logs
LOG_DIR="outputs/amp_mechanism/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"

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
  else
    echo "STEP_OK ${name}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  fi
  return ${code}
}

run_eval_suite() {
  local tag="$1"
  local config="$2"
  local checkpoint="$3"
  local outdir="$4"

  run_step "${tag}_test" \
    python scripts/test.py \
      --config "${config}" \
      --checkpoint "${checkpoint}"

  run_step "${tag}_diagnose" \
    python scripts/diagnose.py \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --output "${outdir}/diagnosis"

  run_step "${tag}_amp_by_lead" \
    python scripts/diagnose_amp_by_lead.py \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --split test \
      --threshold 0.5 \
      --output "${outdir}/amp_by_lead"

  run_step "${tag}_temporal_profile" \
    python scripts/diagnose_temporal_error_profile.py \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --split test \
      --threshold 0.5 \
      --output "${outdir}/temporal_error_profile"

  run_step "${tag}_strong_event_profile" \
    python scripts/diagnose_strong_event_error_profile.py \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --split test \
      --threshold 0.5 \
      --diameter-bins-km 0 50 100 200 500 1000 inf \
      --large-event-km 1000 \
      --lat-bin-size 5 \
      --lon-bin-size 5 \
      --output "${outdir}/strong_event_error_profile"
}

train_and_eval() {
  local tag="$1"
  local config="$2"
  local outdir="$3"

  local resume_args=()
  if [[ -f "${outdir}/last.pt" ]]; then
    resume_args=(--resume "${outdir}/last.pt")
  fi

  run_step "${tag}_train" \
    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python scripts/train.py \
      --config "${config}" \
      "${resume_args[@]}"

  if [[ -f "${outdir}/best.pt" ]]; then
    run_eval_suite "${tag}" "${config}" "${outdir}/best.pt" "${outdir}"
  else
    echo "SKIP ${tag}_eval missing ${outdir}/best.pt" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  fi
}

ORACLE_NOAMP_CONFIG="experiments/amp_mechanism/configs/archive_future_wind_masking/amp_lead_head_sst_future_wind_oracle_noamp_2001.yaml"
ORACLE_NOAMP_OUT="outputs/amp_mechanism/amp_lead_head_sst_future_wind_oracle_noamp_2001"
if [[ -f "/home/gmm/zjj/gxy/DATA/Wind_cropped.nc" && -f "/home/gmm/zjj/gxy/DATA/SST_cropped_celsius.nc" ]]; then
  train_and_eval "future_wind_oracle_noamp" "${ORACLE_NOAMP_CONFIG}" "${ORACLE_NOAMP_OUT}"
else
  echo "SKIP future_wind_oracle_noamp missing 2001-2025 wind/SST files" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

HISTORY_WIND_CONFIG="experiments/amp_mechanism/configs/amp_lead_head_sst_history_wind_stride5_1985.yaml"
HISTORY_WIND_OUT="outputs/amp_mechanism/amp_lead_head_sst_history_wind_stride5_1985"
if [[ -f "/home/gmm/zjj/gxy/DATA/Wind85-25.nc" && -f "/home/gmm/zjj/gxy/DATA/SST85-25_celsius.nc" ]]; then
  train_and_eval "history_wind_nonoracle" "${HISTORY_WIND_CONFIG}" "${HISTORY_WIND_OUT}"
else
  echo "SKIP history_wind_nonoracle missing 1985-2025 wind/SST files" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

echo
echo "========== WIND MECHANISM SUITE FINISHED =========="
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
