#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p outputs/amp_mechanism/logs
LOG_DIR="outputs/amp_mechanism/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"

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
    python scripts/train.py \
      --config "${config}" \
      "${resume_args[@]}"

  if [[ -f "${outdir}/best.pt" ]]; then
    run_eval_suite "${tag}" "${config}" "${outdir}/best.pt" "${outdir}"
  else
    echo "SKIP ${tag}_eval missing ${outdir}/best.pt" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  fi
}

if [[ ! -f "/home/gmm/zjj/gxy/DATA/Wind_cropped.nc" || ! -f "/home/gmm/zjj/gxy/DATA/SST_cropped_celsius.nc" ]]; then
  echo "Missing 2001-2025 SST/Wind files; please check data paths in configs." | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  exit 1
fi

train_and_eval \
  "step2_full" \
  "experiments/amp_mechanism/configs/amp_step2_future_wind_full_noamp_2001.yaml" \
  "outputs/amp_mechanism/amp_step2_future_wind_full_noamp_2001"

train_and_eval \
  "step2_day1_5" \
  "experiments/amp_mechanism/configs/amp_step2_future_wind_day1_5_noamp_2001.yaml" \
  "outputs/amp_mechanism/amp_step2_future_wind_day1_5_noamp_2001"

train_and_eval \
  "step2_day1_3" \
  "experiments/amp_mechanism/configs/archive_future_wind_masking/amp_step2_future_wind_day1_3_noamp_2001.yaml" \
  "outputs/amp_mechanism/amp_step2_future_wind_day1_3_noamp_2001"

train_and_eval \
  "step2_day5_7" \
  "experiments/amp_mechanism/configs/archive_future_wind_masking/amp_step2_future_wind_day5_7_noamp_2001.yaml" \
  "outputs/amp_mechanism/amp_step2_future_wind_day5_7_noamp_2001"

train_and_eval \
  "step2_day4_5" \
  "experiments/amp_mechanism/configs/archive_future_wind_masking/amp_step2_future_wind_day4_5_noamp_2001.yaml" \
  "outputs/amp_mechanism/amp_step2_future_wind_day4_5_noamp_2001"

echo
echo "========== STEP2 FUTURE WIND MASKING FINISHED =========="
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
