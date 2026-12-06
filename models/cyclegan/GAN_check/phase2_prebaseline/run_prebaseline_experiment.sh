#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# Phase-2 pre-baseline test.
#
# Same Probe T config as run_cyclegan_experiment.sh, EXCEPT the fixed non-ROI
# template m (models/cyclegan/GAN_check/phase2_prebaseline/m_template_off.npy) is pre-added to the
# SIM domain (A) at BOTH training and export. G_sim_to_exp therefore only has to
# learn the sample-dependent residual, not re-derive the 98%-fixed baseline.
# The template is zero inside the ROI, so labelled peaks are untouched.
#
# One seed (123). Reports all 5 metabolites via the per-fold benchmark.
# Usage:  ./models/cyclegan/GAN_check/phase2_prebaseline/run_prebaseline_experiment.sh all
# =============================================================================
set -euo pipefail

# --variant decoupleA replaces the former run_decoupleA_experiment.sh entry point.
usage() {
  cat <<EOF
Usage: $0 [--variant prebaseline|decoupleA] [--template PATH] [--run-tag TAG] train|sweep|export|eval|all ...
Both profiles keep the historical training, export and benchmark settings.
The selected template is supplied to both generator training and export.
EOF
}
variant=prebaseline
template_override=""
run_tag_override=""
stages=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --variant|--template|--run-tag)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] $1 requires a value" >&2; exit 2; }
      case "$1" in
        --variant) variant="$2" ;;
        --template) template_override="$2" ;;
        --run-tag) run_tag_override="$2" ;;
      esac
      shift 2 ;;
    train|sweep|export|eval|all) stages+=("$1"); shift ;;
    *) echo "[ERROR] unknown argument '$1'" >&2; usage >&2; exit 2 ;;
  esac
done
[[ ${#stages[@]} -gt 0 ]] || { usage >&2; exit 1; }
case "$variant" in
  prebaseline) default_template=m_template_off.npy; default_run_tag=cyc_5met_4096sobol_prebaseline_off_seed123 ;;
  decoupleA) default_template=m_template_decoupleA_off.npy; default_run_tag=cyc_5met_4096sobol_decoupleA_off_seed123 ;;
  *) echo "[ERROR] unknown variant '$variant'" >&2; exit 2 ;;
esac
[[ -z "$run_tag_override" || "$run_tag_override" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "[ERROR] run tag must be a single name" >&2; exit 2; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${REPO_ROOT}"

PY_TORCH="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"

SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/data/data-biggaba/processed_big_gaba"

# The one difference vs Probe T: the fixed template pre-added to SIM.
M_NPY="${template_override:-${REPO_ROOT}/models/cyclegan/GAN_check/phase2_prebaseline/${default_template}}"

RUN_TAG="${run_tag_override:-${default_run_tag}}"
RUN_DIR="${REPO_ROOT}/outputs/cycle_gan_run/${RUN_TAG}"
BEST_EPOCH=20
OUT_JOBLIB="${RUN_DIR}/${RUN_TAG}_off.joblib"

MODE=off
SPEC_LEN=2048
TRAIN_LEN=10000
N_EPOCHS=50
BATCH_SIZE=8
SEED=123
ROI_ALPHA=0.5
ROI_KERNEL=33
ROI_RANGES="3.95:3.65, 3.35:2.85, 2.55:1.80"
LR_D_SIM=1e-5
G_STEPS=2
LAMBDA_CYCLE_EXP=1.0

EXPORT_BATCH=16
NOISE_SEED=0

KFOLD_K=5
KFOLD_EPOCHS=200
KFOLD_BATCHSIZE=16
KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

EPOCH_TAG="$(printf 'ep%03d' "${BEST_EPOCH}")"
PREFIX="$(echo "${MODE}" | tr '[:lower:]' '[:upper:]')"
EXPORT_CKPT_DIR="${RUN_DIR}/checkpoint_sweep/exports/${EPOCH_TAG}"

log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

stage_train() {
  log "STAGE train (pre-baseline) -> ${RUN_DIR}"
  "${PY_TORCH}" models/cyclegan/cyclegan_train_torch.py \
    --entry train --mode "${MODE}" \
    --sim_path "${SIM_PATH}" \
    --biggaba_root "${BIGGABA_ROOT}" \
    --target_spec_len "${SPEC_LEN}" --target_train_len "${TRAIN_LEN}" \
    --n_epochs "${N_EPOCHS}" --batch_size "${BATCH_SIZE}" --seed "${SEED}" \
    --cyc_weak_discriminator --lr_D_sim "${LR_D_SIM}" --cyc_g_steps "${G_STEPS}" \
    --cyc_lambda_cycle_exp "${LAMBDA_CYCLE_EXP}" --cyc_detach_cycle_exp \
    --cyc_roi_noise_inject \
    --cyc_roi_noise_alpha "${ROI_ALPHA}" --cyc_roi_noise_kernel "${ROI_KERNEL}" \
    --cyc_keep_roi_ppm_ranges "${ROI_RANGES}" \
    --cyc_exp_discriminator_view roi_mask \
    --cyc_sim_prebaseline_npy "${M_NPY}" \
    --train_result "${RUN_DIR}"
}

stage_sweep() {
  log "STAGE sweep ${EPOCH_TAG} -> ${EXPORT_CKPT_DIR}"
  "${PY_TORCH}" models/cyclegan/GAN_check/sweep_cyclegan_checkpoints.py \
    --run_dir "${RUN_DIR}" \
    --checkpoint "${EPOCH_TAG}=${RUN_DIR}/outputs/checkpoints/${PREFIX}_epoch$(printf '%03d' "${BEST_EPOCH}").pt" \
    --mode "${MODE}" --sim_path "${SIM_PATH}"
}

stage_export() {
  log "STAGE export -> ${OUT_JOBLIB}"
  "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
    --ckpt_dir "${EXPORT_CKPT_DIR}" \
    --mode "${MODE}" \
    --sim_path "${SIM_PATH}" \
    --biggaba_root "${BIGGABA_ROOT}" \
    --output_joblib "${OUT_JOBLIB}" \
    --sim_prebaseline_npy "${M_NPY}" \
    --target_spec_len "${SPEC_LEN}" --batch_size "${EXPORT_BATCH}" --noise_seed "${NOISE_SEED}"
}

stage_eval() {
  [[ -f "${OUT_JOBLIB}" ]] || { echo "[ERROR] missing ${OUT_JOBLIB}; run export first" >&2; exit 1; }
  log "STAGE eval (MRSNet ${KFOLD_K}-fold + benchmark)"
  local sim_prefix kfold_base out_dir pre_dirs new_kfold
  sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
  kfold_base="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"
  out_dir="${RUN_DIR}/mrsnet_kfold_${MODE}"
  mkdir -p "${kfold_base}" "${out_dir}"
  pre_dirs="$(ls -d "${kfold_base}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"

  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "${PY_TF}" mrsnet.py train \
      --metabolites "${METABOLITES[@]}" --dataset "${SIM_PATH}" \
      --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" --norm "${KFOLD_NORM}" \
      --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
      --validate "${KFOLD_K}" --gan_path "${OUT_JOBLIB}" \
      > "${out_dir}/kfold.log" 2>&1

  new_kfold=""
  for cand in "${kfold_base}"/KFold_${KFOLD_K}-*; do
    [[ -d "${cand}" ]] || continue
    [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"
  done
  [[ -n "${new_kfold}" ]] || { echo "[ERROR] no new KFold dir produced" >&2; exit 1; }
  echo "${new_kfold}" > "${out_dir}/kfold_dir.txt"
  : > "${out_dir}/benchmark.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max \
      >> "${out_dir}/benchmark.log" 2>&1
  done
  log "eval done -> ${new_kfold} (see ${out_dir}/benchmark.log)"
}

for stage in "${stages[@]}"; do
  case "${stage}" in
    train)   stage_train ;;
    sweep)   stage_sweep ;;
    export)  stage_export ;;
    eval)    stage_eval ;;
    all)     stage_train; stage_sweep; stage_export; stage_eval ;;
    *) echo "[ERROR] unknown stage '${stage}'" >&2; exit 1 ;;
  esac
done
log "ALL REQUESTED STAGES DONE"
