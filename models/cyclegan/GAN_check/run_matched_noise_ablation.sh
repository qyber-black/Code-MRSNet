#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_matched_noise_ablation.sh
#
# Matched-Gaussian ablation for the CycleGAN ROI noise injection.
# Tests the open causal link: is it the *realness* of the injected BigGABA
# texture that drives the downstream gain, or only its (second-order) structure?
#
# Three arms, identical pipeline; only the ROI-injected texture differs
# (dose-matched per row, so injected energy is never a confound):
#   real        0.5*highpass(real BigGABA)        -- the Probe T mechanism
#   gauss_psd   phase-randomized surrogate         -- PSD/autocorr matched, Gaussianized
#   gauss_white white Gaussian                      -- only dose matched
#
# Decision: gauss_psd ~ real  => spectral STRUCTURE suffices, 'real info' not operative.
#           real     < gauss_psd => real higher-order lineshape info IS operative.
#
# Pipeline per arm = stage_export + stage_eval of run_cyclegan_experiment.sh,
# replicated exactly (train --norm sum, benchmark --norm max).
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

PY_TORCH="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"

SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/data/data-biggaba/processed_big_gaba"
EXPORT_CKPT_DIR="${REPO_ROOT}/outputs/runs2/cyc_5met_4096sobol_roi_noise_inject_off_seed123_v1/checkpoint_sweep_10_20_30_40_50/exports/ep020"

MODE=off
SPEC_LEN=2048
EXPORT_BATCH=16
NOISE_SEED=0

KFOLD_K=5
KFOLD_EPOCHS=200
KFOLD_BATCHSIZE=16
KFOLD_NORM=sum                       # training norm (benchmark uses max), as in Probe T
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)

ARMS="${ARMS:-real gauss_psd gauss_white}"
OUT_ROOT="${REPO_ROOT}/models/cyclegan/GAN_check/matched_noise_ablation"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
KFOLD_BASE="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"

log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

run_arm() {
  local arm="$1"
  local arm_dir="${OUT_ROOT}/${arm}"
  local joblib="${arm_dir}/${arm}_off.joblib"
  mkdir -p "${arm_dir}"

  log "ARM ${arm}: export -> ${joblib}"
  "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
    --ckpt_dir "${EXPORT_CKPT_DIR}" --mode "${MODE}" \
    --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
    --output_joblib "${joblib}" \
    --target_spec_len "${SPEC_LEN}" --batch_size "${EXPORT_BATCH}" \
    --noise_seed "${NOISE_SEED}" --roi_noise_source "${arm}" \
    > "${arm_dir}/export.log" 2>&1
  echo "[${arm}] export done"

  mkdir -p "${KFOLD_BASE}"
  local pre_dirs
  pre_dirs="$(ls -d "${KFOLD_BASE}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"

  log "ARM ${arm}: MRSNet ${KFOLD_K}-fold train"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "${PY_TF}" mrsnet.py train \
      --metabolites "${METABOLITES[@]}" --dataset "${SIM_PATH}" \
      --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" --norm "${KFOLD_NORM}" \
      --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
      --validate "${KFOLD_K}" --gan_path "${joblib}" \
      > "${arm_dir}/kfold.log" 2>&1

  local new_kfold=""
  for cand in "${KFOLD_BASE}"/KFold_${KFOLD_K}-*; do
    [[ -d "${cand}" ]] || continue
    [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"
  done
  if [[ -z "${new_kfold}" ]]; then
    echo "[${arm}] ERROR: no new KFold dir produced; see ${arm_dir}/kfold.log" >&2
    return 1
  fi
  echo "${new_kfold}" > "${arm_dir}/kfold_dir.txt"
  echo "[${arm}] KFold dir = ${new_kfold}"

  log "ARM ${arm}: per-fold benchmark (--norm max)"
  : > "${arm_dir}/benchmark.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max \
      >> "${arm_dir}/benchmark.log" 2>&1 \
      || echo "[${arm}] fold-${fold} benchmark FAILED"
  done
  echo "[${arm}] done -> ${new_kfold}"
}

log "MATCHED-NOISE ABLATION start; arms = ${ARMS}"
for arm in ${ARMS}; do
  run_arm "${arm}" || echo "[${arm}] arm failed; continuing"
done
log "ALL ARMS DONE"
echo "KFold dirs:"
for arm in ${ARMS}; do
  f="${OUT_ROOT}/${arm}/kfold_dir.txt"
  [[ -f "${f}" ]] && echo "  ${arm}: $(cat "${f}")"
done
