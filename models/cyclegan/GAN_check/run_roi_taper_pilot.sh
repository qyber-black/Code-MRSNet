#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_roi_taper_pilot.sh
#
# Cosine-taper ROI boundary pilot for the CycleGAN ROI noise injection.
#
# Question: the hard ROI edge at 3.95 ppm clips the upper tail of the Cr CH2
# peak (~3.92). Hard-widening the window to 4.05 (Probe U) recovered the tail
# but STERILISED G's per-sample non-ROI baseline and poisoned Cr (+12.8%, 5-11).
# A raised-cosine taper softens the ROI/non-ROI boundary instead of stepping,
# so fake = (sim + a*noise)*w + G(sim)*(1-w) blends the two across the edge.
# This recovers a little clipped Cr tail WITHOUT the hard-lock brittleness.
#
# This is an EXPORT-ONLY ablation on the frozen Probe T ep020 checkpoint, so
# unlike Probe U it carries NO global-retraining confound: G is identical
# across arms and only the export-time mask edge changes.
#
# Arms (roi_noise_source = real for all; only --roi_taper_ppm differs):
#   t000  taper 0.00 ppm  -- hard mask, bit-identical to Probe T (paired control)
#   t002  taper 0.02 ppm  -- the summary.md-suggested ~0.02 ppm transition
#   t004  taper 0.04 ppm  -- wider transition, to read the gradient
#
# Pipeline per arm = export + 5-fold train (--norm sum) + per-fold benchmark
# (--norm max), identical to Probe T / run_matched_noise_ablation.sh.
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
ROI_NOISE_SOURCE=real

KFOLD_K=5
KFOLD_EPOCHS=200
KFOLD_BATCHSIZE=16
KFOLD_NORM=sum                       # training norm (benchmark uses max), as in Probe T
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)

# arm_label:taper_ppm pairs
ARMS="${ARMS:-t000:0.0 t002:0.02 t004:0.04}"
OUT_ROOT="${REPO_ROOT}/models/cyclegan/GAN_check/roi_taper_pilot"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
KFOLD_BASE="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"

log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

run_arm() {
  local arm="$1" taper="$2"
  local arm_dir="${OUT_ROOT}/${arm}"
  local joblib="${arm_dir}/${arm}_off.joblib"
  mkdir -p "${arm_dir}"

  log "ARM ${arm} (taper=${taper} ppm): export -> ${joblib}"
  "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
    --ckpt_dir "${EXPORT_CKPT_DIR}" --mode "${MODE}" \
    --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
    --output_joblib "${joblib}" \
    --target_spec_len "${SPEC_LEN}" --batch_size "${EXPORT_BATCH}" \
    --noise_seed "${NOISE_SEED}" --roi_noise_source "${ROI_NOISE_SOURCE}" \
    --roi_taper_ppm "${taper}" \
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

log "ROI-TAPER PILOT start; arms = ${ARMS}"
for pair in ${ARMS}; do
  arm="${pair%%:*}"; taper="${pair##*:}"
  run_arm "${arm}" "${taper}" || echo "[${arm}] arm failed; continuing"
done
log "ALL ARMS DONE"
echo "KFold dirs:"
for pair in ${ARMS}; do
  arm="${pair%%:*}"
  f="${OUT_ROOT}/${arm}/kfold_dir.txt"
  [[ -f "${f}" ]] && echo "  ${arm}: $(cat "${f}")"
done
echo "Aggregate with: ${PY_TORCH} models/cyclegan/GAN_check/analysis/aggregate_roi_taper_pilot.py"
