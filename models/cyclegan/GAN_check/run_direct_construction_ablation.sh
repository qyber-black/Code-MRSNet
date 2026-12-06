#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_direct_construction_ablation.sh
#
# "Why use CycleGAN?" test. Replace the CycleGAN generator ENTIRELY with a
# hand-built deterministic construction and run the same Probe-T 5-fold:
#
#   fake = sim
#        + (mean(real BigGABA) - mean(sim)) * (1-mask_ROI)   [computed baseline, NO G]
#        + 0.5 * highpass(real BigGABA)     *    mask_ROI     [ROI texture]
#
# Arms:
#   direct_full   non-ROI baseline = full mean(real)-mean(sim)  (RMS ~0.125)
#   direct_gmatch non-ROI baseline rescaled to G's template RMS  (0.09925)
#
# If either ~ Probe T (0.143-0.151), the CycleGAN is not load-bearing for the
# downstream gain. Known control: no-G ROI-only WITHOUT baseline = 0.188 (5-54).
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

PY_TORCH="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"

SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/data/data-biggaba/processed_big_gaba"
# ckpt only used to read the ROI-injection config (alpha/kernel/ppm); G is NOT run (--no_generator).
EXPORT_CKPT_DIR="${REPO_ROOT}/outputs/runs2/cyc_5met_4096sobol_roi_noise_inject_off_seed123_v1/checkpoint_sweep_10_20_30_40_50/exports/ep020"

MODE=off; SPEC_LEN=2048; EXPORT_BATCH=16; NOISE_SEED=0
KFOLD_K=5; KFOLD_EPOCHS=200; KFOLD_BATCHSIZE=16; KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)
OUT_ROOT="${REPO_ROOT}/models/cyclegan/GAN_check/direct_construction_ablation"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"; export MPLBACKEND="${MPLBACKEND:-Agg}"
sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
KFOLD_BASE="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"
log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

# arm -> baseline rms (0 = full mean gap)
declare -A ARM_RMS=( [direct_full]=0.0 [direct_gmatch]=0.09925 )
ARMS="${ARMS:-direct_full direct_gmatch}"

run_arm() {
  local arm="$1"; local rms="${ARM_RMS[$arm]}"
  local arm_dir="${OUT_ROOT}/${arm}"; local joblib="${arm_dir}/${arm}_off.joblib"
  mkdir -p "${arm_dir}"

  log "ARM ${arm}: export (no-G, baseline rms=${rms}) -> ${joblib}"
  "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
    --ckpt_dir "${EXPORT_CKPT_DIR}" --mode "${MODE}" \
    --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
    --output_joblib "${joblib}" --target_spec_len "${SPEC_LEN}" --batch_size "${EXPORT_BATCH}" \
    --noise_seed "${NOISE_SEED}" --no_generator \
    --nonroi_baseline real_mean --nonroi_baseline_rms "${rms}" --roi_noise_source real \
    > "${arm_dir}/export.log" 2>&1
  echo "[${arm}] export done"

  mkdir -p "${KFOLD_BASE}"
  local pre_dirs; pre_dirs="$(ls -d "${KFOLD_BASE}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"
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
  [[ -n "${new_kfold}" ]] || { echo "[${arm}] ERROR: no new KFold dir; see ${arm_dir}/kfold.log" >&2; return 1; }
  echo "${new_kfold}" > "${arm_dir}/kfold_dir.txt"
  echo "[${arm}] KFold dir = ${new_kfold}"
  log "ARM ${arm}: per-fold benchmark (--norm max)"
  : > "${arm_dir}/benchmark.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max \
      >> "${arm_dir}/benchmark.log" 2>&1 || echo "[${arm}] fold-${fold} benchmark FAILED"
  done
  echo "[${arm}] done -> ${new_kfold}"
}

log "DIRECT-CONSTRUCTION ABLATION start; arms = ${ARMS}"
for arm in ${ARMS}; do run_arm "${arm}" || echo "[${arm}] failed; continuing"; done
log "ALL ARMS DONE"
for arm in ${ARMS}; do f="${OUT_ROOT}/${arm}/kfold_dir.txt"; [[ -f "$f" ]] && echo "  ${arm}: $(cat "$f")"; done
