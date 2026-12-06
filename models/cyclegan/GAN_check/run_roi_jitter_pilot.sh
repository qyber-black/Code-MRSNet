#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_roi_jitter_pilot.sh
#
# ROI-boundary-jitter robustness test (reviewer defence: "ROI choice is tuned").
#
# The manual lock windows (3.95:3.65, 3.35:2.85, 2.55:1.80) match the
# parameter-free level-set on the metabolite basis (build_auto_roi.py, IoU 0.755).
# This test shows the downstream 5-fold is FLAT to small boundary perturbations
# (+/-0.03 ppm, within the basis-derived family) => the boundaries are not finely
# tuned. Over-extension is already known harmful (Probe U 4.05, +12.8%); this
# probes the small-jitter regime the "you tuned it" attack targets.
#
# EXPORT-ONLY on the frozen Probe T ep020 G (same method as the taper pilot):
# G is identical across arms, only the export lock boundary moves. Reuses the
# taper pilot's t000 (manual ROI, 0.14454) as the paired control -- do not re-run
# it. Arms perturb every window edge:
#   jwide    +0.03 ppm outward : 3.98:3.62, 3.38:2.82, 2.58:1.77
#   jnarrow  -0.03 ppm inward  : 3.92:3.68, 3.32:2.88, 2.52:1.83
#   jshift   +0.03 ppm upfield : 3.98:3.68, 3.38:2.88, 2.58:1.83
#
# Pipeline per arm = export (--roi_ppm_ranges_override) + 5-fold train
# (--norm sum) + per-fold benchmark (--norm max), identical to Probe T.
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
KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)

OUT_ROOT="${REPO_ROOT}/models/cyclegan/GAN_check/roi_jitter_pilot"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
KFOLD_BASE="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"

log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

run_arm() {
  local arm="$1" ranges="$2"
  local arm_dir="${OUT_ROOT}/${arm}"
  local joblib="${arm_dir}/${arm}_off.joblib"
  mkdir -p "${arm_dir}"

  log "ARM ${arm}: ROI='${ranges}' export -> ${joblib}"
  "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
    --ckpt_dir "${EXPORT_CKPT_DIR}" --mode "${MODE}" \
    --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
    --output_joblib "${joblib}" \
    --target_spec_len "${SPEC_LEN}" --batch_size "${EXPORT_BATCH}" \
    --noise_seed "${NOISE_SEED}" --roi_noise_source "${ROI_NOISE_SOURCE}" \
    --roi_ppm_ranges_override "${ranges}" \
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

log "ROI-JITTER PILOT start (control = taper pilot t000 = 0.14454, do not re-run)"
run_arm "jwide"   "3.98:3.62, 3.38:2.82, 2.58:1.77" || echo "[jwide] failed; continuing"
run_arm "jnarrow" "3.92:3.68, 3.32:2.88, 2.52:1.83" || echo "[jnarrow] failed; continuing"
run_arm "jshift"  "3.98:3.68, 3.38:2.88, 2.58:1.83" || echo "[jshift] failed; continuing"
log "ALL ARMS DONE"
echo "KFold dirs:"
for arm in jwide jnarrow jshift; do
  f="${OUT_ROOT}/${arm}/kfold_dir.txt"
  [[ -f "${f}" ]] && echo "  ${arm}: $(cat "${f}")"
done
echo "Aggregate: ${PY_TORCH} models/cyclegan/GAN_check/analysis/aggregate_roi_taper_pilot.py --root ${OUT_ROOT} jwide jnarrow jshift"
