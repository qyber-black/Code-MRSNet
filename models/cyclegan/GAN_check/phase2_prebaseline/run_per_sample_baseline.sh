#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Per-sample non-ROI baseline test (user idea): instead of the fixed mean template
# m = mean(real)-mean(sim), use a PER-SAMPLE m_i = b_i - mean(sim) with b_i a fresh
# random BigGABA row per spectrum. Non-ROI is pasted from each real sample's own
# baseline (full variability); ROI keeps sim + texture injection. No generator, no
# retrain (export-side construction on the Probe T ROI config), then 5-fold MRSNet.
# Directly comparable to the mean-based direct-construction (real_mean).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${REPO_ROOT}"
PY_TORCH="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"

SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/data/data-biggaba/processed_big_gaba"
CKPT_DIR="${REPO_ROOT}/outputs/cycle_gan_run/cyc_5met_4096sobol_roi_noise_inject_off_seed123/checkpoint_sweep/exports/ep020"

RUN_DIR="${REPO_ROOT}/outputs/cycle_gan_run/cyc_5met_4096sobol_per_sample_baseline_off"
OUT_JOBLIB="${RUN_DIR}/per_sample_baseline_off.joblib"
mkdir -p "${RUN_DIR}"

KFOLD_K=5; KFOLD_EPOCHS=200; KFOLD_BATCHSIZE=16; KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"; export MPLBACKEND="${MPLBACKEND:-Agg}"
log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

log "STAGE export (per-sample baseline) -> ${OUT_JOBLIB}"
"${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
  --ckpt_dir "${CKPT_DIR}" --mode off \
  --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
  --no_generator --nonroi_baseline real_sample \
  --output_joblib "${OUT_JOBLIB}" \
  --target_spec_len 2048 --batch_size 16 --noise_seed 0

log "STAGE eval (MRSNet 5-fold + benchmark)"
sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
KFOLD_BASE="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"
OUT_DIR="${RUN_DIR}/mrsnet_kfold_off"; mkdir -p "${KFOLD_BASE}" "${OUT_DIR}"
pre_dirs="$(ls -d "${KFOLD_BASE}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "${PY_TF}" mrsnet.py train \
    --metabolites "${METABOLITES[@]}" --dataset "${SIM_PATH}" \
    --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" --norm "${KFOLD_NORM}" \
    --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
    --validate "${KFOLD_K}" --gan_path "${OUT_JOBLIB}" \
    > "${OUT_DIR}/kfold.log" 2>&1

new_kfold=""
for cand in "${KFOLD_BASE}"/KFold_${KFOLD_K}-*; do
  [[ -d "${cand}" ]] || continue
  [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"
done
[[ -n "${new_kfold}" ]] || { echo "[ERROR] no new KFold dir" >&2; exit 1; }
echo "${new_kfold}" > "${OUT_DIR}/kfold_dir.txt"
: > "${OUT_DIR}/benchmark.log"
for fold in $(seq 0 $((KFOLD_K - 1))); do
  "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max \
    >> "${OUT_DIR}/benchmark.log" 2>&1
done
log "DONE -> ${new_kfold}"
