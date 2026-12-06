#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Direction A (GABA-primary): per-sample real baseline WITH richer baseline
# augmentation. Non-ROI = sim + (b' - mean(sim)) where b' = b1 + s*(b1-b2),
# s ~ U(-STRENGTH, +STRENGTH), b1/b2 fresh random real baselines per spectrum.
# Expands non-ROI baseline coverage beyond the discrete real set to push
# baseline invariance (GABA is augmentation-driven). No generator, no retrain.
# STRENGTH env selects the augmentation strength (0 = plain per-sample).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${REPO_ROOT}"
PY_TORCH="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"

STRENGTH="${STRENGTH:-0.5}"
NOISE_SEED="${NOISE_SEED:-0}"
_seedsuf=""; [[ "${NOISE_SEED}" != "0" ]] && _seedsuf="_seed${NOISE_SEED}"
TAG="persample_aug${STRENGTH//./p}${_seedsuf}"
SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/data/data-biggaba/processed_big_gaba"
CKPT_DIR="${REPO_ROOT}/outputs/cycle_gan_run/cyc_5met_4096sobol_roi_noise_inject_off_seed123/checkpoint_sweep/exports/ep020"
RUN_DIR="${REPO_ROOT}/outputs/cycle_gan_run/cyc_5met_4096sobol_${TAG}_off"
OUT_JOBLIB="${RUN_DIR}/${TAG}_off.joblib"
mkdir -p "${RUN_DIR}"

KFOLD_K=5; KFOLD_EPOCHS=200; KFOLD_BATCHSIZE=16; KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"; export MPLBACKEND="${MPLBACKEND:-Agg}"
log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

log "STAGE export (per-sample AUGMENTED strength=${STRENGTH}) -> ${OUT_JOBLIB}"
"${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
  --ckpt_dir "${CKPT_DIR}" --mode off \
  --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
  --no_generator --nonroi_baseline real_sample \
  --nonroi_baseline_augment_strength "${STRENGTH}" \
  --output_joblib "${OUT_JOBLIB}" \
  --target_spec_len 2048 --batch_size 16 --noise_seed "${NOISE_SEED}"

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
log "DONE strength=${STRENGTH} -> ${new_kfold}"
echo "PERSAMPLE_AUG_DONE strength=${STRENGTH}"
