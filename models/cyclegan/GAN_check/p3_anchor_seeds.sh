#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# P3 baseline-anchored-residual: seeds 42 and 7 at the proper 50ep, full pipeline
# each (train -> sweep -> export -> MRSNet 5-fold -> benchmark). Completes the
# 3-seed verdict (seed 123 already ran as the 30ep smoke = KFold_5-145).
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY_TORCH="${REPO}/.venv/bin/python"
PY_TF="${REPO}/run-tfgpu.sh"
LOG="${REPO}/models/cyclegan/GAN_check/p3_anchor_seeds_run.log"
exec > >(tee -a "${LOG}") 2>&1
log(){ echo "================ [$(date +%H:%M:%S)] $* ================"; }

SIM_PATH="${REPO}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT="${REPO}/data/data-biggaba/processed_big_gaba"
MODE=off; SPEC_LEN=2048; TRAIN_LEN=10000; N_EPOCHS=50; BATCH_SIZE=8; BEST_EPOCH=20
ROI_ALPHA=0.5; ROI_KERNEL=33; ROI_RANGES="3.95:3.65, 3.35:2.85, 2.55:1.80"
LR_D_SIM=1e-5; G_STEPS=2; LAMBDA_CYCLE_EXP=1.0
EXPORT_BATCH=16; NOISE_SEED=0
KFOLD_K=5; KFOLD_EPOCHS=200; KFOLD_BATCHSIZE=16; KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
EPOCH_TAG="$(printf 'ep%03d' "${BEST_EPOCH}")"
PREFIX="$(echo "${MODE}" | tr '[:lower:]' '[:upper:]')"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"; export MPLBACKEND=Agg

wait_gpu(){
  while :; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    if [[ "${used}" =~ ^[0-9]+$ ]] && (( used < 6000 )); then log "GPU free (${used} MiB)"; break; fi
    echo "[wait $(date +%H:%M:%S)] GPU used=${used} MiB, sleeping 120s"; sleep 120
  done
}

run_seed(){
  local SEED="$1"
  local RUN_TAG="cyc_5met_4096sobol_nonroi_anchor_off_seed${SEED}"
  local RUN_DIR="${REPO}/outputs/cycle_gan_run/${RUN_TAG}"
  local OUT_JOBLIB="${RUN_DIR}/${RUN_TAG}_off.joblib"
  local EXPORT_CKPT_DIR="${RUN_DIR}/checkpoint_sweep/exports/${EPOCH_TAG}"
  mkdir -p "${RUN_DIR}"

  wait_gpu
  log "SEED ${SEED} TRAIN (${N_EPOCHS}ep) -> ${RUN_DIR}"
  "${PY_TORCH}" models/cyclegan/cyclegan_train_torch.py \
    --entry train --mode "${MODE}" \
    --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
    --target_spec_len "${SPEC_LEN}" --target_train_len "${TRAIN_LEN}" \
    --n_epochs "${N_EPOCHS}" --batch_size "${BATCH_SIZE}" --seed "${SEED}" \
    --cyc_weak_discriminator --lr_D_sim "${LR_D_SIM}" --cyc_g_steps "${G_STEPS}" \
    --cyc_lambda_cycle_exp "${LAMBDA_CYCLE_EXP}" --cyc_detach_cycle_exp \
    --cyc_roi_noise_inject --cyc_roi_noise_alpha "${ROI_ALPHA}" --cyc_roi_noise_kernel "${ROI_KERNEL}" \
    --cyc_keep_roi_ppm_ranges "${ROI_RANGES}" \
    --cyc_exp_discriminator_view roi_mask \
    --cyc_residual_sim_to_exp --cyc_nonroi_baseline_anchor \
    --train_result "${RUN_DIR}" || { log "SEED ${SEED} TRAIN FAILED -> skip"; return 1; }

  log "SEED ${SEED} SWEEP + EXPORT"
  "${PY_TORCH}" models/cyclegan/GAN_check/sweep_cyclegan_checkpoints.py \
    --run_dir "${RUN_DIR}" \
    --checkpoint "${EPOCH_TAG}=${RUN_DIR}/outputs/checkpoints/${PREFIX}_epoch$(printf '%03d' "${BEST_EPOCH}").pt" \
    --mode "${MODE}" --sim_path "${SIM_PATH}" || { log "SEED ${SEED} SWEEP FAILED"; return 1; }
  "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
    --ckpt_dir "${EXPORT_CKPT_DIR}" --mode "${MODE}" \
    --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
    --output_joblib "${OUT_JOBLIB}" \
    --target_spec_len "${SPEC_LEN}" --batch_size "${EXPORT_BATCH}" --noise_seed "${NOISE_SEED}" \
    --nonroi_baseline_anchor || { log "SEED ${SEED} EXPORT FAILED"; return 1; }
  [[ -f "${OUT_JOBLIB}" ]] || { log "SEED ${SEED} no joblib"; return 1; }

  wait_gpu
  log "SEED ${SEED} MRSNet ${KFOLD_K}-fold @ ${KFOLD_EPOCHS}ep"
  local sim_prefix kfold_base out_dir pre_dirs new_kfold
  sim_prefix="$(echo "${SIM_PATH#${REPO}/data/sim-spectra/}" | tr '/' '_')"
  kfold_base="${REPO}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"
  out_dir="${RUN_DIR}/mrsnet_kfold_${MODE}"; mkdir -p "${kfold_base}" "${out_dir}"
  pre_dirs="$(ls -d "${kfold_base}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "${PY_TF}" mrsnet.py train \
    --metabolites Cr GABA Gln Glu NAA --dataset "${SIM_PATH}" \
    --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" --norm "${KFOLD_NORM}" \
    --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
    --validate "${KFOLD_K}" --gan_path "${OUT_JOBLIB}" > "${out_dir}/kfold.log" 2>&1 \
    || { log "SEED ${SEED} MRSNet FAILED (see ${out_dir}/kfold.log)"; return 1; }
  new_kfold=""
  for cand in "${kfold_base}"/KFold_${KFOLD_K}-*; do
    [[ -d "${cand}" ]] || continue
    [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"
  done
  [[ -n "${new_kfold}" ]] || { log "SEED ${SEED} no new KFold dir"; return 1; }
  echo "${new_kfold}" > "${out_dir}/kfold_dir.txt"
  : > "${out_dir}/benchmark.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max >> "${out_dir}/benchmark.log" 2>&1
  done
  log "SEED ${SEED} DONE -> ${new_kfold}"
  echo "SEED ${SEED} KFOLD_DIR: ${new_kfold}"
}

for S in 42 7; do run_seed "${S}" || log "SEED ${S} aborted, continuing"; done
log "ALL SEEDS DONE"
