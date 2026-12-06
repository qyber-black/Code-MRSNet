#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_1to1_domain_downstream.sh  (2026-08-30)
# CycleGAN S2-b recipe trained 1:1 (sim 369 : real 369, 332:332 effective), 500 ep,
# two real-domain arms x 3 seeds, seed-outer / arm-inner (same batch per seed):
#   mp     --biggaba_off_sources mp        (MEGA-PRESS OFF only, 410 dedup -> 369 train)
#   mixed  --biggaba_off_sources mp+press  (historical 636 -> 563 train, subsampled to 369)
# Then export (full 10000 sim through G, ROI texture from the same pool) + MRSNet 5-fold +
# per-fold benchmark. Skips training if the arm's joblib exists (reuses the 08-30 mp seed123 run).
# Record: experiments/2026-08-data-balance/runs.md (run_1to1_domain_downstream)
# =============================================================================
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "${REPO_ROOT}"
PY_TORCH="${REPO_ROOT}/.venv/bin/python"; PY_TF="${REPO_ROOT}/run-tfgpu.sh"
SIM="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BG="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/data/data-biggaba/processed_big_gaba"
KFOLD_K=5; KFOLD_EPOCHS=200; KFOLD_BATCHSIZE=16; KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA); OUT_ROOT="${REPO_ROOT}/outputs/cycle_gan_run"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"; export MPLBACKEND=Agg
sim_prefix="$(echo "${SIM#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
KFOLD_BASE="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"
log() { echo "================ [$(date '+%F %H:%M:%S')] $* ================"; }
declare -A SRC=( [mp]="mp" [mixed]="mp+press" )
SEEDS="${SEEDS:-123 42 7}"; ARMS="${ARMS:-mp mixed}"; EPOCHS=500; NTRAIN=369

run_arm() {
  local arm="$1" seed="$2" src="${SRC[$arm]}"
  local name="cyc_5met_4096sobol_s2b_${arm}_n${NTRAIN}_ep${EPOCHS}_seed${seed}"
  local dir="${OUT_ROOT}/${name}" joblib="${OUT_ROOT}/${name}/${name}_off.joblib" kdir="${OUT_ROOT}/${name}/mrsnet_kfold_off"
  mkdir -p "${dir}" "${kdir}"
  if [[ -f "${kdir}/kfold_dir.txt" ]]; then echo "[${name}] already done, skip"; return 0; fi
  if [[ ! -f "${joblib}" ]]; then
    log "ARM ${name}: CycleGAN train (${src}, 1:1, ${EPOCHS} ep)"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${PY_TORCH}" models/cyclegan/gan_main.py \
      --entry train --mode off --sim_path "${SIM}" --sim_data clean --phantom_benchmark_path "" \
      --biggaba_root "${BG}" --biggaba_off_sources "${src}" \
      --target_spec_len 2048 --target_train_len "${NTRAIN}" --n_epochs "${EPOCHS}" --batch_size 8 --seed "${seed}" \
      --cyc_g_steps 2 --cyc_roi_noise_inject --cyc_keep_roi_ppm_ranges "3.95:3.65, 3.35:2.85, 2.55:1.80" \
      --cyc_exp_discriminator_view roi_mask --cyc_detach_cycle_exp --cyc_lambda_cycle_exp 1.0 \
      --cyc_lambda_adv_exp_to_sim 0.0 --save_epoch_freq 100 \
      --train_result "${dir}" > "${dir}/train.log" 2>&1 || { echo "[${name}] TRAIN FAILED"; return 1; }
    log "ARM ${name}: export"
    "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py --ckpt_dir "${dir}" --mode off \
      --sim_path "${SIM}" --biggaba_root "${BG}" --biggaba_off_sources "${src}" \
      --output_joblib "${joblib}" --target_spec_len 2048 --batch_size 16 --noise_seed 0 --roi_noise_source real \
      > "${dir}/export.log" 2>&1 || { echo "[${name}] EXPORT FAILED"; return 1; }
  fi
  local pre_dirs; pre_dirs="$(ls -d "${KFOLD_BASE}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"
  log "ARM ${name}: MRSNet ${KFOLD_K}-fold train"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "${PY_TF}" mrsnet.py train \
      --metabolites "${METABOLITES[@]}" --dataset "${SIM}" --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" \
      --norm "${KFOLD_NORM}" --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
      --validate "${KFOLD_K}" --gan_path "${joblib}" > "${kdir}/kfold.log" 2>&1
  local new_kfold=""
  for cand in "${KFOLD_BASE}"/KFold_${KFOLD_K}-*; do [[ -d "${cand}" ]] || continue; [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"; done
  [[ -n "${new_kfold}" ]] || { echo "[${name}] ERROR: no new KFold dir"; return 1; }
  log "ARM ${name}: benchmark -> ${new_kfold}"
  : > "${kdir}/benchmark.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max >> "${kdir}/benchmark.log" 2>&1 || echo "[${name}] fold-${fold} benchmark FAILED"
  done
  echo "${new_kfold}" > "${kdir}/kfold_dir.txt"
  echo "[${name}] done -> ${new_kfold}"
}
log "1:1 DOMAIN DOWNSTREAM start; seeds=${SEEDS} arms=${ARMS}"
for seed in ${SEEDS}; do for arm in ${ARMS}; do run_arm "${arm}" "${seed}" || echo "[${arm} seed${seed}] failed; continuing"; done; done
log "ALL DONE"
