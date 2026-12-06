#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_press_donor_ablation.sh  (2026-08-27)
#
# Does the PRESS admixture in the BigGABA "OFF" pool matter downstream?
# build_biggaba(mode='off') has always mixed 420 MEGA-PRESS OFF with 216 PRESS
# EDIT_OFF (realism record stage 2f). Cleanest isolation = per-sample paste
# (no generator): the only thing that changes between arms is the donor pool.
#
#   pool   --biggaba_off_sources
#   mixed  mp+press   (historical default; re-run here for a same-batch control)
#   mp     mp         (MEGA-PRESS OFF only)
#   press  press      (PRESS only; direction check)
#
# 3 noise seeds x 3 pools, seed-outer / pool-inner so the three pools share a
# batch at every seed. Everything else = per-sample paste aug1p0 recipe
# (cyc_5met_4096sobol_persample_aug1p0_off). Pre-registered readout: GABA
# primary, 4-met secondary, 3v3 same-batch t-test (record: stage 2f).
# =============================================================================
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
PY_TORCH="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"
SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/data/data-biggaba/processed_big_gaba"
EXPORT_CKPT_DIR="${REPO_ROOT}/outputs/cycle_gan_run/cyc_5met_4096sobol_roi_noise_inject_off_seed123/checkpoint_sweep/exports/ep020"
MODE=off; SPEC_LEN=2048; EXPORT_BATCH=16
KFOLD_K=5; KFOLD_EPOCHS=200; KFOLD_BATCHSIZE=16; KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)
OUT_ROOT="${REPO_ROOT}/outputs/cycle_gan_run"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"; export MPLBACKEND="${MPLBACKEND:-Agg}"
sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
KFOLD_BASE="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"
log() { echo "================ [$(date '+%F %H:%M:%S')] $* ================"; }
declare -A POOL_SRC=( [mixed]="mp+press" [mp]="mp" [press]="press" )
SEEDS="${SEEDS:-0 1 2}"; POOLS="${POOLS:-mixed mp press}"

run_arm() {
  local pool="$1" seed="$2"; local src="${POOL_SRC[$pool]}"
  local arm="paste_press_${pool}_seed${seed}_off"; local arm_dir="${OUT_ROOT}/${arm}"
  local joblib="${arm_dir}/${arm}.joblib"; local kdir="${arm_dir}/mrsnet_kfold_off"
  if [[ -f "${kdir}/kfold_dir.txt" ]]; then echo "[${arm}] already done, skip"; return 0; fi
  mkdir -p "${kdir}"
  log "ARM ${arm}: export (paste aug1p0, pool=${src}, noise_seed=${seed})"
  "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
    --ckpt_dir "${EXPORT_CKPT_DIR}" --mode "${MODE}" \
    --sim_path "${SIM_PATH}" --biggaba_root "${BIGGABA_ROOT}" \
    --output_joblib "${joblib}" --target_spec_len "${SPEC_LEN}" --batch_size "${EXPORT_BATCH}" \
    --noise_seed "${seed}" --no_generator \
    --nonroi_baseline real_sample --nonroi_baseline_augment_strength 1.0 --roi_noise_source real \
    --biggaba_off_sources "${src}" \
    > "${arm_dir}/export.log" 2>&1
  local pre_dirs; pre_dirs="$(ls -d "${KFOLD_BASE}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"
  log "ARM ${arm}: MRSNet ${KFOLD_K}-fold train"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "${PY_TF}" mrsnet.py train \
      --metabolites "${METABOLITES[@]}" --dataset "${SIM_PATH}" \
      --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" --norm "${KFOLD_NORM}" \
      --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
      --validate "${KFOLD_K}" --gan_path "${joblib}" > "${kdir}/kfold.log" 2>&1
  local new_kfold=""
  for cand in "${KFOLD_BASE}"/KFold_${KFOLD_K}-*; do
    [[ -d "${cand}" ]] || continue
    [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"
  done
  [[ -n "${new_kfold}" ]] || { echo "[${arm}] ERROR: no new KFold dir; see ${kdir}/kfold.log" >&2; return 1; }
  log "ARM ${arm}: per-fold benchmark (--norm max) -> ${new_kfold}"
  : > "${kdir}/benchmark.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max \
      >> "${kdir}/benchmark.log" 2>&1 || echo "[${arm}] fold-${fold} benchmark FAILED"
  done
  echo "${new_kfold}" > "${kdir}/kfold_dir.txt"   # written last = completion marker
  echo "[${arm}] done -> ${new_kfold}"
}

log "PRESS DONOR ABLATION start; seeds=${SEEDS} pools=${POOLS}"
for seed in ${SEEDS}; do for pool in ${POOLS}; do run_arm "${pool}" "${seed}" || echo "[${pool} seed${seed}] failed; continuing"; done; done
log "ALL DONE"
for seed in ${SEEDS}; do for pool in ${POOLS}; do f="${OUT_ROOT}/paste_press_${pool}_seed${seed}_off/mrsnet_kfold_off/kfold_dir.txt"; [[ -f "$f" ]] && echo "  ${pool} seed${seed}: $(cat "$f")"; done; done
