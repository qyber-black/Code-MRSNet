#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_latent_z_realism.sh  (2026-09-03; wmean / wvar arms merged in 2026-09-06)
# Latent-z realism family on the S2-b 1:1 mp recipe (sim 369 : real 369, 500 ep; control =
# cyc_5met_4096sobol_s2b_mp_n369_ep500_seed${SEED}): G_sim_to_exp gets an independent per-sample
# latent z (dim 16, FiLM inject) plus the latent regularisers, and optionally the whitened
# moment terms on the raw non-ROI output. Realism only (no MRSNet: 5-202..213 say non-ROI
# realism above s2b is downstream-inert). Every arm = train -> export; arms whose joblib
# exists are skipped, so re-running with a longer ARMS list only adds the new ones.
#
# Arms (flags on top of the common recipe below):
#   z16_plain            z only, cycle_exp 1                       (does D alone make G use z?)
#   z16_div_inv          + latent div 1 + inv 1                     (content decorrelation)
#   z16_div_inv_sub      + sub 1                                    (R-next full spec)
#   z16_full_nocyc       div/inv/sub 1, cycle_exp 0                 (R-next construction, 3 seeds)
#   z16_wmean1           z16_full_nocyc + lambda_latent_wmean 1     (k 100 real PCs, ema 0.05)
#   z16_wmean10          ... lambda_latent_wmean 10                 (k 100)
#   z16_wmean_full       ... lambda_latent_wmean 1, k 0 = all 331 PCs + null-space term 1
#                        = realism-line construction of record (3 seeds, C2ST 0.994 -> 0.867)
#   z16_wmean_full_wvar1 wmean_full + lambda_latent_wvar 1 (whitened per-PC second moment,
#                        (log s)^2) = FALSIFIED 3 seeds (under-disperses on the PCA tail)
# z injection is FiLM: the first launch (09-03 07:30-08:55) used constant-channel concat and
# InstanceNorm annihilated z (d_z/d_real 0.00); those two arms are kept as *_concat_seed123.
#
# Readout: realism/c2st_cue_decomp.py --part 2 (whitened C2ST by real-PC rank) +
#   realism/two_sample_panel.py --view nonroi (D&C, P&R, FD, 1-NN, C2ST, MMD^2), each arm vs the
#   same-seed control, REF_ARMS and paste; files outputs/realism/*_seed${SEED}_<date>.txt.
#   C2ST permutation null off (200 perms x logreg took >35 min/set); the accuracy is the readout.
#   (The 09-03 run_latent_z readout — subspace probe + dmu/texture panel — was retired 2026-09-06;
#   scripts in outputs/realism/scripts_untracked/, every arm has since been re-read by this panel.)
# Seeds: SEED=42 / SEED=7 replicate; controls for those seeds already exist.
# Record: experiments/2026-09-c2st-attention/runs.md (sections run_latent_z, run_wmean)
# =============================================================================
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "${REPO_ROOT}"
PY="${REPO_ROOT}/.venv/bin/python"
SIM="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BG="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/data/data-biggaba/processed_big_gaba"
OUT_ROOT="${REPO_ROOT}/outputs/cycle_gan_run"
REAL_DIR="${REPO_ROOT}/outputs/realism"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"; export MPLBACKEND=Agg
log() { echo "================ [$(date '+%F %H:%M:%S')] $* ================"; }
SEED="${SEED:-123}"; EPOCHS="${EPOCHS:-500}"; NTRAIN=369; ZDIM="${ZDIM:-16}"
ARMS="${ARMS:-z16_plain z16_div_inv z16_div_inv_sub z16_full_nocyc}"
REF_ARMS="${REF_ARMS:-z16_full_nocyc}"      # always shown in the panel readout when its joblib exists
FULL="--cyc_lambda_cycle_exp 0.0 --cyc_lambda_latent_div 1.0 --cyc_lambda_latent_inv 1.0 --cyc_lambda_latent_sub 1.0"
WMEAN_FULL="${FULL} --cyc_lambda_latent_wmean 1.0 --cyc_latent_wmean_k 0 --cyc_latent_wmean_null 1.0"

arm_flags() {
  case "$1" in
    z16_plain)            echo "--cyc_lambda_cycle_exp 1.0" ;;
    z16_div_inv)          echo "--cyc_lambda_cycle_exp 1.0 --cyc_lambda_latent_div 1.0 --cyc_lambda_latent_inv 1.0" ;;
    z16_div_inv_sub)      echo "--cyc_lambda_cycle_exp 1.0 --cyc_lambda_latent_div 1.0 --cyc_lambda_latent_inv 1.0 --cyc_lambda_latent_sub 1.0" ;;
    z16_full_nocyc)       echo "${FULL}" ;;
    z16_wmean1)           echo "${FULL} --cyc_lambda_latent_wmean 1.0" ;;
    z16_wmean10)          echo "${FULL} --cyc_lambda_latent_wmean 10.0" ;;
    z16_wmean_full)       echo "${WMEAN_FULL}" ;;
    z16_wmean_full_wvar1) echo "${WMEAN_FULL} --cyc_lambda_latent_wvar 1.0" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

arm_name() { echo "cyc_5met_4096sobol_s2b_mp_n${NTRAIN}_ep${EPOCHS}_$1_seed${SEED}"; }
jl() { local n; n="$(arm_name "$1")"; echo "${OUT_ROOT}/${n}/${n}_off.joblib"; }

run_arm() {
  local arm="$1" flags; flags="$(arm_flags "${arm}")" || return 1
  local name; name="$(arm_name "${arm}")"
  local dir="${OUT_ROOT}/${name}" joblib; joblib="$(jl "${arm}")"
  mkdir -p "${dir}"
  if [[ -f "${joblib}" ]]; then echo "[${name}] joblib exists, skip"; return 0; fi
  log "ARM ${name}: train (${flags})"
  # shellcheck disable=SC2086
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${PY}" models/cyclegan/gan_main.py \
    --entry train --mode off --sim_path "${SIM}" --sim_data clean --phantom_benchmark_path "" \
    --biggaba_root "${BG}" --biggaba_off_sources mp \
    --target_spec_len 2048 --target_train_len "${NTRAIN}" --n_epochs "${EPOCHS}" --batch_size 8 --seed "${SEED}" \
    --cyc_g_steps 2 --cyc_roi_noise_inject --cyc_keep_roi_ppm_ranges "3.95:3.65, 3.35:2.85, 2.55:1.80" \
    --cyc_exp_discriminator_view roi_mask --cyc_detach_cycle_exp \
    --cyc_lambda_adv_exp_to_sim 0.0 --save_epoch_freq 100 \
    --cyc_g_sim_to_exp_latent_dim "${ZDIM}" --cyc_g_sim_to_exp_latent_inject film ${flags} \
    --train_result "${dir}" > "${dir}/train.log" 2>&1 || { echo "[${name}] TRAIN FAILED"; return 1; }
  log "ARM ${name}: export"
  "${PY}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py --ckpt_dir "${dir}" --mode off \
    --sim_path "${SIM}" --biggaba_root "${BG}" --biggaba_off_sources mp \
    --output_joblib "${joblib}" --target_spec_len 2048 --batch_size 16 --noise_seed 0 --roi_noise_source real \
    > "${dir}/export.log" 2>&1 || { echo "[${name}] EXPORT FAILED"; return 1; }
  echo "[${name}] done"
}

log "LATENT-Z REALISM start; seed=${SEED} arms=${ARMS}"
for arm in ${ARMS}; do run_arm "${arm}" || echo "[${arm}] failed; continuing"; done

ctrl="cyc_5met_4096sobol_s2b_mp_n${NTRAIN}_ep${EPOCHS}_seed${SEED}"
log "readout: whitened C2ST by PC rank + standard panel (non-ROI view)"
mkdir -p "${REAL_DIR}"
fakes="ctrl_s2b_1to1=${OUT_ROOT}/${ctrl}/${ctrl}_off.joblib"
for arm in ${REF_ARMS} ${ARMS}; do
  [[ " ${fakes} " == *" ${arm}="* ]] && continue
  [[ -f "$(jl "${arm}")" ]] && fakes="${fakes} ${arm}=$(jl "${arm}")"
done
fakes="${fakes} paste_asis_s0=${OUT_ROOT}/paste_conj_asis_seed0_off/paste_conj_asis_seed0_off.joblib"
stamp="seed${SEED}_$(date +%Y%m%d)"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="" "${PY}" realism/c2st_cue_decomp.py --real "biggaba_mp:${BG}" --fake ${fakes} \
  --max_n 410 --seed 0 --part 2 > "${REAL_DIR}/c2st_cue_decomp_latentz_${stamp}.txt" 2>&1 || echo "cue decomp FAILED"
labels=""; paths=""
for kv in ${fakes}; do labels="${labels} ${kv%%=*}"; paths="${paths} ${kv#*=}"; done
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="" "${PY}" realism/two_sample_panel.py --real "biggaba_mp:${BG}" --fake ${paths} --label ${labels} \
  --view nonroi --max_n 410 --seed 0 --n_perm_c2st 0 --n_perm_mmd 500 \
  --json_out "${REAL_DIR}/two_sample_panel_nonroi_latentz_${stamp}.json" \
  > "${REAL_DIR}/two_sample_panel_nonroi_latentz_${stamp}.txt" 2>&1 || echo "panel FAILED"
log "ALL DONE"
