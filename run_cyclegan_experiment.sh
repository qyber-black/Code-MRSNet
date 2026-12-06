#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_cyclegan_experiment.sh
#
# Unified, end-to-end command for the CycleGAN sim-to-real route.
# Reproduces the project-best result (Probe T, KFold_5-9 = 0.14330, 4-met max):
# structural ROI noise injection + weak discriminator + ROI-masked D.
#
# Pipeline (each stage is selectable):
#   train    Train the 1D CycleGAN (G_sim_to_exp) with ROI noise injection.
#   sweep    Materialise the best-epoch generator weights (ep020) for export.
#   export   Generate the fake "real" spectra joblib for MRSNet --gan_path.
#   eval     Train MRSNet 5-fold on the joblib and benchmark on phantoms.
#   figures  Regenerate the analysis/paper figures under models/cyclegan/GAN_check/figures/.
#   all      train -> sweep -> export -> eval (figures excluded; run separately).
#
# Usage:
#   ./run_cyclegan_experiment.sh all
#   ./run_cyclegan_experiment.sh train
#   ./run_cyclegan_experiment.sh export eval
#   ./run_cyclegan_experiment.sh figures
#
# All knobs live in the CONFIG block below; edit there, not in the commands.
# =============================================================================
set -euo pipefail

# ----------------------------------------------------------------------------
# CONFIG  (edit these; everything downstream is derived)
# ----------------------------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

# Python interpreters: PyTorch venv for GAN stages, TF wrapper for MRSNet.
PY_TORCH="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"

# Domains.
SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT="${BIGGABA_ROOT:-$(dirname "${REPO_ROOT}")/data-biggaba/processed_big_gaba}"

# Run identity / outputs. RUN_TAG overridable so alternate configs (e.g. the
# auto-ROI confirmation run) train into a fresh dir without clobbering Probe T.
RUN_TAG="${RUN_TAG:-cyc_5met_4096sobol_roi_noise_inject_off_seed123}"
RUN_DIR="${REPO_ROOT}/outputs/cycle_gan_run/${RUN_TAG}"
BEST_EPOCH=20                                   # Probe T best epoch
OUT_JOBLIB="${RUN_DIR}/${RUN_TAG}_off.joblib"   # fed to MRSNet --gan_path

# CycleGAN training hyperparameters (Probe T).
MODE=off
SPEC_LEN=2048
TRAIN_LEN=10000
N_EPOCHS=50
BATCH_SIZE=8
SEED="${SEED:-123}"
ROI_ALPHA=0.5
ROI_KERNEL=33
ROI_RANGES="3.95:3.65, 3.35:2.85, 2.55:1.80"
# KEEP_ROI_AUTO=1 replaces the manual ROI_RANGES with the parameter-free
# peak+/-k*FWHM footprint auto-derived from the basis (build_auto_roi); used for
# the reviewer-defence confirmation retrain. Default 0 = manual (Probe T).
KEEP_ROI_AUTO="${KEEP_ROI_AUTO:-0}"
KEEP_ROI_AUTO_K="${KEEP_ROI_AUTO_K:-1.0}"
LR_D_SIM="${LR_D_SIM:-1e-5}"
G_STEPS="${G_STEPS:-2}"
LAMBDA_CYCLE_EXP=1.0
# Discriminator-strength axis. Probe T = WEAK_D=1 (shrunk width, low lr_D, fake pool).
# WEAK_D=0 is the "naive strong D" of KFold_5-69 (d_base 64, lr_D=lr_G, pool 0);
# D_SPECTRAL_NORM=1 (+ D_NO_NORM=1) is the never-tested Lipschitz-regularised
# "stable strong D" (canonical SN-GAN discriminator).
G_STEPS_START="${G_STEPS_START:--1}"          # >=1 enables the G-first curriculum
G_STEPS_WARMUP="${G_STEPS_WARMUP:-0}"         # leading epochs that use G_STEPS_START
WEAK_D="${WEAK_D:-1}"
D_SPECTRAL_NORM="${D_SPECTRAL_NORM:-0}"
D_NO_NORM="${D_NO_NORM:-0}"
# LAMBDA_ADV scales the sim->exp adversarial term (0.0 = forward adversarial off).
# LAMBDA_ADV_EXP_TO_SIM scales the reverse exp->sim term (<0 inherits LAMBDA_ADV).
# Both 1.0 = Probe T; both 0.0 = adversarial-OFF; mixed = forward/reverse isolation.
LAMBDA_ADV="${LAMBDA_ADV:-1.0}"
LAMBDA_ADV_EXP_TO_SIM="${LAMBDA_ADV_EXP_TO_SIM:--1.0}"
# Keep the historical ROI-masked view by default. The basis-residual candidate is
# opt-in and its exact audited patch settings are added in stage_train below.
EXP_DISCRIMINATOR_VIEW="${EXP_DISCRIMINATOR_VIEW:-roi_mask}"
EXP_RESIDUAL_PROJECTION_PATH="${EXP_RESIDUAL_PROJECTION_PATH:-${REPO_ROOT}/outputs/roi_design/residual_discriminator_projection.npz}"

# Export.
EXPORT_BATCH=16
NOISE_SEED=0

# MRSNet 5-fold downstream evaluation.
KFOLD_K=5
KFOLD_EPOCHS=200
KFOLD_BATCHSIZE=16
KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

EPOCH_TAG="$(printf 'ep%03d' "${BEST_EPOCH}")"
PREFIX="$(echo "${MODE}" | tr '[:lower:]' '[:upper:]')"
EXPORT_CKPT_DIR="${RUN_DIR}/checkpoint_sweep/exports/${EPOCH_TAG}"

log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

# ----------------------------------------------------------------------------
# Stage 1: train the CycleGAN generator with ROI noise injection.
#   ROI is structurally locked to  sim + alpha*highpass(real_BigGABA);
#   the experiment discriminator is ROI-masked (blind to concentration);
#   a weak D + g_steps=2 + detached cycle_exp keep the adversarial term a
#   light regulariser rather than a realism engine.
# ----------------------------------------------------------------------------
stage_train() {
  log "STAGE train -> ${RUN_DIR}"
  local -a roi_args
  if [[ "${KEEP_ROI_AUTO}" == "1" ]]; then
    roi_args=(--cyc_keep_roi_auto --cyc_keep_roi_auto_k "${KEEP_ROI_AUTO_K}")
    log "  ROI = AUTO (peak+/-${KEEP_ROI_AUTO_K}xFWHM footprint, derived from basis)"
  else
    roi_args=(--cyc_keep_roi_ppm_ranges "${ROI_RANGES}")
  fi
  local -a d_args=()
  if [[ "${G_STEPS_START}" -ge 1 && "${G_STEPS_WARMUP}" -ge 1 ]]; then
    d_args+=(--cyc_g_steps_start "${G_STEPS_START}" --cyc_g_steps_warmup_epochs "${G_STEPS_WARMUP}")
    log "  G/D curriculum: g_steps=${G_STEPS_START} for the first ${G_STEPS_WARMUP} epochs, then ${G_STEPS}"
  fi
  if [[ "${WEAK_D}" == "1" ]]; then
    d_args+=(--cyc_weak_discriminator --lr_D_sim "${LR_D_SIM}")
  else
    log "  D = STRONG (no weak-D preset: d_base 64, lr_D=lr_G, pool_size 0)"
  fi
  if [[ "${D_SPECTRAL_NORM}" == "1" ]]; then
    d_args+=(--cyc_d_spectral_norm)
    log "  D = spectral norm ON"
  fi
  local -a exp_d_args=(--cyc_exp_discriminator_view "${EXP_DISCRIMINATOR_VIEW}")
  if [[ "${EXP_DISCRIMINATOR_VIEW}" == "basis_residual_patch" ]]; then
    [[ -f "${EXP_RESIDUAL_PROJECTION_PATH}" ]] || {
      echo "Missing residual projection: ${EXP_RESIDUAL_PROJECTION_PATH}" >&2
      return 1
    }
    exp_d_args+=(--cyc_exp_residual_projection_path "${EXP_RESIDUAL_PROJECTION_PATH}"
      --cyc_noise_disc_kernel 33 --cyc_noise_disc_patch_len 128
      --cyc_noise_disc_patches 1 --cyc_noise_disc_patch_normalize)
    log "  D_exp view = audited basis residual + normalized non-ROI patch"
  fi
  if [[ "${D_NO_NORM}" == "1" ]]; then
    d_args+=(--cyc_d_no_norm)
    log "  D = InstanceNorm dropped (SN-GAN standard)"
  fi
  "${PY_TORCH}" "${REPO_ROOT}/models/cyclegan/cyclegan_train_torch.py" \
    --entry train --mode "${MODE}" \
    --sim_path "${SIM_PATH}" \
    --biggaba_root "${BIGGABA_ROOT}" \
    --target_spec_len "${SPEC_LEN}" --target_train_len "${TRAIN_LEN}" \
    --n_epochs "${N_EPOCHS}" --batch_size "${BATCH_SIZE}" --seed "${SEED}" \
    "${d_args[@]}" --cyc_g_steps "${G_STEPS}" \
    --cyc_lambda_cycle_exp "${LAMBDA_CYCLE_EXP}" --cyc_detach_cycle_exp \
    --cyc_lambda_adv "${LAMBDA_ADV}" \
    --cyc_lambda_adv_exp_to_sim "${LAMBDA_ADV_EXP_TO_SIM}" \
    --cyc_roi_noise_inject \
    --cyc_roi_noise_alpha "${ROI_ALPHA}" --cyc_roi_noise_kernel "${ROI_KERNEL}" \
    "${roi_args[@]}" \
    "${exp_d_args[@]}" \
    --train_result "${RUN_DIR}"
    # NB: --cyc_legacy_exp_tile_split removed — default splits raw spectra by
    # identity BEFORE tiling (leak-free); the flag remains only to reproduce old runs.
}

# ----------------------------------------------------------------------------
# Stage 2: extract the best-epoch (ep020) generator weights into an export dir.
#   Produces ${EXPORT_CKPT_DIR}/${PREFIX}_EXP_G.pth (+ model config).
# ----------------------------------------------------------------------------
stage_sweep() {
  log "STAGE sweep ${EPOCH_TAG} -> ${EXPORT_CKPT_DIR}"
  "${PY_TORCH}" models/cyclegan/GAN_check/sweep_cyclegan_checkpoints.py \
    --run_dir "${RUN_DIR}" \
    --checkpoint "${EPOCH_TAG}=${RUN_DIR}/checkpoints/${PREFIX}_epoch$(printf '%03d' "${BEST_EPOCH}").pt" \
    --mode "${MODE}" --sim_path "${SIM_PATH}"
}

# ----------------------------------------------------------------------------
# Stage 3: export fake "real" spectra to a joblib for MRSNet --gan_path.
#   ROI-injection parameters are read from the saved model config, not re-passed.
# ----------------------------------------------------------------------------
stage_export() {
  log "STAGE export -> ${OUT_JOBLIB}"
  "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
    --ckpt_dir "${EXPORT_CKPT_DIR}" \
    --mode "${MODE}" \
    --sim_path "${SIM_PATH}" \
    --biggaba_root "${BIGGABA_ROOT}" \
    --output_joblib "${OUT_JOBLIB}" \
    --target_spec_len "${SPEC_LEN}" --batch_size "${EXPORT_BATCH}" --noise_seed "${NOISE_SEED}"
}

# ----------------------------------------------------------------------------
# Stage 4: downstream MRSNet 5-fold training + per-fold phantom benchmark.
#   This is the decisive metric (analogue of CycleGAN's FCN-score): a 5-fold
#   MRSNet trained on the generated spectra and evaluated on held-out phantoms.
# ----------------------------------------------------------------------------
stage_eval() {
  [[ -f "${OUT_JOBLIB}" ]] || { echo "[ERROR] missing ${OUT_JOBLIB}; run export first" >&2; exit 1; }
  log "STAGE eval (MRSNet ${KFOLD_K}-fold + benchmark)"
  local sim_prefix kfold_base out_dir pre_dirs new_kfold
  sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
  kfold_base="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"
  out_dir="${RUN_DIR}/mrsnet_kfold_${MODE}"
  mkdir -p "${kfold_base}" "${out_dir}"
  pre_dirs="$(ls -d "${kfold_base}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"

  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "${PY_TF}" mrsnet.py train \
      --metabolites "${METABOLITES[@]}" --dataset "${SIM_PATH}" \
      --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" --norm "${KFOLD_NORM}" \
      --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
      --validate "${KFOLD_K}" --gan_path "${OUT_JOBLIB}" \
      > "${out_dir}/kfold.log" 2>&1

  new_kfold=""
  for cand in "${kfold_base}"/KFold_${KFOLD_K}-*; do
    [[ -d "${cand}" ]] || continue
    [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"
  done
  [[ -n "${new_kfold}" ]] || { echo "[ERROR] no new KFold dir produced" >&2; exit 1; }
  echo "${new_kfold}" > "${out_dir}/kfold_dir.txt"
  : > "${out_dir}/benchmark.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max \
      >> "${out_dir}/benchmark.log" 2>&1
  done
  log "eval done -> ${new_kfold} (see ${out_dir}/benchmark.log)"
}

# ----------------------------------------------------------------------------
# Stage 5: regenerate the analysis / paper figures into models/cyclegan/GAN_check/figures/.
#   Each script defaults to the committed Probe T ep020 export; override its
#   --fake_joblib / --summary_json args to point at this run if desired.
# ----------------------------------------------------------------------------
stage_figures() {
  log "STAGE figures -> models/cyclegan/GAN_check/figures/"
  "${PY_TORCH}" models/cyclegan/GAN_check/analysis/characterize_injected_noise.py
  "${PY_TORCH}" models/cyclegan/GAN_check/analysis/decompose_nonroi_transform.py
  "${PY_TORCH}" models/cyclegan/GAN_check/analysis/visualize_nonroi_decomp.py
  "${PY_TORCH}" models/cyclegan/GAN_check/analysis/nonroi_distribution.py
  "${PY_TORCH}" models/cyclegan/GAN_check/analysis/probe_nonroi_distribution_match.py
  "${PY_TORCH}" models/cyclegan/GAN_check/analysis/probe_roi_linewidth_fwhm.py
  "${PY_TORCH}" models/cyclegan/GAN_check/analysis/verify_roi_injection_identity.py
}

# ----------------------------------------------------------------------------
# Dispatch.
# ----------------------------------------------------------------------------
[[ $# -ge 1 ]] || { grep -E '^#( |$)' "$0" | sed -E 's/^# ?//' | head -40; exit 1; }
for stage in "$@"; do
  case "${stage}" in
    train)   stage_train ;;
    sweep)   stage_sweep ;;
    export)  stage_export ;;
    eval)    stage_eval ;;
    figures) stage_figures ;;
    all)     stage_train; stage_sweep; stage_export; stage_eval ;;
    *) echo "[ERROR] unknown stage '${stage}' (train|sweep|export|eval|figures|all)" >&2; exit 1 ;;
  esac
done
log "ALL REQUESTED STAGES DONE"
