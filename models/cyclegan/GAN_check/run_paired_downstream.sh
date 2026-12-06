#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# =============================================================================
# run_paired_downstream.sh  (2026-09-01 dmu / 2026-09-04 conj; merged 2026-09-06)
# Downstream disposition of a realism finding: 2 arms x 3 seeds of MRSNet 5-fold + per-fold
# benchmark, seed-outer / arm-inner so both arms of a seed share a training batch (same-batch
# paired readout: 4-met max + GABA). No CycleGAN training here; VARIANT selects how each arm's
# joblib is produced, everything downstream of the joblib is identical.
#
#   VARIANT=dmu   (2026-09-01, KFold_5-202..207, TIE) — attention campaign R0: does the dmu
#     non-ROI mean refinement (fake' = fake + dmu, one fixed curve, MP-only real mean) change
#     the benchmark?  arms: ctrl = the s2b reverse-off 10000 export re-evaluated (same-batch
#     anchor) | dmu = the same joblib + dmu on non-ROI edit_off (build_dmu_refined_export.py).
#     SEEDS = the CycleGAN seeds of the source exports (123 42 7).
#   VARIANT=conj  (2026-09-04, KFold_5-208..213, TIE) — does the BigGABA imaginary-channel
#     sign convention matter downstream? The CSV loader delivers the dispersive channel with
#     the opposite sign to SIM/phantom (ROI imag cosine -0.81); cleanest isolation = per-sample
#     paste (no generator, mp donors) where the only change is `--biggaba_conj_imag` (negate
#     channel 1 of every donor row, non-ROI paste AND ROI texture).  arms: asis = paste_press_mp
#     recipe (0.14293 lineage) | conj = + --biggaba_conj_imag.  SEEDS = export noise seeds (0 1 2).
#     Everything else = per-sample paste aug1p0 recipe (run_press_donor_ablation.sh).
#   VARIANT=mix3  (2026-09-07) — three-corner ensemble: does ONE training set that mixes the
#     three specialised constructions (CycleGAN S1 inert-D → Cr, envelope-only → GABA, nuisance
#     arm L → Gln; per-index thirds, build_three_corner_mix.py) beat the best single export?
#     arms: ctrl = the S1 snStrongD export re-evaluated (same-batch anchor of 0.14015) | mix3 =
#     per-index mix of snStrongD seed S + cand_envonly_sK + cand_nuis_L_sK (K = 1/2/3 for
#     S = 123/42/7; corner exports regenerated 09-07 with the recorded recipes).
#     SEEDS = the CycleGAN seeds (123 42 7).
#
# Record: experiments/2026-09-c2st-attention/runs.md
#   (sections run_dmu_refine_downstream, run_biggaba_conj_paste);
#   mix3: experiments/2026-08-nuisance/runs.md (run_mix3_downstream)
# Usage: VARIANT=dmu bash models/cyclegan/GAN_check/run_paired_downstream.sh
#        VARIANT=conj SEEDS="0 1 2" ARMS="asis conj" bash ...
#        VARIANT=mix3 bash ...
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

VARIANT="${VARIANT:-dmu}"
case "${VARIANT}" in
  dmu)  SEEDS="${SEEDS:-123 42 7}"; ARMS="${ARMS:-ctrl dmu}" ;;
  conj) SEEDS="${SEEDS:-0 1 2}";    ARMS="${ARMS:-asis conj}"
        CONJ_CKPT="${OUT_ROOT}/cyc_5met_4096sobol_roi_noise_inject_off_seed123/checkpoint_sweep/exports/ep020" ;;
  mix3) SEEDS="${SEEDS:-123 42 7}"; ARMS="${ARMS:-ctrl mix3}" ;;
  *) echo "unknown VARIANT ${VARIANT} (dmu|conj|mix3)" >&2; exit 1 ;;
esac
# corner_k <cyclegan seed>: seed index of the envelope / nuisance corner exports paired with it
corner_k() { case "$1" in 123) echo 1 ;; 42) echo 2 ;; 7) echo 3 ;; *) echo "$1" ;; esac; }

# arm_dir <arm> <seed>: run directory (run name = basename; kept as the original campaigns wrote them)
arm_dir() {
  case "${VARIANT}" in
    dmu)  echo "${OUT_ROOT}/dmu_refine/s2b_dmu_$1_seed$2" ;;
    conj) echo "${OUT_ROOT}/paste_conj_$1_seed$2_off" ;;
    mix3) echo "${OUT_ROOT}/three_corner/mix3_$1_seed$2" ;;
  esac
}

# make_joblib <arm> <seed> <dir>: print the joblib path for this arm, building it if needed
make_joblib() {
  local arm="$1" seed="$2" dir="$3" name; name="$(basename "${dir}")"
  case "${VARIANT}" in
    dmu)
      local src="${OUT_ROOT}/cyc_5met_4096sobol_s2b_revoff_off_seed${seed}/cyc_5met_4096sobol_s2b_revoff_off_seed${seed}_off.joblib"
      [[ -f "${src}" ]] || { echo "[${name}] MISSING ${src}" >&2; return 1; }
      if [[ "${arm}" == "ctrl" ]]; then echo "${src}"; return 0; fi
      local joblib="${dir}/${name}_off.joblib"
      if [[ ! -f "${joblib}" ]]; then
        log "ARM ${name}: build dmu-refined joblib" >&2
        "${PY_TORCH}" models/cyclegan/GAN_check/analysis/build_dmu_refined_export.py \
          --gen "${src}" --out "${joblib}" > "${dir}/build.log" 2>&1 \
          || { echo "[${name}] BUILD FAILED" >&2; return 1; }
      fi
      echo "${joblib}" ;;
    conj)
      local flag=""; [[ "${arm}" == "conj" ]] && flag="--biggaba_conj_imag"
      local joblib="${dir}/${name}.joblib"
      log "ARM ${name}: export (paste aug1p0, mp donors, noise_seed=${seed}, flag='${flag}')" >&2
      # shellcheck disable=SC2086
      "${PY_TORCH}" models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py \
        --ckpt_dir "${CONJ_CKPT}" --mode off --sim_path "${SIM}" --biggaba_root "${BG}" \
        --output_joblib "${joblib}" --target_spec_len 2048 --batch_size 16 \
        --noise_seed "${seed}" --no_generator \
        --nonroi_baseline real_sample --nonroi_baseline_augment_strength 1.0 --roi_noise_source real \
        --biggaba_off_sources mp ${flag} > "${dir}/export.log" 2>&1 \
        || { echo "[${name}] EXPORT FAILED" >&2; return 1; }
      echo "${joblib}" ;;
    mix3)
      local cyc="${OUT_ROOT}/cyc_5met_4096sobol_snStrongD_off_seed${seed}/cyc_5met_4096sobol_snStrongD_off_seed${seed}_off.joblib"
      local k; k="$(corner_k "${seed}")"
      local env="${REPO_ROOT}/outputs/realism/cand_envonly_s${k}.joblib" nuis="${REPO_ROOT}/outputs/nuisance/cand_nuis_L_s${k}.joblib"
      for f in "${cyc}" "${env}" "${nuis}"; do [[ -f "${f}" ]] || { echo "[${name}] MISSING ${f}" >&2; return 1; }; done
      if [[ "${arm}" == "ctrl" ]]; then echo "${cyc}"; return 0; fi
      local joblib="${dir}/${name}_off.joblib"
      if [[ ! -f "${joblib}" ]]; then
        log "ARM ${name}: build three-corner mix (cyc seed${seed} + env s${k} + nuis L s${k})" >&2
        "${PY_TORCH}" models/cyclegan/GAN_check/analysis/build_three_corner_mix.py \
          --corner "cyc=${cyc}" "env=${env}" "nuis=${nuis}" --seed "${seed}" --out "${joblib}" > "${dir}/build.log" 2>&1 \
          || { echo "[${name}] BUILD FAILED" >&2; return 1; }
      fi
      echo "${joblib}" ;;
  esac
}

run_arm() {
  local arm="$1" seed="$2" dir name kdir joblib
  dir="$(arm_dir "${arm}" "${seed}")"; name="$(basename "${dir}")"; kdir="${dir}/mrsnet_kfold_off"
  if [[ -f "${kdir}/kfold_dir.txt" ]]; then echo "[${name}] already done, skip"; return 0; fi
  mkdir -p "${kdir}"
  joblib="$(make_joblib "${arm}" "${seed}" "${dir}")" || return 1
  local pre_dirs; pre_dirs="$(ls -d "${KFOLD_BASE}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"
  log "ARM ${name}: MRSNet ${KFOLD_K}-fold train"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "${PY_TF}" mrsnet.py train \
      --metabolites "${METABOLITES[@]}" --dataset "${SIM}" --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" \
      --norm "${KFOLD_NORM}" --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
      --validate "${KFOLD_K}" --gan_path "${joblib}" > "${kdir}/kfold.log" 2>&1
  local new_kfold=""
  for cand in "${KFOLD_BASE}"/KFold_${KFOLD_K}-*; do [[ -d "${cand}" ]] || continue; [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"; done
  [[ -n "${new_kfold}" ]] || { echo "[${name}] ERROR: no new KFold dir; see ${kdir}/kfold.log" >&2; return 1; }
  log "ARM ${name}: per-fold benchmark (--norm max) -> ${new_kfold}"
  : > "${kdir}/benchmark.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max >> "${kdir}/benchmark.log" 2>&1 || echo "[${name}] fold-${fold} benchmark FAILED"
  done
  echo "${new_kfold}" > "${kdir}/kfold_dir.txt"   # written last = completion marker
  echo "[${name}] done -> ${new_kfold}"
}

log "PAIRED DOWNSTREAM start; variant=${VARIANT} seeds=${SEEDS} arms=${ARMS}"
for seed in ${SEEDS}; do for arm in ${ARMS}; do run_arm "${arm}" "${seed}" || echo "[${arm} seed${seed}] failed; continuing"; done; done
log "ALL DONE"
for seed in ${SEEDS}; do for arm in ${ARMS}; do f="$(arm_dir "${arm}" "${seed}")/mrsnet_kfold_off/kfold_dir.txt"; [[ -f "$f" ]] && echo "  ${arm} seed${seed}: $(cat "$f")"; done; done
