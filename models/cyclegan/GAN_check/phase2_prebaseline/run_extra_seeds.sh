#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Phase-2 pre-baseline: 2 additional MRSNet seed-runs on the SAME exported joblib
# (CycleGAN not retrained; export is deterministic). Confirms whether the Glu gain
# (0.188 Probe T -> 0.170 seed-1) is real or seed noise. Each seed-run trains a fresh
# 5-fold MRSNet and benchmarks per fold into its own log.
# Usage:  ./models/cyclegan/GAN_check/phase2_prebaseline/run_extra_seeds.sh
set -euo pipefail

# --source persample replaces the former run_extra_seeds_persample.sh entry point.
usage() {
  cat <<EOF
Usage: $0 [--source prebaseline|persample] [--run-dir PATH] [--joblib PATH]
Run the same two additional MRSNet repeats on an existing export.
Defaults preserve the selected source's historical run directory and joblib.
EOF
}
source_variant=prebaseline
run_dir_override=""
joblib_override=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --source|--run-dir|--joblib)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] $1 requires a value" >&2; exit 2; }
      case "$1" in
        --source) source_variant="$2" ;;
        --run-dir) run_dir_override="$2" ;;
        --joblib) joblib_override="$2" ;;
      esac
      shift 2 ;;
    *) echo "[ERROR] unknown argument '$1'" >&2; usage >&2; exit 2 ;;
  esac
done
case "$source_variant" in
  prebaseline) default_run=cyc_5met_4096sobol_prebaseline_off_seed123; default_joblib=cyc_5met_4096sobol_prebaseline_off_seed123_off.joblib ;;
  persample) default_run=cyc_5met_4096sobol_per_sample_baseline_off; default_joblib=per_sample_baseline_off.joblib ;;
  *) echo "[ERROR] unknown source '$source_variant'" >&2; exit 2 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${REPO_ROOT}"

PY_TF="${REPO_ROOT}/run-tfgpu.sh"
SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
RUN_DIR="${run_dir_override:-${REPO_ROOT}/outputs/cycle_gan_run/${default_run}}"
OUT_JOBLIB="${joblib_override:-${RUN_DIR}/${default_joblib}}"

KFOLD_K=5
KFOLD_EPOCHS=200
KFOLD_BATCHSIZE=16
KFOLD_NORM=sum
KFOLD_MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES=(Cr GABA Gln Glu NAA)

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

sim_prefix="$(echo "${SIM_PATH#${REPO_ROOT}/data/sim-spectra/}" | tr '/' '_')"
KFOLD_BASE="${REPO_ROOT}/data/model/${KFOLD_MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/${KFOLD_NORM}/${KFOLD_BATCHSIZE}/${KFOLD_EPOCHS}/${sim_prefix}"
OUT_DIR="${RUN_DIR}/mrsnet_kfold_off"
mkdir -p "${OUT_DIR}"

log() { echo "================ [$(date +%H:%M:%S)] $* ================"; }

for sr in 2 3; do
  log "seed-run ${sr}: MRSNet 5-fold train"
  pre_dirs="$(ls -d "${KFOLD_BASE}"/KFold_${KFOLD_K}-* 2>/dev/null | sort -V | tr '\n' ' ' || true)"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "${PY_TF}" mrsnet.py train \
      --metabolites "${METABOLITES[@]}" --dataset "${SIM_PATH}" \
      --epochs "${KFOLD_EPOCHS}" --batchsize "${KFOLD_BATCHSIZE}" --norm "${KFOLD_NORM}" \
      --model "${KFOLD_MODEL_ARCH}" --acquisitions edit_off edit_on --datatype imaginary real \
      --validate "${KFOLD_K}" --gan_path "${OUT_JOBLIB}" \
      > "${OUT_DIR}/kfold_seed${sr}.log" 2>&1

  new_kfold=""
  for cand in "${KFOLD_BASE}"/KFold_${KFOLD_K}-*; do
    [[ -d "${cand}" ]] || continue
    [[ " ${pre_dirs} " == *" ${cand} "* ]] || new_kfold="${cand}"
  done
  [[ -n "${new_kfold}" ]] || { echo "[ERROR] seed-run ${sr}: no new KFold dir" >&2; exit 1; }
  echo "${new_kfold}" > "${OUT_DIR}/kfold_dir_seed${sr}.txt"
  log "seed-run ${sr}: benchmark -> ${new_kfold}"
  : > "${OUT_DIR}/benchmark_seed${sr}.log"
  for fold in $(seq 0 $((KFOLD_K - 1))); do
    "${PY_TF}" mrsnet.py benchmark --model "${new_kfold}/fold-${fold}" --norm max \
      >> "${OUT_DIR}/benchmark_seed${sr}.log" 2>&1
  done
done
log "EXTRA SEEDS DONE"
