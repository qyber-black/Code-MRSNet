#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Matched five-fold standard-noisy versus physical domain-randomization experiment.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PY_CPU="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"
SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
A1_PATH="${REPO_ROOT}/outputs/roi_design/peakshape_sim_a1_seed3101.joblib"
RUN_ID="${RUN_ID:-domainrand_5fold_bestval_seed3101}"
OUT_ROOT="${REPO_ROOT}/outputs/nuisance_invariance/${RUN_ID}"
VIEW_BANK="${REPO_ROOT}/outputs/nuisance_invariance/view_bank_k2_seed20260929.npy"
MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
BENCH_BASE="${REPO_ROOT}/data/model/${MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/counterfactual_views_v1"
ARMS=(standard_noisy_erm randomized_erm)

if [[ -d "${OUT_ROOT}" ]] && [[ -n "$(find "${OUT_ROOT}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Output directory is not empty; refusing to overwrite: ${OUT_ROOT}" >&2
  exit 3
fi

if ! "${PY_TF}" - <<'PY'
import sys
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow GPUs:", gpus)
sys.exit(0 if gpus else 1)
PY
then
  echo "No TensorFlow GPU is visible; refusing to start the five-fold run." >&2
  exit 2
fi

if [[ ! -f "${VIEW_BANK}" ]]; then
  echo "Required frozen view bank is missing: ${VIEW_BANK}" >&2
  exit 4
fi

"${PY_TF}" -m models.nuisance_invariance.train_three_arm \
  --sim-path "${SIM_PATH}" \
  --view-bank "${VIEW_BANK}" \
  --output-root "${OUT_ROOT}" \
  --benchmark-root "${REPO_ROOT}/data/model" \
  --experiment-id "${RUN_ID}" \
  --folds 5 \
  --epochs 200 \
  --batch-size 16 \
  --lambda-counterfactual 0 \
  --fold-seed 20260929 \
  --model-seed 3101 \
  --arms "${ARMS[@]}" \
  --restore-best-validation

for fold in 0 1 2 3 4; do
  for arm in "${ARMS[@]}"; do
    "${PY_TF}" mrsnet.py benchmark \
      --model "${BENCH_BASE}/${RUN_ID}_${arm}/fold-${fold}" \
      --norm max
  done
done

"${PY_TF}" -m models.nuisance_invariance.evaluate_challenge \
  --sim-path "${SIM_PATH}" \
  --challenge-joblib "${A1_PATH}" \
  --model-root "${OUT_ROOT}" \
  --training-folds 5 \
  --folds 0 1 2 3 4 \
  --fold-seed 20260929 \
  --arms "${ARMS[@]}" \
  --output "${OUT_ROOT}/a1_challenge.json"

"${PY_CPU}" -m models.nuisance_invariance.summarize_pilot --comparison domain-fivefold \
  --model-root "${OUT_ROOT}" \
  --challenge-json "${OUT_ROOT}/a1_challenge.json" \
  --folds 0 1 2 3 4 \
  --output "${OUT_ROOT}/domain_randomization_fivefold_summary.json"
