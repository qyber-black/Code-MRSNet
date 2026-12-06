#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Fold-0 kill-gate for counterfactual nuisance-invariant quantification.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PY_CPU="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"
SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
A1_PATH="${REPO_ROOT}/outputs/roi_design/peakshape_sim_a1_seed3101.joblib"
RUN_ID="${RUN_ID:-cf_fold0_lambda1_seed3101}"
LAMBDA_CF="${LAMBDA_CF:-1.0}"
RESTORE_BEST_VALIDATION="${RESTORE_BEST_VALIDATION:-0}"
OUT_ROOT="${REPO_ROOT}/outputs/nuisance_invariance/${RUN_ID}"
VIEW_BANK="${REPO_ROOT}/outputs/nuisance_invariance/view_bank_k2_seed20260929.npy"
MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
BENCH_BASE="${REPO_ROOT}/data/model/${MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/counterfactual_views_v1"

RESTORE_ARGS=()
case "${RESTORE_BEST_VALIDATION}" in
  1|true|TRUE) RESTORE_ARGS+=(--restore-best-validation) ;;
  0|false|FALSE) ;;
  *) echo "RESTORE_BEST_VALIDATION must be 0/1/false/true" >&2; exit 4 ;;
esac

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
  echo "No TensorFlow GPU is visible; refusing to start the long pilot." >&2
  exit 2
fi

if [[ ! -f "${VIEW_BANK}" ]]; then
  "${PY_CPU}" -m models.nuisance_invariance.prepare_view_bank \
    --sim-path "${SIM_PATH}" \
    --output "${VIEW_BANK}" \
    --views 2 \
    --seed 20260929
fi

"${PY_TF}" -m models.nuisance_invariance.train_three_arm \
  --sim-path "${SIM_PATH}" \
  --view-bank "${VIEW_BANK}" \
  --output-root "${OUT_ROOT}" \
  --benchmark-root "${REPO_ROOT}/data/model" \
  --experiment-id "${RUN_ID}" \
  --folds 5 \
  --only-fold 0 \
  --epochs 200 \
  --batch-size 16 \
  --lambda-counterfactual "${LAMBDA_CF}" \
  --fold-seed 20260929 \
  --model-seed 3101 \
  "${RESTORE_ARGS[@]}"

for arm in clean_erm randomized_erm counterfactual_invariant; do
  "${PY_TF}" mrsnet.py benchmark \
    --model "${BENCH_BASE}/${RUN_ID}_${arm}/fold-0" \
    --norm max
done

"${PY_TF}" -m models.nuisance_invariance.evaluate_challenge \
  --sim-path "${SIM_PATH}" \
  --challenge-joblib "${A1_PATH}" \
  --model-root "${OUT_ROOT}" \
  --training-folds 5 \
  --folds 0 \
  --fold-seed 20260929 \
  --output "${OUT_ROOT}/a1_challenge.json"

"${PY_CPU}" -m models.nuisance_invariance.summarize_pilot \
  --model-root "${OUT_ROOT}" \
  --challenge-json "${OUT_ROOT}/a1_challenge.json" \
  --fold 0 \
  --output "${OUT_ROOT}/pilot_summary.json"
