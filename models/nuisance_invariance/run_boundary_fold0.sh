#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Frozen equal-size fold-0 gate for simplex-face training support.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PY_CPU="${REPO_ROOT}/.venv/bin/python"
PY_TF="${REPO_ROOT}/run-tfgpu.sh"
SIM_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BOUNDARY_PATH="${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol-zeros/0.0-none-0.0-0.0/2000-1"
VIEW_BANK="${REPO_ROOT}/outputs/nuisance_invariance/view_bank_k2_seed20260929.npy"
BOUNDARY_VIEW_BANK="${REPO_ROOT}/outputs/nuisance_invariance/boundary_view_bank_k2_seed20261003.npy"
RUN_ID="boundary_replace_fold0_seed3101"
OUT_ROOT="${REPO_ROOT}/outputs/nuisance_invariance/${RUN_ID}"
MODEL_ARCH="caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
BENCH_BASE="${REPO_ROOT}/data/model/${MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/counterfactual_views_v1"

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
  echo "No TensorFlow GPU is visible; refusing to start the training gate." >&2
  exit 2
fi

if [[ ! -f "${BOUNDARY_PATH}/info.joblib" ]]; then
  "${PY_CPU}" mrsnet.py simulate -v \
    --metabolites Cr GABA Gln Glu NAA \
    --source fid-a-2d --manufacturer siemens --omega 123.23 --linewidth 2.0 \
    --pulse_sequence megapress --sample_rate 2000 --samples 4096 \
    --sample sobol-zeros -n 2000 \
    --noise_p 0 --noise_type adc_normal --noise_mu 0 --noise_sigma 0.03
fi

if [[ ! -f "${BOUNDARY_VIEW_BANK}" ]]; then
  "${PY_CPU}" -m models.nuisance_invariance.prepare_view_bank \
    --sim-path "${BOUNDARY_PATH}" \
    --output "${BOUNDARY_VIEW_BANK}" \
    --views 2 --seed 20261003
fi

"${PY_TF}" -m models.nuisance_invariance.train_boundary_support \
  --sim-path "${SIM_PATH}" \
  --view-bank "${VIEW_BANK}" \
  --boundary-sim-path "${BOUNDARY_PATH}" \
  --boundary-view-bank "${BOUNDARY_VIEW_BANK}" \
  --output-root "${OUT_ROOT}" \
  --benchmark-root "${REPO_ROOT}/data/model" \
  --experiment-id "${RUN_ID}" \
  --folds 5 --only-fold 0 --replace-rows 2000 \
  --replacement-seed 20261003 --fold-seed 20260929 --model-seed 3101 \
  --epochs 200 --batch-size 16

for arm in interior_control boundary_replace; do
  "${PY_TF}" mrsnet.py benchmark \
    --model "${BENCH_BASE}/${RUN_ID}_${arm}/fold-0" \
    --norm max
done

"${PY_CPU}" -m models.nuisance_invariance.analysis.benchmark_glu_attribution --gate boundary \
  --model-root "${OUT_ROOT}" --fold 0 \
  --output "${OUT_ROOT}/boundary_gate_summary.json"
