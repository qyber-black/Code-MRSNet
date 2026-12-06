#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail

# Repo root is two levels up (this script lives in models/flow/). Everything below
# is derived from it so the script is not tied to one machine's home directory.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

# The flow modules are a package under models/, so they are addressed as
# models.flow.* and must be run with the repo root as CWD.
PY_TORCH="${PY_TORCH:-${REPO_ROOT}/.venv/bin/python}"

SIM_PATH="${SIM_PATH:-${REPO_ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1}"
BIGGABA_ROOT="${BIGGABA_ROOT:-$(dirname "${REPO_ROOT}")/data-biggaba/processed_big_gaba}"
BENCHMARK_PATH="${BENCHMARK_PATH:-data/benchmark}"
OUT_ROOT="${OUT_ROOT:-outputs/flow_runs/off_v1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"

"${PY_TORCH}" -m models.flow.train_qpm \
  --sim-path "${SIM_PATH}" \
  --biggaba-root "${BIGGABA_ROOT}" \
  --benchmark-path "${BENCHMARK_PATH}" \
  --mode off \
  --epochs 40 \
  --batch-size 64 \
  --output-dir "${OUT_ROOT}/qpm"

"${PY_TORCH}" -m models.flow.train_autoencoder \
  --sim-path "${SIM_PATH}" \
  --biggaba-root "${BIGGABA_ROOT}" \
  --benchmark-path "${BENCHMARK_PATH}" \
  --mode off \
  --epochs 60 \
  --batch-size 64 \
  --lambda-teacher 0.0 \
  --qpm-ckpt "${OUT_ROOT}/qpm/qpm_best.pt" \
  --output-dir "${OUT_ROOT}/content_ae"

"${PY_TORCH}" -m models.flow.train_flow \
  --sim-path "${SIM_PATH}" \
  --biggaba-root "${BIGGABA_ROOT}" \
  --benchmark-path "${BENCHMARK_PATH}" \
  --mode off \
  --warmup-epochs 25 \
  --adapt-epochs 25 \
  --batch-size 64 \
  --sample-steps 4 \
  --max-val-batches 8 \
  --qpm-ckpt "${OUT_ROOT}/qpm/qpm_best.pt" \
  --ae-ckpt "${OUT_ROOT}/content_ae/content_ae_best.pt" \
  --output-dir "${OUT_ROOT}/flow"

"${PY_TORCH}" -m models.flow.eval_flow \
  --sim-path "${SIM_PATH}" \
  --biggaba-root "${BIGGABA_ROOT}" \
  --benchmark-path "${BENCHMARK_PATH}" \
  --mode off \
  --batch-size 64 \
  --sampling-steps 4 \
  --qpm-ckpt "${OUT_ROOT}/qpm/qpm_best.pt" \
  --ae-ckpt "${OUT_ROOT}/content_ae/content_ae_best.pt" \
  --flow-ckpt "${OUT_ROOT}/flow/flow_best.pt" \
  --output-dir "${OUT_ROOT}/eval"
