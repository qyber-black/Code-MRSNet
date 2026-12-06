#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Official arm (re-run) for CycleGAN-best KFold_5-9, all 5 folds, under current code —
# for full symmetry with the Osprey arm. Default benchmark_sequences.json (144 official),
# norm=max. Overwrites the existing benchmark_all_max JSONs (should reproduce 0.14330).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
PY="${REPO}/run-tfgpu.sh"
MDIR="data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_sobol_1.0-adc_normal-0.0-0.03_10000-1/KFold_5-9"
LOG="${REPO}/models/cyclegan/GAN_check/official_s9_run.log"
: > "${LOG}"
for fold in 0 1 2 3 4; do
  echo "[$(date +%H:%M:%S)] === official fold-${fold} ===" | tee -a "${LOG}"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "${PY}" mrsnet.py benchmark --model "${MDIR}/fold-${fold}" --norm max -vv >> "${LOG}" 2>&1
  echo "[$(date +%H:%M:%S)] official fold-${fold} EXIT=$?" | tee -a "${LOG}"
done
echo "ALL DONE" | tee -a "${LOG}"
