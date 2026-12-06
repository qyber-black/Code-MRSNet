#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Osprey arm for the CycleGAN-best model (KFold_5-9, 4096-sobol, ROI noise inject).
# Official arm is REUSED from the existing benchmark_all_max JSONs (verified = 0.14330 anchor;
# loader patch is a no-op for official DICOM, so re-running would only reproduce it).
# Only runs the Osprey-processed 144 recipes; writes osprey_* tagged JSONs per fold. norm=max.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
PY="${REPO}/run-tfgpu.sh"
MDIR="data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_sobol_1.0-adc_normal-0.0-0.03_10000-1/KFold_5-9"
LOG="${REPO}/models/cyclegan/GAN_check/osprey_s9_run.log"
: > "${LOG}"
for fold in 0 1 2 3 4; do
  echo "[$(date +%H:%M:%S)] === osprey fold-${fold} ===" | tee -a "${LOG}"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "${PY}" mrsnet.py benchmark --model "${MDIR}/fold-${fold}" --norm max \
      --benchmark_sequences osprey_sequences.json -vv >> "${LOG}" 2>&1
  echo "[$(date +%H:%M:%S)] osprey fold-${fold} EXIT=$?" | tee -a "${LOG}"
done
echo "ALL DONE" | tee -a "${LOG}"
