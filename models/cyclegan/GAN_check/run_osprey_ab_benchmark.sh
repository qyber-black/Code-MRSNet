#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# A/B benchmark: SAME baseline model (caeq_fc KFold_5-1, no CycleGAN), SAME 144 recipes/GT,
# ONLY processing differs — Osprey V2 (A) vs official scanner/in-house (B).
# A: --benchmark_sequences osprey_sequences.json  -> writes osprey_* tagged JSONs per fold
# B: default benchmark_sequences.json             -> writes untagged benchmark_all_* JSONs per fold
# norm=max (4-met-max primary metric). Runs all 5 folds for each condition.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
PY="${REPO}/run-tfgpu.sh"
MDIR="data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_sobol_1.0-adc_normal-0.0-0.03_10000-1/KFold_5-1"
LOG="${REPO}/models/cyclegan/GAN_check/osprey_ab_run.log"
: > "${LOG}"

run_one () {  # $1=fold  $2=tag(osprey|official)
  local fold="$1" tag="$2" extra=""
  [[ "$tag" == "osprey" ]] && extra="--benchmark_sequences osprey_sequences.json"
  echo "[$(date +%H:%M:%S)] === ${tag} fold-${fold} ===" | tee -a "${LOG}"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "${PY}" mrsnet.py benchmark --model "${MDIR}/fold-${fold}" --norm max ${extra} -vv \
    >> "${LOG}" 2>&1
  echo "[$(date +%H:%M:%S)] ${tag} fold-${fold} EXIT=$?" | tee -a "${LOG}"
}

# fold-0 osprey already done earlier; redo for uniformity + run official.
for fold in 0 1 2 3 4; do
  run_one "${fold}" osprey
  run_one "${fold}" official
done
echo "ALL DONE" | tee -a "${LOG}"
