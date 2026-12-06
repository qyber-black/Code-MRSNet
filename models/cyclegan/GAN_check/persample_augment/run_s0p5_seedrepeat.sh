#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Seed repeat of the s=0.5 optimum (seeds 1 and 2; seed 0 already = KFold_5-141).
# Confirms GABA 0.108 / 4-met 0.1376 is not export-seed luck. Sequential.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
for sd in 1 2; do
  echo "======== [$(date +%F_%T)] s=0.5 seed=${sd} start ========"
  STRENGTH=0.5 NOISE_SEED=${sd} ./models/cyclegan/GAN_check/persample_augment/run_persample_augment.sh
  echo "======== [$(date +%F_%T)] s=0.5 seed=${sd} done ========"
done
echo "S0P5_SEEDREPEAT_DONE"
