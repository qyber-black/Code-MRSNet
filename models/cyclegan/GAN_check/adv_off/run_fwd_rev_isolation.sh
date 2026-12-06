#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Forward vs reverse adversarial isolation (sequential to avoid GPU contention).
# fwd-only-OFF : sim->exp adv = 0, exp->sim adv = 1  (isolates the exported forward D)
# rev-only-OFF : sim->exp adv = 1, exp->sim adv = 0  (isolates the reverse D_sim coupling)
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "======== [$(date +%F_%T)] FWD-ONLY-OFF start ========"
RUN_TAG=cyc_5met_4096sobol_advFWDoff_off_seed123 \
  LAMBDA_ADV=0.0 LAMBDA_ADV_EXP_TO_SIM=1.0 \
  ./run_cyclegan_experiment.sh all
echo "======== [$(date +%F_%T)] FWD-ONLY-OFF done ========"

echo "======== [$(date +%F_%T)] REV-ONLY-OFF start ========"
RUN_TAG=cyc_5met_4096sobol_advREVoff_off_seed123 \
  LAMBDA_ADV=1.0 LAMBDA_ADV_EXP_TO_SIM=0.0 \
  ./run_cyclegan_experiment.sh all
echo "======== [$(date +%F_%T)] REV-ONLY-OFF done ========"
echo "ALL_ISOLATION_DONE"
