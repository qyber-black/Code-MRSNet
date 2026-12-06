#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Probe T config, ONLY change: n_epochs 50 -> 200, to settle "is 50 enough / would longer help"
# permanently. warmup_cosine schedule: decay_start = ceil(0.4*200) = ep80, cosine anneal ep80->200.
# save_epoch_freq default 10 -> saves ep010..200. Benchmark back-half ladder (ep100/150/200) after.
# seed=123, all else identical to Probe T (weak-D, ROI inject, roi_mask D, detach cycle_exp).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
SIM=${PWD}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1

.venv/bin/python models/cyclegan/cyclegan_train_torch.py \
  --entry train --mode off \
  --sim_path "$SIM" \
  --target_spec_len 2048 --target_train_len 10000 --n_epochs 200 --batch_size 8 --seed 123 \
  --cyc_weak_discriminator --lr_D_sim 1e-5 --cyc_g_steps 2 \
  --cyc_lambda_cycle_exp 1.0 --cyc_detach_cycle_exp \
  --cyc_roi_noise_inject \
  --cyc_roi_noise_alpha 0.5 \
  --cyc_roi_noise_kernel 33 \
  --cyc_keep_roi_ppm_ranges "3.95:3.65, 3.35:2.85, 2.55:1.80" \
  --cyc_exp_discriminator_view roi_mask \
  --cyc_legacy_exp_tile_split \
  --train_result outputs/runs2/cyc_5met_4096sobol_roi_noise_inject_off_seed123_200ep
