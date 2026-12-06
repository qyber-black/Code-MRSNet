#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Test Q on (a) own training distribution and (b) cross-domain BigGABA real_exp.

The cross-domain test is critical: if Q gives wildly different predictions on real_exp
vs sim, it's not safe to use as a training-time concentration loss on fake_exp (which
should converge somewhere between sim and real_exp distributions).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# Repo root: this file sits at models/cyclegan/GAN_check/analysis/, so four levels up.
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from mrsnet.generative_data import build_biggaba, build_sim_reg_arrays  # noqa: E402
from mrsnet import dataset  # noqa: E402
from models.reg.learnable_quantizer_1d import load_learnable_quantizer  # noqa: E402


def main() -> None:
  Q_CKPT = 'runs/qnet_off_biggabalike_v1/OFF_QNET_best.pth'
  # 4096-sobol is the only SIM variant that still exists; the 2048 datasets
  # (random / biggaba_like) are retired. BigGABA sits beside the repo.
  SIM_PATH = str(ROOT / 'data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0'
                      / 'Cr-GABA-Gln-Glu-NAA/megapress/sobol'
                      / '1.0-adc_normal-0.0-0.03/10000-1')
  BIGGABA_ROOT = str(ROOT.parent / 'data-biggaba' / 'processed_big_gaba')

  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  print(f'Loading Q from {Q_CKPT} on {device}...')
  Q = load_learnable_quantizer(Q_CKPT, device=device)
  Q.eval()

  print('=== Test 1: Q on own SIM (biggaba_like, noisy, via build_sim_reg_arrays like training) ===')
  ds, _on, _con, sim, conc = build_sim_reg_arrays(
      SIM_PATH, 'off', 2048,
      force_clean=False, normalise=False, norm='none',
  )
  metabolites = ds.metabolites
  sim = sim.astype(np.float32)
  conc = conc.astype(np.float32)
  rng = np.random.default_rng(0)
  idx = rng.choice(len(sim), min(2000, len(sim)), replace=False)
  sim, conc = sim[idx], conc[idx]
  with torch.no_grad():
    pred_sim = Q.estimate_concentrations(torch.from_numpy(sim).to(device)).cpu().numpy()
  print(f'  pred range: min={pred_sim.min():.4f} max={pred_sim.max():.4f}')
  for i, m in enumerate(metabolites):
    mae = np.abs(pred_sim[:, i] - conc[:, i]).mean()
    print(f'  {m:>5s}: MAE={mae:.4f}  true_mean={conc[:, i].mean():.3f} pred_mean={pred_sim[:, i].mean():.3f}')

  print('\n=== Test 2: Q on BigGABA real_exp (cross-domain) ===')
  _, bg_off = build_biggaba(BIGGABA_ROOT, mode='off', target_len=2048, post_norm='max')
  print(f'  BigGABA shape: {bg_off.shape}')
  with torch.no_grad():
    pred_bg = Q.estimate_concentrations(torch.from_numpy(bg_off).to(device)).cpu().numpy()
  print(f'  pred range: min={pred_bg.min():.4f} max={pred_bg.max():.4f}')
  print(f'  per-metabolite predictions on BigGABA real_exp (no ground truth, just statistics):')
  for i, m in enumerate(metabolites):
    print(f'  {m:>5s}: pred_mean={pred_bg[:, i].mean():.3f}  std={pred_bg[:, i].std():.3f}  '
          f'min={pred_bg[:, i].min():.3f}  max={pred_bg[:, i].max():.3f}')

  print('\n=== Test 3: Compare distributions (sim vs BigGABA predictions) ===')
  print(f'  {"metabolite":>10s} | {"sim_pred_mean":>14s} | {"bg_pred_mean":>14s} | {"shift_%":>10s}')
  for i, m in enumerate(metabolites):
    sim_mean = pred_sim[:, i].mean()
    bg_mean = pred_bg[:, i].mean()
    shift = (bg_mean - sim_mean) / (sim_mean + 1e-8) * 100
    print(f'  {m:>10s} | {sim_mean:14.4f} | {bg_mean:14.4f} | {shift:+9.1f}%')

  print('\n=== Interpretation ===')
  print('If sim_pred_mean and bg_pred_mean are close (within ~30%), Q sees similar concentrations')
  print('in both domains → safe to use as training constraint on fake_exp.')
  print('If they differ a lot (>50%), Q is biased toward training distribution → unsafe.')


if __name__ == '__main__':
  main()
