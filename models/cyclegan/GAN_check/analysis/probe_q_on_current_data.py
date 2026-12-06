#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Verify Q checkpoint MAE on current CycleGAN SIM data (biggaba_like_independent_naa1, noise 0.03).

Q was trained on (random, noise 0.1, 4096-source). Current data differs in all three.
Test if Q is still useful, or if we need to retrain.
"""

from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mrsnet import dataset  # noqa: E402
from mrsnet.gan_torch.learnable_quantizer_1d import load_learnable_quantizer  # noqa: E402


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument('--q_ckpt', default='runs/qnet_off/OFF_QNET_best.pth')
  p.add_argument('--sim_path', default=_REPO + '/data/sim-spectra/fid-a-2d_2000_2048/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/biggaba_like_independent_naa1/1.0-adc_normal-0.0-0.03/10000-1')
  p.add_argument('--target_spec_len', type=int, default=2048)
  p.add_argument('--n_samples', type=int, default=1000)
  args = p.parse_args()

  device = torch.device('cpu')
  print(f'Loading Q from {args.q_ckpt}...')
  Q = load_learnable_quantizer(args.q_ckpt, device=device)
  Q.eval()

  print(f'Loading SIM data from {args.sim_path}...')
  ds = dataset.Dataset.load(args.sim_path, force_clean=False)  # noisy, matching cyclegan input
  metabolites = ds.metabolites
  print(f'Metabolites: {metabolites}')

  sim_arr, conc_arr = ds.export(
      high_ppm=-4.5, low_ppm=-1.0,
      n_fft_pts=args.target_spec_len,
      acquisitions=['edit_off'],
      datatype=['real', 'imaginary'],
      normalise=True,
      export_concentrations=True,
      verbose=0,
  )
  sim = sim_arr[:, 0].astype(np.float32)  # (N, 2, L)
  conc = conc_arr.astype(np.float32)  # (N, M)

  # Subsample
  if args.n_samples > 0 and len(sim) > args.n_samples:
    rng = np.random.default_rng(0)
    idx = rng.choice(len(sim), args.n_samples, replace=False)
    sim = sim[idx]
    conc = conc[idx]
  print(f'Eval set: {sim.shape}, conc range per metabolite:')
  for i, m in enumerate(metabolites):
    print(f'  {m}: min={conc[:,i].min():.4f} max={conc[:,i].max():.4f} mean={conc[:,i].mean():.4f}')

  print('\nRunning Q...')
  with torch.no_grad():
    x = torch.from_numpy(sim).to(device)
    pred = Q.estimate_concentrations(x).cpu().numpy()

  print(f'\nPrediction range: min={pred.min():.4f} max={pred.max():.4f}')

  # Per-metabolite MAE
  mae_per = np.abs(pred - conc).mean(axis=0)
  print('\nPer-metabolite MAE:')
  for i, m in enumerate(metabolites):
    print(f'  {m:>5s}: {mae_per[i]:.4f}  (vs original training MAE ~0.04-0.13)')

  overall_mae = np.abs(pred - conc).mean()
  print(f'\nOverall MAE: {overall_mae:.4f}')
  print(f'(Q best on training data: 0.0374)')

  # Check sample-level: pick a few random samples
  print('\nSample predictions (first 5 samples):')
  for i in range(min(5, len(sim))):
    true_str = ' '.join([f'{c:.3f}' for c in conc[i]])
    pred_str = ' '.join([f'{p:.3f}' for p in pred[i]])
    print(f'  true: [{true_str}]')
    print(f'  pred: [{pred_str}]')


if __name__ == '__main__':
  main()
