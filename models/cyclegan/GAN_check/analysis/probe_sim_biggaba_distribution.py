#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare peak-ratio distributions between SIM (5-met random) and BigGABA OFF spectra.

For each metabolite ROI, compute max amplitude in magnitude domain.
Then compute pair-wise ratios (Cr/NAA, Glx/NAA, GluGln/NAA) per spectrum.
Print summary statistics for SIM vs BigGABA.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Repo root: this file sits at models/cyclegan/GAN_check/analysis/, so four levels up.
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from mrsnet.generative_data import build_biggaba  # noqa: E402
from mrsnet import dataset  # noqa: E402


ROI_DEFS = {
    'NAA':    (-2.12, -1.85),
    'Cr':     (-3.35, -2.85),
    'Glx':    (-3.90, -3.65),
    'GluGln': (-2.55, -2.15),
}


def magnitude(spec_2ch: np.ndarray) -> np.ndarray:
  """spec_2ch shape (..., 2, L) -> magnitude shape (..., L)."""
  return np.sqrt(spec_2ch[..., 0, :] ** 2 + spec_2ch[..., 1, :] ** 2)


def roi_mask(length: int, lo: float, hi: float) -> np.ndarray:
  ppm = np.linspace(-4.5, -1.0, length)
  return (ppm >= lo) & (ppm <= hi)


def peak_max_in_rois(spectra_2ch: np.ndarray) -> dict:
  """Returns dict: roi_name -> array of per-sample max magnitudes."""
  mag = magnitude(spectra_2ch)
  out = {}
  for name, (lo, hi) in ROI_DEFS.items():
    mask = roi_mask(mag.shape[-1], lo, hi)
    out[name] = mag[..., mask].max(axis=-1)  # (N,)
  return out


def summarize_distribution(arr: np.ndarray, name: str) -> str:
  return (f'{name:>14s}: n={len(arr):>5d} mean={arr.mean():.4f} '
          f'std={arr.std():.4f} median={np.median(arr):.4f} '
          f'p25={np.percentile(arr, 25):.4f} p75={np.percentile(arr, 75):.4f}')


def main() -> None:
  p = argparse.ArgumentParser()
  # 4096-sobol is the only SIM variant that still exists; the 2048 datasets
  # (random / biggaba_like) are retired. BigGABA sits beside the repo.
  p.add_argument('--sim_path',
                 default=str(ROOT / 'data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0'
                                  / 'Cr-GABA-Gln-Glu-NAA/megapress/sobol'
                                  / '1.0-adc_normal-0.0-0.03/10000-1'))
  p.add_argument('--biggaba_root',
                 default=str(ROOT.parent / 'data-biggaba' / 'processed_big_gaba'))
  p.add_argument('--target_spec_len', type=int, default=2048)
  p.add_argument('--n_sim', type=int, default=2000, help='subsample N from SIM for speed')
  args = p.parse_args()

  print('Loading SIM (clean)...')
  ds_sim = dataset.Dataset.load(args.sim_path, force_clean=True)
  sim_arr, _ = ds_sim.export(
      high_ppm=-4.5,
      low_ppm=-1.0,
      n_fft_pts=args.target_spec_len,
      acquisitions=['edit_off'],
      datatype=['real', 'imaginary'],
      normalise=True,  # match cyclegan training normalization
      export_concentrations=False,
      verbose=0,
  )
  sim = sim_arr[:, 0].astype(np.float32)  # (N, 2, L)
  if args.n_sim > 0 and len(sim) > args.n_sim:
    rng = np.random.default_rng(0)
    idx = rng.choice(len(sim), args.n_sim, replace=False)
    sim = sim[idx]
  print(f'  SIM shape: {sim.shape}')

  print('Loading BigGABA OFF...')
  _, bg_off = build_biggaba(args.biggaba_root, mode='off', target_len=args.target_spec_len, post_norm='max')
  print(f'  BigGABA OFF shape: {bg_off.shape}')

  print('\nComputing per-ROI peak max magnitudes...')
  sim_peaks = peak_max_in_rois(sim)
  bg_peaks = peak_max_in_rois(bg_off)

  print('\n=== Absolute peak magnitudes per ROI ===')
  for roi in ROI_DEFS:
    print(summarize_distribution(sim_peaks[roi], f'SIM {roi}'))
    print(summarize_distribution(bg_peaks[roi], f'BG  {roi}'))
    print()

  print('=== Peak ratios (X/NAA) per spectrum ===')
  for roi in ['Cr', 'Glx', 'GluGln']:
    sim_ratio = sim_peaks[roi] / (sim_peaks['NAA'] + 1e-8)
    bg_ratio = bg_peaks[roi] / (bg_peaks['NAA'] + 1e-8)
    print(summarize_distribution(sim_ratio, f'SIM {roi}/NAA'))
    print(summarize_distribution(bg_ratio, f'BG  {roi}/NAA'))
    # Compute distributional shift
    sim_mean, bg_mean = sim_ratio.mean(), bg_ratio.mean()
    rel_shift = (bg_mean - sim_mean) / (sim_mean + 1e-8) * 100
    print(f'    --> BG mean is {rel_shift:+.1f}% relative to SIM mean')
    print()


if __name__ == '__main__':
  main()
