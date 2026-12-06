#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Decompose the SIM -> real realism gap by spectral band and by physical axis.

`tools/two_sample_panel.py` answers "can anything tell these apart" and returns one aggregate
number (MMD^2 = 1.0953 for clean SIM vs BigGABA). That number cannot say WHICH physical property
is responsible, so it cannot tell you what to fix. This script splits it two ways:

  A. per-band MMD^2   -- which ppm regions carry the gap
  B. per-axis scalars -- which physical property differs, each one mapping to a knob in
                         models/flow/data.py:232 apply_synthetic_residual (or to a component
                         that operator does not have at all)

Both read the cached export matrices written by two_sample_panel.py, so this is seconds, not the
~40 min the SIM joblib deserialisation costs.

    python tools/realism_gap_decomposition.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from two_sample_panel import mmd_permutation  # noqa: E402

PPM_LO, PPM_HI = -4.5, -1.0

# Metabolite / nuisance bands in conventional positive ppm; the export axis is negative.
BANDS = [
    ("MM 0.9-1.7", 0.90, 1.70),
    ("NAA 1.9-2.1", 1.90, 2.10),
    ("Glx 2.1-2.5", 2.10, 2.50),
    ("GABA 2.8-3.1", 2.80, 3.10),
    ("Cr 3.0 / Cho 3.2", 3.00, 3.30),
    ("mI+Glx 3.4-3.8", 3.40, 3.80),
    ("Cr 3.9", 3.85, 4.00),
    ("water tail 4.0-4.5", 4.00, 4.50),
]


def band_mask(lo_ppm: float, hi_ppm: float, length: int) -> np.ndarray:
  """Bins covering [lo_ppm, hi_ppm] given as positive ppm, on the negative export axis."""
  ppm = np.linspace(PPM_LO, PPM_HI, length)
  return (ppm >= -hi_ppm) & (ppm <= -lo_ppm)


def magnitude(x: np.ndarray) -> np.ndarray:
  """(N, 2, L) real/imag -> (N, L) magnitude."""
  return np.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2)


def lowpass(mag: np.ndarray, kernel: int = 65) -> np.ndarray:
  pad = kernel // 2
  padded = np.pad(mag, ((0, 0), (pad, pad)), mode="reflect")
  win = np.ones(kernel, dtype=np.float32) / kernel
  return np.stack([np.convolve(row, win, mode="valid") for row in padded])


# --------------------------------------------------------------------------- physical axes

def naa_fwhm_ppm(mag: np.ndarray, length: int) -> np.ndarray:
  """Full width at half maximum of the NAA peak, in ppm, per sample."""
  m = band_mask(1.80, 2.25, length)
  idx = np.flatnonzero(m)
  ppm_per_bin = (PPM_HI - PPM_LO) / (length - 1)
  out = np.empty(len(mag), dtype=np.float32)
  for i, row in enumerate(mag[:, m]):
    peak = row.max()
    if peak <= 0:
      out[i] = np.nan
      continue
    out[i] = np.count_nonzero(row >= 0.5 * peak) * ppm_per_bin
  _ = idx
  return out


def naa_reference(mag: np.ndarray, length: int, norm: str) -> np.ndarray:
  """Per-sample amplitude reference.

  `peak` (NAA peak HEIGHT) is the intuitive choice and is WRONG here: SIM's lines are ~3.5x
  narrower than in-vivo, so for the same signal its peak is ~2.1x taller, and every ratio taken
  against it is deflated by that factor. Measured: peak-normalised MM/water/baseline all land at
  0.30-0.37 of real, but under `area` the same quantities are 0.66-0.79 -- about half the
  apparent deficit was the normaliser, not the spectrum. `area` (integral over the NAA band) is
  invariant to line width and is the default.
  """
  naa = band_mask(1.90, 2.10, length)
  if norm == "peak":
    return mag[:, naa].max(axis=1) + 1e-12
  return (mag[:, naa].sum(axis=1) + 1e-12) / naa.sum()


def band_energy_ratio(mag: np.ndarray, lo: float, hi: float, length: int,
                      norm: str = "area") -> np.ndarray:
  """RMS in a band relative to the NAA reference -- a scale-free amplitude measure."""
  b = band_mask(lo, hi, length)
  return np.sqrt(np.mean(mag[:, b] ** 2, axis=1)) / naa_reference(mag, length, norm)


def baseline_rms(mag: np.ndarray, length: int, norm: str = "area") -> np.ndarray:
  """RMS of the smooth (low-pass) component outside the metabolite ROIs."""
  roi = np.zeros(length, dtype=bool)
  for lo, hi in ((1.80, 2.55), (2.85, 3.35), (3.65, 3.95)):
    roi |= band_mask(lo, hi, length)
  low = lowpass(mag)
  return np.sqrt(np.mean(low[:, ~roi] ** 2, axis=1)) / naa_reference(mag, length, norm)


def hf_rms(mag: np.ndarray, length: int, norm: str = "area") -> np.ndarray:
  """RMS of the high-frequency residual (magnitude minus its low-pass)."""
  return np.sqrt(np.mean((mag - lowpass(mag)) ** 2, axis=1)) / naa_reference(mag, length, norm)


AXES = {
    "NAA FWHM (ppm)": lambda m, L, _n: naa_fwhm_ppm(m, L),
    "MM band 0.9-1.7": lambda m, L, n: band_energy_ratio(m, 0.90, 1.70, L, n),
    "water tail 4.0-4.5": lambda m, L, n: band_energy_ratio(m, 4.00, 4.50, L, n),
    "baseline RMS": baseline_rms,
    "HF residual RMS": hf_rms,
}


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  cache = Path(__file__).resolve().parents[1] / "outputs" / "cache" / "two_sample_panel"
  ap.add_argument("--real", default=str(cache / "biggaba_processed_big_gaba_off_2048.npy"))
  ap.add_argument("--fake", default=str(cache / "sim_10000-1_off_2048.npy"))
  ap.add_argument("--label", default="clean_SIM")
  ap.add_argument("--n", type=int, default=400)
  ap.add_argument("--n_perm", type=int, default=200)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  real = np.load(args.real)[: args.n].astype(np.float32)
  fake = np.load(args.fake)[: args.n].astype(np.float32)
  L = real.shape[-1]
  print(f"real {real.shape}  {args.label} {fake.shape}\n")

  total = mmd_permutation(real.reshape(len(real), -1), fake.reshape(len(fake), -1),
                          n_perm=args.n_perm, seed=args.seed)["mmd2"]
  print("A. WHERE the gap lives -- MMD^2 restricted to each band")
  print(f"{'band':<22}{'MMD2':>10}{'vs total':>10}")
  print("-" * 42)
  print(f"{'WHOLE SPECTRUM':<22}{total:>10.4f}{'100%':>10}")
  for name, lo, hi in BANDS:
    m = band_mask(lo, hi, L)
    r = real[:, :, m].reshape(len(real), -1)
    f = fake[:, :, m].reshape(len(fake), -1)
    v = mmd_permutation(r, f, n_perm=args.n_perm, seed=args.seed)["mmd2"]
    print(f"{name:<22}{v:>10.4f}{v / total * 100:>9.0f}%")

  print("\nB. WHAT differs -- per-sample physical summaries")
  print("   (amplitude axes normalised by NAA AREA, which is line-width invariant;")
  print("    the peak-height ratio is shown too, to expose how much it is confounded)")
  print(f"{'axis':<22}{'real med':>10}{'SIM med':>10}{'SIM/real':>10}{'W1':>10}{'(peak-norm)':>13}")
  print("-" * 75)
  mr, mf = magnitude(real), magnitude(fake)
  for name, fn in AXES.items():
    a, b = fn(mr, L, "area"), fn(mf, L, "area")
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    med_a, med_b = float(np.median(a)), float(np.median(b))
    pa, pb = fn(mr, L, "peak"), fn(mf, L, "peak")
    pa, pb = pa[np.isfinite(pa)], pb[np.isfinite(pb)]
    peak_ratio = float(np.median(pb)) / float(np.median(pa))
    print(f"{name:<22}{med_a:>10.4f}{med_b:>10.4f}{med_b / med_a:>10.2f}"
          f"{wasserstein_distance(a, b):>10.4f}{peak_ratio:>13.2f}")

  print("\nSIM/real = 1.00 means that axis already matches; far from 1.00 is a gap.")


if __name__ == "__main__":
  main()
