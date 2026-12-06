#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prototype the two physics components the forward operator does not have, and measure them.

`apply_synthetic_residual` (models/flow/data.py:232) has broadening, phase, shift, gain, a random
spline baseline and noise. It has **no macromolecular resonances and no residual-water tail**, and
the 2026-08-05 width-matched measurement put those at 9% and 22% short of in-vivo respectively.

Components are prototyped HERE rather than edited into the Flow route so that nothing is ported
into shared model code until it is shown to help.

## What is being tuned, and what is the independent test

Each component has ONE amplitude scale, calibrated so its band energy matches the in-vivo median.
That part is circular by construction — a component built to close a band deficit will close it.
The honest test is the MMD profile, which is not what the amplitude was tuned against, and the
bands the component does not touch.

## Label preservation

Both components are ADDITIVE nuisance, not modifications of the metabolite signal, so the
concentration labels still describe the metabolite content exactly. They do change what a
quantifier has to learn to ignore — which is the point, since real spectra contain them. This is a
different claim from "the spectrum is unchanged" and should not be conflated with it.

    python realism/build_candidate.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.flow.data import _smooth_channel  # noqa: E402
from realism_gap_decomposition import AXES, PPM_HI, PPM_LO, magnitude, naa_fwhm_ppm  # noqa: E402
from two_sample_panel import mmd2_multiscale, reference_bandwidths  # noqa: E402

SCALES = (0.25, 1.0, 4.0, 16.0, 64.0)

# Macromolecule resonance positions in ppm, the conventional MM set quoted for short-TE brain
# spectra (M0.9, M1.2, M1.4, M1.7, M2.0, M2.3, M3.0). Widths are broad relative to metabolites.
# Relative amplitudes here are a flat-ish prior, NOT a published MM basis fit — the overall scale
# is calibrated below, but the shape is an assumption and is the weakest part of this prototype.
MM_PEAKS = [(0.90, 0.14, 1.00), (1.21, 0.12, 0.70), (1.38, 0.12, 0.60),
            (1.67, 0.12, 0.45), (2.04, 0.14, 0.85), (2.29, 0.14, 0.60), (3.00, 0.16, 0.55)]

WATER_PPM, WATER_WIDTH = 4.70, 0.55  # centre sits outside the 1.0-4.5 window; only its tail enters


def ppm_axis(length: int) -> np.ndarray:
  """Positive-ppm axis (the export stores it negated)."""
  return -np.linspace(PPM_LO, PPM_HI, length)


def mm_profile(length: int) -> np.ndarray:
  ppm = ppm_axis(length)
  out = np.zeros(length, dtype=np.float32)
  for centre, width, amp in MM_PEAKS:
    out += amp * np.exp(-0.5 * ((ppm - centre) / width) ** 2)
  return out / (out.max() + 1e-12)


def water_profile(length: int) -> np.ndarray:
  ppm = ppm_axis(length)
  out = 1.0 / (1.0 + ((ppm - WATER_PPM) / WATER_WIDTH) ** 2)  # Lorentzian tail
  return (out / (out.max() + 1e-12)).astype(np.float32)


def add_component(x: np.ndarray, profile: np.ndarray, scale: float, rng, jitter: float = 0.3,
                  imag_frac: float = 0.15) -> np.ndarray:
  """Add a per-sample-scaled additive component; imag_frac mirrors the spline-baseline convention."""
  amps = scale * (1.0 + rng.uniform(-jitter, jitter, size=len(x))).astype(np.float32)
  out = x.copy()
  out[:, 0] += amps[:, None] * profile[None, :]
  out[:, 1] += imag_frac * amps[:, None] * profile[None, :]
  return out


def broaden_persample(x: np.ndarray, lo: float, hi: float, rng) -> np.ndarray:
  out = np.empty_like(x)
  for i, s in enumerate(x):
    sg = rng.uniform(lo, hi)
    out[i] = np.stack([_smooth_channel(s[0], sg), _smooth_channel(s[1], sg)])
  return out


def renorm(x: np.ndarray) -> np.ndarray:
  peak = np.abs(x).reshape(len(x), -1).max(axis=1)[:, None, None] + 1e-12
  return (x / peak).astype(np.float32)


def calibrate(x: np.ndarray, profile: np.ndarray, axis_name: str, target: float, L: int,
              seed: int) -> float:
  """Bisect the amplitude scale until the axis median matches the in-vivo median."""
  lo, hi = 0.0, 2.0
  for _ in range(24):
    mid = 0.5 * (lo + hi)
    cand = renorm(add_component(x, profile, mid, np.random.default_rng(seed)))
    got = float(np.median(AXES[axis_name](magnitude(cand), L, "area")))
    if got < target:
      lo = mid
    else:
      hi = mid
  return 0.5 * (lo + hi)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  cache = ROOT / "outputs" / "cache" / "two_sample_panel"
  ap.add_argument("--real", default=str(cache / "biggaba_processed_big_gaba_off_2048.npy"))
  ap.add_argument("--sim", default=str(cache / "sim_10000-1_off_2048.npy"))
  ap.add_argument("--n", type=int, default=400)
  ap.add_argument("--sigma_lo", type=float, default=2.0)
  ap.add_argument("--sigma_hi", type=float, default=22.0)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  real = np.load(args.real)[: args.n].astype(np.float32)
  sim = np.load(args.sim)[: args.n].astype(np.float32)
  L = real.shape[-1]
  mr = magnitude(real)
  R = real.reshape(len(real), -1)
  bw = reference_bandwidths(R, SCALES)
  ref = {n: float(np.median(f(mr, L, "area"))) for n, f in AXES.items() if n != "NAA FWHM (ppm)"}

  base = renorm(broaden_persample(sim, args.sigma_lo, args.sigma_hi,
                                  np.random.default_rng(args.seed)))
  mm, water = mm_profile(L), water_profile(L)
  s_water = calibrate(base, water, "water tail 4.0-4.5", ref["water tail 4.0-4.5"], L, args.seed)
  s_mm = calibrate(base, mm, "MM band 0.9-1.7", ref["MM band 0.9-1.7"], L, args.seed)
  print(f"calibrated amplitudes: water {s_water:.4f}   MM {s_mm:.4f}\n")

  rng = lambda: np.random.default_rng(args.seed)  # noqa: E731
  cands = {
      "clean SIM": renorm(sim.copy()),
      "broadened U(%g,%g)" % (args.sigma_lo, args.sigma_hi): base,
      "  + water": renorm(add_component(base, water, s_water, rng())),
      "  + MM": renorm(add_component(base, mm, s_mm, rng())),
      "  + both": renorm(add_component(add_component(base, water, s_water, rng()),
                                       mm, s_mm, rng())),
  }

  head = f"{'candidate':<24}{'FWHM':>8}{'MM':>7}{'water':>7}{'base':>7}{'HF':>7}"
  print(head + "".join(f"{'MMDx%.2f' % s:>10}" for s in SCALES))
  print("-" * (len(head) + 10 * len(SCALES)))
  for name, cand in cands.items():
    m = magnitude(cand)
    fw = float(np.median(naa_fwhm_ppm(m, L))) / 0.1009
    r = {k: float(np.median(AXES[k](m, L, "area"))) / ref[k] for k in ref}
    v = mmd2_multiscale(R, cand.reshape(len(cand), -1), bw)
    print(f"{name:<24}{fw:>8.2f}{r['MM band 0.9-1.7']:>7.2f}"
          f"{r['water tail 4.0-4.5']:>7.2f}{r['baseline RMS']:>7.2f}"
          f"{r['HF residual RMS']:>7.2f}" + "".join(f"{x:>10.4f}" for x in v))

  print("\nBand ratios for a component that was calibrated to that band prove nothing — they were\n"
        "tuned to land at 1.00. The MMD columns and the untouched axes are the real evidence.")


if __name__ == "__main__":
  main()
