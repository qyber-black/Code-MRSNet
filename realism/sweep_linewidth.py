#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Sweep line broadening alone and re-measure the realism gap at each width.

The 2026-08-05 baseline found line width to be the dominant axis: clean SIM's NAA peak is 0.29x
the in-vivo width, and SIM carries 3.60x the high-frequency content. The second number is
suspected to be a CONSEQUENCE of the first rather than an independent axis. This sweep tests that,
and finds the sigma that matches in-vivo width.

Only broadening is applied -- `_smooth_channel` imported from `models/flow/data.py`, the same
operator `apply_synthetic_residual` uses, so a sigma found here transfers directly to
`line_broadening_sigma_min/max`. No phase, shift, gain, baseline or noise, so nothing else can
confound the reading. Broadening is a fixed linear convolution: it cannot move a peak or change
its integral, so concentration labels are preserved by construction.

Spectra are re-max-normalised after broadening, matching how BigGABA is loaded (post_norm='max');
otherwise the widened peak's lower height alone would shift every amplitude ratio.

    python realism/sweep_linewidth.py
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
from realism_gap_decomposition import AXES, magnitude, naa_fwhm_ppm  # noqa: E402
from two_sample_panel import mmd2_multiscale, reference_bandwidths  # noqa: E402

SCALES = (0.25, 1.0, 4.0, 16.0, 64.0)


def broaden(x: np.ndarray, sigma: float) -> np.ndarray:
  """(N, 2, L) -> broadened and re-max-normalised, using the physics operator itself."""
  if sigma <= 0:
    out = x.copy()
  else:
    out = np.stack([np.stack([_smooth_channel(s[0], sigma), _smooth_channel(s[1], sigma)])
                    for s in x])
  peak = np.abs(out).reshape(len(out), -1).max(axis=1)[:, None, None] + 1e-12
  return (out / peak).astype(np.float32)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  cache = ROOT / "outputs" / "cache" / "two_sample_panel"
  ap.add_argument("--real", default=str(cache / "biggaba_processed_big_gaba_off_2048.npy"))
  ap.add_argument("--sim", default=str(cache / "sim_10000-1_off_2048.npy"))
  ap.add_argument("--n", type=int, default=400)
  ap.add_argument("--sigmas", default="0,1,2,3,4,6,8,10,12,16")
  ap.add_argument("--n_perm", type=int, default=100)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  real = np.load(args.real)[: args.n].astype(np.float32)
  sim = np.load(args.sim)[: args.n].astype(np.float32)
  L = real.shape[-1]
  mr = magnitude(real)
  target_fwhm = float(np.median(naa_fwhm_ppm(mr, L)))
  print(f"in-vivo target: NAA FWHM {target_fwhm:.4f} ppm  (n={len(real)})\n")

  sigmas = [float(s) for s in args.sigmas.split(",")]
  R = real.reshape(len(real), -1)
  bw = reference_bandwidths(R, SCALES)
  print(f"bandwidths fixed on the reference alone: {['%.0f' % b for b in bw]}\n")
  head = f"{'sigma':>7}{'FWHM':>9}{'/real':>7}{'HF/real':>9}{'MM/real':>9}{'water':>8}{'base':>7}"
  print(head + "".join(f"{'MMDx%.2f' % s:>10}" for s in SCALES))
  print("-" * (len(head) + 10 * len(SCALES)))

  ref = {name: float(np.median(fn(mr, L, "area"))) for name, fn in AXES.items()
         if name != "NAA FWHM (ppm)"}
  rows = []
  for sg in sigmas:
    b = broaden(sim, sg)
    mb = magnitude(b)
    fw = float(np.median(naa_fwhm_ppm(mb, L)))
    mmd = mmd2_multiscale(R, b.reshape(len(b), -1), bw)
    got = {name: float(np.median(fn(mb, L, "area"))) for name, fn in AXES.items()
           if name != "NAA FWHM (ppm)"}
    r = {k: got[k] / ref[k] for k in ref}
    rows.append((sg, fw, mmd, r))
    print(f"{sg:>7.1f}{fw:>9.4f}{fw / target_fwhm:>7.2f}{r['HF residual RMS']:>9.2f}"
          f"{r['MM band 0.9-1.7']:>9.2f}{r['water tail 4.0-4.5']:>8.2f}"
          f"{r['baseline RMS']:>7.2f}" + "".join(f"{v:>10.4f}" for v in mmd))

  best_w = min(rows, key=lambda t: abs(t[1] - target_fwhm))
  print(f"\nwidth-matched at sigma={best_w[0]:.1f} (FWHM {best_w[1]:.4f} vs {target_fwhm:.4f})")
  print("\nA MMD column that MOVES with sigma resolves the change; one that sits still is\n"
        "saturated at that scale. Fine and coarse scales can disagree, and here they do --\n"
        "report the profile, not a single number.\n"
        "Caveat on MM/water/baseline: broadening smears peak energy INTO those bands, so their\n"
        "ratios rise without any component being added. They are not clean of the width axis.")


if __name__ == "__main__":
  main()
