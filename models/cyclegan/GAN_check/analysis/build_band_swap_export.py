#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Localise which non-ROI ppm segment carries the generator's Glu regression.

The per-sample paste and the CycleGAN export are **bit-identical inside the ROI** (verified:
max |diff| = 0 on every metabolite peak), so every downstream difference between them comes
from the non-ROI region. Their non-ROI difference is not concentrated in one place — it splits
roughly 33 / 22 / 12 / 33 percent across the four non-ROI segments — so a single guessed band
cannot be tested. This script swaps **one segment at a time** from the paste into the generator
export, leaving everything else (and the whole ROI) untouched.

Endpoints are already measured, and they bracket the screen:
  0 %  swapped = the generator export itself   (rev-off seed 42: Glu 0.1518)
  100 % swapped = the per-sample paste          (Glu 0.1280)

Usage:
  build_band_swap_export.py --gen <gen.joblib> --paste <paste.joblib> \
      --segment {highfield,gap_365_335,gap_285_255,lowfield,all} --out <out.joblib>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np


def _roi_mask(length: int, ranges_str: str) -> np.ndarray:
  """ROI boolean mask over the ppm axis.

  Copied rather than imported from build_hybrid_nonroi_export.py: that module runs its whole
  one-off analysis at import time, so importing it here would execute an unrelated script.
  The convention (axis -4.5..-1.0, sign-agnostic bounds) is kept identical on purpose.
  """
  ppm = np.linspace(-4.5, -1.0, length)
  mask = np.zeros(length, bool)
  for part in (ranges_str or "").split(","):
    if ":" not in part:
      continue
    lo, hi = (float(x) for x in part.split(":", 1))
    if lo > 0 and hi > 0:
      lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


# Probe T ROI windows; the same string the training and export paths use.
ROI_RANGES = "3.95:3.65, 3.35:2.85, 2.55:1.80"

# Non-ROI segments, named by what they sit between. Bounds are in positive ppm.
SEGMENTS = {
    "highfield":   (3.95, 4.50),   # above the Cr 3.93 / Glu 3.75 window
    "gap_365_335": (3.35, 3.65),   # between that window and the Cr 3.03 / GABA 3.01 window
    "gap_285_255": (2.55, 2.85),   # between the Cr 3.03 window and the GABA 2.28 window
    "lowfield":    (1.00, 1.80),   # below the GABA 2.28 / NAA 2.01 window
}


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--gen", required=True, help="generator export joblib (the base)")
  ap.add_argument("--paste", required=True, help="per-sample paste joblib (the donor)")
  ap.add_argument("--segment", required=True, choices=list(SEGMENTS) + ["all"])
  ap.add_argument("--out", required=True)
  ap.add_argument("--roi_ranges", default=ROI_RANGES)
  args = ap.parse_args()

  gen = joblib.load(args.gen)
  paste = joblib.load(args.paste)
  keys = sorted(set(gen) & set(paste))
  if not keys:
    raise SystemExit(f"no shared keys between the two joblibs: {sorted(gen)} vs {sorted(paste)}")

  out = dict(gen)
  for key in keys:
    g = np.asarray(gen[key], dtype=np.float32)
    p = np.asarray(paste[key], dtype=np.float32)
    if g.shape != p.shape:
      raise SystemExit(f"{key}: shape mismatch {g.shape} vs {p.shape}")
    length = g.shape[-1]

    roi = _roi_mask(length, args.roi_ranges)
    ppm = np.linspace(4.5, 1.0, length)

    # Alignment proof: the two exports must agree bit-for-bit inside the ROI. If they do
    # not, they were not built from the same SIM ordering / injection and any swap between
    # them would be meaningless.
    roi_diff = float(np.abs(g[..., roi] - p[..., roi]).max())
    if roi_diff != 0.0:
      raise SystemExit(f"{key}: exports differ inside the ROI (max {roi_diff:.3e}); not aligned")

    if args.segment == "all":
      swap = ~roi
    else:
      lo, hi = SEGMENTS[args.segment]
      swap = (~roi) & (ppm >= lo) & (ppm <= hi)

    blended = g.copy()
    blended[..., swap] = p[..., swap]
    out[key] = blended

    changed = float(np.abs(blended - g).mean())
    print(f"  {key}: swapped {int(swap.sum())}/{length} points "
          f"({args.segment}); ROI untouched (verified 0.0); mean|Δ| = {changed:.5f}")

  joblib.dump(out, args.out)
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
