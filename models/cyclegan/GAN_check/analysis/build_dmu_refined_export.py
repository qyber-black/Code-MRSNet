#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Build a Δμ-refined export: add the non-ROI mean-offset correction curve to a generator export.

2026-09-01 attention campaign (experiments/2026-09-c2st-attention/): ~90 % of the
generator exports' remaining C2ST detectability is the non-ROI mean offset
Δμ = mean(real MP-OFF) − mean(export OFF) — one fixed curve. This tool applies exactly that
refinement, export-side, no training: fake' = fake + Δμ on the non-ROI bins of edit_off only
(the ROI is concentration-bearing and stays bit-identical; edit_on is untouched, matching the
OFF-only construction of every corpus export).

Usage:
  build_dmu_refined_export.py --gen <gen_off.joblib> --out <out.joblib> \
      [--biggaba_pattern "megapress_csv/**/MP_EDIT_OFF.csv"] [--roi_ranges "..."]
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

ROI_RANGES = "3.95:3.65, 3.35:2.85, 2.55:1.80"


def _roi_mask(length: int, ranges_str: str) -> np.ndarray:
  """Same convention as build_band_swap_export.py (axis -4.5..-1.0, sign-agnostic bounds)."""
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


def load_real_pool(pattern: str, length: int) -> np.ndarray:
  """(N, 2, L) deduplicated real OFF pool, max-normalised — the same loading as
  realism/nonroi_mask_metrics._load_csv_set, duplicated to keep this tool import-light."""
  from mrsnet.generative_data import _fid_csv_to_2ch, apply_2ch_normalization
  root = Path(__file__).resolve().parents[4] / "data/data-biggaba/processed_big_gaba"
  out = []
  for p in sorted(glob.glob(str(root / pattern), recursive=True)):
    a = _fid_csv_to_2ch(p, length)
    if a is not None:
      out.append(np.asarray(a, np.float32))
  arr = apply_2ch_normalization(np.stack(out), "max")
  flat = arr.reshape(len(arr), -1)
  _, ui = np.unique(flat, axis=0, return_index=True)
  arr = arr[np.sort(ui)]
  print(f"real pool: {len(arr)} spectra after exact dedup ({pattern})")
  return arr.reshape(len(arr), 2, length)


def hf_split(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """(N, 2, L) -> (smooth, highpass) per channel, 9-bin moving mean (audit convention)."""
  sm = np.apply_along_axis(lambda t: np.convolve(t, np.ones(9) / 9, "same"), -1, x)
  return sm, x - sm


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--gen", required=True, help="generator export joblib (OFF)")
  ap.add_argument("--out", required=True)
  ap.add_argument("--biggaba_pattern", default="megapress_csv/**/MP_EDIT_OFF.csv",
                  help="real OFF pool (default MP-only, the 08-27 domain default)")
  ap.add_argument("--roi_ranges", default=ROI_RANGES)
  ap.add_argument("--texture_match", action="store_true",
                  help="after dmu, rescale the non-ROI highpass component (9-bin movmean "
                       "residual, ensemble-centred so the per-bin mean — and with it the dmu "
                       "exactness — is untouched) to the real pool's non-ROI hf RMS. Fixes "
                       "the 2-4x fine-texture overshoot the 09-01 feature audit measured.")
  args = ap.parse_args()

  gen = joblib.load(args.gen)
  if not (isinstance(gen, dict) and "edit_off" in gen):
    raise SystemExit(f"{args.gen}: expected a dict with edit_off, got {type(gen)}")
  g = np.asarray(gen["edit_off"], dtype=np.float32)
  length = g.shape[-1]
  roi = _roi_mask(length, args.roi_ranges)
  nr = ~roi

  real = load_real_pool(args.biggaba_pattern, length)
  real_mean = real.mean(0)
  g3 = g.reshape(len(g), 2, length)
  gen_mean = g3.mean(0)
  dmu = real_mean - gen_mean                                # (2, L)

  refined = g3 + np.where(nr, dmu, 0.0)[None]               # zero inside the ROI

  if args.texture_match:
    _, r_hf = hf_split(real)
    target_rms = float(np.sqrt((r_hf[..., nr] ** 2).mean()))
    sm, hf = hf_split(refined)
    cand_rms = float(np.sqrt((hf[..., nr] ** 2).mean()))
    scale = target_rms / cand_rms
    hf_mean = hf.mean(0, keepdims=True)                   # kept so the per-bin mean is exact
    shaped = sm + hf_mean + (hf - hf_mean) * scale
    refined = np.where(nr[None, None, :], shaped, refined)
    print(f"texture_match: non-ROI hf RMS {cand_rms:.5f} -> {target_rms:.5f} "
          f"(scale {scale:.3f}, ensemble-centred)")

  refined = refined.reshape(g.shape).astype(np.float32)

  roi_diff = float(np.abs((refined - g).reshape(len(g), 2, length)[..., roi]).max())
  if roi_diff != 0.0:
    raise SystemExit(f"ROI changed (max {roi_diff:.3e}) — bug, aborting")
  gap_before = float(np.abs((real_mean - gen_mean)[:, nr]).mean())
  new_mean = refined.reshape(len(g), 2, length).mean(0)
  gap_after = float(np.abs((real_mean - new_mean)[:, nr]).mean())
  print(f"edit_off: {len(g)} spectra; non-ROI bins {int(nr.sum())}/{length}; "
        f"ROI untouched (verified 0.0)")
  print(f"non-ROI mean |gap| to real: {gap_before:.5f} -> {gap_after:.6f}")

  out = dict(gen)
  out["edit_off"] = refined
  joblib.dump(out, args.out)
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
