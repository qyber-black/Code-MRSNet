#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exact operator decomposition of the NON-ROI learned transform.

Non-ROI is deterministic: delta = G(sim) - sim depends on sim alone (proven by
verify_nonroi_no_injected_noise.py). So its *composition* is not a noise question but
an operator question: what is the deterministic map G made of? This script gives an
EXACT additive decomposition of the non-ROI delta over the actual exported dataset
(least-squares residuals are exact for this finite set, not statistical estimates):

    delta = m        (fixed per-bin template, sample-INDEPENDENT)
          + L        (per-bin LINEAR-in-SIM part: best diagonal operator on centered SIM)
          + N        (NONLINEAR residual: everything the above two cannot explain)

The three energies are orthogonal and sum to 100% of ||delta||^2. Each is also split
by frequency band (octave-ish), all deterministic. No downstream / loss involved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mrsnet import dataset  # noqa: E402


def _build_roi_mask(length: int, ranges_str: str) -> np.ndarray:
  ppm = np.linspace(-4.5, -1.0, length)
  mask = np.zeros(length, dtype=bool)
  for part in (ranges_str or "").split(","):
    part = part.strip()
    if ":" not in part:
      continue
    lo, hi = (float(x.strip()) for x in part.split(":", 1))
    if lo > 0.0 and hi > 0.0:
      lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


def _ss(x: np.ndarray) -> float:
  return float(np.sum(x.astype(np.float64) ** 2))


def _band_energy(delta_full: np.ndarray, nonroi: np.ndarray) -> dict:
  """Exact energy of delta in successive low-pass residual bands (box kernels)."""
  x = torch.from_numpy(delta_full)
  bands = {}
  prev = x
  kernels = [129, 65, 33, 17, 9]  # coarse -> fine cutoffs
  remaining = x.clone()
  total = _ss(delta_full[:, :, nonroi])
  cum_low = torch.zeros_like(x)
  last_low = x
  out = {}
  for k in kernels:
    pad = k // 2
    low = F.avg_pool1d(F.pad(x, (pad, pad), mode="reflect"), kernel_size=k, stride=1)
    band = last_low - low  # energy between this cutoff and the previous (finer detail added)
    out[f"band_above_k{k}"] = _ss(band.numpy()[:, :, nonroi]) / (total + 1e-30)
    last_low = low
  out["band_below_k129_lowest"] = _ss(last_low.numpy()[:, :, nonroi]) / (total + 1e-30)
  return out


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--fake_joblib", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.joblib")
  p.add_argument("--summary_json", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.summary.json")
  p.add_argument("--joblib_key", default="edit_off")
  p.add_argument("--mode", default="off", choices=["off", "on"])
  p.add_argument("--out_json", default="models/cyclegan/GAN_check/nonroi_transform_decomp_ep020.json")
  args = p.parse_args()

  cfg = json.loads(Path(args.summary_json).read_text())
  L = int(cfg["target_spec_len"]); roi_ranges = str(cfg["keep_roi_ppm_ranges"])
  sim_path = cfg["sim_path"]; n = int(cfg["n_samples"])

  fake = np.asarray(joblib.load(args.fake_joblib)[args.joblib_key], dtype=np.float32)
  while fake.ndim > 3:
    fake = fake[:, 0]
  fake = fake[:n]

  ds = dataset.Dataset.load(sim_path, force_clean=True)
  acq = "edit_on" if args.mode == "on" else "edit_off"
  sim_arr, _ = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=[acq],
                         datatype=["real", "imaginary"], normalise=True,
                         export_concentrations=False, verbose=0)
  sim = sim_arr[:, 0].astype(np.float32)[:n]

  roi = _build_roi_mask(L, roi_ranges)
  nonroi = ~roi
  delta_full = (fake - sim).astype(np.float64)

  # restrict to non-ROI bins: shapes (N, C, Lnr)
  d = delta_full[:, :, nonroi]
  s = sim[:, :, nonroi].astype(np.float64)
  N = d.shape[0]
  total = _ss(d)

  # 1. fixed per-(channel,bin) template m: sample-independent component
  m = d.mean(axis=0, keepdims=True)                      # (1, C, Lnr)
  E_mean = (N * _ss(m)) / total                          # ||m broadcast||^2 / total  (orthogonal)
  d_c = d - m                                            # centered delta (zero sample-mean)
  s_c = s - s.mean(axis=0, keepdims=True)                # centered sim

  # 2. per-(channel,bin) diagonal LINEAR operator: b * s_c   (lower bound on linear explainability)
  num = (d_c * s_c).sum(axis=0)                          # (C, Lnr)
  den = (s_c * s_c).sum(axis=0) + 1e-30
  b = num / den                                          # per-bin slope
  L_fit = b[None, :, :] * s_c                            # fitted linear part
  E_lin = _ss(L_fit) / total

  # 3. nonlinear residual
  resid = d_c - L_fit
  E_nonlin = _ss(resid) / total

  # frequency band split of the whole non-ROI delta (exact)
  bands = _band_energy(delta_full, nonroi)

  # how concentrated the fixed template is: its own low-freq fraction
  out = {
      "claim": "exact orthogonal decomposition of non-ROI G(sim)-sim over the exported dataset",
      "n_samples": N, "nonroi_fraction": float(nonroi.mean()),
      "E_fixed_template": E_mean,
      "E_linear_in_sim": E_lin,
      "E_nonlinear_residual": E_nonlin,
      "E_content_dependent_total": E_lin + E_nonlin,
      "sum_check": E_mean + E_lin + E_nonlin,
      "frequency_bands_of_total_delta": bands,
      "template_rms": float(np.sqrt(np.mean(m ** 2))),
      "delta_rms_nonroi": float(np.sqrt(np.mean(d ** 2))),
  }
  Path(args.out_json).write_text(json.dumps(out, indent=2))

  print("\n=== EXACT decomposition of non-ROI delta = G(sim) - sim ===")
  print(f"  fixed template (content-independent) : {E_mean*100:6.2f}%")
  print(f"  linear-in-SIM (per-bin diagonal)     : {E_lin*100:6.2f}%")
  print(f"  nonlinear residual                   : {E_nonlin*100:6.2f}%")
  print(f"  --------------------------------------------------")
  print(f"  sum (must be 100%)                   : {(E_mean+E_lin+E_nonlin)*100:6.2f}%")
  print(f"  content-dependent total (lin+nonlin) : {(E_lin+E_nonlin)*100:6.2f}%")
  print("\n  frequency bands of total non-ROI delta (fraction of energy):")
  for k, v in bands.items():
    print(f"    {k:<22}: {v*100:6.2f}%")
  print(f"\n[decomp] wrote {args.out_json}")


if __name__ == "__main__":
  main()
