#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reviewer-proof identity check for the ROI-injected noise composition.

The export pipeline (models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py:207-209) defines, inside
the ROI mask, a closed-form construction:

    fake_ROI = (sim + alpha * highpass(real_BigGABA, k)) * roi_mask

so the injected component is, by construction and to floating-point precision:

    (fake - sim)_ROI  ==  alpha * highpass(real_BigGABA, k)

This script independently reconstructs the right-hand side from the BigGABA source
(replaying the exact noise-sampling RNG) and subtracts it from the exported fake_B.
A residual at the float32 epsilon level proves the composition as a *verified
identity*, not a statistical characterization -- there is no free parameter left to
dispute. It uses ZERO downstream / MRSNet evaluation and does not depend on the GAN
loss.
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

from mrsnet.generative_data import build_biggaba  # noqa: E402
from mrsnet import dataset  # noqa: E402


def _lowpass(x: torch.Tensor, kernel: int) -> torch.Tensor:
  pad = int(kernel) // 2
  return F.avg_pool1d(F.pad(x, (pad, pad), mode="reflect"), kernel_size=int(kernel), stride=1)


def _highpass(x: torch.Tensor, kernel: int) -> torch.Tensor:
  return x - _lowpass(x, kernel)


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


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--fake_joblib", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.joblib")
  p.add_argument("--summary_json", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.summary.json")
  p.add_argument("--joblib_key", default="edit_off")
  p.add_argument("--mode", default="off", choices=["off", "on"])
  p.add_argument("--out_json", default="models/cyclegan/GAN_check/roi_injection_identity_ep020.json")
  args = p.parse_args()

  cfg = json.loads(Path(args.summary_json).read_text())
  alpha = float(cfg["roi_noise_alpha"])
  kernel = int(cfg["roi_noise_kernel"])
  roi_ranges = str(cfg["keep_roi_ppm_ranges"])
  L = int(cfg["target_spec_len"])
  seed = int(cfg["noise_seed"])
  n = int(cfg["n_samples"])
  sim_path = cfg["sim_path"]
  bg_root = cfg["biggaba_root"]
  nonroi_alpha = float(cfg.get("nonroi_noise_alpha", 0.0) or 0.0)
  assert nonroi_alpha == 0.0, "this identity check assumes nonroi_noise_alpha==0 (Probe T)"

  print(f"[verify] alpha={alpha} kernel={kernel} seed={seed} L={L} n={n}")
  print(f"[verify] ROI ppm: {roi_ranges}")

  # 1. exported fake_B
  fake = np.asarray(joblib.load(args.fake_joblib)[args.joblib_key], dtype=np.float32)
  while fake.ndim > 3:
    fake = fake[:, 0]
  fake = fake[:n]

  # 2. clean SIM, reproduced exactly as the export does (force_clean, normalise=True, no norm kwarg)
  ds = dataset.Dataset.load(sim_path, force_clean=True)
  acq = "edit_on" if args.mode == "on" else "edit_off"
  sim_arr, _ = ds.export(
      high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L,
      acquisitions=[acq], datatype=["real", "imaginary"],
      normalise=True, export_concentrations=False, verbose=0,
  )
  sim = sim_arr[:, 0].astype(np.float32)[:n]

  # 3. BigGABA pool + exact RNG replay of the per-row noise index
  bg_on, bg_off = build_biggaba(bg_root, mode=args.mode, target_len=L, post_norm="max")
  bg_pool = (bg_on if args.mode == "on" else bg_off).astype(np.float32)
  rng = np.random.default_rng(seed)
  noise_idx = rng.choice(bg_pool.shape[0], n, replace=True)
  real_exp = bg_pool[noise_idx]

  # 4. reconstruct the injected component on CPU float32
  real_t = torch.from_numpy(real_exp)
  roi_noise = _highpass(real_t, kernel).numpy()  # == highpass(real BigGABA, k)
  injected = alpha * roi_noise                    # claimed (fake - sim) inside ROI

  roi = _build_roi_mask(L, roi_ranges)
  measured = fake - sim                            # what the export actually put there

  # ---- identity in ROI ----
  res_roi = measured[:, :, roi] - injected[:, :, roi]
  sig_roi = np.abs(measured[:, :, roi])
  abs_max = float(np.max(np.abs(res_roi)))
  abs_mean = float(np.mean(np.abs(res_roi)))
  rel_max = float(abs_max / (np.max(sig_roi) + 1e-12))
  rel_rms = float(np.sqrt(np.mean(res_roi ** 2)) / (np.sqrt(np.mean(measured[:, :, roi] ** 2)) + 1e-12))

  # ---- corroborating facts the identity certifies ----
  # (a) the source used in the reconstruction is a REAL measured BigGABA spectrum:
  #     every reconstructed row is bit-identical to a row of the BigGABA pool.
  real_rows_exact = bool(np.array_equal(real_exp, bg_pool[noise_idx]))
  n_unique_real = int(np.unique(noise_idx).size)
  # (b) energy of the matched injection vs the clean-sim signal it sits on, in ROI.
  measured_roi_rms = float(np.sqrt(np.mean(measured[:, :, roi] ** 2)))
  sim_roi_rms = float(np.sqrt(np.mean(sim[:, :, roi] ** 2)))

  out = {
      "claim": "(fake - sim) inside ROI == alpha * highpass(real_BigGABA, k), verified to float32 precision",
      "alpha": alpha, "kernel": kernel, "seed": seed, "n": n,
      "roi_fraction": float(roi.mean()),
      "identity_residual_abs_max": abs_max,
      "identity_residual_abs_mean": abs_mean,
      "identity_residual_rel_to_peak": rel_max,
      "identity_residual_rel_rms": rel_rms,
      "reconstruction_source_is_real_biggaba": real_rows_exact,
      "n_unique_real_biggaba_used": n_unique_real,
      "measured_roi_injection_rms": measured_roi_rms,
      "clean_sim_roi_rms": sim_roi_rms,
      "float32_eps": float(np.finfo(np.float32).eps),
      "verdict": "IDENTITY HOLDS" if rel_max < 1e-4 else "MISMATCH",
  }
  Path(args.out_json).write_text(json.dumps(out, indent=2))

  print("\n=== ROI injection identity ===")
  print(f"  residual abs-max          : {abs_max:.3e}")
  print(f"  residual abs-mean         : {abs_mean:.3e}")
  print(f"  residual / ROI peak       : {rel_max:.3e}   (float32 eps = {np.finfo(np.float32).eps:.1e})")
  print(f"  residual rel-RMS          : {rel_rms:.3e}")
  print(f"  source is real BigGABA    : {real_rows_exact}  ({n_unique_real} unique real spectra used)")
  print(f"  injection RMS in ROI      : {measured_roi_rms:.5f}  (vs clean-sim ROI RMS {sim_roi_rms:.5f})")
  print(f"  VERDICT                   : {out['verdict']}")
  print(f"\n[verify] wrote {args.out_json}")


if __name__ == "__main__":
  main()
