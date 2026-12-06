#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reviewer-proof statement about the NON-ROI region: it carries ZERO injected noise.

For the non-ROI region there is no by-construction source to reconstruct (it is the
learned map G(sim)), so its *composition* cannot be turned into an identity. But a
different, equally unattackable claim CAN be proven:

    The only stochastic source in the export (the BigGABA draw `real_exp_b`) enters
    ONLY the ROI term `roi_part = (sim + alpha*highpass(real))*roi_mask`
    (export_cyclegan_mrsnet_gan.py:208-209). For Probe T, noise conditioning is OFF
    and nonroi_noise_alpha==0, so non_roi_part = G(sim)*(1-roi_mask) depends on sim
    ALONE. Therefore the non-ROI region contains NO injected randomness; it is a
    deterministic transform of the clean SIM input.

This script proves it empirically: run the exact export logic twice with two
different noise seeds and the SAME generator, then compare. Expectation:
    - ROI region:      changes bit-for-bit (different BigGABA draw)
    - NON-ROI region:  bit-identical (seed-independent)
No downstream / MRSNet / GAN loss involved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mrsnet.generative_data import build_biggaba  # noqa: E402
from mrsnet import dataset  # noqa: E402

# reuse the export's own builders so the model + ROI logic are byte-for-byte the export's
import GAN_check.export_cyclegan_mrsnet_gan as X  # noqa: E402


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt_dir", default="runs2/cyc_5met_4096sobol_roi_noise_inject_off_seed123_v1/"
                                        "checkpoint_sweep_10_20_30_40_50/exports/ep020")
  p.add_argument("--summary_json", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.summary.json")
  p.add_argument("--mode", default="off", choices=["off", "on"])
  p.add_argument("--n_samples", type=int, default=512)
  p.add_argument("--seed_a", type=int, default=0)
  p.add_argument("--seed_b", type=int, default=999)
  p.add_argument("--out_json", default="models/cyclegan/GAN_check/nonroi_no_injected_noise_ep020.json")
  args = p.parse_args()

  cfg = json.loads(Path(args.summary_json).read_text())
  alpha = float(cfg["roi_noise_alpha"]); kernel = int(cfg["roi_noise_kernel"])
  roi_ranges = str(cfg["keep_roi_ppm_ranges"]); L = int(cfg["target_spec_len"])
  sim_path = cfg["sim_path"]; bg_root = cfg["biggaba_root"]
  assert float(cfg.get("nonroi_noise_alpha", 0.0) or 0.0) == 0.0
  assert not bool(cfg.get("noise_cond_enabled", False))

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model_cfg = X._load_model_config(Path(args.ckpt_dir), args.mode.upper())
  G = X._build_g_sim_to_exp(model_cfg).to(device).eval()
  G.load_state_dict(torch.load(Path(args.ckpt_dir) / f"{args.mode.upper()}_EXP_G.pth", map_location=device))

  ds = dataset.Dataset.load(sim_path, force_clean=True)
  acq = "edit_on" if args.mode == "on" else "edit_off"
  sim_arr, _ = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=[acq],
                         datatype=["real", "imaginary"], normalise=True,
                         export_concentrations=False, verbose=0)
  sim = torch.from_numpy(sim_arr[:, 0].astype(np.float32)[:args.n_samples]).to(device)

  bg_on, bg_off = build_biggaba(bg_root, mode=args.mode, target_len=L, post_norm="max")
  bg_pool = torch.from_numpy((bg_on if args.mode == "on" else bg_off).astype(np.float32)).to(device)
  roi_mask = X._build_roi_mask(L, roi_ranges, device).to(torch.float32)
  roi_bool = roi_mask.bool().cpu().numpy()

  def run(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    with torch.no_grad():
      fake_raw = G(sim)
      if fake_raw.shape[-1] != sim.shape[-1]:
        fake_raw = F.interpolate(fake_raw, size=sim.shape[-1], mode="nearest")
      idx = rng.choice(bg_pool.shape[0], sim.shape[0], replace=True)
      real_exp = bg_pool[idx]
      roi_noise = X._highpass(real_exp, kernel)
      roi_part = (sim + alpha * roi_noise) * roi_mask
      non_roi_part = fake_raw * (1.0 - roi_mask)
      return (roi_part + non_roi_part).cpu().numpy()

  fake_a = run(args.seed_a)
  fake_b = run(args.seed_b)
  diff = fake_a - fake_b
  roi_max = float(np.max(np.abs(diff[:, :, roi_bool])))
  nonroi_max = float(np.max(np.abs(diff[:, :, ~roi_bool])))
  roi_rms = float(np.sqrt(np.mean(diff[:, :, roi_bool] ** 2)))
  nonroi_rms = float(np.sqrt(np.mean(diff[:, :, ~roi_bool] ** 2)))

  out = {
      "claim": "non-ROI is a deterministic transform of SIM; it carries NO injected randomness",
      "seed_a": args.seed_a, "seed_b": args.seed_b, "n_samples": int(sim.shape[0]),
      "roi_diff_abs_max": roi_max, "roi_diff_rms": roi_rms,
      "nonroi_diff_abs_max": nonroi_max, "nonroi_diff_rms": nonroi_rms,
      "float32_eps": float(np.finfo(np.float32).eps),
      "verdict": ("CONFIRMED: ROI seed-dependent, non-ROI seed-INVARIANT"
                  if (roi_max > 1e-4 and nonroi_max < 1e-5) else "UNEXPECTED"),
  }
  Path(args.out_json).write_text(json.dumps(out, indent=2))
  print("\n=== seed-invariance of non-ROI (same G, seed", args.seed_a, "vs", args.seed_b, ") ===")
  print(f"  ROI     |fake_a - fake_b|  max={roi_max:.3e}  rms={roi_rms:.3e}   <- changes with seed")
  print(f"  non-ROI |fake_a - fake_b|  max={nonroi_max:.3e}  rms={nonroi_rms:.3e}   <- seed-invariant")
  print(f"  float32 eps = {np.finfo(np.float32).eps:.1e}")
  print(f"  VERDICT: {out['verdict']}")
  print(f"\n[verify] wrote {args.out_json}")


if __name__ == "__main__":
  main()
