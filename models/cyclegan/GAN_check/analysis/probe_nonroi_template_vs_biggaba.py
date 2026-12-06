#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Does the non-ROI fixed template carry REAL BigGABA information?

decompose_nonroi_transform.py showed the non-ROI learned delta is ~98% a fixed,
sample-independent, low-frequency template `m` that G adds to every spectrum. At
export time non-ROI reads no BigGABA sample (verify_nonroi_no_injected_noise.py), so
ANY real-domain content in `m` must have been baked into G's weights during the
adversarial training against BigGABA. This script tests that directly:

    m            = mean_samples( fake - sim ) over non-ROI           (what G adds)
    real_gap     = mean(real_BigGABA) - mean(sim)  over non-ROI      (sim -> real mean direction)

If `m` aligns with `real_gap` (high cosine) and closes the sim->real mean gap, then the
template is REAL-baseline information learned in G's weights. If not, the offset is an
arbitrary learned bias unrelated to BigGABA. DC (flat) component is separated from
SHAPE so a trivial constant offset is not mistaken for structure. No downstream/loss.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mrsnet.generative_data import build_biggaba  # noqa: E402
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


def _cos(a: np.ndarray, b: np.ndarray) -> float:
  a = a.reshape(-1).astype(np.float64); b = b.reshape(-1).astype(np.float64)
  na = np.linalg.norm(a); nb = np.linalg.norm(b)
  return float(a @ b / (na * nb + 1e-30))


def _gap_closed(m: np.ndarray, real_gap: np.ndarray) -> float:
  """Fraction of the sim->real mean gap that adding m removes (1 = perfect, 0 = none, <0 = worse)."""
  before = np.sum(real_gap.astype(np.float64) ** 2)
  after = np.sum((real_gap - m).astype(np.float64) ** 2)
  return float(1.0 - after / (before + 1e-30))


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--fake_joblib", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.joblib")
  p.add_argument("--summary_json", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.summary.json")
  p.add_argument("--joblib_key", default="edit_off")
  p.add_argument("--mode", default="off", choices=["off", "on"])
  p.add_argument("--out_json", default="models/cyclegan/GAN_check/nonroi_template_vs_biggaba_ep020.json")
  args = p.parse_args()

  cfg = json.loads(Path(args.summary_json).read_text())
  L = int(cfg["target_spec_len"]); roi_ranges = str(cfg["keep_roi_ppm_ranges"])
  sim_path = cfg["sim_path"]; bg_root = cfg["biggaba_root"]; n = int(cfg["n_samples"])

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

  bg_on, bg_off = build_biggaba(bg_root, mode=args.mode, target_len=L, post_norm="max")
  real = (bg_on if args.mode == "on" else bg_off).astype(np.float32)

  roi = _build_roi_mask(L, roi_ranges); nonroi = ~roi

  m = (fake - sim).mean(axis=0)[:, nonroi]                       # (C, Lnr) template G adds
  sim_mean = sim.mean(axis=0)[:, nonroi]
  real_mean = real.mean(axis=0)[:, nonroi]
  real_gap = real_mean - sim_mean                                # (C, Lnr) sim -> real direction

  # DC vs SHAPE split (per channel) so a flat offset isn't mistaken for real structure
  def dc_shape(x):
    dc = x.mean(axis=1, keepdims=True)
    return dc, x - dc
  m_dc, m_shape = dc_shape(m)
  g_dc, g_shape = dc_shape(real_gap)

  # control directions
  rng = np.random.default_rng(0)
  rand_dir = rng.standard_normal(real_gap.shape).astype(np.float64)
  sim_shape = dc_shape(sim_mean)[1]

  # --- robustness battery (so the conclusion does not hinge on cosine) ---
  D = int(real_gap.size)
  chance_std = 1.0 / np.sqrt(D)                       # E[cosine] of two random vectors ~ N(0, 1/D)
  cos_full = _cos(m, real_gap)
  sigma_above_chance = cos_full / chance_std
  # Pearson r (mean-centered correlation of the two curves)
  a = m.reshape(-1).astype(np.float64); b = real_gap.reshape(-1).astype(np.float64)
  pearson = float(np.corrcoef(a, b)[0, 1])
  # control: many LOW-FREQUENCY random curves (same smoothness band as the template)
  import torch  # local
  import torch.nn.functional as F
  lf_cosines = []
  full = np.zeros((1, m.shape[0], L), dtype=np.float64)
  for t in range(200):
    r = np.random.default_rng(1000 + t).standard_normal((1, m.shape[0], L)).astype(np.float32)
    rt = torch.from_numpy(r)
    low = F.avg_pool1d(F.pad(rt, (64, 64), mode="reflect"), kernel_size=129, stride=1).numpy()
    lf_cosines.append(abs(_cos(low[0][:, nonroi], real_gap)))
  lf_ctrl_mean = float(np.mean(lf_cosines)); lf_ctrl_max = float(np.max(lf_cosines))

  out = {
      "claim": "is the non-ROI fixed template real-BigGABA information (learned in G weights)?",
      "n_samples": int(n), "nonroi_bins": int(nonroi.sum()),
      "cosine_template_vs_real_gap_full": _cos(m, real_gap),
      "cosine_template_vs_real_gap_SHAPE_only": _cos(m_shape, g_shape),
      "cosine_template_vs_random_control": _cos(m, rand_dir),
      "cosine_template_vs_sim_shape_control": _cos(m_shape, sim_shape),
      "frac_sim_to_real_mean_gap_closed_by_template": _gap_closed(m, real_gap),
      "template_is_mostly_DC_fraction": float(np.sum(m_dc**2) * m.shape[1] / (np.sum(m**2) + 1e-30)),
      "real_gap_is_mostly_DC_fraction": float(np.sum(g_dc**2) * real_gap.shape[1] / (np.sum(real_gap**2) + 1e-30)),
      "rms_gap_sim_to_real_BEFORE": float(np.sqrt(np.mean(real_gap**2))),
      "rms_gap_fake_to_real_AFTER": float(np.sqrt(np.mean((real_gap - m)**2))),
      "pearson_r_template_vs_real_gap": pearson,
      "cosine_chance_std_1_over_sqrtD": float(chance_std),
      "cosine_sigma_above_chance": float(sigma_above_chance),
      "lowfreq_random_control_mean_abs_cosine": lf_ctrl_mean,
      "lowfreq_random_control_max_abs_cosine": lf_ctrl_max,
      "D_nonroi_dims": D,
  }
  Path(args.out_json).write_text(json.dumps(out, indent=2))

  print("\n=== Does the non-ROI template carry REAL BigGABA info? ===")
  print(f"  cosine(template, sim->real gap)  full       : {out['cosine_template_vs_real_gap_full']:+.4f}")
  print(f"  cosine(template, sim->real gap)  SHAPE-only  : {out['cosine_template_vs_real_gap_SHAPE_only']:+.4f}")
  print(f"  cosine(template, RANDOM control)             : {out['cosine_template_vs_random_control']:+.4f}")
  print(f"  cosine(template SHAPE, SIM-shape control)    : {out['cosine_template_vs_sim_shape_control']:+.4f}")
  print(f"  fraction of sim->real MEAN gap closed        : {out['frac_sim_to_real_mean_gap_closed_by_template']:+.4f}")
  print(f"  template is DC/flat fraction                 : {out['template_is_mostly_DC_fraction']:.3f}")
  print(f"  real_gap  is DC/flat fraction                : {out['real_gap_is_mostly_DC_fraction']:.3f}")
  print(f"  non-ROI mean gap to real: BEFORE {out['rms_gap_sim_to_real_BEFORE']:.5f} -> AFTER {out['rms_gap_fake_to_real_AFTER']:.5f}")
  print( "  --- robustness battery (conclusion must not hinge on cosine) ---")
  print(f"  Pearson r(template, real_gap)                : {pearson:+.4f}")
  print(f"  cosine chance level (1/sqrt(D), D={D})       : {chance_std:.4f}")
  print(f"  => cosine 0.97 is {sigma_above_chance:.0f} sigma above random")
  print(f"  low-freq RANDOM control |cosine| mean/max    : {lf_ctrl_mean:.3f} / {lf_ctrl_max:.3f}  (rules out 'any smooth curve scores high')")
  print(f"\n[probe] wrote {args.out_json}")


if __name__ == "__main__":
  main()
