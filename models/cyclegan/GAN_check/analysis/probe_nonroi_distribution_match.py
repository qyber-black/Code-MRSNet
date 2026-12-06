#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Distribution-distance audit: does fake_exp's NON-ROI move toward real_exp, or stay = sim?

Answers the diagnostic question "D_exp sits at chance from epoch 0 -> did the
generator learn anything in the region D judges (non-ROI), or is fake just = sim there?"
This is LOSS-INDEPENDENT: it measures the marginal distributions directly.

Decisive triplet per region (non-ROI judged by D; ROI is the structurally-injected part):
    d(sim, real)  = baseline sim->real gap
    d(fake, real) = gap after the generator
    d(fake, sim)  = how far the generator moved things
  (a) generator transferred toward real :  d(fake,real) << d(sim,real)  AND  d(fake,sim) large
  (b) generator did nothing in non-ROI  :  d(fake,real) ~ d(sim,real)   AND  d(fake,sim) ~ 0

Metrics: 1-Wasserstein on pooled amplitudes, on high-pass (k=33) amplitudes (the "noise
texture"), per-sample HF-energy distribution, and the per-bin std profile.
"""
from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root

import argparse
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

try:
  from scipy.stats import wasserstein_distance as _w1
except Exception:  # pragma: no cover
  def _w1(u, v):  # sorted-quantile fallback (equal-length)
    u = np.sort(np.asarray(u)); v = np.sort(np.asarray(v))
    n = min(len(u), len(v))
    qu = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(u)), u)
    qv = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(v)), v)
    return float(np.mean(np.abs(qu - qv)))

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def highpass(x_np: np.ndarray, kernel: int) -> np.ndarray:
  """x_np: (N, 2, L) -> high-pass via reflect-pad avg_pool, matching training/export."""
  out = np.empty_like(x_np)
  pad = kernel // 2
  with torch.no_grad():
    for s in range(0, x_np.shape[0], 1024):
      xb = torch.from_numpy(x_np[s:s + 1024]).to(DEV)
      low = F.avg_pool1d(F.pad(xb, (pad, pad), mode="reflect"), kernel_size=kernel, stride=1)
      out[s:s + 1024] = (xb - low).cpu().numpy()
  return out


def build_roi_mask(length: int, ranges_str: str) -> np.ndarray:
  ppm = np.linspace(-4.5, -1.0, length)
  mask = np.zeros(length, dtype=bool)
  for part in (ranges_str or "").split(","):
    part = part.strip()
    if ":" not in part:
      continue
    lo, hi = (float(t.strip()) for t in part.split(":", 1))
    if lo > 0 and hi > 0:
      lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


def pooled_vals(x_np: np.ndarray, bin_mask: np.ndarray, cap: int, rng) -> np.ndarray:
  """Pool all (sample, channel, bin-in-region) scalar values, subsample to <=cap."""
  v = x_np[:, :, bin_mask].reshape(-1)
  if v.size > cap:
    v = v[rng.choice(v.size, cap, replace=False)]
  return v


def per_sample_hf_energy(hf_np: np.ndarray, bin_mask: np.ndarray) -> np.ndarray:
  """RMS of high-pass content per sample within region (over channels+bins)."""
  seg = hf_np[:, :, bin_mask]
  return np.sqrt(np.mean(seg ** 2, axis=(1, 2)))


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--fake_joblib", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.joblib")
  p.add_argument("--joblib_key", default="edit_off")
  p.add_argument("--sim_path", default=_REPO + "/data/sim-spectra/"
                 "fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/"
                 "1.0-adc_normal-0.0-0.03/10000-1")
  p.add_argument("--biggaba_root", default=_REPO + "/data/data-biggaba/processed_big_gaba")
  p.add_argument("--mode", default="off")
  p.add_argument("--target_spec_len", type=int, default=2048)
  p.add_argument("--roi_ppm", default="3.95:3.65, 3.35:2.85, 2.55:1.80")
  p.add_argument("--hp_kernel", type=int, default=33)
  p.add_argument("--cap", type=int, default=400000)
  p.add_argument("--out_prefix", default="models/cyclegan/GAN_check/figures/nonroi_dist_probe_t_ep020")
  args = p.parse_args()
  rng = np.random.default_rng(0)
  L = args.target_spec_len

  # --- fake_exp (joblib) ---
  fake = joblib.load(args.fake_joblib)[args.joblib_key]
  fake = np.asarray(fake, dtype=np.float32)
  while fake.ndim > 3:
    fake = fake[:, 0]
  print(f"[load] fake_exp {fake.shape}")

  # --- sim (clean), exact export preprocessing ---
  ds = dataset.Dataset.load(args.sim_path, force_clean=True)
  acq = "edit_on" if args.mode == "on" else "edit_off"
  sim_arr, _ = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=[acq],
                         datatype=["real", "imaginary"], normalise=True,
                         export_concentrations=False, verbose=0)
  sim = sim_arr[:, 0].astype(np.float32)[: fake.shape[0]]
  print(f"[load] sim       {sim.shape}")

  # --- real_exp (BigGABA), exact export preprocessing ---
  bg_on, bg_off = build_biggaba(args.biggaba_root, mode=args.mode, target_len=L, post_norm="max")
  real = (bg_on if args.mode == "on" else bg_off).astype(np.float32)
  print(f"[load] real_exp  {real.shape}")

  roi = build_roi_mask(L, args.roi_ppm)
  nonroi = ~roi
  print(f"[mask] ROI={roi.mean()*100:.1f}%  non-ROI={nonroi.mean()*100:.1f}%\n")

  hp = {n: highpass(a, args.hp_kernel) for n, a in (("sim", sim), ("fake", fake), ("real", real))}

  def w1(a, b, region):
    return _w1(pooled_vals(a, region, args.cap, rng), pooled_vals(b, region, args.cap, rng))

  rows = []
  for region_name, region in (("NON-ROI (what D judges)", nonroi), ("ROI (structural inject)", roi)):
    amp = {pair: w1({"sim": sim, "fake": fake, "real": real}[pair[0]],
                    {"sim": sim, "fake": fake, "real": real}[pair[1]], region)
           for pair in (("sim", "real"), ("fake", "real"), ("fake", "sim"))}
    hfd = {pair: _w1(pooled_vals(hp[pair[0]], region, args.cap, rng),
                     pooled_vals(hp[pair[1]], region, args.cap, rng))
           for pair in (("sim", "real"), ("fake", "real"), ("fake", "sim"))}
    eng = {n: per_sample_hf_energy(hp[n], region) for n in ("sim", "fake", "real")}
    rows.append((region_name, amp, hfd, eng, region))

  print("=" * 78)
  print("DISTRIBUTION DISTANCES  (1-Wasserstein; smaller = closer)")
  print("=" * 78)
  for region_name, amp, hfd, eng, region in rows:
    print(f"\n### {region_name}")
    print(f"  {'metric':<22}{'d(sim,real)':>13}{'d(fake,real)':>14}{'d(fake,sim)':>13}")
    print(f"  {'raw amplitude':<22}{amp[('sim','real')]:>13.5f}{amp[('fake','real')]:>14.5f}{amp[('fake','sim')]:>13.5f}")
    print(f"  {'high-pass (noise)':<22}{hfd[('sim','real')]:>13.5f}{hfd[('fake','real')]:>14.5f}{hfd[('fake','sim')]:>13.5f}")
    rr = (amp[('fake','real')] / amp[('sim','real')]) if amp[('sim','real')] else float('nan')
    rh = (hfd[('fake','real')] / hfd[('sim','real')]) if hfd[('sim','real')] else float('nan')
    print(f"  -> fake/real as frac of sim/real:  amp={rr:.2f}x   hf={rh:.2f}x   "
          f"(<1 = moved toward real; ~1 = no move)")
    print(f"  per-sample HF-energy (RMS, mean+/-std):")
    for n in ("sim", "fake", "real"):
      print(f"      {n:<5} {eng[n].mean():.5f} +/- {eng[n].std():.5f}")
    # per-bin std profile, mean over region
    for n, a in (("sim", sim), ("fake", fake), ("real", real)):
      ps = a.std(axis=0)  # (2, L)
      print(f"      per-bin std (mean over region) {n:<5} {ps[:, region].mean():.5f}")

  # ---- plot ----
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  ppm = -np.linspace(-4.5, -1.0, L)
  fig, ax = plt.subplots(2, 2, figsize=(15, 9))
  # (0,0) per-bin std profile
  for n, a, c in (("sim", sim, "tab:blue"), ("fake", fake, "tab:orange"), ("real", real, "tab:green")):
    ax[0, 0].plot(ppm, np.sqrt((a.std(axis=0) ** 2).mean(axis=0)), label=n, color=c, lw=1.0)
  for lo, hi in [tuple(sorted(map(lambda s: abs(float(s)), pp.split(":")))) for pp in args.roi_ppm.split(",")]:
    ax[0, 0].axvspan(lo, hi, color="gray", alpha=0.15)
  ax[0, 0].set_title("Per-bin std across samples (gray = ROI)"); ax[0, 0].invert_xaxis()
  ax[0, 0].set_xlabel("ppm"); ax[0, 0].legend()
  # (0,1) mean |spectrum|
  for n, a, c in (("sim", sim, "tab:blue"), ("fake", fake, "tab:orange"), ("real", real, "tab:green")):
    ax[0, 1].plot(ppm, np.abs(a).mean(axis=0).mean(axis=0), label=n, color=c, lw=1.0)
  ax[0, 1].set_title("Mean |amplitude|"); ax[0, 1].invert_xaxis(); ax[0, 1].set_xlabel("ppm"); ax[0, 1].legend()
  # (1,0) non-ROI HF amplitude hist
  for n, c in (("sim", "tab:blue"), ("fake", "tab:orange"), ("real", "tab:green")):
    ax[1, 0].hist(pooled_vals(hp[n], nonroi, 200000, rng), bins=200, range=(-0.05, 0.05),
                  histtype="step", density=True, label=n, color=c)
  ax[1, 0].set_title("NON-ROI high-pass amplitude distribution"); ax[1, 0].legend(); ax[1, 0].set_yscale("log")
  # (1,1) non-ROI per-sample HF energy hist
  for n, c in (("sim", "tab:blue"), ("fake", "tab:orange"), ("real", "tab:green")):
    e = per_sample_hf_energy(hp[n], nonroi)
    ax[1, 1].hist(e, bins=80, histtype="step", density=True, label=f"{n} ({e.mean():.4f})", color=c)
  ax[1, 1].set_title("NON-ROI per-sample HF energy (RMS)"); ax[1, 1].legend(); ax[1, 1].set_xlabel("RMS")
  fig.tight_layout()
  out_png = f"{args.out_prefix}.png"
  fig.savefig(out_png, dpi=110)
  print(f"\n[plot] wrote {out_png}")


if __name__ == "__main__":
  main()
