#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Characterize the COMPOSITION of the injected ROI noise = 0.5 * highpass_k33(real BigGABA).

Answers "what is the added noise made of?" by testing it against a Gaussian baseline that
has been passed through the SAME high-pass filter (so any difference is REAL structure, not
a filtering artifact). Metrics: autocorrelation length, variation-rate spectrum, amplitude
kurtosis, peak vs off-peak texture, and injection dose vs SIM peak amplitude.
"""
from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mrsnet.generative_data import build_biggaba  # noqa: E402
from mrsnet import dataset  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
L = 2048
ALPHA, KERN = 0.5, 33
ROI_PPM = [(-3.95, -3.65), (-3.35, -2.85), (-2.55, -1.80)]
SIM_PATH = (f"{ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
            "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
BG = _REPO + "/data/data-biggaba/processed_big_gaba"


def highpass(x, k):
  pad = k // 2
  out = np.empty_like(x)
  with torch.no_grad():
    for s in range(0, x.shape[0], 1024):
      xb = torch.from_numpy(x[s:s + 1024]).to(DEV)
      out[s:s + 1024] = (xb - F.avg_pool1d(F.pad(xb, (pad, pad), mode="reflect"),
                                            k, stride=1)).cpu().numpy()
  return out


def roi_mask():
  ppm = np.linspace(-4.5, -1.0, L)
  m = np.zeros(L, bool)
  for lo, hi in ROI_PPM:
    m |= (ppm >= lo) & (ppm <= hi)
  return m


def autocorr_len(seg2d):
  """Mean over samples/chans of 1/e autocorrelation length (in bins) along ppm."""
  x = seg2d - seg2d.mean(axis=-1, keepdims=True)
  n = x.shape[-1]
  ac = np.zeros(min(40, n))
  var = (x ** 2).mean()
  for lag in range(len(ac)):
    ac[lag] = (x[..., :n - lag] * x[..., lag:]).mean() / (var + 1e-12)
  le = np.argmax(ac < 1 / np.e) if np.any(ac < 1 / np.e) else len(ac)
  return float(le), ac


def kurt(v):
  v = v - v.mean(); s = v.std() + 1e-12
  return float(((v / s) ** 4).mean() - 3.0)


def main():
  # real_exp
  bg_on, bg_off = build_biggaba(BG, mode="off", target_len=L, post_norm="max")
  real = bg_off.astype(np.float32)
  # sim (clean)
  ds = dataset.Dataset.load(SIM_PATH, force_clean=True)
  sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                  datatype=["real", "imaginary"], normalise=True,
                  export_concentrations=False, verbose=0)[0][:, 0].astype(np.float32)[:2000]
  roi = roi_mask()
  print(f"real {real.shape} sim {sim.shape}  ROI={roi.mean()*100:.0f}%\n")

  inj_real = ALPHA * highpass(real, KERN)                 # the actual injected component
  # Gaussian baseline: white noise w/ matched PRE-filter variance, SAME highpass applied
  rng = np.random.default_rng(0)
  g = rng.normal(0, real.std(), size=real.shape).astype(np.float32)
  inj_gauss = ALPHA * highpass(g, KERN)
  inj_sim = ALPHA * highpass(sim, KERN)                   # texture already in clean SIM

  print("=" * 70)
  print("INJECTED NOISE COMPOSITION  (real vs matched-Gaussian-through-same-filter)")
  print("=" * 70)

  # 1. dose
  sim_peak_rms = np.sqrt((sim[:, :, roi] ** 2).mean())
  dose = np.sqrt((inj_real[:, :, roi] ** 2).mean())
  print(f"\n[dose] injected RMS in ROI = {dose:.5f}   SIM-peak RMS in ROI = {sim_peak_rms:.5f}"
        f"   ratio = {dose / sim_peak_rms * 100:.1f}% of peak signal")

  # 2. autocorrelation length
  lr, ac_r = autocorr_len(inj_real[:, :, roi].reshape(-1, roi.sum()))
  lg, ac_g = autocorr_len(inj_gauss[:, :, roi].reshape(-1, roi.sum()))
  print(f"\n[autocorr 1/e length, bins]  real={lr:.1f}   gaussian={lg:.1f}   "
        f"({'REAL has structure beyond filter' if lr > lg + 0.5 else 'similar to filtered-Gaussian'})")
  print(f"   autocorr[0:6] real     = {np.round(ac_r[:6], 3)}")
  print(f"   autocorr[0:6] gaussian = {np.round(ac_g[:6], 3)}")

  # 3. variation-rate spectrum (FFT along ppm), ROI bins only, mean power
  def rate_spec(a):
    seg = a[:, :, roi].reshape(-1, roi.sum())
    P = (np.abs(np.fft.rfft(seg, axis=-1)) ** 2).mean(axis=0)
    return P / P.sum()
  Pr, Pg = rate_spec(inj_real), rate_spec(inj_gauss)
  # fraction of energy in the lowest 25% of rates (slow) vs highest 25% (fast)
  q = len(Pr) // 4
  print(f"\n[variation-rate spectrum] energy in slow quartile / fast quartile:")
  print(f"   real     slow={Pr[:q].sum():.3f}  fast={Pr[-q:].sum():.3f}  "
        f"({'COLORED (structured)' if Pr[:q].sum() > 1.4*Pr[-q:].sum() else 'near-flat'})")
  print(f"   gaussian slow={Pg[:q].sum():.3f}  fast={Pg[-q:].sum():.3f}")

  # 4. amplitude kurtosis (heavy tails?)
  print(f"\n[amplitude excess kurtosis]  real={kurt(inj_real[:, :, roi].reshape(-1)):.2f}   "
        f"gaussian={kurt(inj_gauss[:, :, roi].reshape(-1)):.2f}   (0 = Gaussian)")

  # 5. peak-region vs off-peak texture (peak = high mean|SIM|)
  msim = np.abs(sim).mean(axis=(0, 1))
  thr = np.quantile(msim[roi], 0.75)
  peak = roi & (msim > thr)
  offp = roi & (msim <= thr) & (msim < np.quantile(msim[roi], 0.5))
  rms_peak = np.sqrt((inj_real[:, :, peak] ** 2).mean())
  rms_off = np.sqrt((inj_real[:, :, offp] ** 2).mean())
  print(f"\n[peak vs off-peak texture RMS]  peak-region={rms_peak:.5f}  off-peak={rms_off:.5f}  "
        f"ratio={rms_peak / (rms_off + 1e-12):.2f}x")
  print(f"   -> {'texture CONCENTRATES near peaks = real lineshape texture' if rms_peak > 1.3*rms_off else 'roughly uniform = noise-floor-like'}")

  # plot
  import matplotlib; matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
  ax[0].plot(ac_r[:25], label="real", marker="o", ms=3)
  ax[0].plot(ac_g[:25], label="gaussian(filtered)", marker="s", ms=3)
  ax[0].axhline(1/np.e, ls="--", c="gray", lw=.8); ax[0].set_title("Autocorrelation along ppm")
  ax[0].set_xlabel("lag (bins)"); ax[0].legend()
  ax[1].plot(Pr, label="real"); ax[1].plot(Pg, label="gaussian(filtered)")
  ax[1].set_title("Variation-rate spectrum (norm.)"); ax[1].set_xlabel("rate bin (slow->fast)"); ax[1].legend()
  ax[2].hist(inj_real[:, :, roi].reshape(-1), bins=200, range=(-0.05, 0.05), density=True,
             histtype="step", label=f"real (kurt {kurt(inj_real[:,:,roi].reshape(-1)):.1f})")
  ax[2].hist(inj_gauss[:, :, roi].reshape(-1), bins=200, range=(-0.05, 0.05), density=True,
             histtype="step", label="gaussian(filtered)")
  ax[2].set_yscale("log"); ax[2].set_title("Injected amplitude distribution"); ax[2].legend()
  fig.tight_layout(); out = "models/cyclegan/GAN_check/figures/injected_noise_composition.png"; fig.savefig(out, dpi=110)
  print(f"\n[plot] {out}")


if __name__ == "__main__":
  main()
