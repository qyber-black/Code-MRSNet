# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""D-M0 probe (read-only): confirm repeated single transients form usable noise pairs.

Loads the 16 single-average OFF transients of one dev-set (gel, conc), reconstructs
spectra, and characterizes the real OFF noise: amplitude vs the hand-set physics noise
scales, color (white vs 1/f), and inter-transient frequency drift (alignment need).

No training, no file writes outside stdout. Uses qdicom.read_dicom (pydicom only).
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrsnet.qdicom.read_dicom_siemens import read_dicom

TAG = (0x7FE1, 0x1010)


def load_fid(path):
  dicom, _ = read_dicom(path)
  raw = dicom[TAG].value
  vals = struct.unpack("<%df" % (len(raw) // 4), raw)
  fid = np.array([complex(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)])
  return fid


def main():
  gel = sys.argv[1] if len(sys.argv) > 1 else "E5a"
  conc = sys.argv[2] if len(sys.argv) > 2 else "GLN05"
  base = f"data/benchmark/{gel}/MEGA_SingleAve_WS_OFF/{conc}"
  files = sorted(f for f in os.listdir(base) if f.endswith(".IMA"))
  print(f"[{gel}/{conc}] {len(files)} transient files in {base}")

  fids = np.stack([load_fid(os.path.join(base, f)) for f in files])  # (T, N)
  print(f"FID array: shape={fids.shape}, dtype={fids.dtype}, npts={fids.shape[1]}")

  # frequency-domain spectra (magnitude for peak tracking, complex for noise)
  spec = np.fft.fftshift(np.fft.fft(fids, axis=1), axes=1)  # (T, N) complex
  mag = np.abs(spec)
  npts = spec.shape[1]

  # --- inter-transient frequency drift: argmax of magnitude (dominant peak) ---
  peak_idx = mag.argmax(axis=1)
  print(f"\n[drift] dominant-peak bin per transient: "
        f"min={peak_idx.min()} max={peak_idx.max()} "
        f"spread={peak_idx.max() - peak_idx.min()} bins (of {npts})")
  print(f"        peak bins = {peak_idx.tolist()}")

  # --- real noise = transient - mean(transients) (captures noise + residual drift) ---
  mean_spec = spec.mean(axis=0)
  resid = spec - mean_spec[None, :]  # (T, N) complex
  sig_scale = np.abs(mean_spec).max()
  noise_std = np.abs(resid).std()
  rel_noise = noise_std / max(sig_scale, 1e-12)
  print(f"\n[amplitude] |mean signal| max = {sig_scale:.4g}")
  print(f"            residual std (|resid|) = {noise_std:.4g}")
  print(f"            RELATIVE noise level = {rel_noise:.4f}  "
        f"(hand physics: white=0.02, colored=0.03 of normalized signal)")

  # --- color of the noise: power spectrum of the residual across the spectral axis ---
  # residual is already in freq domain; estimate its 'spectral flatness' (white=1, tonal->0)
  r = resid.real.flatten()
  r = r - r.mean()
  psd = np.abs(np.fft.rfft(resid.real, axis=1)) ** 2  # power along spectral axis
  psd_mean = psd.mean(axis=0)
  psd_mean = psd_mean[1:]  # drop DC
  geo = np.exp(np.log(psd_mean + 1e-20).mean())
  arith = psd_mean.mean()
  flatness = geo / max(arith, 1e-20)
  # 1/f check: slope of log-power vs log-freq
  f = np.arange(1, len(psd_mean) + 1)
  slope = np.polyfit(np.log(f), np.log(psd_mean + 1e-20), 1)[0]
  print(f"\n[color] spectral flatness of residual = {flatness:.3f} "
        f"(1.0=white, <1=structured/colored)")
  print(f"        log-log power slope = {slope:.2f} "
        f"(~0 white, ~-1 pink/1f, <-1 strongly low-freq)")

  # --- pair budget ---
  T = fids.shape[1]
  n_trans = fids.shape[0]
  pairs_per_cond = n_trans * (n_trans - 1) // 2
  print(f"\n[pairs] {n_trans} transients -> {pairs_per_cond} within-condition pairs "
        f"for this (gel,conc); 8 conc x 2 gels (E5a,E5b) = "
        f"{pairs_per_cond * 16} OFF pairs, 16 distinct contents")


if __name__ == "__main__":
  main()
