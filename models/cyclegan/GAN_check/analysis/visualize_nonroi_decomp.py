#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Visualize the STRUCTURE of each component in the exact non-ROI operator decomposition.

decompose_nonroi_transform.py reports the scalar ENERGIES of

    delta(non-ROI) = m  +  L  +  N
                     |     |     |
                     |     |     +-- nonlinear residual          (~0.6%)
                     |     +-------- linear-in-SIM (per-bin slope b)  (~1.5%)
                     +-------------- fixed sample-independent template (~98%)

This script draws what each piece actually LOOKS like:

  Component 1 (m): a curve over ppm (the fixed baseline template), per channel.
  Component 2 (L): the per-bin slope b(ppm) curve, and the variance it injects.
  Component 3 (N): PCA over samples of the content-dependent delta -> scree,
                   top spatial modes (curves over ppm), and a 3D score scatter.

All quantities are exact over the finite exported dataset (no statistics/fitting noise).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mrsnet import dataset  # noqa: E402


def _build_roi_mask(length: int, ranges_str: str) -> np.ndarray:
  # NOTE: internal NEGATIVE-ppm convention (matches export's high_ppm=-4.5). The user-facing
  # / display convention is POSITIVE 4.5->1.0; ranges_str (e.g. "3.95:3.65") is given positive
  # and sign-flipped below. bin<->ppm mapping is the same either way; only the label sign differs.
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


def _full_with_nan(vec_nonroi: np.ndarray, nonroi: np.ndarray) -> np.ndarray:
  """Place a non-ROI vector back into full length, ROI bins = NaN (so plots break over ROI)."""
  out = np.full(nonroi.shape[0], np.nan)
  out[nonroi] = vec_nonroi
  return out


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--fake_joblib", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.joblib")
  p.add_argument("--summary_json", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.summary.json")
  p.add_argument("--joblib_key", default="edit_off")
  p.add_argument("--out_png", default="models/cyclegan/GAN_check/figures/nonroi_decomp_structure_ep020.png")
  p.add_argument("--channel", type=int, default=0, help="0=real 1=imag for the per-bin curves")
  p.add_argument("--n_pca", type=int, default=6)
  args = p.parse_args()

  cfg = json.loads(Path(args.summary_json).read_text())
  L = int(cfg["target_spec_len"]); roi_ranges = str(cfg["keep_roi_ppm_ranges"])
  sim_path = cfg["sim_path"]; n = int(cfg["n_samples"])
  ppm = np.linspace(4.5, 1.0, L)   # display in standard positive MRS convention (4.5 -> 1.0)

  fake = np.asarray(joblib.load(args.fake_joblib)[args.joblib_key], dtype=np.float32)
  while fake.ndim > 3:
    fake = fake[:, 0]
  fake = fake[:n]

  ds = dataset.Dataset.load(sim_path, force_clean=True)
  sim_arr, _ = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                         datatype=["real", "imaginary"], normalise=True,
                         export_concentrations=False, verbose=0)
  sim = sim_arr[:, 0].astype(np.float32)[:n]

  roi = _build_roi_mask(L, roi_ranges)
  nonroi = ~roi
  C = sim.shape[1]
  delta = (fake - sim).astype(np.float64)            # (N, C, L)

  d = delta[:, :, nonroi]                            # (N, C, Lnr)
  s = sim[:, :, nonroi].astype(np.float64)
  N = d.shape[0]
  total = float(np.sum(d ** 2))

  # --- the exact decomposition (same math as decompose_nonroi_transform.py) ---
  m = d.mean(axis=0)                                 # (C, Lnr)  component 1
  d_c = d - m[None]                                  # centered delta = L + N (content-dependent)
  s_c = s - s.mean(axis=0, keepdims=True)
  b = (d_c * s_c).sum(0) / ((s_c * s_c).sum(0) + 1e-30)   # (C, Lnr)  component-2 slope
  L_fit = b[None] * s_c                              # (N, C, Lnr) component 2
  resid = d_c - L_fit                                # (N, C, Lnr) component 3

  E_m = N * float(np.sum(m ** 2)) / total
  E_L = float(np.sum(L_fit ** 2)) / total
  E_N = float(np.sum(resid ** 2)) / total

  ch = args.channel
  ppm_nr = _full_with_nan  # alias
  nr_ppm = ppm.copy()

  # =================== figure ===================
  fig = plt.figure(figsize=(16, 11))
  ep_tag = next((t for t in Path(args.fake_joblib).parts if t.startswith("probe_t_ep")), "").replace("probe_t_", "")
  fig.suptitle(
      f"Non-ROI operator decomposition  delta=G(sim)-sim  ({ep_tag or 'ep020'}, ch={'real' if ch==0 else 'imag'})\n"
      f"energies:  fixed template m={E_m*100:.2f}%   linear-in-SIM L={E_L*100:.2f}%   "
      f"nonlinear N={E_N*100:.2f}%", fontsize=13)

  # --- Component 1: fixed template m as a curve over ppm ---
  ax1 = fig.add_subplot(3, 3, 1)
  for c, lab in enumerate(["real", "imag"][:C]):
    ax1.plot(nr_ppm, ppm_nr(m[c], nonroi), lw=1.2, label=lab)
  ax1.axhline(0, color="k", lw=0.5)
  ax1.set_title(f"(1) fixed template m  [{E_m*100:.1f}% of energy]")
  ax1.set_xlabel("ppm"); ax1.set_ylabel("delta"); ax1.legend(fontsize=8); ax1.invert_xaxis()

  # template overlaid on mean-sim to show it's a baseline shift
  ax2 = fig.add_subplot(3, 3, 2)
  ax2.plot(nr_ppm, ppm_nr(s.mean(0)[ch], nonroi), color="0.6", lw=1.0, label="mean SIM (non-ROI)")
  ax2.plot(nr_ppm, ppm_nr(m[ch], nonroi), color="C3", lw=1.2, label="template m")
  ax2.axhline(0, color="k", lw=0.5)
  ax2.set_title("(1) template vs mean SIM baseline")
  ax2.set_xlabel("ppm"); ax2.legend(fontsize=8); ax2.invert_xaxis()

  # --- Component 2: per-bin slope b(ppm) ---
  ax3 = fig.add_subplot(3, 3, 3)
  for c, lab in enumerate(["real", "imag"][:C]):
    ax3.plot(nr_ppm, ppm_nr(b[c], nonroi), lw=1.0, label=lab)
  ax3.axhline(0, color="k", lw=0.5)
  ax3.set_title(f"(2) linear slope b(ppm)  [{E_L*100:.2f}%]")
  ax3.set_xlabel("ppm"); ax3.set_ylabel("d(delta)/d(sim)"); ax3.legend(fontsize=8); ax3.invert_xaxis()

  # std of the linear injection across samples vs std of the nonlinear residual
  ax4 = fig.add_subplot(3, 3, 4)
  ax4.plot(nr_ppm, ppm_nr(L_fit[:, ch].std(0), nonroi), color="C1", lw=1.0, label="std of L (linear)")
  ax4.plot(nr_ppm, ppm_nr(resid[:, ch].std(0), nonroi), color="C2", lw=1.0, label="std of N (nonlin)")
  ax4.set_title("(2)+(3) per-bin variation injected across samples")
  ax4.set_xlabel("ppm"); ax4.set_ylabel("std over samples"); ax4.legend(fontsize=8); ax4.invert_xaxis()

  # --- Component 3: PCA of the content-dependent delta (d_c = L + N) over samples ---
  X = d_c[:, ch, :]                                  # (N, Lnr)
  Xc = X - X.mean(0, keepdims=True)
  # SVD: rows=samples; right singular vectors = spatial modes
  U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
  var = (S ** 2) / (S ** 2).sum()
  k = min(args.n_pca, len(S))

  ax5 = fig.add_subplot(3, 3, 5)
  ax5.bar(np.arange(1, k + 1), var[:k] * 100, color="0.4")
  ax5.set_title("(3) PCA scree of content-dependent delta (L+N)")
  ax5.set_xlabel("PC"); ax5.set_ylabel("% variance")
  for i in range(k):
    ax5.text(i + 1, var[i] * 100, f"{var[i]*100:.0f}", ha="center", va="bottom", fontsize=7)

  ax6 = fig.add_subplot(3, 3, 6)
  for i in range(min(3, k)):
    ax6.plot(nr_ppm, ppm_nr(Vt[i], nonroi), lw=1.0, label=f"PC{i+1} ({var[i]*100:.0f}%)")
  ax6.axhline(0, color="k", lw=0.5)
  ax6.set_title("(3) top PCA spatial modes (eigen-spectra)")
  ax6.set_xlabel("ppm"); ax6.legend(fontsize=8); ax6.invert_xaxis()

  # 3D scatter of sample scores PC1-PC2-PC3
  # colour = per-sample linear-in-SIM fraction (||L|| / ||L+N||), tying the
  # point cloud to the linear/nonlinear split in the title (NOT a PC axis).
  scores = U[:, :3] * S[:3]
  dc_norm = np.sqrt((d_c[:, ch, :] ** 2).sum(axis=1))
  lf_norm = np.sqrt((L_fit[:, ch, :] ** 2).sum(axis=1))
  lin_frac = lf_norm / (dc_norm + 1e-12)             # (N,) in [0, 1]
  ax7 = fig.add_subplot(3, 3, 7, projection="3d")
  sub = slice(None, None, max(1, N // 3000))
  sc = ax7.scatter(scores[sub, 0], scores[sub, 1], scores[sub, 2], s=3,
                   c=lin_frac[sub], cmap="viridis", vmin=0, vmax=1, alpha=0.5)
  cb = fig.colorbar(sc, ax=ax7, fraction=0.046, pad=0.1)
  cb.set_label("linear-in-SIM fraction", fontsize=8)
  ax7.set_title("(3) sample scores PC1-PC2-PC3 (colour=linear fraction)")
  ax7.set_xlabel("PC1"); ax7.set_ylabel("PC2"); ax7.set_zlabel("PC3")

  # image: centered delta as a (sample x ppm) heatmap (structure across the dataset)
  ax8 = fig.add_subplot(3, 3, 8)
  order = np.argsort(scores[:, 0])                   # sort samples by PC1 to reveal structure
  img = d_c[order][:, ch, :]                         # (N, Lnr)
  vlim = np.percentile(np.abs(img), 99)
  im = ax8.imshow(img, aspect="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                  extent=[0, img.shape[1], 0, N])
  ax8.set_title("(3) content-delta heatmap (samples sorted by PC1)")
  ax8.set_xlabel("non-ROI bin index"); ax8.set_ylabel("sample (sorted)")
  fig.colorbar(im, ax=ax8, fraction=0.046)

  # energy pie / band summary
  ax9 = fig.add_subplot(3, 3, 9)
  ax9.pie([E_m, E_L, E_N], labels=[f"m {E_m*100:.1f}%", f"L {E_L*100:.2f}%", f"N {E_N*100:.2f}%"],
          colors=["C3", "C1", "C2"], autopct="", startangle=90,
          wedgeprops=dict(width=0.4))
  ax9.set_title("energy share of the 3 components")

  fig.tight_layout(rect=[0, 0, 1, 0.95])
  fig.savefig(args.out_png, dpi=130)
  print(f"[viz] wrote {args.out_png}")
  print(f"  E_m={E_m*100:.2f}%  E_L={E_L*100:.2f}%  E_N={E_N*100:.2f}%  (sum={(E_m+E_L+E_N)*100:.2f}%)")
  print(f"  PCA of content-delta: PC1={var[0]*100:.1f}% PC2={var[1]*100:.1f}% PC3={var[2]*100:.1f}% "
        f"(top-3 = {var[:3].sum()*100:.1f}%)")


if __name__ == "__main__":
  main()
