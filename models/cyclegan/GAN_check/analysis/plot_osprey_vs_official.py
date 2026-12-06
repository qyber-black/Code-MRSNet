#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Overlay Osprey-V2-processed vs official-processed phantom spectra (same recipes).

For one benchmark experiment, loads both arms via the SAME loaders the benchmark uses,
matches recipes, and plots the frequency-domain spectra over the model's ppm window
(~1.0-4.5 ppm). Per-spectrum max-normalised (absolute scale is max-normed away by the
model, so only lineshape / baseline / phase differences are meaningful).

Usage: plot_osprey_vs_official.py [E_id] [official_variant]
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mrsnet.dataset as dataset

E_ID = sys.argv[1] if len(sys.argv) > 1 else "E3"
OFF_VAR = sys.argv[2] if len(sys.argv) > 2 else "MEGA_RAW_Combi_WS_ON"
METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
PPM_LO, PPM_HI = 1.0, 4.5           # model window (sign-flipped -4.5..-1.0)
GRID = np.linspace(PPM_LO, PPM_HI, 1024)
ACQS = ["edit_off", "edit_on", "difference"]
# Approx metabolite peak ppm for annotation
PEAKS = {"NAA": 2.01, "Cr": 3.03, "Glu": 2.35, "Gln": 2.45, "GABA": 3.00}


def recipe_elem(spec_id):
  """The recipe-folder component of the spectrum id (3rd path part: E/variant/RECIPE...)."""
  parts = spec_id.split("/")
  return parts[2] if len(parts) > 2 else spec_id


def recipe_folders(variant):
  d = os.path.join("data/benchmark", E_ID, variant)
  return sorted(f for f in os.listdir(d) if os.path.isdir(os.path.join(d, f)))


def load_arm(variant, folders):
  """Key each spectrum by the recipe folder (from the filesystem) that its id starts with.
  The id mashes recipe-folder+patientID, so we map back via the known folder list."""
  base = os.path.join("data/benchmark", E_ID)
  ds = dataset.Dataset(E_ID).load_dicoms(
      os.path.join(base, variant),
      concentrations=os.path.join(base, "concentrations.json"),
      metabolites=METS, verbose=0)
  out = {}
  for s in ds.spectra:
    elem = recipe_elem(s[sorted(s.keys())[0]].id).rstrip("/")
    cand = [f for f in folders if elem.startswith(f)]
    if cand:
      out[max(cand, key=len)] = s
  return out


def spec_on_grid(spec, kind):
  """Return (mag_norm, real_norm) interpolated onto GRID (positive ppm)."""
  fft, ppm = spec.get_f()
  x = -ppm                      # to conventional positive ppm
  order = np.argsort(x)
  x = x[order]; fft = fft[order]
  mag = np.interp(GRID, x, np.abs(fft))
  real = np.interp(GRID, x, np.real(fft))
  scale = mag.max() if mag.max() > 0 else 1.0
  return mag / scale, real / scale


def main():
  folders = sorted(set(recipe_folders("Osprey_WS_ON")) & set(recipe_folders(OFF_VAR)))
  osp = load_arm("Osprey_WS_ON", folders)
  off = load_arm(OFF_VAR, folders)
  common = sorted(set(osp) & set(off))
  print(f"{E_ID}: matched {len(common)}/{len(folders)} recipes; arms Osprey_WS_ON vs {OFF_VAR}")
  if not common:
    raise SystemExit("no matched recipes")

  # ---- Figure 1: one representative recipe (middle of list) ----
  rep = common[len(common) // 2]
  fig, axs = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
  for j, acq in enumerate(ACQS):
    om, orl = spec_on_grid(osp[rep][acq], acq)
    fm, frl = spec_on_grid(off[rep][acq], acq)
    for i, (osig, fsig, lab) in enumerate([(orl, frl, "real"), (om, fm, "magnitude")]):
      ax = axs[i, j]
      ax.plot(GRID, fsig, color="tab:blue", lw=1.3, label="official")
      ax.plot(GRID, osig, color="tab:red", lw=1.3, label="Osprey V2")
      ax.set_title(f"{acq} — {lab}")
      ax.set_xlim(PPM_HI, PPM_LO)  # standard MRS: high ppm on left (idempotent under sharex)
      ax.axhline(0, color="0.7", lw=0.6)
      if i == 1:
        ax.set_xlabel("ppm")
      for m, p in PEAKS.items():
        if PPM_LO < p < PPM_HI:
          ax.axvline(p, color="0.85", lw=0.6, zorder=0)
      if i == 0 and j == 0:
        ax.legend(loc="upper right", fontsize=9)
  fig.suptitle(f"{E_ID}  recipe={rep}\nOsprey V2 vs official ({OFF_VAR}) — per-spectrum max-normalised", fontsize=13)
  fig.tight_layout(rect=[0, 0, 1, 0.96])
  p1 = f"models/cyclegan/GAN_check/osprey_vs_official_{E_ID}_recipe.png"
  fig.savefig(p1, dpi=140); plt.close(fig)

  # ---- Figure 2: mean +/- std magnitude across all matched recipes ----
  fig, axs = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
  for j, acq in enumerate(ACQS):
    O = np.array([spec_on_grid(osp[k][acq], acq)[0] for k in common])
    F = np.array([spec_on_grid(off[k][acq], acq)[0] for k in common])
    ax = axs[j]
    for arr, c, lab in [(F, "tab:blue", "official"), (O, "tab:red", "Osprey V2")]:
      mu, sd = arr.mean(0), arr.std(0)
      ax.plot(GRID, mu, color=c, lw=1.5, label=lab)
      ax.fill_between(GRID, mu - sd, mu + sd, color=c, alpha=0.18)
    ax.set_title(f"{acq} — mean magnitude (n={len(common)})")
    ax.set_xlim(PPM_HI, PPM_LO); ax.set_xlabel("ppm")
    for m, p in PEAKS.items():
      if PPM_LO < p < PPM_HI:
        ax.axvline(p, color="0.85", lw=0.6, zorder=0)
    if j == 0:
      ax.legend(loc="upper right"); ax.set_ylabel("norm. magnitude")
  fig.suptitle(f"{E_ID}  Osprey V2 vs official ({OFF_VAR}) — recipe-averaged magnitude", fontsize=13)
  fig.tight_layout(rect=[0, 0, 1, 0.94])
  p2 = f"models/cyclegan/GAN_check/osprey_vs_official_{E_ID}_mean.png"
  fig.savefig(p2, dpi=140); plt.close(fig)

  # ---- quick numeric summary: baseline level + peak FWHM proxy on edit_off mag ----
  def edge_baseline(arr):  # mean of the two ppm-window edges (off-peak)
    m = arr.mean(0)
    edge = np.r_[m[:60], m[-60:]]
    return float(edge.mean())
  O = np.array([spec_on_grid(osp[k]["edit_off"], "edit_off")[0] for k in common])
  F = np.array([spec_on_grid(off[k]["edit_off"], "edit_off")[0] for k in common])
  print(f"edit_off off-peak baseline (norm.): official={edge_baseline(F):.4f}  osprey={edge_baseline(O):.4f}")
  print(f"wrote {p1}\nwrote {p2}")


if __name__ == "__main__":
  main()
