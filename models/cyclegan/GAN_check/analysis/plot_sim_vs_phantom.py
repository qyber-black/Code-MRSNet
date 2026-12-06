#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Three-way overlay: SIM (model training distribution) vs official-processed vs
Osprey-processed phantoms, pooled across all 144 benchmark recipes.

Answers: does the SIM the model was trained on resemble the official processing or
Osprey? Whichever it resembles, the model favours. Per-spectrum max-normalised
magnitude, averaged; only lineshape/baseline is meaningful (scale is normed away).
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mrsnet.dataset as dataset

METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
PPM_LO, PPM_HI = 1.0, 4.5
GRID = np.linspace(PPM_LO, PPM_HI, 1024)
ACQS = ["edit_off", "edit_on", "difference"]
PEAKS = {"NAA": 2.01, "Cr": 3.03, "Glu": 2.35, "Gln": 2.45, "GABA": 3.00}
SIM_JOBLIB = ("data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
              "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1/"
              "spectra_noisy.joblib")
N_SIM = 400  # subset of SIM for the mean (deterministic: first N)


def mag_on_grid(spec):
  fft, ppm = spec.get_f()
  x = -ppm
  order = np.argsort(x)
  x, fft = x[order], fft[order]
  mag = np.interp(GRID, x, np.abs(fft))
  s = mag.max() if mag.max() > 0 else 1.0
  return mag / s


def phantom_means():
  with open("data/benchmark/benchmark_sequences.json") as f:
    seqs = json.load(f)
  acc = {a: {"official": [], "osprey": []} for a in ACQS}
  for eid, variants in seqs.items():
    off_var = variants[0]
    for arm, var in [("official", off_var), ("osprey", "Osprey_WS_ON")]:
      base = os.path.join("data/benchmark", eid)
      ds = dataset.Dataset(eid).load_dicoms(
          os.path.join(base, var),
          concentrations=os.path.join(base, "concentrations.json"),
          metabolites=METS, verbose=0)
      for s in ds.spectra:
        for a in ACQS:
          if a in s:
            acc[a][arm].append(mag_on_grid(s[a]))
  return acc


def sim_means():
  o = joblib.load(SIM_JOBLIB)[:N_SIM]
  acc = {a: [] for a in ACQS}
  for s in o:
    for a in ACQS:
      if a in s:
        acc[a].append(mag_on_grid(s[a]))
  return acc


def main():
  sim = sim_means()
  ph = phantom_means()
  fig, axs = plt.subplots(1, 3, figsize=(18, 5), sharex=True)
  series = [("SIM (training)", "0.35", sim, None),
            ("official phantom", "tab:blue", ph, "official"),
            ("Osprey phantom", "tab:red", ph, "osprey")]
  for j, acq in enumerate(ACQS):
    ax = axs[j]
    for lab, c, src, arm in series:
      arr = np.array(src[acq] if arm is None else src[acq][arm])
      mu = arr.mean(0)
      ax.plot(GRID, mu, color=c, lw=1.6, label=f"{lab} (n={len(arr)})")
    ax.set_title(f"{acq} — mean magnitude")
    ax.set_xlim(PPM_HI, PPM_LO); ax.set_xlabel("ppm")
    for p in PEAKS.values():
      if PPM_LO < p < PPM_HI:
        ax.axvline(p, color="0.88", lw=0.6, zorder=0)
    if j == 0:
      ax.legend(loc="upper right", fontsize=9); ax.set_ylabel("norm. magnitude")
  fig.suptitle("SIM (model training) vs official vs Osprey phantoms — pooled over 144 recipes, max-normalised", fontsize=13)
  fig.tight_layout(rect=[0, 0, 1, 0.95])
  out = "models/cyclegan/GAN_check/sim_vs_phantom_threeway.png"
  fig.savefig(out, dpi=140); plt.close(fig)

  # numeric: L2 distance of each arm's mean to SIM mean (edit_off), + off-peak baseline
  def edge(m):
    return float(np.r_[m[:60], m[-60:]].mean())
  sm = np.array(sim["edit_off"]).mean(0)
  om = np.array(ph["edit_off"]["official"]).mean(0)
  rm = np.array(ph["edit_off"]["osprey"]).mean(0)
  print(f"edit_off off-peak baseline (norm.): SIM={edge(sm):.4f}  official={edge(om):.4f}  osprey={edge(rm):.4f}")
  print(f"edit_off mean L2 to SIM:  official={np.linalg.norm(om-sm):.3f}   osprey={np.linalg.norm(rm-sm):.3f}")
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
