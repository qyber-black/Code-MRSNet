#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One Osprey-V2-vs-official overlay per recipe, for all 144 benchmark recipes.

Same loading / featurisation as plot_osprey_vs_official.py, but loops over every
matched recipe in every benchmark experiment and saves one figure each (2 rows:
real / magnitude; 3 cols: edit_off / edit_on / difference). Per-spectrum
max-normalised; only lineshape / baseline / phase differences are meaningful.

Output dir is fixed to the requested path (contains a space).
"""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mrsnet.dataset as dataset

OUT_DIR = _REPO + "/tmp_plot_batch/osprey_V2 and phantom"
METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
PPM_LO, PPM_HI = 1.0, 4.5
GRID = np.linspace(PPM_LO, PPM_HI, 1024)
ACQS = ["edit_off", "edit_on", "difference"]
PEAKS = {"NAA": 2.01, "Cr": 3.03, "Glu": 2.35, "Gln": 2.45, "GABA": 3.00}


def recipe_elem(spec_id):
  parts = spec_id.split("/")
  return parts[2] if len(parts) > 2 else spec_id


def recipe_folders(eid, variant):
  d = os.path.join("data/benchmark", eid, variant)
  return sorted(f for f in os.listdir(d) if os.path.isdir(os.path.join(d, f)))


def load_arm(eid, variant, folders):
  base = os.path.join("data/benchmark", eid)
  ds = dataset.Dataset(eid).load_dicoms(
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


def model_view(spec_dict):
  """Reproduce exactly what the model is fed (mrsnet/dataset.py::_export_spectra,
  normalise=True): rescale_fft to the 2048-pt ppm window [-4.5,-1], then divide every
  acquisition by max(|edit_off|) (per-sample, edit_off-anchored), keeping phase.
  Returns acq -> (true_ppm_x, real_norm, imag_norm). real and imaginary are the model's
  input channels (datatype = [imaginary, real])."""
  nf = None
  if "edit_off" in spec_dict:
    eoff, _ = spec_dict["edit_off"].rescale_fft(high_ppm=-4.5, low_ppm=-1, npts=2048)
    nf = np.max(np.abs(eoff))
  out = {}
  for a in ACQS:
    if a not in spec_dict:
      continue
    cfft, rnu = spec_dict[a].rescale_fft(high_ppm=-4.5, low_ppm=-1, npts=2048)
    denom = nf if nf else np.max(np.abs(cfft))
    out[a] = (-rnu, np.real(cfft) / denom, np.imag(cfft) / denom)  # x = -rnu -> true ppm
  return out


def plot_recipe(eid, recipe, osp_s, off_s, out_path):
  osp_v, off_v = model_view(osp_s), model_view(off_s)
  fig, axs = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
  for j, acq in enumerate(ACQS):
    if acq not in osp_v or acq not in off_v:
      continue
    ox, orl, oim = osp_v[acq]
    fx, frl, fim = off_v[acq]
    for i, (oxx, osig, fxx, fsig, lab) in enumerate([(ox, orl, fx, frl, "real"),
                                                      (ox, oim, fx, fim, "imaginary")]):
      ax = axs[i, j]
      ax.plot(fxx, fsig, color="tab:blue", lw=1.3, label="official")
      ax.plot(oxx, osig, color="tab:red", lw=1.3, label="Osprey V2")
      ax.set_title(f"{acq} — {lab}")
      ax.set_xlim(PPM_HI, PPM_LO)  # standard MRS: high ppm on left (idempotent under sharex)
      ax.axhline(0, color="0.7", lw=0.6)
      if i == 1:
        ax.set_xlabel("ppm")
      for p in PEAKS.values():
        if PPM_LO < p < PPM_HI:
          ax.axvline(p, color="0.85", lw=0.6, zorder=0)
      if i == 0 and j == 0:
        ax.legend(loc="upper right", fontsize=9)
  fig.suptitle(f"{eid}  recipe={recipe}\nOsprey V2 (red) vs official (blue) — model input view "
               f"(rescale_fft 2048pt, normalised by max|edit_off|)", fontsize=13)
  fig.tight_layout(rect=[0, 0, 1, 0.96])
  fig.savefig(out_path, dpi=130)
  plt.close(fig)


def main():
  os.makedirs(OUT_DIR, exist_ok=True)
  with open("data/benchmark/benchmark_sequences.json") as f:
    seqs = json.load(f)
  total = 0
  for eid in sorted(seqs):
    off_var = seqs[eid][0]
    folders = sorted(set(recipe_folders(eid, "Osprey_WS_ON")) & set(recipe_folders(eid, off_var)))
    osp = load_arm(eid, "Osprey_WS_ON", folders)
    off = load_arm(eid, off_var, folders)
    common = sorted(set(osp) & set(off))
    for recipe in common:
      safe = recipe.replace("/", "_")
      out_path = os.path.join(OUT_DIR, f"{eid}__{safe}.png")
      plot_recipe(eid, recipe, osp[recipe], off[recipe], out_path)
      total += 1
    print(f"{eid}: {len(common)} recipes ({off_var})", flush=True)
  print(f"TOTAL recipes plotted: {total}")


if __name__ == "__main__":
  main()
