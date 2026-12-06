#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Re-plot E4d with three lines per panel:
  - official, NO phase correction (current pipeline default, Cfg phase_correct=None)
  - official, WITH ACME phase correction (Cfg phase_correct='acme'; load_dicom already
    requests phase_correct=True, so this enables it)
  - Osprey V2 (already preprocessed/phase-corrected by Osprey)
Rows: real / imaginary / magnitude. Model-input view: rescale_fft 2048pt, per-sample
normalised by max|edit_off|. magnitude is phase-invariant, so official-noPhase vs
official-acme magnitude being identical proves phase correction does not change the noise.
"""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mrsnet.cfg import Cfg
Cfg.init(os.path.realpath("mrsnet.py"))
import mrsnet.dataset as dataset

EID = "E4d"
OFF_VAR = "MEGA_RAW_Combi_WS_ON"
METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
ACQS = ["edit_off", "edit_on", "difference"]
PPM_LO, PPM_HI = 1.0, 4.5
PEAKS = {"NAA": 2.01, "Cr": 3.03, "Glu": 2.35, "Gln": 2.45, "GABA": 3.00}
OUT_DIR = _REPO + "/tmp_plot_batch/osprey_V2 and phantom/E4d_phase"


def recipe_folders(variant):
  d = os.path.join("data/benchmark", EID, variant)
  return sorted(f for f in os.listdir(d) if os.path.isdir(os.path.join(d, f)))


def load_arm(variant, folders):
  base = os.path.join("data/benchmark", EID)
  ds = dataset.Dataset(EID).load_dicoms(
      os.path.join(base, variant),
      concentrations=os.path.join(base, "concentrations.json"),
      metabolites=METS, verbose=0)
  out = {}
  for s in ds.spectra:
    elem = s[sorted(s.keys())[0]].id.split("/")[2].rstrip("/")
    cand = [f for f in folders if elem.startswith(f)]
    if cand:
      out[max(cand, key=len)] = s
  return out


def view(spec_dict):
  nf = None
  if "edit_off" in spec_dict:
    e, _ = spec_dict["edit_off"].rescale_fft(high_ppm=-4.5, low_ppm=-1, npts=2048)
    nf = np.max(np.abs(e))
  out = {}
  for a in ACQS:
    if a not in spec_dict:
      continue
    c, rnu = spec_dict[a].rescale_fft(high_ppm=-4.5, low_ppm=-1, npts=2048)
    d = nf if nf else np.max(np.abs(c))
    out[a] = (-rnu, np.real(c) / d, np.imag(c) / d, np.abs(c) / d)
  return out


def main():
  os.makedirs(OUT_DIR, exist_ok=True)
  folders = sorted(set(recipe_folders("Osprey_WS_ON")) & set(recipe_folders(OFF_VAR)))

  # Osprey once (phase_correct gated False for preprocessed regardless of Cfg)
  osp = load_arm("Osprey_WS_ON", folders)
  # Official without phase correction
  Cfg.val["phase_correct"] = None
  off_np = load_arm(OFF_VAR, folders)
  # Official with ACME phase correction
  Cfg.val["phase_correct"] = "acme"
  off_pc = load_arm(OFF_VAR, folders)
  Cfg.val["phase_correct"] = None

  common = sorted(set(osp) & set(off_np) & set(off_pc))
  print(f"{EID}: {len(common)} recipes")
  rows = [("real", 1), ("imaginary", 2), ("magnitude", 3)]
  for recipe in common:
    ov, npv, pcv = view(osp[recipe]), view(off_np[recipe]), view(off_pc[recipe])
    fig, axs = plt.subplots(3, 3, figsize=(18, 12), sharex=True)
    for j, acq in enumerate(ACQS):
      if acq not in npv:
        continue
      for i, (lab, idx) in enumerate(rows):
        ax = axs[i, j]
        ax.plot(npv[acq][0], npv[acq][idx], color="tab:blue", lw=1.1, label="official (no phase)")
        ax.plot(pcv[acq][0], pcv[acq][idx], color="tab:green", lw=1.1, label="official (acme phase)")
        ax.plot(ov[acq][0], ov[acq][idx], color="tab:red", lw=1.1, label="Osprey V2")
        ax.set_title(f"{acq} — {lab}")
        ax.set_xlim(PPM_HI, PPM_LO)
        ax.axhline(0, color="0.7", lw=0.6)
        for p in PEAKS.values():
          ax.axvline(p, color="0.88", lw=0.6, zorder=0)
        if i == 2:
          ax.set_xlabel("ppm")
        if i == 0 and j == 0:
          ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{EID} recipe={recipe}  |  official no-phase vs ACME-phase vs Osprey "
                 f"(rescale_fft 2048pt, norm by max|edit_off|)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT_DIR, f"{EID}__{recipe}__phase.png"), dpi=130)
    plt.close(fig)
  print(f"wrote {len(common)} figures to {OUT_DIR}")


if __name__ == "__main__":
  main()
