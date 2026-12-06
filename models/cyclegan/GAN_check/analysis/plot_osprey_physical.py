#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Osprey V2 vs official — PHYSICAL-amplitude comparison, strictly mirroring
mrsnet/noise_estimator.py::plot_spectrum_noise.

Calibration (noise_estimator口径): scale each arm by  naa_basis_max / naa_arm_peak * [NAA]
(scaling computed from edit_off, applied to all acquisitions) so both arms land on the
basis "amplitude per mM" scale. get_f() native resolution; official is resampled onto the
Osprey frequency grid (analogue of noise_estimator resampling sim onto the exp grid).

Per acquisition (edit_on AND edit_off) one figure, GridSpec 3x2:
  real (full) / imaginary (full) / difference (Osprey-official) / residual histogram + GG fit.
frequency_ranges defaults to None (as in noise_estimator) -> no yellow axvspan, full-window
histogram. No metabolite peak lines. Dynamic dist-legend position. Residuals fit with a
generalized Gaussian (curve_fit) and overlaid with mu/sigma/beta.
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
from mrsnet.noise_estimator import GGNoiseEstimator
from mrsnet.noise_model_fitter import GGNoiseModelFitter

METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
ACQS = ["edit_on", "edit_off"]            # one figure per acquisition, like noise_estimator
VIEW_PPM_LO, VIEW_PPM_HI = 0.0, 5.0        # display + histogram window (metabolite region)
FREQUENCY_RANGES = None                    # default in noise_estimator -> no yellow bands
FIT_METHOD = "curve_fit"
OUT_DIR = _REPO + "/tmp_plot_batch/osprey_V2 and phantom/physical"

import json
with open("data/benchmark/benchmark_sequences.json") as f:
  SEQS = json.load(f)

_est = GGNoiseEstimator(series=sorted(SEQS)[0], plot=False)
NAA_BASIS_MAX = float(np.max(np.abs(_est.basis.spectra["NAA"]["edit_off"].get_f()[0])))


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
  for s, c in zip(ds.spectra, ds.concentrations, strict=False):
    elem = s[sorted(s.keys())[0]].id.split("/")[2].rstrip("/")
    cand = [f for f in folders if elem.startswith(f)]
    if cand:
      out[max(cand, key=len)] = (s, c)
  return out


def arm_scaling(spec_dict, conc):
  """NAA-anchored physical scaling computed from edit_off (applied to all acquisitions)."""
  eoff, foff = spec_dict["edit_off"].get_f()
  naa = _est.find_naa_peak(eoff, foff)
  naa_conc = float(conc.get("NAA", 0.0) or 0.0)
  if naa["Max"] > 0 and naa_conc > 0:
    return NAA_BASIS_MAX / naa["Max"] * naa_conc
  return 1.0


def plot_acq(eid, recipe, acq, osp_pair, off_pair, out_path):
  osp_sd, osp_c = osp_pair
  off_sd, off_c = off_pair
  if acq not in osp_sd or acq not in off_sd:
    return False
  osp_scale = arm_scaling(osp_sd, osp_c)
  off_scale = arm_scaling(off_sd, off_c)

  exp, exp_freq = osp_sd[acq].get_f()          # Osprey = "experimental" (native grid kept)
  exp = exp * osp_scale
  off, off_freq = off_sd[acq].get_f()
  off = off * off_scale
  # resample official onto the Osprey frequency grid (real & imag separately)
  off_rs = np.interp(exp_freq, off_freq, off.real) + 1j * np.interp(exp_freq, off_freq, off.imag)
  err = exp - off_rs
  freq = -exp_freq                              # chemical shift

  fig = plt.figure(figsize=(20, 15))
  gs = plt.GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 1])
  gs.update(hspace=0.4, wspace=0.3)
  ax_real = fig.add_subplot(gs[0, :]); ax_imag = fig.add_subplot(gs[1, :])
  ax_diff = fig.add_subplot(gs[2, 0]); ax_dist = fig.add_subplot(gs[2, 1])
  fig.suptitle(f'{eid}/{recipe} - {acq.replace("_", " ").title()} '
               f'(physical, NAA x [NAA] anchored)', fontsize=14)

  ax_real.plot(freq, off_rs.real, label='official')
  ax_real.plot(freq, exp.real, label='Osprey V2')
  ax_real.set_title('Real Component', fontsize=14)
  ax_real.set_xlabel('Chemical Shift (ppm)', fontsize=12); ax_real.set_ylabel('Amplitude', fontsize=12)
  ax_real.legend(fontsize=12, loc='upper right'); ax_real.grid(True, alpha=0.3); ax_real.set_xlim(VIEW_PPM_HI, VIEW_PPM_LO)
  if FREQUENCY_RANGES:
    for start, end in FREQUENCY_RANGES:
      ax_real.axvspan(start, end, alpha=0.2, color='yellow')

  ax_imag.plot(freq, off_rs.imag, label='official')
  ax_imag.plot(freq, exp.imag, label='Osprey V2')
  ax_imag.set_title('Imaginary Component', fontsize=14)
  ax_imag.set_xlabel('Chemical Shift (ppm)', fontsize=12); ax_imag.set_ylabel('Amplitude', fontsize=12)
  ax_imag.legend(fontsize=12, loc='upper right'); ax_imag.grid(True, alpha=0.3); ax_imag.set_xlim(VIEW_PPM_HI, VIEW_PPM_LO)
  if FREQUENCY_RANGES:
    for start, end in FREQUENCY_RANGES:
      ax_imag.axvspan(start, end, alpha=0.2, color='yellow')

  mae = float(np.mean(np.abs(err)))
  ax_diff.plot(freq, err.real, 'r-', label='Real')
  ax_diff.plot(freq, err.imag, 'g-', label='Imaginary')
  ax_diff.set_title(f'Difference (Osprey - official, MAE: {mae:.4e})', fontsize=14)
  ax_diff.set_xlabel('Chemical Shift (ppm)', fontsize=12); ax_diff.set_ylabel('Amplitude', fontsize=12)
  ax_diff.legend(fontsize=12, loc='upper right'); ax_diff.grid(True, alpha=0.3); ax_diff.set_xlim(VIEW_PPM_HI, VIEW_PPM_LO)
  if FREQUENCY_RANGES:
    for start, end in FREQUENCY_RANGES:
      ax_diff.axvspan(start, end, alpha=0.2, color='yellow')

  if FREQUENCY_RANGES:
    mask = np.zeros_like(freq, dtype=bool)
    for start, end in FREQUENCY_RANGES:
      mask |= (start <= freq) & (freq <= end)
  else:
    mask = (VIEW_PPM_LO <= freq) & (freq <= VIEW_PPM_HI)

  fitter = GGNoiseModelFitter(FIT_METHOD)
  for comp, color, lab in [(err.real[mask], 'red', 'Re'), (err.imag[mask], 'green', 'Im')]:
    ax_dist.hist(comp.flatten(), bins='auto', density=True, color=color, alpha=0.4,
                 label=f'{lab} (MAE: {np.mean(np.abs(comp)):.4e})')
    try:
      p = fitter.fit_generalized_gaussian_curve_fit(comp)
    except Exception:
      p = None
    if p is not None:
      x = np.linspace(np.min(comp), np.max(comp), 100)
      y = GGNoiseModelFitter().gen_gaussian(x, p["location"], p["scale"], p["shape"])
      ax_dist.plot(x, y, color=color, linestyle='-',
                   label=f'{lab}Fit (μ={p["location"]:.2f}, σ={p["scale"]:.2f}, β={p["shape"]:.2f})')
  ax_dist.set_title(f'Error Distribution ({FIT_METHOD} fit)', fontsize=14)
  ax_dist.set_xlabel('Error Amplitude', fontsize=12); ax_dist.set_ylabel('Density', fontsize=12)
  xl = ax_dist.get_xlim()
  loc = 'upper right' if abs(0 - xl[0]) < abs(0 - xl[1]) else 'upper left'
  ax_dist.legend(fontsize=12, loc=loc); ax_dist.grid(True, alpha=0.3)

  plt.subplots_adjust(top=0.9)
  fig.savefig(out_path, dpi=130, bbox_inches='tight')
  plt.close(fig)
  return True


def main():
  os.makedirs(OUT_DIR, exist_ok=True)
  # clear previous edit_off-only physical figures
  for f in os.listdir(OUT_DIR):
    if f.endswith("__physical.png") or f.endswith(".png"):
      os.remove(os.path.join(OUT_DIR, f))
  total = 0
  for eid in sorted(SEQS):
    offv = SEQS[eid][0]
    folders = sorted(set(recipe_folders(eid, "Osprey_WS_ON")) & set(recipe_folders(eid, offv)))
    osp = load_arm(eid, "Osprey_WS_ON", folders)
    off = load_arm(eid, offv, folders)
    for recipe in sorted(set(osp) & set(off)):
      for acq in ACQS:
        op = os.path.join(OUT_DIR, f"{eid}__{recipe}__{acq}.png")
        if plot_acq(eid, recipe, acq, osp[recipe], off[recipe], op):
          total += 1
    print(f"{eid}: done ({offv})", flush=True)
  print(f"TOTAL figures (recipes x acqs): {total}")


if __name__ == "__main__":
  main()
