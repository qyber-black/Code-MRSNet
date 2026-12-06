#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reuse mrsnet/noise_estimator.py's process_spectrum + plot_spectrum_noise VERBATIM to
compare Osprey vs official — only the data import is changed.

noise_estimator compares exp vs basis-SIM. Here:
  - exp  (the "Experimental" line)  = Osprey V2
  - sim-slot (the "Simulated" line) = official, fed through a basis.combine() shim
process_spectrum scales only exp (to basis-NAA units) and treats the other side as already
in basis units, so the official spectra are pre-scaled to basis-NAA units in the LOADER
(via Spectrum.scale). All scaling-of-exp, sim-resample-to-exp-grid, err=exp-sim, GG fit and
plotting are noise_estimator's untouched code.

Figures (gg-noise_cmp_<recipe>_<acq>.png) therefore read: Experimental = Osprey, Simulated = official.
"""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
import os
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrsnet.cfg import Cfg
Cfg.init(os.path.realpath("mrsnet.py"))
import mrsnet.dataset as dataset
from mrsnet.noise_estimator import GGNoiseEstimator
from mrsnet.noise_model_fitter import GGNoiseModelFitter

METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
OUT_ROOT = _REPO + "/tmp_plot_batch/osprey_V2 and phantom/noise_estimator_style"
SEQS = json.load(open("data/benchmark/benchmark_sequences.json"))
VIEW_HI, VIEW_LO = 5.0, 0.0   # ppm display window (high on left)


class OspreyVsOfficial(GGNoiseEstimator):
  """Same as GGNoiseEstimator but plot_spectrum_noise relabels the two lines
  Osprey (=exp) / official (=sim-slot) and limits the spectral x-axis to 5-0 ppm.
  Copied from noise_estimator.plot_spectrum_noise; ONLY labels + x-limits changed."""
  def plot_spectrum_noise(self, spectrum_name, series, variant, sim_data, exp_data, errors, exp_freqs, results, plots_dir):
    for acq in ["edit_on", "edit_off"]:
      fig = plt.figure(figsize=(20, 15))
      gs = plt.GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 1]); gs.update(hspace=0.4, wspace=0.3)
      ax_real = fig.add_subplot(gs[0, :]); ax_imag = fig.add_subplot(gs[1, :])
      ax_diff = fig.add_subplot(gs[2, 0]); ax_dist = fig.add_subplot(gs[2, 1])
      fig.suptitle(f'{series}/{variant}/{spectrum_name} - {acq.replace("_", " ").title()}', fontsize=14)
      sim = sim_data[acq]; exp = exp_data[acq]; err = errors[acq]; freq = -exp_freqs

      ax_real.plot(freq, exp.real, label='Osprey V2')        # was 'Experimental'
      ax_real.plot(freq, sim.real, label='official')          # was 'Simulated'
      ax_real.set_title('Real Component', fontsize=14)
      ax_real.set_xlabel('Chemical Shift (ppm)', fontsize=12); ax_real.set_ylabel('Amplitude', fontsize=12)
      ax_real.legend(fontsize=12, loc='upper right'); ax_real.grid(True, alpha=0.3); ax_real.set_xlim(VIEW_HI, VIEW_LO)
      if self.frequency_ranges:
        for start, end in self.frequency_ranges:
          ax_real.axvspan(start, end, alpha=0.2, color='yellow')

      ax_imag.plot(freq, exp.imag, label='Osprey V2')
      ax_imag.plot(freq, sim.imag, label='official')
      ax_imag.set_title('Imaginary Component', fontsize=14)
      ax_imag.set_xlabel('Chemical Shift (ppm)', fontsize=12); ax_imag.set_ylabel('Amplitude', fontsize=12)
      ax_imag.legend(fontsize=12, loc='upper right'); ax_imag.grid(True, alpha=0.3); ax_imag.set_xlim(VIEW_HI, VIEW_LO)
      if self.frequency_ranges:
        for start, end in self.frequency_ranges:
          ax_imag.axvspan(start, end, alpha=0.2, color='yellow')

      ax_diff.plot(freq, err.real, 'r-', label='Real')
      ax_diff.plot(freq, err.imag, 'g-', label='Imaginary')
      ax_diff.set_title(f'Difference (Osprey - official, MAE: {results[acq]["mae_spectrum_fit"]:.4e})', fontsize=14)
      ax_diff.set_xlabel('Chemical Shift (ppm)', fontsize=12); ax_diff.set_ylabel('Amplitude', fontsize=12)
      ax_diff.legend(fontsize=12, loc='upper right'); ax_diff.grid(True, alpha=0.3); ax_diff.set_xlim(VIEW_HI, VIEW_LO)
      if self.frequency_ranges:
        for start, end in self.frequency_ranges:
          ax_diff.axvspan(start, end, alpha=0.2, color='yellow')

      if self.frequency_ranges:
        mask = np.zeros_like(freq, dtype=bool)
        for start, end in self.frequency_ranges:
          mask |= (start <= freq) & (freq <= end)
      else:
        mask = np.ones_like(freq, dtype=bool)

      error_real = err.real[mask]
      ax_dist.hist(error_real.flatten(), bins='auto', density=True, color='red', alpha=0.4,
                   label=f'Re (MAE: {results[acq]["real"]["mae_error_dist"]:.4e})')
      error_imag = err.imag[mask]
      ax_dist.hist(error_imag.flatten(), bins='auto', density=True, color='green', alpha=0.4,
                   label=f'Im (MAE: {results[acq]["imaginary"]["mae_error_dist"]:.4e})')
      pr = results[acq]["real"]; pi = results[acq]["imaginary"]
      xr = np.linspace(np.min(error_real), np.max(error_real), 100)
      xi = np.linspace(np.min(error_imag), np.max(error_imag), 100)
      yr = GGNoiseModelFitter().gen_gaussian(xr, pr["location"], pr["scale"], pr["shape"])
      yi = GGNoiseModelFitter().gen_gaussian(xi, pi["location"], pi["scale"], pi["shape"])
      ax_dist.plot(xr, yr, 'r-', label=f'ReFit (μ={pr["location"]:.2f}, σ={pr["scale"]:.2f}, β={pr["shape"]:.2f})')
      ax_dist.plot(xi, yi, 'g-', label=f'ImFit (μ={pi["location"]:.2f}, σ={pi["scale"]:.2f}, β={pi["shape"]:.2f})')
      ax_dist.set_title(f'Error Distribution ({results["fitting_method"]} fit)', fontsize=14)
      ax_dist.set_xlabel('Error Amplitude', fontsize=12); ax_dist.set_ylabel('Density', fontsize=12)
      xl = ax_dist.get_xlim()
      loc = 'upper right' if abs(0 - xl[0]) < abs(0 - xl[1]) else 'upper left'
      ax_dist.legend(fontsize=12, loc=loc); ax_dist.grid(True, alpha=0.3)

      plt.subplots_adjust(top=0.9)
      plt.savefig(os.path.join(plots_dir, f'gg-noise_cmp_{spectrum_name}_{acq}.png'), dpi=300, bbox_inches='tight')
      plt.close()


class BasisShim:
  """Mimics the Basis interface used by process_spectrum: .metabolites, .spectra (for the
  NAA anchor), and .combine() — which returns the pre-scaled official spectra for the
  recipe currently being processed."""
  def __init__(self, real_basis):
    self.metabolites = real_basis.metabolites
    self.spectra = real_basis.spectra
    self._current = None
  def combine(self, concentrations, id=None):
    return self._current, None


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


def main():
  os.makedirs(OUT_ROOT, exist_ok=True)
  total = 0
  for eid in sorted(SEQS):
    offv = SEQS[eid][0]
    est = OspreyVsOfficial(series=eid, plot=True, fitting_method="curve_fit")
    naa_basis_max = float(np.max(np.abs(est.basis.spectra["NAA"]["edit_off"].get_f()[0])))
    shim = BasisShim(est.basis)
    est.basis = shim

    plots_dir = os.path.join(OUT_ROOT, eid)
    os.makedirs(plots_dir, exist_ok=True)

    folders = sorted(set(recipe_folders(eid, "Osprey_WS_ON")) & set(recipe_folders(eid, offv)))
    osp = load_arm(eid, "Osprey_WS_ON", folders)
    off = load_arm(eid, offv, folders)

    for recipe in sorted(set(osp) & set(off)):
      osp_sd, osp_c = osp[recipe]
      off_sd, off_c = off[recipe]
      naa_conc = float(osp_c.get("NAA", 0.0) or 0.0)
      if naa_conc <= 0:
        continue
      # --- import-side: pre-scale official to basis-NAA units (set Spectrum.scale) ---
      eoff, foff = off_sd["edit_off"].get_f()
      naa_off = est.find_naa_peak(eoff, foff)
      if naa_off["Max"] <= 0:
        continue
      off_scale = naa_basis_max / naa_off["Max"] * naa_conc
      for a in off_sd:
        off_sd[a].scale = off_scale
      # --- import-side: rewrite Osprey ids so spectrum_name (id.split('/')[-2]) == recipe ---
      for a in osp_sd:
        osp_sd[a].id = f"{eid}/{recipe}/s"
      shim._current = off_sd
      try:
        est.process_spectrum(osp_sd, osp_c, variant="Osprey_WS_ON", plots_dir=plots_dir)
        total += 1
      except Exception as e:
        print(f"  {eid}/{recipe}: skipped ({type(e).__name__}: {e})")
    print(f"{eid}: done ({offv})", flush=True)
  print(f"TOTAL recipes processed: {total}  (2 figs each: edit_on/edit_off)")


if __name__ == "__main__":
  main()
