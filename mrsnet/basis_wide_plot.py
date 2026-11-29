# mrsnet/basis_wide_plot.py - MRSNet - basis plots over a wide ppm range
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Zien Ma, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Wide-ppm basis plotting helpers.

This module intentionally does not modify the existing Basis.plot/Spectrum.plot
logic. It provides an additional plotting path for saving basis figures over a
much wider ppm axis.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

import mrsnet.molecules as molecules


def plot_basis_wide_ppm(basis, data="magnitude"):
  """Plot basis spectra over the full native ppm axis without using rescale_fft().

  Args:
      basis: Basis instance.
      data: One of 'magnitude', 'phase', 'real', 'imaginary'.

  Returns
  -------
  matplotlib.figure.Figure
      The native-ppm figure with a stable metabolite-by-acquisition grid.
  """
  acqs = basis.acquisitions
  num_m = len(basis.spectra)
  num_a = len(acqs)
  fig, axes = plt.subplots(num_m, num_a, sharex=True, sharey="row", squeeze=False)

  super_title = (
      f"FFT Basis Wide PPM: {basis.source} ({basis.manufacturer}) @ "
      f"{basis.omega}Hz Linewidth: {basis.linewidth} - {basis.pulse_sequence.upper()}"
  )
  plt.suptitle(super_title)

  pad = 5
  ppm_min = None
  ppm_max = None
  for acq in sorted(acqs):
    for metab in sorted(basis.spectra.keys()):
      _, x_vals = basis.spectra[metab][acq].get_f()
      curr_min = float(np.min(x_vals))
      curr_max = float(np.max(x_vals))
      ppm_min = curr_min if ppm_min is None else min(ppm_min, curr_min)
      ppm_max = curr_max if ppm_max is None else max(ppm_max, curr_max)
  ppm_span = ppm_max - ppm_min
  ppm_pad = max(ppm_span * 0.02, 0.05)
  plot_ppm_min = ppm_min - ppm_pad
  plot_ppm_max = ppm_max + ppm_pad

  for col, acq in enumerate(sorted(acqs)):
    for row, metab in enumerate(sorted(basis.spectra.keys())):
      ax = axes[row, col]
      spec = basis.spectra[metab][acq]
      y_vals, x_vals = spec.get_f()
      if data == "magnitude":
        y_plot = np.abs(y_vals)
        ax.set_ylabel("Magn.")
      elif data == "phase":
        y_plot = np.angle(y_vals)
        ax.set_ylabel("Phase")
      elif data == "real":
        y_plot = np.real(y_vals)
        ax.set_ylabel("Re")
      elif data == "imaginary":
        y_plot = np.imag(y_vals)
        ax.set_ylabel("Im")
      else:
        raise RuntimeError("Unknown plot mode " + str(data))

      ax.plot(x_vals, y_plot)
      ax.set_xlim(plot_ppm_min, plot_ppm_max)
      ax.xaxis.set_major_formatter(FuncFormatter(lambda x_val, tick_pos: f"{-x_val + 0.0:.8g}"))
      ax.set_xlabel("Frequency (ppm)")

      ml = molecules.convert_names([metab], shorten=True)[0]
      if col == 0:
        ax.annotate(
            ml,
            xy=(0, 0.5),
            xytext=(-ax.yaxis.labelpad - pad, 0),
            xycoords=ax.yaxis.label,
            textcoords="offset points",
            size="large",
            ha="right",
            va="center",
        )
      else:
        ax.set_ylabel("")
      if row == 0:
        ax.annotate(
            acq,
            xy=(0.5, 1),
            xytext=(0, pad),
            xycoords="axes fraction",
            textcoords="offset points",
            size="large",
            ha="center",
            va="baseline",
        )
      if row != num_m - 1:
        ax.set_xlabel("")

  return fig
