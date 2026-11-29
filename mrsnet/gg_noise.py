# mrsnet/gg_noise.py - MRSNet - generalised Gaussian noise model from measured spectra
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Zien Ma, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein <frank@langbein.org>, Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generalised Gaussian (GG) noise model for simulated spectra.

The noise parameters (location, scale, shape) were fitted per measured spectrum,
acquisition (edit_off, edit_on) and datatype (real, imaginary) to the residual
between a measured spectrum and its simulation. They are stored in a CSV file
next to the basis, named

  PREFIX_GG-NOISE_SEQUENCE_LINEWIDTH_SAMPLERATE_SAMPLES_OMEGA.csv

with the columns Experiment, Spectrum, Sequence, Acquisition, Datatype,
Location, Scale, Shape and HighestPeakMetabolitConcetration. The measured
spectra were scaled so that the peak of the reference metabolite matches its
basis peak times its concentration; dividing location and scale by that
concentration gives the noise for a spectrum whose reference peak has unit
concentration.

The model draws the parameters of one measured spectrum for all acquisitions
and datatypes together, so their correlations are kept, and adds Gaussian
jitter with a Silverman bandwidth per dimension: a kernel density estimate
with a diagonal bandwidth. Shape and scale are positive and skewed, so they are
modelled on the logarithmic scale; location is modelled linearly.
"""

import os

import numpy as np
import pandas as pd

from mrsnet.constants import SOURCE_FIDA, SOURCE_FIDA_2D, SOURCE_LCMODEL, SOURCE_PYGAMMA, SOURCE_SU_PREFIX

# File name prefix of the noise parameter files for each basis source.
PREFIXES = {SOURCE_FIDA: 'FIDA', SOURCE_FIDA_2D: 'FIDA2D', SOURCE_LCMODEL: 'LCMODEL', SOURCE_PYGAMMA: 'PYGAMMA'}
PARAMETERS = ('Shape', 'Scale', 'Location')
REFERENCE_COLUMN = 'HighestPeakMetabolitConcetration'


def file_prefix(source):
  """Return the noise parameter file prefix for a basis source."""
  if source in PREFIXES:
    return PREFIXES[source]
  if source.startswith(SOURCE_SU_PREFIX):
    return 'SU3T'
  raise RuntimeError(f"No GG noise parameters defined for basis source {source}")


def _linewidth_matches(field, linewidth):
  if field.lower() == 'none':
    return linewidth is None
  if linewidth is None:
    return False
  try:
    return abs(float(field) - float(linewidth)) < 1e-2
  except ValueError:
    return False


def _name_matches(name, prefix, source, pulse_sequence, linewidth, sample_rate, samples, omega):
  if not name.endswith('.csv'):
    return False
  vals = name[:-4].split('_')
  if len(vals) != 7 or vals[0] != prefix or vals[1] != 'GG-NOISE':
    return False
  try:
    n = int(vals[5])
    return (vals[2].lower() == pulse_sequence
            and _linewidth_matches(vals[3], linewidth)
            and int(vals[4]) == int(sample_rate)
            # LCModel bases have twice the samples of the spectra the noise was estimated on.
            and (n == int(samples) or (source == SOURCE_LCMODEL and 2 * n == int(samples)))
            and abs(float(vals[6]) - float(omega)) < 1e-2)
  except (TypeError, ValueError):
    return False


def find_parameter_file(paths, source, pulse_sequence, linewidth, sample_rate, samples, omega):
  """Find the noise parameter CSV for a basis.

  Each path is searched as given and with the source appended, in the folder
  itself, in basis_files/, and in every folder whose name starts with the
  pulse sequence (the layouts of the basis distribution).
  """
  prefix = file_prefix(source)
  searched = []
  for path in paths:
    for base in dict.fromkeys([path, os.path.join(path, source)]):
      if not os.path.isdir(base):
        continue
      dirs = [base]
      for sub in sorted(os.listdir(base)):
        if os.path.isdir(os.path.join(base, sub)) and (sub == 'basis_files' or sub.startswith(pulse_sequence)):
          dirs.append(os.path.join(base, sub))
      for d in dirs:
        searched.append(d)
        for name in sorted(os.listdir(d)):
          if _name_matches(name, prefix, source, pulse_sequence, linewidth, sample_rate, samples, omega):
            return os.path.join(d, name)
  raise RuntimeError(f"GG noise parameters not found for {source}-{pulse_sequence}-{linewidth}-{sample_rate}-"
                     f"{samples}-{omega} (searched {', '.join(searched) if searched else 'no existing folder'})")


def _bandwidth(x):
  """Silverman bandwidth per column for a product Gaussian kernel."""
  n, d = x.shape
  if n < 2:
    return np.zeros(d)
  sd = np.std(x, axis=0, ddof=1)
  iqr = np.subtract(*np.percentile(x, [75, 25], axis=0)) / 1.349
  spread = np.where(iqr > 0, np.minimum(sd, iqr), sd)
  return spread * (4.0 / ((d + 2) * n)) ** (1.0 / (d + 4))


class GGNoiseModel:
  """Sample GG noise parameters from those fitted to measured spectra."""

  def __init__(self, df, file=None):
    """Build the model from a parameter table (see the module documentation)."""
    missing = [c for c in ('Experiment', 'Spectrum', 'Sequence', 'Acquisition', 'Datatype', *PARAMETERS,
                           REFERENCE_COLUMN) if c not in df.columns]
    if missing:
      raise RuntimeError(f"GG noise parameter table {file} lacks columns {missing}")
    self.file = file
    self.acquisitions = sorted(df['Acquisition'].unique())
    self.datatypes = ['real', 'imaginary']
    # One row per measured spectrum with all acquisitions and datatypes.
    keys = ['Experiment', 'Spectrum', 'Sequence']
    self.columns = [(a, dt, p) for a in self.acquisitions for dt in self.datatypes for p in PARAMETERS]
    table = df.pivot_table(index=keys, columns=['Acquisition', 'Datatype'],
                           values=[*PARAMETERS, REFERENCE_COLUMN], aggfunc='first')
    full = table.dropna()
    self.n_dropped = len(table) - len(full)
    if len(full) < 1:
      raise RuntimeError(f"No spectrum in {file} has GG noise parameters for all acquisitions and datatypes")
    values = np.empty((len(full), len(self.columns)))
    for j, (a, dt, p) in enumerate(self.columns):
      v = full[(p, a, dt)].to_numpy(dtype=np.float64)
      ref = full[(REFERENCE_COLUMN, a, dt)].to_numpy(dtype=np.float64)
      if np.any(ref <= 0):
        raise RuntimeError(f"Non-positive {REFERENCE_COLUMN} in {file}")
      if p == 'Shape':
        if np.any(v <= 0):
          raise RuntimeError(f"Non-positive GG shape in {file}")
        v = np.log(v)
      elif p == 'Scale':
        if np.any(v <= 0):
          raise RuntimeError(f"Non-positive GG scale in {file}")
        v = np.log(v / ref)
      else:
        v = v / ref
      values[:, j] = v
    self.values = values
    self.bandwidth = _bandwidth(values)

  @classmethod
  def load(cls, file):
    """Load the model from a parameter CSV file."""
    return cls(pd.read_csv(file, encoding='utf-8-sig'), file=file)

  def sample(self):
    """Draw one parameter set.

    Returns
    -------
        dict: acquisition -> datatype -> (location, scale, shape) for unit reference concentration
    """
    row = self.values[np.random.randint(len(self.values))]
    x = row + self.bandwidth * np.random.standard_normal(len(row))
    out = {}
    for (a, dt, p), v in zip(self.columns, x, strict=True):
      out.setdefault(a, {}).setdefault(dt, {})[p] = v
    return {a: {dt: (q['Location'], float(np.exp(q['Scale'])), float(np.exp(q['Shape'])))
                for dt, q in d.items()} for a, d in out.items()}

  def describe(self):
    """Return a short description of the model."""
    return (f"GG noise model from {self.file}: {len(self.values)} spectra"
            + (f" ({self.n_dropped} incomplete ones dropped)" if self.n_dropped else ""))
