# mrsnet/dataset.py - MRSNet - spectra dataset
#
# SPDX-FileCopyrightText: Copyright (C) 2019 Max Chandler, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2020-2025 Frank C Langbein <frank@langbein.org>, Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2022-2024 Zien Ma, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Dataset management for MRSNet.

This module provides the Dataset class for managing collections of spectra
and their corresponding concentrations, including loading from files,
generating synthetic data, and exporting for model training.
"""

import math
import os
from itertools import combinations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import sobol_seq
from tqdm import tqdm

from mrsnet.cfg import Cfg
from mrsnet.normalisation import normalise_concentrations, normalise_spectra
from mrsnet import molecules
from mrsnet.spectrum import Spectrum


class Dataset:
  """Collection of spectra and concentrations for training, testing, or prediction.

  This class manages datasets containing multiple spectra with their corresponding
  metabolite concentrations. It supports loading from files, generating synthetic
  data, and exporting for model training.

  Attributes
  ----------
      name (str): Name of the dataset
      metabolites (list): List of metabolite names in this dataset
      spectra (list): List of spectrum dictionaries (one per sample)
      concentrations (list): List of concentration dictionaries (one per sample)
      pulse_sequence (str): Pulse sequence type for all spectra
      noise_added (bool): Whether noise has been added to the spectra
  """

  def __init__(self, name):
    """Initialize a new dataset.

    Parameters
    ----------
        name (str): Name of the dataset
    """
    self.name = name
    self.metabolites = None
    self.spectra = []
    self.concentrations = []
    self.pulse_sequence = None
    self.noise_added = False
    self.gan_export = None

  @staticmethod
  def _random_baseline_curve(length, knots, scale):
    knots = max(4, int(knots))
    xs = np.linspace(0.0, 1.0, knots, dtype=np.float32)
    ys = np.random.normal(loc=0.0, scale=float(scale), size=knots).astype(np.float32)
    dense = np.linspace(0.0, 1.0, int(length), dtype=np.float32)
    return np.interp(dense, xs, ys).astype(np.float32)

  @staticmethod
  def _gaussian_peak(axis, center, sigma, amplitude):
    sigma = max(float(sigma), 1e-6)
    return (float(amplitude) * np.exp(-0.5 * ((axis - float(center)) / sigma) ** 2)).astype(np.float32)

  @staticmethod
  def _normalise_relative_bounds(relative_bounds):
    return {molecules.short_name(k): v for k, v in relative_bounds.items()}

  @staticmethod
  def _biggaba_like_absolute_bounds():
    return Dataset._normalise_relative_bounds({
      'Cr': (0.59, 0.82),
      'PCr': (0.019, 0.052),
      'GABA': (0.043, 0.079),
      'Glu': (0.50, 0.76),
      'Gln': (0.086, 0.178),
      'GlX': (0.59, 0.88),
      'NAAG': (0.048, 0.115),
      'MyI': (0.21, 0.36),
      'GSH': (0.033, 0.068),
      'GPC': (0.029, 0.063),
      'PCh': (0.014, 0.037),
      'Cho': (0.04, 0.08),
      'Gly': (0.01, 0.04),
      'Lac': (0.001, 0.01),
      'Asp': (0.01, 0.04),
      'Tau': (0.014, 0.073),
      'Scyllo': (0.003, 0.015),
      'ala': (0.002, 0.01),
      'formate': (0.001, 0.005),
      'DSS': (0.001, 0.005),
      'H2O': (0.02, 0.05),
    })

  @staticmethod
  def _apply_artifact_profile(spectra, profile):
    if profile is None or profile == 'none':
      return spectra
    if 'edit_off' not in spectra or 'edit_on' not in spectra:
      return spectra
    if profile not in ['baseline_water', 'biggaba', 'biggaba_processed']:
      raise RuntimeError(f"Unknown artifact profile: {profile}")

    off_fft, ppm = spectra['edit_off'].get_f()
    on_fft, _ = spectra['edit_on'].get_f()
    ref_amp = max(
      float(np.max(np.abs(off_fft))),
      float(np.max(np.abs(on_fft))),
      1e-6,
    )
    npts = len(ppm)
    if profile == 'baseline_water':
      shared_baseline_scale = 0.010
      delta_baseline_scale = 0.003
      water_amp_lo, water_amp_hi = (0.015, 0.040)
      water_sigma_lo, water_sigma_hi = (0.090, 0.180)
      water_center_base = -4.57
      mm_specs = []
      lipid_specs = []
    elif profile == 'biggaba_processed':
      # Match processed BigGABA-like targets:
      # keep nuisance lighter than raw-ish in vivo, but still preserve
      # some processed-domain background structure absent from artifact-none.
      shared_baseline_scale = 0.010
      delta_baseline_scale = 0.003
      water_amp_lo, water_amp_hi = (0.006, 0.020)
      water_sigma_lo, water_sigma_hi = (0.080, 0.160)
      water_center_base = -4.58
      mm_specs = [
        (-3.00, (0.006, 0.018), (0.035, 0.075)),
        (-2.28, (0.005, 0.014), (0.035, 0.070)),
        (-2.05, (0.006, 0.020), (0.040, 0.085)),
        (-3.75, (0.003, 0.010), (0.040, 0.090)),
      ]
      lipid_specs = []
    else:
      # Raw-ish in-vivo profile: broader nuisance background including MM/lipid.
      shared_baseline_scale = 0.020
      delta_baseline_scale = 0.007
      water_amp_lo, water_amp_hi = (0.030, 0.090)
      water_sigma_lo, water_sigma_hi = (0.120, 0.260)
      water_center_base = -4.55
      mm_specs = [
        (-3.00, (0.018, 0.060), (0.050, 0.110)),
        (-2.28, (0.015, 0.050), (0.045, 0.100)),
        (-2.05, (0.020, 0.065), (0.050, 0.120)),
        (-3.75, (0.010, 0.035), (0.060, 0.140)),
      ]
      lipid_specs = [
        (-1.28, (0.020, 0.080), (0.060, 0.150)),
        (-1.17, (0.012, 0.050), (0.060, 0.140)),
        (-1.05, (0.008, 0.035), (0.050, 0.120)),
      ]

    shared_baseline = Dataset._random_baseline_curve(npts, knots=17, scale=shared_baseline_scale * ref_amp)

    def _augment(acq, fft):
      local_baseline = shared_baseline + Dataset._random_baseline_curve(
        npts, knots=11, scale=delta_baseline_scale * ref_amp
      )
      baseline_phase = np.random.uniform(-0.08, 0.08)
      baseline = local_baseline.astype(np.complex64) * np.exp(1j * baseline_phase)

      # Keep the residual water broad enough that part of the tail survives
      # the common export window [-4.5, -1.0] ppm.
      water_center = water_center_base + np.random.uniform(-0.030, 0.020)
      water_sigma = np.random.uniform(water_sigma_lo, water_sigma_hi)
      water_amp = ref_amp * np.random.uniform(water_amp_lo, water_amp_hi)
      if acq == 'edit_on':
        water_amp *= np.random.uniform(0.90, 1.15)
      else:
        water_amp *= np.random.uniform(0.85, 1.10)
      water_real = Dataset._gaussian_peak(ppm, water_center, water_sigma, water_amp)
      water_phase = np.random.uniform(-0.35, 0.35)
      water = water_real.astype(np.complex64) * np.exp(1j * water_phase)
      background = baseline + water
      if profile == 'biggaba':
        for center, amp_bounds, sigma_bounds in mm_specs:
          peak_amp = ref_amp * np.random.uniform(*amp_bounds)
          if acq == 'edit_on':
            peak_amp *= np.random.uniform(0.90, 1.12)
          else:
            peak_amp *= np.random.uniform(0.88, 1.10)
          peak = Dataset._gaussian_peak(
            ppm,
            center + np.random.uniform(-0.030, 0.030),
            np.random.uniform(*sigma_bounds),
            peak_amp,
          ).astype(np.complex64)
          peak *= np.exp(1j * np.random.uniform(-0.25, 0.25))
          background = background + peak
        for center, amp_bounds, sigma_bounds in lipid_specs:
          peak_amp = ref_amp * np.random.uniform(*amp_bounds)
          if acq == 'edit_on':
            peak_amp *= np.random.uniform(0.92, 1.18)
          else:
            peak_amp *= np.random.uniform(0.90, 1.12)
          peak = Dataset._gaussian_peak(
            ppm,
            center + np.random.uniform(-0.035, 0.035),
            np.random.uniform(*sigma_bounds),
            peak_amp,
          ).astype(np.complex64)
          peak *= np.exp(1j * np.random.uniform(-0.20, 0.20))
          background = background + peak
      return fft + background

    for acq in ['edit_off', 'edit_on']:
      fft, _ = spectra[acq].get_f()
      fft_aug = _augment(acq, fft)
      spectra[acq].set_f(
        fft_aug,
        spectra[acq].sample_rate,
        center_ppm=spectra[acq].center_ppm,
        b0_shift_ppm=spectra[acq].b0_shift_ppm,
        scale=1.0,
      )

    if 'difference' in spectra:
      spectra['difference'] = Spectrum.comb(
        1.0, spectra['edit_on'], -1.0, spectra['edit_off'], spectra['difference'].id, 'difference'
      )
    return spectra

  def load_dicoms(self, folder, concentrations=None, metabolites=[], verbose=0):
    """Load spectra from DICOM or CSV files in a folder.

    Recursively searches a folder for .ima (DICOM) and .csv files and loads
    them as spectra. Applies B0 correction to each set of spectra.

    Parameters
    ----------
        folder (str): Path to folder containing spectrum files
        concentrations (dict, optional): Dictionary mapping spectrum IDs to concentrations.
                                       Defaults to None
        metabolites (list, optional): List of metabolite names to extract. Defaults to []
        verbose (int, optional): Verbosity level. Defaults to 0

    Returns
    -------
        Dataset: Self for method chaining

    Raises
    ------
        RuntimeError: If duplicate spectrum IDs are found
    """
    from mrsnet.spectrum import Spectrum
    specs = {}
    concs = {}
    concs_ok = True
    if self.metabolites is None:
      self.metabolites = []
    for dir, _subdirs, files in os.walk(folder):
      for file in sorted(files):
        if file[-4:].lower() == '.ima':
          s, c = Spectrum.load_dicom(os.path.join(dir,file), concentrations, metabolites, verbose)
        elif file[-4:].lower() == '.csv':
          s, c = Spectrum.load_csv(os.path.join(dir,file), concentrations, metabolites, verbose)
        else:
          s = None
        if s is not None:
          for m in s.metabolites:
            if m not in self.metabolites:
              self.metabolites.append(m)
          if s.id not in specs:
            specs[s.id] = {}
          if s.acquisition in specs[s.id]:
            raise RuntimeError(f"Duplicate spectrum id would overwrite spectra: {s.id}-{s.acquisition}")
          specs[s.id][s.acquisition] = s
          concs[s.id] = c
          if len(c) == 0:
            concs_ok = False
    self.metabolites.sort()
    for id in sorted(specs.keys()):
      if not any(getattr(specs[id][a], 'preprocessed', False) for a in specs[id]):
        Spectrum.correct_b0_multi(specs[id])
      self.spectra.append(specs[id])
      if concs_ok:
        self.concentrations.append(concs[id])
    return self

  def generate_spectra(self, basis, num, samplers, verbose, linewidth_mode=None, basis_pool=None, lw_values=None, artifact_profile='none'):
    """Generate synthetic spectra from a basis set.

    Creates a dataset by combining basis spectra with randomly sampled
    concentrations using various sampling strategies.

    Parameters
    ----------
        basis (Basis or MultiBasis): Basis object containing metabolite spectra
        num (int): Number of spectra to generate
        samplers (list): List of sampling strategies ('random', 'dirichlet', 'sobol', etc.)
        verbose (int): Verbosity level
        linewidth_mode (str, optional): One of None, 'perSpectrum', 'perMetabolite'. When set, linewidth is varied per spectrum or per metabolite using lw_values.
        basis_pool (dict, optional): When using mixed linewidth, maps (source, manufacturer, omega, pulse_sequence) to dict of linewidth -> basis. Used with linewidth_mode and lw_values.
        lw_values (list, optional): Linewidth values to sample from when linewidth_mode is set (e.g. [2.0, 4.0, 6.0] for perSpectrum mixing).

    Returns
    -------
        Dataset: Self for method chaining

    Raises
    ------
        RuntimeError: If num <= 0 or metabolite mismatch between dataset and basis
    """
    # Generate the dataset from the basis (assuming metabolites taken from those in the basis).
    if num <= 0:
      raise RuntimeError(f"n_samples must be greater than 0, not {num}!")
    if self.metabolites is None:
      self.metabolites = basis.metabolites
    else:
      for m in basis.metabolites:
        if m not in self.metabolites:
          raise RuntimeError(f"Basis metabolite not in dataset: {m}")
      for m in self.metabolites:
        if m not in basis.metabolites:
          raise RuntimeError(f"Dataset metabolite not in basis: {m}")

    if self.pulse_sequence is None:
      self.pulse_sequence = basis.pulse_sequence
    elif self.pulse_sequence != basis.pulse_sequence:
      raise RuntimeError("Dataset pulse sequence does not match basis pulse sequence")

    n0 = num // len(samplers)
    n1 = num % len(samplers)
    n_metabolites = len(self.metabolites)
    all_concentrations = np.empty((0,n_metabolites))
    for sampler in samplers:
      n = n0 + (1 if n1 > 0 else 0)
      n1 -= 1
      if verbose > 0:
        print(f"Generating {n} concentrations with {sampler} sampling")
      if sampler == 'random':
        # Random uniform concentrations
        concentrations = np.random.ranf((n, n_metabolites))
      elif sampler == 'in_vivo_like':
        # Heuristic in-vivo-like sampling:
        # - NAA is used as the anchor and is kept highest
        # - all other metabolites are sampled as strictly positive fractions of NAA
        # This is more realistic than uniform random for brain spectra while still
        # keeping broad coverage for training.
        if 'NAA' not in self.metabolites:
          raise RuntimeError(f"in_vivo_like requires metabolite NAA; dataset has {self.metabolites}")
        naa_idx = self.metabolites.index('NAA')
        concentrations = np.zeros((n, n_metabolites), dtype=np.float64)
        naa_values = np.random.uniform(0.9, 1.1, size=n)
        concentrations[:, naa_idx] = naa_values
        relative_bounds = Dataset._normalise_relative_bounds({
          # Ratios are sampled as fractions of NAA. The aim is not exact
          # physiology, but a healthier in-vivo prior where:
          # NAA > Cr ~= Glu > MyI/Gln > GABA/GSH/Cho-family, and no target
          # metabolite collapses to zero.
          'Cr': (0.55, 0.82),
          'PCr': (0.02, 0.07),
          'GABA': (0.04, 0.09),
          'Glu': (0.45, 0.78),
          'Gln': (0.08, 0.22),
          'GlX': (0.55, 0.90),
          'NAAG': (0.04, 0.14),
          'MyI': (0.18, 0.38),
          'GSH': (0.03, 0.08),
          'GPC': (0.03, 0.08),
          'PCh': (0.015, 0.05),
          'Cho': (0.04, 0.10),
          'Gly': (0.01, 0.06),
          'Lac': (0.001, 0.02),
          'Asp': (0.01, 0.05),
          'Tau': (0.01, 0.10),
          'Scyllo': (0.003, 0.03),
          'ala': (0.002, 0.02),
          'formate': (0.001, 0.01),
          'DSS': (0.001, 0.01),
          'H2O': (0.02, 0.08),
        })
        for j, met in enumerate(self.metabolites):
          if j == naa_idx:
            continue
          lo, hi = relative_bounds.get(met, (0.01, 0.15))
          concentrations[:, j] = naa_values * np.random.uniform(lo, hi, size=n)
      elif sampler == 'biggaba_like':
        # A stricter in-vivo prior intended for sim2real with BigGABA-like
        # spectra: narrower spread, NAA stably highest, and low-concentration
        # metabolites kept positive but not exaggerated.
        if 'NAA' not in self.metabolites:
          raise RuntimeError(f"biggaba_like requires metabolite NAA; dataset has {self.metabolites}")
        naa_idx = self.metabolites.index('NAA')
        concentrations = np.zeros((n, n_metabolites), dtype=np.float64)
        naa_values = np.random.uniform(0.95, 1.05, size=n)
        concentrations[:, naa_idx] = naa_values
        relative_bounds = Dataset._normalise_relative_bounds({
          'Cr': (0.62, 0.78),
          'PCr': (0.02, 0.05),
          'GABA': (0.045, 0.075),
          'Glu': (0.52, 0.72),
          'Gln': (0.09, 0.17),
          'GlX': (0.62, 0.84),
          'NAAG': (0.05, 0.11),
          'MyI': (0.22, 0.34),
          'GSH': (0.035, 0.065),
          'GPC': (0.03, 0.06),
          'PCh': (0.015, 0.035),
          'Cho': (0.04, 0.075),
          'Gly': (0.01, 0.04),
          'Lac': (0.001, 0.01),
          'Asp': (0.01, 0.035),
          'Tau': (0.015, 0.07),
          'Scyllo': (0.003, 0.015),
          'ala': (0.002, 0.01),
          'formate': (0.001, 0.005),
          'DSS': (0.001, 0.005),
          'H2O': (0.02, 0.05),
        })
        for j, met in enumerate(self.metabolites):
          if j == naa_idx:
            continue
          lo, hi = relative_bounds.get(met, (0.01, 0.10))
          concentrations[:, j] = naa_values * np.random.uniform(lo, hi, size=n)
      elif sampler in ('biggaba_like_independent', 'biggaba_like_independent_naa1'):
        # BigGABA-like absolute ranges without using NAA as a multiplicative
        # anchor. REG/CycleGAN preprocessing normalises spectra per sample, so
        # a shared NAA scale factor is mostly unobservable and encourages mean
        # predictions for NAA and weak overlapping metabolites.
        if 'NAA' not in self.metabolites:
          raise RuntimeError(f"{sampler} requires metabolite NAA; dataset has {self.metabolites}")
        naa_idx = self.metabolites.index('NAA')
        concentrations = np.zeros((n, n_metabolites), dtype=np.float64)
        absolute_bounds = Dataset._biggaba_like_absolute_bounds()
        if sampler == 'biggaba_like_independent_naa1':
          concentrations[:, naa_idx] = 1.0
        else:
          concentrations[:, naa_idx] = np.random.uniform(0.95, 1.05, size=n)
        for j, met in enumerate(self.metabolites):
          if j == naa_idx:
            continue
          lo, hi = absolute_bounds.get(met, (0.01, 0.10))
          concentrations[:, j] = np.random.uniform(lo, hi, size=n)
      elif sampler == 'linear_NAA_Cr':
        def _idx(m):
          if m not in self.metabolites:
            raise RuntimeError(f"linear_NAA_Cr requires metabolite {m}; dataset has {self.metabolites}")
          return self.metabolites.index(m)
        concentrations = np.zeros((n, n_metabolites))
        con_NAA = np.ones((n, 1))
        con_Cr = np.linspace(1 / n, 1, num=n)
        concentrations[:, _idx('NAA')] = con_NAA[:, 0]
        concentrations[:, _idx('Cr')] = con_Cr
      elif sampler == 'linear_NAA_GABA':
        def _idx(m):
          if m not in self.metabolites:
            raise RuntimeError(f"linear_NAA_GABA requires metabolite {m}; dataset has {self.metabolites}")
          return self.metabolites.index(m)
        concentrations = np.zeros((n, n_metabolites))
        con_NAA = np.ones((n, 1))
        con_GABA = np.linspace(1 / n, 1, num=n)
        concentrations[:, _idx('NAA')] = con_NAA[:, 0]
        concentrations[:, _idx('GABA')] = con_GABA
      elif sampler == 'linear_Cr_GABA':
        def _idx(m):
          if m not in self.metabolites:
            raise RuntimeError(f"linear_Cr_GABA requires metabolite {m}; dataset has {self.metabolites}")
          return self.metabolites.index(m)
        concentrations = np.zeros((n, n_metabolites))
        con_Cr = np.ones((n, 1))
        con_GABA = np.linspace(1 / n, 1, num=n)
        concentrations[:, _idx('Cr')] = con_Cr[:, 0]
        concentrations[:, _idx('GABA')] = con_GABA
      elif sampler == 'linear_NAA_Cr_GABA':
        def _idx(m):
          if m not in self.metabolites:
            raise RuntimeError(f"linear_NAA_Cr_GABA requires metabolite {m}; dataset has {self.metabolites}")
          return self.metabolites.index(m)
        concentrations = np.zeros((n, n_metabolites))
        con_NAA = np.ones((n, 1))
        con_Cr = np.linspace(1 / n, 1, num=n)
        con_GABA = np.linspace(1 / n, 1, num=n)
        concentrations[:, _idx('NAA')] = con_NAA[:, 0]
        concentrations[:, _idx('Cr')] = con_Cr
        concentrations[:, _idx('GABA')] = con_GABA
      elif sampler == 'linear_NAA_all':
        def _idx(m):
          if m not in self.metabolites:
            raise RuntimeError(f"linear_NAA_all requires metabolite {m}; dataset has {self.metabolites}")
          return self.metabolites.index(m)
        concentrations = np.zeros((n, n_metabolites))
        con_NAA = np.ones((n, 1))
        con_Cr = np.linspace(1 / n, 1, num=n)
        con_GABA = np.linspace(1 / n, 1, num=n)
        con_Gln = np.linspace(1 / n, 1, num=n)
        con_Glu = np.linspace(1 / n, 1, num=n)
        concentrations[:, _idx('NAA')] = con_NAA[:, 0]
        concentrations[:, _idx('Cr')] = con_Cr
        concentrations[:, _idx('GABA')] = con_GABA
        concentrations[:, _idx('Gln')] = con_Gln
        concentrations[:, _idx('Glu')] = con_Glu
      elif sampler == 'linear_Cr':
        def _idx(m):
          if m not in self.metabolites:
            raise RuntimeError(f"linear_Cr requires metabolite {m}; dataset has {self.metabolites}")
          return self.metabolites.index(m)
        concentrations = np.zeros((n, n_metabolites))
        con_Cr = np.linspace(1 / n, 1, num=n)
        concentrations[:, _idx('Cr')] = con_Cr
      elif sampler == 'linear_NAA':
        def _idx(m):
          if m not in self.metabolites:
            raise RuntimeError(f"linear_NAA requires metabolite {m}; dataset has {self.metabolites}")
          return self.metabolites.index(m)
        concentrations = np.zeros((n, n_metabolites))
        con_NAA = np.linspace(1 / n, 1, num=n)
        concentrations[:, _idx('NAA')] = con_NAA
      elif sampler == 'dirichlet':
        # Dirichlet sampling, equal weight for all metabolites
        concentrations = np.random.default_rng().dirichlet([1] * n_metabolites, n)
      elif sampler == 'sobol':
        # Sobol sampling
        skip = math.floor(math.log(n*n_metabolites,2)) # Skip broken in sobol package!
        concentrations = sobol_seq.i4_sobol_generate(n_metabolites, n+skip)[skip:,:]
      elif sampler[-6:] == '-zeros':
        # Select all zero concentration possibilities, equal weight for all remaining metabolites according to sampling method
        concentrations = np.zeros((n, n_metabolites))
        groups = []
        groups_n = []
        n_per_combs = n // n_metabolites
        n_total = 0
        for n_excited in range(1,n_metabolites + 1):
          combs = list(combinations(list(range(0,n_metabolites)), n_excited))
          n_per_group = n_per_combs // len(combs)
          if verbose > 0:
            print(f"  For {n_excited} excited: {n_per_group} samples per {len(combs)} combinations")
          if n_per_group < 1:
            raise RuntimeError(f"Insufficient samples for *-zeros with {len(groups)} groups")
          for comb in combs:
            groups.append(comb)
            groups_n.append(n_per_group)
            n_total += n_per_group
        groups.reverse()
        groups_n.reverse()
        n_remain = n - n_total
        idx = 0
        if sampler == 'sobol-zeros':
          skip = math.floor(math.log(n*n_metabolites,2))
        for g, n_g in zip(groups, groups_n, strict=False):
          if n_remain > 0:
            n_g += 1
            n_remain -= 1
          if sampler == 'random-zeros':
            # Random uniform concentrations
            concentrations[idx:idx+n_g,g] = np.random.ranf((n_g, len(g)))
          elif sampler == 'dirichlet-zeros':
            # Dirichlet sampling, equal weight for all metabolites
            concentrations[idx:idx+n_g,g] = np.random.default_rng().dirichlet([1]*len(g), n_g)
          elif sampler == 'sobol-zeros':
            # Sobol sampling
            concentrations[idx:idx+n_g,g] = sobol_seq.i4_sobol_generate(len(g), n_g+skip)[skip:,:]
            skip += n_g # Get different samples for the groups
          else:
            raise RuntimeError(f"Unknown concentration generation method: {sampler}")
          idx += n_g
      elif sampler[-4:] == '-one':
        # Set one concentration to one
        concentrations = np.zeros((n, n_metabolites))
        combs = list(combinations(list(range(0,n_metabolites)), n_metabolites-1))
        n_per_group = n // len(combs)
        if verbose > 0:
          print(f"  {n_per_group} samples for {len(combs)} combinations with one 1.0")
        if n_per_group < 1:
          raise RuntimeError(f"Insufficient samples for *-one with {len(combs)} combinations")
        n_total = 0
        groups = []
        groups_n = []
        for comb in combs:
          groups.append(comb)
          groups_n.append(n_per_group)
          n_total += n_per_group
        n_remain = n - n_total
        idx = 0
        if sampler == 'sobol-one':
          skip = math.floor(math.log(n*n_metabolites,2))
        for g, n_g in zip(groups, groups_n, strict=False):
          if n_remain > 0:
            n_g += 1
            n_remain -= 1
          if sampler == 'random-one':
            # Random uniform concentrations
            concentrations[idx:idx+n_g,g] = np.random.ranf((n_g, len(g)))
          elif sampler == 'dirichlet-one':
            # Dirichlet sampling, equal weight for all metabolites
            concentrations[idx:idx+n_g,g] = np.random.default_rng().dirichlet([1]*len(g), n_g)
          elif sampler == 'sobol-one':
            # Sobol sampling
            concentrations[idx:idx+n_g,g] = sobol_seq.i4_sobol_generate(len(g), n_g+skip)[skip:,:]
            skip += n_g # Get different samples for the groups
          else:
            raise RuntimeError('Unknown concentration generation method: ' + sampler)
          for one in range(0,n_metabolites):
            if one not in g:
              concentrations[idx:idx+n_g,one] = 1.0
          idx += n_g
      else:
        raise RuntimeError('Unknown concentration generation method: ' + sampler)
      all_concentrations = np.concatenate((all_concentrations,concentrations),axis=0)

    if verbose > 0:
      print("Combining basis spectra")
    for count in range(num):
      cons = all_concentrations[count]
      id = str(count)
      if linewidth_mode is None or basis_pool is None or lw_values is None:
        s,c = basis.combine(cons,id)
      elif linewidth_mode == 'perSpectrum':
        # choose a single linewidth uniformly for this spectrum
        lw = float(np.random.choice(lw_values))
        b = basis_pool.get(lw, None)
        if b is None:
          raise RuntimeError(f"No basis for chosen linewidth {lw}")
        s,c = b.combine(cons, id)
      elif linewidth_mode == 'perMetabolite':
        # choose linewidth per metabolite uniformly
        lw_sel = [float(np.random.choice(lw_values)) for _ in self.metabolites]
        spectra = {}
        con = {m: float(cons[j]) for j, m in enumerate(self.metabolites)}
        parts_b = []
        for j, m in enumerate(self.metabolites):
          b = basis_pool.get(lw_sel[j], None)
          if b is None:
            raise RuntimeError(f"No basis for chosen linewidth {lw_sel[j]}")
          # One variant per metabolite, the same for all acquisitions (MultiBasis holds lists)
          first = b.spectra[m][basis.acquisitions[0]]
          parts_b.append((b, np.random.randint(len(first)) if isinstance(first, list) else None))
        for acq in basis.acquisitions:
          parts = []
          for (b, k), m in zip(parts_b, self.metabolites, strict=True):
            spec_or_list = b.spectra[m][acq]
            parts.append(spec_or_list[k] if k is not None else spec_or_list)
          spectra[acq] = Spectrum.combs([con[m] for m in self.metabolites], parts, id, acq, allow_mixed_linewidths=True)
        Spectrum.correct_b0_multi(spectra)
        if self.pulse_sequence == "megapress":
          if np.max(np.abs(spectra['edit_on'].get_f()[0] - spectra['edit_off'].get_f()[0] - spectra['difference'].get_f()[0])) >= Cfg.val['num_eps']:
            raise RuntimeError("Combined difference spectrum differs from edit_on - edit_off")
        c = con
        s = spectra
      else:
        raise RuntimeError(f"Unknown linewidth_mode: {linewidth_mode}")
      s = Dataset._apply_artifact_profile(s, artifact_profile)
      self.spectra.append(s)
      self.concentrations.append(c)

  def add_noise(self, noise_p, noise_type, noise_mu, noise_sigma, verbose, bases=None, spectra_basis_idx=None):
    """Add noise to all spectra in the dataset.

    Parameters
    ----------
        noise_p (float): Probability of adding noise to each spectrum (0-1)
        noise_type (str): Type of noise to add ('adc_normal', 'gg_random', or 'none')
        noise_mu (float): Maximum noise mean parameter
        noise_sigma (float): Maximum noise standard deviation parameter
        verbose (int): Verbosity level
        bases (list, optional): List of basis objects for GG noise. Required when noise_type == 'gg_random'.
        spectra_basis_idx (list, optional): Per-spectrum basis index. Required when noise_type == 'gg_random'.

    Raises
    ------
        RuntimeError: If noise is added twice, unknown noise type, or GG noise without bases/spectra_basis_idx
    """
    # Add noise to all spectra
    if self.noise_added:
      raise RuntimeError("Noise added twice to dataset")
    if noise_p > 0.0 and noise_type != "none":
      if noise_type == "gg_random" and (bases is None or spectra_basis_idx is None):
        raise RuntimeError("GG noise requires bases and spectra_basis_idx to be passed from the simulator.")
      if verbose > 0:
        if noise_type == "adc_normal":
          print(f"Adding ADC noise Normal(mu={noise_mu},sigma={noise_sigma}) with probability {noise_p} to time signal")
        elif noise_type == "gg_random":
          print(f"Adding generalised Gaussian noise with probability {noise_p} to frequency signal")
        else:
          raise RuntimeError("Unknown noise type "+noise_type)
      self.noise_added = True
      num = len(self.spectra)
      n_add = np.random.uniform(0.0, 1.0, num)
      if noise_type == "adc_normal":
        n_mu = np.random.uniform(0.0,noise_mu,num)
        n_sigma = np.random.uniform(0.0,noise_sigma,num)
      elif noise_type == "gg_random":
        # Noise parameters of measured spectra, per basis, and the basis peak heights. The parameters
        # are for a spectrum whose reference (highest) peak has unit concentration, so each spectrum
        # gets the gain max_m(c_m * peak_m) / max_m(peak_m): its own signal level relative to that
        # reference, independent of the other spectra in the dataset.
        gg_noise = [b.get_gg_noise_model(verbose) for b in bases]
        basis_peaks = []
        for b in bases:
          ra = "edit_off" if "edit_off" in b.acquisitions else b.acquisitions[0]
          pk = []
          for mname in self.metabolites:
            entry = b.spectra[mname][ra]
            pk.append(max(float(np.max(np.abs(s.get_f()[0]))) for s in (entry if isinstance(entry, list) else [entry])))
          pk = np.array(pk, dtype=np.float64)
          basis_peaks.append(pk / np.max(pk))
      else:
        raise RuntimeError("Unknown noise type "+noise_type)

      n_cnt = 0
      for idx in range(num):
        if n_add[idx] <= noise_p:
          n_cnt += 1
          # Add noise; GG parameters are drawn once per spectrum for all acquisitions
          gg_params = None
          for a in self.spectra[idx]:
            if a != 'difference':
              if noise_type == "adc_normal":
                self.spectra[idx][a].add_noise_adc_normal(mu=n_mu[idx], sigma=n_sigma[idx])
              elif noise_type == "gg_random":
                if gg_params is None:
                  bidx = spectra_basis_idx[idx]
                  gg_params = gg_noise[bidx].sample()
                  if any(acq not in gg_params for acq in self.spectra[idx] if acq != 'difference'):
                    raise RuntimeError(f"GG noise parameters lack acquisitions {list(self.spectra[idx])}; "
                                       f"they have {list(gg_params)}")
                  c = np.array([self.concentrations[idx][m] for m in self.metabolites], dtype=np.float64)
                  gain = float(noise_sigma) * float(np.max(c * basis_peaks[bidx]))
                (loc_re, scale_re, shape_re), (loc_im, scale_im, shape_im) = (gg_params[a]['real'],
                                                                              gg_params[a]['imaginary'])
                self.spectra[idx][a].add_noise_gg_random(shape_re, shape_im, gain * scale_re, gain * scale_im,
                                                         gain * loc_re, gain * loc_im)
              else:
                raise RuntimeError("Unknown noise type "+noise_type)
          if 'difference' in self.spectra[idx]:
            # Add difference of noisy spectra
            if 'edit_off' not in self.spectra[idx] or 'edit_on' not in self.spectra[idx]:
              raise RuntimeError("Difference spectrum without edit_off or edit_on")
            self.spectra[idx]['difference'] = Spectrum.comb(1.0,self.spectra[idx]['edit_on'],
                                                            -1.0,self.spectra[idx]['edit_off'],
                                                            self.spectra[idx]['edit_on'].id+"_+_"+self.spectra[idx]['edit_off'].id,
                                                            "difference")
          # B0 correction
          Spectrum.correct_b0_multi(self.spectra[idx])
      if verbose > 1:
        print(f"  Added noise to {n_cnt} of {num} spectra")

  def save(self, path, folder=None, spectra_only=False):
    """Save dataset to disk.

    Parameters
    ----------
        path (str): Base path for saving
        folder (str, optional): Specific folder name. Defaults to None
        spectra_only (bool, optional): Save only spectra, not metadata. Defaults to False

    Returns
    -------
        str: Path to saved dataset folder
    """
    from mrsnet.getfolder import get_folder
    if folder is None:
      folder = get_folder(os.path.join(path,self.name),str(len(self.spectra))+"-%s")
    if not spectra_only:
      joblib.dump({
          'name': self.name,
          'metabolites': self.metabolites,
          'concentrations': self.concentrations,
          'pulse_sequence': self.pulse_sequence
        }, os.path.join(folder, 'info.joblib'))
    if self.noise_added:
      fn = "spectra_noisy.joblib"
    else:
      fn = "spectra_clean.joblib"
    joblib.dump(self.spectra, os.path.join(folder, fn))
    return folder

  @staticmethod
  def load(folder, force_clean=False, info_only=False, gan_path=None):
    """Load dataset from disk.

    Parameters
    ----------
        folder (str): Path to dataset folder
        force_clean (bool, optional): Force loading clean spectra. Defaults to False
        info_only (bool, optional): Load only metadata, not spectra. Defaults to False

    Returns
    -------
        Dataset: Loaded dataset object
    """
    info = joblib.load(os.path.join(folder, "info.joblib"))
    spectra = None
    if not force_clean and os.path.isfile(os.path.join(folder, "spectra_noisy.joblib")):
      if not info_only:
        spectra = joblib.load(os.path.join(folder, "spectra_noisy.joblib"))
      noise = True
    else:
      if not info_only:
        spectra = joblib.load(os.path.join(folder, "spectra_clean.joblib"))
      noise = False
    ds = Dataset(info['name'])

    if gan_path is not None and not force_clean:
      spectra_tmp = joblib.load(gan_path)
      # Legacy GAN exports may be stored either as list[dict[str, Spectrum]]
      # or as already-exported real/imag arrays keyed by acquisition name.
      if isinstance(spectra_tmp, list):
        ds.spectra = spectra_tmp
        ds.concentrations = info['concentrations'][:len(spectra_tmp)]
        ds.metabolites = info['metabolites']
        ds.pulse_sequence = info['pulse_sequence']
      elif isinstance(spectra_tmp, dict):
        gan_export = {}
        n_samples = None
        for key, value in spectra_tmp.items():
          arr = np.asarray(value, dtype=np.float32)
          if arr.ndim == 4 and arr.shape[1] == 1 and arr.shape[2] == 2:
            arr = arr[:, 0, :, :]
          elif arr.ndim != 3 or arr.shape[1] != 2:
            raise RuntimeError(
              f"Unsupported gan_path tensor for acquisition {key}: shape={arr.shape}"
            )
          gan_export[key] = arr
          n_samples = arr.shape[0] if n_samples is None else min(n_samples, arr.shape[0])
        if n_samples is None:
          n_samples = 0
        ds.gan_export = {key: value[:n_samples] for key, value in gan_export.items()}
        ds.spectra = spectra[:n_samples]
        ds.concentrations = info['concentrations'][:n_samples]
        ds.metabolites = info['metabolites']
        ds.pulse_sequence = info['pulse_sequence']
      else:
        raise RuntimeError(f"Unsupported gan_path payload type: {type(spectra_tmp)}")
    else:
      ds.spectra = spectra
      ds.metabolites = info['metabolites']
      ds.concentrations = info['concentrations']
      ds.pulse_sequence = info['pulse_sequence']
    ds.noise_added = noise
    return ds

  def plot_concentrations(self, norm='none'):
    """Plot concentration histograms for all metabolites.

    Parameters
    ----------
        norm (str, optional): Normalization method ('none', 'sum', 'max'). Defaults to 'none'

    Returns
    -------
        matplotlib.figure.Figure or None: Figure object if concentrations exist, None otherwise
    """
    if len(self.concentrations) > 0:
      n_spec = len(self.spectra)
      n_hst = len(self.metabolites)
      n_col = int(np.floor(np.sqrt(n_hst)))
      n_row = n_col
      while n_row * n_col < n_hst:
        n_row += 1
      fig, axes = plt.subplots(n_row, n_col,  sharex=True, sharey=True)
      if isinstance(axes,np.ndarray):
        axes = axes.flatten()
      else:
        axes = np.asarray([axes])
      norm_str = "" if norm == 'none' else f"({norm} normalised) "
      plt.suptitle(f"Concentrations {norm_str}of {self.name}; {len(self.spectra)} spectra")
      raw = [[c[m] for m in self.metabolites] for c in self.concentrations]
      cs, _ = normalise_concentrations(raw, norm, role="target")
      for m in range(0,n_hst):
        axes[m].hist(cs[:,m], bins=int(np.max([25, np.ceil(n_spec/100)])))
        axes[m].set_title(self.metabolites[m])
        axes[m].set_xlim([0, 1])
      return fig
    return None

  def export(self, metabolites=None, high_ppm=-4.5, low_ppm=-1, n_fft_pts=2048, norm='sum',
             acquisitions=['edit_off','difference'],datatype='magnitude', normalise=True, export_concentrations=True, verbose=0,
             free_spectra=False):
    """Export dataset to tensor format for model training.

    Parameters
    ----------
        metabolites (list, optional): List of metabolites to export. Defaults to None
        high_ppm (float, optional): Upper PPM bound. Defaults to -4.5
        low_ppm (float, optional): Lower PPM bound. Defaults to -1
        n_fft_pts (int, optional): Number of FFT points. Defaults to 2048
        norm (str, optional): Concentration normalization method. Defaults to 'sum'
        acquisitions (list, optional): List of acquisition types. Defaults to ['edit_off','difference']
        datatype (str, optional): Data type for export. Defaults to 'magnitude'
        normalise (bool, optional): Whether to normalize spectra. Defaults to True
        export_concentrations (bool, optional): Whether to export concentrations. Defaults to True
        verbose (int, optional): Verbosity level. Defaults to 0

    Returns
    -------
        tuple: (input_tensor, output_tensor) for model training

    Raises
    ------
        RuntimeError: If tensor shapes are unexpected
    """
    if metabolites is None:
      metabolites = self.metabolites

    if len(self.spectra) > 0:
      if verbose > 0:
        print("Converting spectra to tensor")
      use_gan_export = self.gan_export is not None
      if use_gan_export and (normalise is False or high_ppm != -4.5 or low_ppm != -1):
        raise RuntimeError(
          "gan_path tensor export only supports normalise=True, high_ppm=-4.5, low_ppm=-1"
        )
      if use_gan_export:
        sample_count = min([len(self.spectra), *[value.shape[0] for value in self.gan_export.values()]])
        d_inp = np.ndarray((sample_count, len(acquisitions), len(datatype), n_fft_pts), dtype=np.float64)
        for s in tqdm(range(sample_count), disable=(verbose<1)):
          d_inp[s] = Dataset._export_spectra_with_gan_cache(
            self.spectra[s], self.gan_export, s, acquisitions, datatype, high_ppm, low_ppm, n_fft_pts, normalise
          )
      else:
        if Cfg.val['npfft_module'][0] == "pyfftw.interfaces":
          # pyfftw causes segmentation fault in parallel execution without this
          import pyfftw
          pyfftw.interfaces.cache.enable()
          pyfftw.interfaces.cache.set_keepalive_time(60)
        d_inp = joblib.Parallel(n_jobs=-1, prefer="threads")(joblib.delayed(Dataset._export_spectra)(s,
                      acquisitions, datatype, high_ppm, low_ppm, n_fft_pts, normalise)
                  for s in tqdm(self.spectra, disable=(verbose<1)))
        if free_spectra:
          # Release the ~20 GB complex source array before the np.array() below,
          # which otherwise doubles the export while the source is still resident.
          # This is the host-OOM peak for the caeq runs (noisy+clean both loaded).
          import gc
          self.spectra = None
          gc.collect()
        d_inp = np.array(d_inp, dtype=np.float64)
      if verbose > 0:
        print("  Shape: " + str(d_inp.shape) + " - [spectrum, acquisition, datatype, frequency]")
    else:
      d_inp = np.ndarray((0,0))
    if export_concentrations and len(self.concentrations) > 0:
      if verbose > 0:
        print("Converting concentrations to tensor")
      d_out = joblib.Parallel(n_jobs=-1, prefer="threads")(joblib.delayed(Dataset._export_concentrations)(c,
                    metabolites, norm)
                for c in tqdm(self.concentrations, disable=(verbose<1)))
      d_out = np.array(d_out, dtype=np.float64)
      if verbose > 0:
        print("  Shape: " + str(d_out.shape) + " - [spectrum, metabolite_concentration]")
    else:
      d_out = np.ndarray((0,0))

    if np.sum(d_out.shape) > 0 and \
      (d_out.shape[0] != d_inp.shape[0] or d_out.shape[1] != len(metabolites) or \
       d_inp.shape[1] != len(acquisitions) or d_inp.shape[2] != len(datatype) or \
       d_inp.shape[3] != n_fft_pts):
      raise RuntimeError("Unexpected input/output tensor shape(s)")

    if verbose > 4:
      self._check_export(d_inp,d_out,metabolites, high_ppm, low_ppm, n_fft_pts, norm,
                         acquisitions, datatype, normalise, verbose)

    return d_inp, d_out

  def _check_export(self,d_inp,d_out,metabolites,high_ppm,low_ppm,n_fft_pts,norm,
                    acquisitions,datatype,normalise,verbose):
    """Check dataset export functionality.

    Parameters
    ----------
        d_inp: Input data
        d_out: Output data
        metabolites (list): List of metabolite names
        high_ppm (float): Upper PPM bound
        low_ppm (float): Lower PPM bound
        n_fft_pts (int): Number of FFT points
        norm (str): Normalization method
        acquisitions (list): List of acquisition types
        datatype (list): List of data types
        normalise (bool): Whether to normalize
        verbose (int): Verbosity level
    """
    # Test mrsnet.dataset.export
    from colorama import Fore, Style
    print("# Testing mrsnet.dataset.export")
    if len(self.spectra) > 0:
      # Check if spectra tensor d_inp lists acquisitions and datatypes in
      # order of spectra and order given by acquisitions and datatype
      res = True
      for s in range(len(self.spectra)):
        print(f"## Spectra tensor export test: {s: 10d}", end='\r', flush=True)
        nl="\n"
        fft = np.ndarray((len(acquisitions),n_fft_pts),dtype=np.complex64)
        a_idx = 0
        for a in acquisitions:
          fft[a_idx,:], _ = self.spectra[s][a].rescale_fft(high_ppm=high_ppm,
                                                           low_ppm=low_ppm,
                                                           npts=n_fft_pts)
          a_idx += 1
        if normalise:
          new_fft, no, _ = normalise_spectra(fft, acquisitions)
          diff = np.max(np.abs(np.abs(new_fft)*no - np.abs(fft)))
          if diff > 1e-4: # Magnitude errors can be in the 1e-5 range
            print(f"{nl}- Max. FFT center/normalise magnitude error: {diff}")
            nl=""
          diff = np.max(np.abs(np.angle(new_fft) - np.angle(fft)))
          if diff > 1e-6: # Phase errors can be in the 1e-7 range
            print(f"{nl}- Max. FFT center/normalise phase error: {diff}")
            nl=""
          if verbose > 5:
            for a_idx in range(len(acquisitions)):
              figure, axes = plt.subplots(2, 3)
              axes[0,0].plot(np.abs(fft[a_idx,:]))
              axes[0,0].set_title(f"FFT-Magnitude-{acquisitions[a_idx]}")
              axes[0,1].plot(np.abs(new_fft[a_idx,:]))
              axes[0,1].set_title(f"NORMALISED_FFT-Magnitude-{acquisitions[a_idx]}")
              axes[0,2].plot(np.abs(new_fft[a_idx,:])*no - np.abs(fft[a_idx,:]))
              axes[0,2].set_title(f"DIFF-Magnitude-{acquisitions[a_idx]}")
              axes[1,0].plot(np.angle(fft[a_idx,:]))
              axes[1,0].set_title(f"FFT-Phase-{acquisitions[a_idx]}")
              axes[1,1].plot(np.angle(new_fft[a_idx,:]))
              axes[1,1].set_title(f"NORMALISED-FFT-Phase-{acquisitions[a_idx]}")
              axes[1,2].plot(np.angle(new_fft[a_idx,:]) - np.angle(fft[a_idx,:]))
              axes[1,2].set_title(f"DIFF-Phase-{acquisitions[a_idx]}")
              plt.show()
              plt.close()
          fft = new_fft
        for a in range(len(acquisitions)):
          for d in range(len(datatype)):
            if datatype[d] == 'real':
              inp = np.real(fft[a,:])
            elif datatype[d] == 'imaginary':
              inp = np.imag(fft[a,:])
            elif datatype[d] == 'magnitude':
              inp = np.abs(fft[a,:])
            elif datatype[d] == 'phase':
              inp = np.angle(fft[a,:])
              if normalise:
                inp = (inp/np.pi+1.0)/2.0
            diff = np.max(np.abs(inp - d_inp[s,a,d,:]))
            if diff > 1e-6: # Careful with narrower error margin, due to fft/exp.
              print(f"{nl}- Spectrum {s}-{acquisitions[a]}-{datatype[d]} export error {diff}")
              nl=""
              res = False
      if res:
        print(f"## Spectra tensor export test: {Fore.GREEN}OK        {Style.RESET_ALL}")
      else:
        print(f"## Spectra tensor export test: {Fore.RED}FAILED    {Style.RESET_ALL}")
    if len(self.concentrations) > 0:
      # Check if concentration tensor d_out lists concentrations in order of
      # spectra and order given by metabolite
      res = True
      for c in range(len(self.concentrations)):
        print(f"## Concentration tensor export test: {c: 10d}", end='\r', flush=True)
        raw = [self.concentrations[c][m] for m in metabolites]
        _, factors = normalise_concentrations(raw, norm, role="target")
        nf = factors[0]
        diff = np.max(np.abs([ self.concentrations[c][metabolites[m]] - d_out[c,m]*nf \
                               for m in range(len(metabolites)) ]))
        if diff > 1e-10:
          print(f"\n- Max. concentration error: {diff}")
          res = False
      if res:
        print(f"## Concentration tensor export test: {Fore.GREEN}OK        {Style.RESET_ALL}")
      else:
        print(f"## Concentration tensor export test: {Fore.RED}FAILED    {Style.RESET_ALL}")

  @staticmethod
  def _export_spectra(s, acquisitions, datatypes, high_ppm, low_ppm, n_fft_pts, normalise):
    """Export spectrum data to tensor format.

    Parameters
    ----------
        s: Spectrum object
        acquisitions (list): List of acquisition types
        datatypes (list): List of data types
        high_ppm (float): Upper PPM bound
        low_ppm (float): Lower PPM bound
        n_fft_pts (int): Number of FFT points
        normalise (bool): Whether to normalize

    Returns
    -------
        numpy.ndarray: Exported spectrum tensor
    """
    inp = np.ndarray((len(acquisitions),len(datatypes),n_fft_pts), dtype=np.float64)
    fft = np.ndarray((len(acquisitions),n_fft_pts),dtype=np.complex64)
    a_idx = 0
    for a in acquisitions:
      fft[a_idx,:], _ = s[a].rescale_fft(high_ppm=high_ppm, low_ppm=low_ppm, npts=n_fft_pts)
      a_idx += 1
    if normalise:
      fft, _, _ = normalise_spectra(fft, acquisitions)
    for a_idx in range(0,fft.shape[0]):
      d_idx = 0
      for d in datatypes:
        if d == 'real':
          inp[a_idx,d_idx,:] = np.real(fft[a_idx,:])
        elif d == 'imaginary':
          inp[a_idx,d_idx,:] = np.imag(fft[a_idx,:])
        elif d == 'magnitude':
          inp[a_idx,d_idx,:] = np.abs(fft[a_idx,:])
        elif d == 'phase':
          inp[a_idx,d_idx,:] = np.angle(fft[a_idx,:])
          if normalise:
            inp[a_idx,d_idx,:] = (inp[a_idx,d_idx,:]/np.pi+1.0)/2.0 # Normalise to (0..1]
        else:
          raise RuntimeError(f"Unknown datatype {d}")
        d_idx += 1
    return inp

  @staticmethod
  def _export_spectra_with_gan_cache(s, gan_export, sample_idx, acquisitions, datatypes, high_ppm, low_ppm, n_fft_pts, normalise):
    """Export spectra while reusing already-exported gan_path tensors when available."""
    inp = np.ndarray((len(acquisitions), len(datatypes), n_fft_pts), dtype=np.float64)
    a_norm = acquisitions.index("edit_off") if "edit_off" in acquisitions else None
    fft = np.ndarray((len(acquisitions), n_fft_pts), dtype=np.complex64)
    for a_idx, a in enumerate(acquisitions):
      if a in gan_export:
        if gan_export[a].shape[2] != n_fft_pts:
          raise RuntimeError(
            f"gan_path tensor length mismatch for {a}: got {gan_export[a].shape[2]}, expected {n_fft_pts}"
          )
        fft[a_idx, :] = gan_export[a][sample_idx, 0, :] + 1j * gan_export[a][sample_idx, 1, :]
      else:
        fft[a_idx, :], _ = s[a].rescale_fft(high_ppm=high_ppm, low_ppm=low_ppm, npts=n_fft_pts)
    if normalise:
      m = np.abs(fft)
      p = np.angle(fft)
      if a_norm is None:
        denom = np.max(m)
      else:
        denom = np.max(m[a_norm, :])
      if denom != 0:
        m /= denom
      fft = np.multiply(m, np.exp(1j * p))
    for a_idx in range(0, fft.shape[0]):
      for d_idx, d in enumerate(datatypes):
        if d == 'real':
          inp[a_idx, d_idx, :] = np.real(fft[a_idx, :])
        elif d == 'imaginary':
          inp[a_idx, d_idx, :] = np.imag(fft[a_idx, :])
        elif d == 'magnitude':
          inp[a_idx, d_idx, :] = np.abs(fft[a_idx, :])
        elif d == 'phase':
          inp[a_idx, d_idx, :] = np.angle(fft[a_idx, :])
          if normalise:
            inp[a_idx, d_idx, :] = (inp[a_idx, d_idx, :] / np.pi + 1.0) / 2.0
        else:
          raise RuntimeError(f"Unknown datatype {d}")
    return inp

  @staticmethod
  def _export_concentrations(c, metabolites, norm):
    """Export concentration data to tensor format.

    Parameters
    ----------
        c: Concentration dictionary
        metabolites (list): List of metabolite names
        norm (str): Normalization method

    Returns
    -------
        numpy.ndarray: Exported concentration tensor
    """
    out, _ = normalise_concentrations([c[m] for m in metabolites], norm, role="target")
    return out
