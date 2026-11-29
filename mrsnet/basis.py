# mrsnet/basis.py - MRSNet - spectral basis
#
# SPDX-FileCopyrightText: Copyright (C) 2019 Max Chandler, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2022-2024 Zien Ma, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2020-2025 Frank C Langbein <frank@langbein.org>, Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Spectral basis management for MRSNet.

This module provides classes for managing collections of single metabolite spectra
and generating combined spectra from them. It supports various basis sources
including LCModel, FID-A, PyGamma, and SU-* basis sets.
"""

import copy
import os
import traceback

import matplotlib.pyplot as plt
import numpy as np

import mrsnet.molecules as molecules
from mrsnet.cfg import Cfg
from mrsnet.gg_noise import GGNoiseModel, find_parameter_file
from mrsnet.spectrum import Spectrum


class BasisCollection:
  """Collection of Basis objects for managing multiple basis sets.

  This class provides a container for multiple Basis objects, allowing
  easy management and retrieval of different basis sets.

  Attributes
  ----------
      _bases (dict): Dictionary mapping basis names to Basis objects
  """

  def __init__(self):
    """Initialize empty basis collection."""
    self._bases = {}

  def __iter__(self):
    """Return iterator for the basis collection.

    Returns
    -------
        BasisCollectionIterator: Iterator over all basis objects
    """
    return BasisCollectionIterator(self)

  def __str__(self):
    """Return string representation of the basis collection.

    Returns
    -------
        str: String listing all basis names in the collection
    """
    strr = "BasisCollection: \n" + "\n".join(["  "+idx for idx in self._bases])
    return strr

  def __getitem__(self, idx):
    for k, key in enumerate(self._bases):
      if k == idx:
        return self._bases[key]
    raise IndexError()

  def add(self, metabolites, source, manufacturer, omega, linewidth, pulse_sequence,
          sample_rate, samples, path_basis=os.path.join('data','basis'), search_basis=[]):  # noqa: B008
    """Add a new basis to the collection.

    Creates a new Basis object with the specified parameters and adds it to
    the collection. The basis is automatically set up by loading spectra.

    Parameters
    ----------
        metabolites (list): List of metabolite names
        source (str): Basis source (e.g., 'lcmodel', 'fid-a', 'pygamma')
        manufacturer (str): Scanner manufacturer (e.g., 'siemens', 'ge')
        omega (float): Larmor frequency in Hz
        linewidth (float): Linewidth parameter
        pulse_sequence (str): Pulse sequence type (e.g., 'megapress')
        sample_rate (float): Sample rate in Hz
        samples (int): Number of samples
        path_basis (str, optional): Path to basis files. Defaults to 'data/basis'
        search_basis (list, optional): Additional search paths. Defaults to []

    Raises
    ------
        RuntimeError: If a basis with the same parameters already exists
    """
    basis = Basis(metabolites=metabolites, source=source,
                  manufacturer=manufacturer, omega=omega,
                  linewidth=linewidth, pulse_sequence=pulse_sequence,
                  sample_rate=sample_rate, samples=samples).setup(path_basis, search_basis)
    # Note that setup above also normalises the basis globally; we store the normalisation
    # factor in the basis to be able to scale it for adding noise, etc.
    idx = basis.name()
    if idx in self._bases:
      raise Exception(f"Basis {idx} already in basis collection")
    self._bases[idx] = basis

  def add_multi(self, metabolites, source, manufacturer, omega, linewidth, pulse_sequence,
          sample_rate, samples, path_basis=os.path.join('data','basis'), search_basis=[]):
    basis = MultiBasis(metabolites=metabolites, source=source,
                  manufacturer=manufacturer, omega=omega,
                  linewidth=linewidth, pulse_sequence=pulse_sequence,
                  sample_rate=sample_rate, samples=samples).setup(path_basis, search_basis)
    idx = basis.name()
    if idx in self._bases:
      raise RuntimeError(f"Basis {idx} already in basis collection")
    self._bases[idx] = basis

  def get(self, metabolites, source, manufacturer, omega, linewidth, pulse_sequence, sample_rate=None, samples=None):
    """Get a basis from the collection by parameters.

    Parameters
    ----------
        metabolites (list): List of metabolite names
        source (str): Basis source
        manufacturer (str): Scanner manufacturer
        omega (float): Larmor frequency in Hz
        linewidth (float): Linewidth parameter
        pulse_sequence (str): Pulse sequence type

    Returns
    -------
        Basis or None: The matching basis object, or None if not found
    """
    # Prefer robust field-based matching over direct key lookup because
    # the stored key (Basis.name()) also includes sample_rate and samples.
    wanted_mets = sorted(metabolites)
    candidates = []
    for basis in self._bases.values():
      if wanted_mets == getattr(basis, 'requested_metabolites', basis.metabolites) \
         and source == basis.source \
         and manufacturer == basis.manufacturer \
         and (basis.omega is None or abs(float(omega) - basis.omega) <= Cfg.val['num_eps']) \
         and ((basis.linewidth is None and linewidth is None) or (basis.linewidth is not None and linewidth is not None and abs(float(linewidth) - float(basis.linewidth)) <= Cfg.val['num_eps'])) \
         and pulse_sequence == basis.pulse_sequence:
        if sample_rate is not None and basis.sample_rate != sample_rate:
          continue
        if samples is not None and basis.samples != samples:
          continue
        candidates.append(basis)
    if len(candidates) == 1:
      return candidates[0]
    if len(candidates) > 1:
      # Ambiguous without sample_rate/samples; prefer exact match
      raise RuntimeError("Ambiguous basis match")
    return None

  def describe(self):
    """Get description of all bases in the collection.

    Returns
    -------
        list: List of dictionaries describing each basis with keys:
            - metabolites: List of metabolite names
            - source: Basis source
            - manufacturer: Scanner manufacturer
            - omega: Larmor frequency
            - linewidth: Linewidth parameter
            - pulse_sequence: Pulse sequence type
    """
    res = []
    for k in self._bases.keys():
      idx = k.split("_")
      res.append({
          'metabolites': idx[0].split("-"),
          'source': idx[1],
          'manufacturer': idx[2],
          'omega': idx[3],
          'linewidth': idx[4],
          'pulse_sequence': idx[5],
          'sample_rate': idx[6] if len(idx) > 6 else None,
          'samples': idx[7] if len(idx) > 7 else None
        })
    return res

class BasisCollectionIterator:
  """Iterator for BasisCollection objects.

  Provides iteration over all basis spectra in a BasisCollection.
  """

  def __init__(self, basis_collection):
    """Initialize iterator.

    Parameters
    ----------
        basis_collection (BasisCollection): Collection to iterate over
    """
    self._basis_collection = basis_collection
    self._indices = list(basis_collection._bases)
    self._index = 0

  def __next__(self):
    """Get next basis spectrum in iteration.

    Returns
    -------
        Basis: Next basis spectrum

    Raises
    ------
        StopIteration: When all spectra have been iterated
    """
    if self._index < len(self._indices):
      res = self._basis_collection._bases[self._indices[self._index]]
      self._index += 1
      return res
    raise StopIteration

class Basis:
  """Individual basis spectrum management.

  The Basis object contains sets of single metabolite spectra and is used
  to generate combined spectra from them. All spectra are assumed to be
  for one basis source, manufacturer, pulse sequence, omega, and linewidth.

  Attributes
  ----------
      path (str): Path to basis files
      metabolites (list): List of metabolite names in this basis
      source (str): Basis source (e.g., 'lcmodel', 'fid-a', 'pygamma')
      manufacturer (str): Scanner manufacturer
      omega (float): Larmor frequency in Hz
      linewidth (float): Linewidth parameter
      pulse_sequence (str): Pulse sequence type
      sample_rate (float): Sample rate in Hz
      samples (int): Number of samples
      acquisitions (list): List of acquisition types (e.g., ['edit_off', 'difference'])
      spectra (dict): Dictionary of spectra organized by metabolite and acquisition
  """

  def __init__(self, metabolites=[], source=None, manufacturer=None,
               omega=None, linewidth=None, pulse_sequence=None, sample_rate=2500, samples=4096):
    """Initialize a new basis.

    Parameters
    ----------
        metabolites (list, optional): List of metabolite names. Defaults to []
        source (str, optional): Basis source. Defaults to None
        manufacturer (str, optional): Scanner manufacturer. Defaults to None
        omega (float, optional): Larmor frequency in Hz. Defaults to None
        linewidth (float, optional): Linewidth parameter. Defaults to None
        pulse_sequence (str, optional): Pulse sequence type. Defaults to None
        sample_rate (float, optional): Sample rate in Hz. Defaults to 2500
        samples (int, optional): Number of samples. Defaults to 4096
    """
    self.path = None
    self.metabolites = sorted(metabolites)
    self.source = source
    self.manufacturer = manufacturer
    self.omega = omega
    self.pulse_sequence = pulse_sequence
    self.path = None # Paths where basis has been loaded from

    if self.source is not None and self.source == "lcmodel":
      self.linewidth = None # Unknown
      self.sample_rate = 2000 # Taken from lcmodel basis file
      self.samples = 8192 # Taken from lcmodel basis file
    elif self.source is not None and self.source[0:3] == "su-":
      self.linewidth = None # Unknown
      self.sample_rate = None # Collect from filename (only one per source name)
      self.samples = None # Collect from filename (only one per source name)
    else:
      self.linewidth = linewidth
      self.sample_rate = sample_rate
      self.samples = samples

    self.global_normalise = 1.0 # Global normalisation applied to the basis spectra (for adding noise, etc)

    self.acquisitions = None # Indicates if setup or not and lists acquisitions
    self.spectra = {}  # Dict of spectra in basis: spectra['METABOLITE'] = {'ACQUISITION': Spectrum}

  def __str__(self):
    """Return string representation of the basis.

    Returns
    -------
        str: Formatted string with all basis parameters
    """
    return ("Basis: \n  Metabolites: %s\n  Source: %s\n  Manufacturer: %s\n  Omega: %f\n  Linewidth: %s\n  Pulse Sequence: %s\n  Sample Rate: %f\n  Samples: %d"  # noqa: UP031
            % ("-".join(self.metabolites), self.source, self.manufacturer,
               self.omega, str(self.linewidth), self.pulse_sequence,
               self.sample_rate, self.samples))

  def name(self):
    """Generate a unique name string for this basis.

    Returns
    -------
        str: Unique identifier combining all basis parameters
    """
    return "_".join(["-".join(self.metabolites), self.source, self.manufacturer,
                     str(self.omega), str(self.linewidth), self.pulse_sequence,
                     str(self.sample_rate), str(self.samples)])

  def setup(self, path_basis=os.path.join('data','basis'), search_basis=[]):  # noqa: B008
    """Set up the basis by loading and processing spectra.

    Loads spectra from files, adds missing MEGAPRESS spectra, performs
    consistency checks, normalizes all spectra, and applies B0 correction.

    Parameters
    ----------
        path_basis (str, optional): Path to basis files. Defaults to 'data/basis'
        search_basis (list, optional): Additional search paths. Defaults to []

    Returns
    -------
        Basis: Self for method chaining

    Raises
    ------
        RuntimeError: If no basis is loaded, metabolites are missing, or
                     acquisitions are inconsistent
    """
    if self.acquisitions is not None:
      return self
    # Load set
    self._load(path_basis, search_basis)
    if len(self.spectra) < 1:
      raise RuntimeError("No basis loaded")
    # Add missing spectra (for megapress)
    self._add_missing_spectra()
    # Check for consistency
    for m in self.metabolites:
      if m not in self.spectra.keys():
        raise RuntimeError(f"Metabolite {m} not in basis")
    acqs = []
    for m in self.spectra.keys():
      if m not in self.metabolites:
        raise RuntimeError(f"Basis spectra contain additional spectrum for {m}")
      if len(acqs) == 0:
        acqs = sorted(self.spectra[m].keys())
        if len(acqs) == 0:
          raise RuntimeError("No acquisitons")
      else:
        if sorted(self.spectra[m].keys()) != acqs:
          raise RuntimeError("Acquisitions between metabolite spectra for basis not consistent")
    self.acquisitions = acqs
    # Global normalisation
    self._normalise()
    # Global B0 correction
    self._correct_b0()
    return self

  def get_gg_noise_model(self, verbose):
    """Return the GG noise model fitted to measured spectra for this basis (see mrsnet.gg_noise)."""
    paths = getattr(self, 'search_paths', None) or ([self.path] if isinstance(self.path, str) else self.path)
    model = GGNoiseModel.load(find_parameter_file(paths, self.source, self.pulse_sequence, self.linewidth,
                                                  self.sample_rate, self.samples, self.omega))
    if verbose > 0:
      print(model.describe())
    return model

  def _load(self,path_basis,search_basis):
    """Load basis spectra from various sources.

    Parameters
    ----------
        path_basis (str): Base path for basis files
        search_basis (list): List of additional search paths
    """
    self.path = [path_basis, *search_basis]
    self.search_paths = [path_basis, *search_basis]
    glx = False
    if 'GlX' in self.metabolites:
      self.metabolites.remove("GlX")
      self.metabolites.append("Glu")
      self.metabolites.append("Gln")
      self.metabolites.sort()
      glx = True
    if self.source is not None and self.source == 'lcmodel':
      if self.linewidth is not None:
        raise RuntimeError('Cannot supply LCModel basis set with linewidths argument. It is not a simulator option; it has one fixed linewidth.')
      self._load_lcm(path_basis=os.path.join(path_basis,'lcmodel'),search_basis=[os.path.join(x,'lcmodel') for x in search_basis])
    elif self.source is not None and self.source[0:5] == 'fid-a':
      if self.manufacturer == 'siemens':
        self._load_fida(path_basis=os.path.join(path_basis,self.source),search_basis=[os.path.join(x,self.source) for x in search_basis],source=self.source)
      else:
        raise RuntimeError('No FID-A simulator for ' + self.manufacturer + ' scanner.')
    elif self.source is not None and self.source[0:3] == 'su-':
      if self.manufacturer == 'siemens':
        if self.linewidth is not None:
          raise RuntimeError('Cannot supply SU-* basis set with linewidths argument. It is not a simulator option; it has one fixed linewidth.')
        self._load_su3t(path_basis=os.path.join(path_basis, self.source),
                        search_basis=[os.path.join(x, self.source) for x in search_basis], source=self.source)
      else:
        raise RuntimeError('No SU-* basis for ' + self.manufacturer + ' scanner.')
    elif self.source is not None and self.source == 'pygamma':
      if self.manufacturer == 'siemens':
        self._load_pygamma(path_basis=os.path.join(path_basis,'pygamma'),search_basis=[os.path.join(x,'pygamma') for x in search_basis])
      else:
        raise RuntimeError('No PyGamma simulator for ' + self.manufacturer + ' scanner.')
    else:
      raise RuntimeError('Unknown basis source: ' + self.source)
    if glx:
      if 'Glu' not in self.spectra or 'Gln' not in self.spectra:
        raise RuntimeError("Cannot use GlX as Glu/Gln not in basis")
      spec = {}
      for a in self.spectra['Gln'].keys():
        if a in self.spectra['Glu']:
          spec[a] = Spectrum.comb(1.0,self.spectra['Gln'][a],1.0,self.spectra['Glu'][a],
                                  self.spectra['Gln'][a].id+"_+_"+self.spectra['Glu'][a].id,
                                  a)
      self.spectra['GlX'] = spec
      del self.spectra['Gln']
      del self.spectra['Glu']
      self.metabolites.remove("Glu")
      self.metabolites.remove("Gln")
      self.metabolites.append("GlX")
      self.metabolites.sort()

  def _load_fida(self, path_basis, search_basis, source, second_call=False):
    """Load basis spectra from FID-A simulator.

    Parameters
    ----------
        path_basis (str): Base path for basis files
        search_basis (list): List of additional search paths
        source (str): Source identifier
        second_call (bool, optional): Whether this is a second call. Defaults to False
    """
    if source[0:5] != 'fid-a':
      raise RuntimeError(f"Source is not fid-a: {source}")
    if source == 'fid-a':
      start='FIDA_'
    else:
      source_id = source.split("-")
      if len(source_id) == 3:
        start='FIDA'+source_id[2].upper()+'_'
      else:
        raise RuntimeError(f"Unknown FID-A source format {source}")
    # Track remaining metabolites to simulate in a case-insensitive map
    pending_map = {m.lower(): m for m in self.metabolites}
    for spath in [path_basis, *search_basis]:
      if os.path.isdir(os.path.join(spath,'basis_files')):
        for file in os.listdir(os.path.join(spath,'basis_files')):
          if file.startswith(start) and file.endswith('.mat'):
            vals = file.split("_")
            try:
              if self.pulse_sequence == 'press':
                acq_ok = vals[3] == "PRESS"
              else:
                acq_ok = vals[3] == "EDITON" or vals[3] == "EDITOFF"
              if vals[2].lower() == self.pulse_sequence \
                and acq_ok \
                and np.abs(float(vals[4]) - float(self.linewidth)) < 1e-2 \
                and int(vals[5]) == self.sample_rate \
                and int(vals[6]) == self.samples \
                and np.abs(float(vals[7][0:-4]) - self.omega) < 1e-2:
                spec = Spectrum.load_fida(os.path.join(spath,'basis_files',file),file[0:-4],source)
                if len(spec.metabolites) > 1:
                  raise RuntimeError("More than one metabolite in FID-A basis")
                if spec.metabolites[0].lower() in [x.lower() for x in self.metabolites] \
                  and np.abs(spec.linewidth - float(self.linewidth)) < 1e-2 \
                  and np.abs(spec.omega - self.omega) < 1e-2 \
                  and spec.sample_rate == self.sample_rate \
                  and len(spec.fft) == self.samples:
                  # Map to canonical metabolite casing as requested
                  canonical_m = next((_m for _m in self.metabolites if _m.lower() == spec.metabolites[0].lower()), None)
                  if canonical_m is None:
                    continue
                  if canonical_m not in self.spectra:
                    self.spectra[canonical_m] = {}
                  self.spectra[canonical_m][spec.acquisition] = spec
                  abspath_spath = os.path.abspath(spath)
                  same_dir = True
                  if self.path is not None:
                    if isinstance(self.path, str):
                      same_dir = os.path.abspath(self.path) == abspath_spath
                    else:
                      paths_abs = [os.path.abspath(p) for p in self.path]
                      same_dir = (
                        abspath_spath in paths_abs
                        or any(abspath_spath.startswith(p + os.sep) for p in paths_abs)
                      )
                    if not same_dir:
                      print(f"**WARNING - FID-A basis files in different directories: {self.path!s} and {spath!s}")
                  if same_dir:
                    self.path = spath
                  # Mark matched metabolite as done in pending map (case-insensitive)
                  lkey = canonical_m.lower()
                  if lkey in pending_map:
                    pending_map.pop(lkey, None)
            except Exception as e:
              print("Error loading FID-A file:",e)
              print(traceback.format_exc())
              pass
    # Finalize the list of metabolites still to simulate
    to_simulate = list(pending_map.values())
    if len(to_simulate) > 0:
      if second_call:
        raise RuntimeError('Recursion error, should have simulated spectra - but I can\'t seem to find it and '
                           'I\'m going to end up in an endless loop. '
                           f'Spectra still to_simulate: {to_simulate}')
      else:
        print('Some spectra are missing, simulating: ' + str(to_simulate))
        print(f'omega: {self.omega}, linewidth: {self.linewidth}, samples: {self.samples}, sample_rate: {self.sample_rate}')
        from mrsnet.simulators.fida.fida_simulator import fida_spectra
        fida_spectra(to_simulate, omega=self.omega, linewidth=self.linewidth,
                     npts=self.samples, sample_rate=self.sample_rate,
                     source=source, pulse_sequence=self.pulse_sequence,
                     save_dir=os.path.join(path_basis,'basis_files'))
        self._load_fida(path_basis, search_basis, source, second_call=True)

  def _load_su3t(self, path_basis, search_basis, source):
    """Load basis spectra from SU-3T simulator.

    Parameters
    ----------
        path_basis (str): Base path for basis files
        search_basis (list): List of additional search paths
        source (str): Source identifier
    """
    if source[0:3] != 'su-':
      raise RuntimeError(f"Unknown source: {source}")
    to_load = copy.copy(self.metabolites)
    for spath in [path_basis, *search_basis]:
      if os.path.isdir(spath):
        for file in os.listdir(spath):
          if file.startswith("SU3T_") and file.endswith('.mat'):
            vals = file.split("_")
            # Set sample_rate and samples from filename (but check below so
            # they are the same across files; there should only be one sample_rate
            # and one number of samples per source name for the su-* bases).
            if self.sample_rate is None:
              self.sample_rate = int(vals[4])
            if self.samples is None:
              self.samples = int(vals[5])
            try:
              if vals[2].lower() == self.pulse_sequence \
                and (vals[3] == "EDITON" or vals[3] == "EDITOFF") \
                and int(vals[4]) == self.sample_rate \
                and int(vals[5]) == self.samples:
                spec = Spectrum.load_fida(os.path.join(spath,file),file[0:-4],source,su=True)
                if len(spec.metabolites) > 1:
                  raise RuntimeError("More than one metabolite in SU3T basis")
                if spec.metabolites[0].lower() in [x.lower() for x in self.metabolites] \
                  and np.abs(spec.omega - self.omega) < 1e-2 \
                  and spec.sample_rate == self.sample_rate \
                  and len(spec.fft) == self.samples:
                  if spec.metabolites[0] not in self.spectra:
                    self.spectra[spec.metabolites[0]] = {}
                  if isinstance(self.path, str) and self.path != spath:
                    print(f"**WARNING - SU3T basis files in different directories: {self.path!s} and {spath!s}")
                  else:
                    self.path = os.path.join(spath)
                  self.spectra[spec.metabolites[0]][spec.acquisition] = spec
                  if spec.metabolites[0] in to_load:
                    to_load.remove(spec.metabolites[0])
            except Exception:  # noqa: S110
              pass
    if len(to_load) > 0:
      raise RuntimeError("Metabolites missing from basis: " + str(to_load))

  def _load_pygamma(self, path_basis=os.path.join('data', 'basis', 'pygamma'), search_basis=[]):  # noqa: B008
    """Load basis spectra from PyGamma simulator.

    Parameters
    ----------
        path_basis (str, optional): Base path for basis files. Defaults to 'data/basis/pygamma'
        search_basis (list, optional): List of additional search paths. Defaults to []
    """
    # Constants, synchronise with pygamma_simulator (passed as arguments, but defaults hardcoded
    # in pygamma simulator as well)
    for metabolite_name in self.metabolites:
      specs, spath = Spectrum.load_pygamma(path_basis, search_basis, metabolite_name,
                                          self.pulse_sequence, self.omega,
                                          self.linewidth, self.samples, 1.0/self.sample_rate)
      if specs is not None:
        for s in specs:
          if s.metabolites[0] not in self.spectra:
            self.spectra[s.metabolites[0]] = {}
          self.spectra[s.metabolites[0]][s.acquisition] = s
        self.path = spath

  def _load_lcm(self, path_basis=os.path.join('data', 'basis', 'lcmodel'), search_basis=[]):  # noqa: B008
    """Load basis spectra from LCModel basis files.

    Parameters
    ----------
        path_basis (str, optional): Base path for LCModel basis files. Defaults to 'data/basis/lcmodel'
        search_basis (list, optional): List of additional search paths. Defaults to []

    Raises
    ------
        RuntimeError: If manufacturer is not supported or pulse sequence is not MEGAPRESS
    """
    if self.manufacturer == 'siemens':
      m_strs = ['Siemens']
    elif self.manufacturer == 'ge':
      m_strs = ['GE']
    elif self.manufacturer == 'philips':
      m_strs = ['Philips', 'Phillips']
    else:
      raise RuntimeError('No LCModel basis set for ' + self.manufacturer + ' scanner')
    if self.pulse_sequence == 'megapress':
      p_str = 'MEGAPRESS'
      acqs = ['edit_off', 'difference']
    else:
      raise RuntimeError('No LCModel basis set for ' + self.pulse_sequence + ' pulse sequence')
    for spath in [path_basis, *search_basis]:
      for a in acqs:
        diff_var_str = ("_"+Cfg.val['lcmodel_megapress_difference_variant']) if a == 'difference' else ''
        basis_file = None
        for m_str in m_strs:
          candidates = [
            os.path.join(spath, 'basis_files', p_str+"_"+a+"_"+m_str+"_3T"+diff_var_str+".basis"),
            os.path.join(spath, 'megapress', p_str+"_"+a+"_"+m_str+"_3T"+diff_var_str+".basis"),
            os.path.join(spath, p_str+"_"+a+"_"+m_str+"_3T"+diff_var_str+".basis"),
          ]
          basis_file = next((candidate for candidate in candidates if os.path.isfile(candidate)), None)
          if basis_file is not None:
            break
        if basis_file is not None:
          specs = Spectrum.load_lcm(basis_file, a, self.omega, self.metabolites)
          if isinstance(self.path, str) and self.path != spath:
            print(f"**WARNING - LCModel basis files in different directories: {self.path!s} and {spath!s}")
          else:
            self.path = os.path.join(spath)
          for s in specs:
            if len(s.metabolites) > 1:
              raise RuntimeError("More than one metabolite in basis spectrum")
            if s.metabolites[0] in self.metabolites:
              if s.metabolites[0] not in self.spectra:
                self.spectra[s.metabolites[0]] = {}
              self.spectra[s.metabolites[0]][s.acquisition] = s
    for m in self.spectra.keys():
      # Note, if there is no difference spectrum the editing does not affect the edit_on spectrum. Therefore, the difference is 0.
      if 'difference' not in self.spectra[m].keys():
        self.spectra[m]['difference'] = copy.deepcopy(self.spectra[m]['edit_off'])
        self.spectra[m]['difference'].acquisition = 'difference'
        self.spectra[m]['difference'].set_f(np.zeros_like(self.spectra[m]['edit_off'].fft),
                                            self.spectra[m]['edit_off'].sample_rate,
                                            center_ppm=self.spectra[m]['edit_off'].center_ppm,
                                            b0_shift_ppm=self.spectra[m]['edit_off'].b0_shift_ppm)

  def _add_missing_spectra(self):
    """Add missing spectra for MEGAPRESS sequence.

    Ensures all required acquisitions (edit_off, edit_on, difference) are present.
    """
    if self.pulse_sequence == 'megapress':
      for m in self.spectra.keys():
        if 'edit_on' in self.spectra[m] and 'edit_off' in self.spectra[m] and 'difference' in self.spectra[m]:
          # Basis is complete
          pass
        elif 'edit_on' in self.spectra[m] and 'edit_off' in self.spectra[m]:
          # Normalize everywhere to DIFF = ON - OFF
          self.spectra[m]['difference'] = Spectrum.comb(1.0,self.spectra[m]['edit_on'],-1.0,self.spectra[m]['edit_off'],
                                                        self.spectra[m]['edit_on'].id+":ON_-_OFF:"+self.spectra[m]['edit_off'].id,
                                                        "difference")
        elif 'edit_off' in self.spectra[m] and 'difference' in self.spectra[m]:
          # ON = OFF + DIFF (after normalization)
          self.spectra[m]['edit_on'] = Spectrum.comb(1.0,self.spectra[m]['difference'],1.0,self.spectra[m]['edit_off'],
                                                     self.spectra[m]['difference'].id+"_+_"+self.spectra[m]['edit_off'].id,
                                                     "edit_on")
        elif 'edit_on' in self.spectra[m] and 'difference' in self.spectra[m]:
          # OFF = ON - DIFF (after normalization)
          self.spectra[m]['edit_off'] = Spectrum.comb(
            1.0,
            self.spectra[m]['edit_on'],
            -1.0,
            self.spectra[m]['difference'],
            self.spectra[m]['edit_on'].id+"_-_"+self.spectra[m]['difference'].id,
            "edit_off",
          )
        else:
          raise RuntimeError(f"Incomplete megapress spectrum for {m}")

  def _normalise(self):
    """Normalize all spectra against the maximum FFT magnitude.

    This ensures consistent noise addition and scaling across all spectra.
    """
    # All spectra are normalised against the maximum fft magnitude.
    # This is mainly to ensure the same noise is added (if it is added).
    global_max = 0.0
    for m in self.spectra.keys():
      for a in self.spectra[m].keys():
        fft, _ = self.spectra[m][a].get_f()
        global_max = np.max([global_max, np.max(np.abs(fft))])
    for m in self.spectra.keys():
      for a in self.spectra[m].keys():
        self.spectra[m][a].scale /= global_max
    self.global_normalise = global_max # Remember global normalisation of basis for adding noise, etc.

  def _correct_b0(self):
    """Apply B0 field correction to all spectra.

    Calibrates the entire basis set against the priority reference peak.
    """
    # There's not going to be an individual shift per metabolite...
    # so we calibrate the entire set against the priority reference peak
    b0_shift = None
    peak_val = 0.0
    if self.pulse_sequence == "megapress":
      for pair in molecules.B0_CORRECTION:
        if pair[0] in self.spectra:
          shift, val = self.spectra[pair[0]]['edit_off'].correct_b0()
          if shift is not None and peak_val < val:
            b0_shift = shift
            peak_val = val
    elif self.pulse_sequence == "press":
      for pair in molecules.B0_CORRECTION:
        if pair[0] in self.spectra:
          shift, val = self.spectra[pair[0]]['unedited'].correct_b0()
          if shift is not None and peak_val < val:
            b0_shift = shift
            peak_val = val
    else:
      raise RuntimeError(f"No B0 correction for {self.pulse_sequence}")
    if b0_shift is None:
      raise RuntimeError("B0 correction for basis failed")
    # Apply shift
    for m in self.spectra.keys():
      for a in self.spectra[m].keys():
        self.spectra[m][a].correct_b0(b0_shift)

  def combine(self, concentrations, id):
    """Combine basis spectra with given concentrations.

    Creates combined spectra by weighting individual metabolite spectra
    according to the provided concentrations.

    Parameters
    ----------
        concentrations (list or dict): Metabolite concentrations. If list,
                                     order must match self.metabolites. If dict,
                                     keys must be metabolite names.
        id (str): Identifier for the combined spectra

    Returns
    -------
        tuple: (spectra_dict, concentrations_dict) where:
            - spectra_dict: Dictionary mapping acquisition types to combined Spectrum objects
            - concentrations_dict: Dictionary mapping metabolite names to concentrations

    Raises
    ------
        RuntimeError: If number of concentrations doesn't match number of metabolites
                     or if MEGAPRESS difference spectrum validation fails
    """
    if len(concentrations) != len(self.spectra.keys()):
      raise RuntimeError(f"Concentrations ({len(concentrations)}) do not match number of spectra in basis ({len(self.spectra.keys())})")
    spectra = {}
    con = {}
    if type(concentrations) is dict:
      for m in self.metabolites:
        con[m] = concentrations[m]
    else:
      l = 0
      for m in self.metabolites:
        con[m] = concentrations[l]
        l += 1
    concentrations = [con[m] for m in self.metabolites]
    for a in self.acquisitions:
      spectra[a] = Spectrum.combs(concentrations,
                                  [self.spectra[m][a] for m in self.metabolites],
                                  id, a)
    Spectrum.correct_b0_multi(spectra)
    # Sanity check for difference: always enforce DIFF = ON - OFF
    if self.pulse_sequence == "megapress":
      if np.max(np.abs(spectra['edit_on'].get_f()[0] - spectra['edit_off'].get_f()[0] - spectra['difference'].get_f()[0])) >= Cfg.val['num_eps']:
        raise RuntimeError("Combined difference spectrum differs from edit_on - edit_off")
    return spectra, con

  def plot(self, data='magnitude', type='fft'):
    """Plot all basis spectra in a grid layout.

    Creates a subplot grid showing all metabolite spectra for all acquisitions.

    Parameters
    ----------
        data (str, optional): Type of data to plot ('magnitude', 'phase', 'real', 'imaginary').
                             Defaults to 'magnitude'
        type (str, optional): Domain to plot ('fft' or 'time'). Defaults to 'fft'

    Returns
    -------
        matplotlib.figure.Figure: The created figure object
    """
    acqs = self.acquisitions
    num_m = len(self.spectra)
    num_a = len(acqs)
    fig, axes = plt.subplots(num_m, num_a, sharex=True, sharey='row', squeeze=False)

    super_title = type.upper()+' Basis: ' + self.source + " (" + self.manufacturer + ") @ " + str(self.omega) + "Hz Linewidth: " + str(self.linewidth) + " - " + self.pulse_sequence.upper()
    plt.suptitle(super_title)

    pad = 5
    col = 0
    for a in sorted(acqs):
      row = 0
      for m in sorted(self.spectra.keys()):
        self.spectra[m][a].plot(axes[row,col], type=type, mode=data)
        ml = molecules.convert_names([m], shorten=True)[0]
        if col == 0:
          axes[row,col].annotate(ml, xy=(0, 0.5), xytext=(-axes[row,col].yaxis.labelpad - pad, 0),
                                 xycoords=axes[row,col].yaxis.label, textcoords='offset points',
                                 size='large', ha='right', va='center')
        else:
          axes[row,col].set_ylabel("")
        if row == 0:
          axes[row,col].annotate(a, xy=(0.5, 1), xytext=(0, pad),
                                 xycoords='axes fraction', textcoords='offset points',
                                 size='large', ha='center', va='baseline')
        if row != num_m-1:
          axes[row,col].set_xlabel("")
        row += 1
      col += 1

    return fig

class MultiBasis:
  """Basis set with several spectral variants per metabolite.

  The requested metabolites may include x-variants (e.g. xGABA1, a GABA spin
  system with other parameters, see molecules.py). Each variant belongs to the
  metabolite named by its standard name (xGABA1 -> GABA). The basis loads all
  requested names as one Basis, so they share normalisation and B0 correction,
  and groups them by metabolite: spectra[METABOLITE][ACQUISITION] is the list of
  variant spectra. A dataset generated from it has the standard metabolite names,
  and every spectrum combines one randomly chosen variant per metabolite.
  """

  def __init__(self, metabolites=[], source=None, manufacturer=None,  # noqa: B006
               omega=None, linewidth=None, pulse_sequence=None, sample_rate=2500, samples=4096):
    """Initialise the multi-basis.

    Parameters
    ----------
        metabolites (list): Metabolite names, standard or x-variants (e.g. ['Cr', 'GABA', 'xGABA1', 'NAA']).
        source (str): Basis source (e.g. 'fid-a', 'fid-a-2d', 'lcmodel').
        manufacturer (str): Scanner manufacturer.
        omega (float): Larmor frequency in MHz.
        linewidth (float or None): Linewidth in Hz (None for lcmodel/su-*).
        pulse_sequence (str): Pulse sequence name (e.g. 'megapress').
        sample_rate (int): Sample rate in Hz.
        samples (int): Number of time-domain samples.
    """
    self.requested_metabolites = sorted(metabolites)
    self.variants = {}
    for m in self.requested_metabolites:
      self.variants.setdefault(molecules.standard_variant_name(m), []).append(m)
    if 'GlX' in self.variants and any(len(self.variants.get(m, [])) > 1 or m not in self.variants.get(m, [m])
                                      for m in ('Glu', 'Gln')):
      raise RuntimeError("GlX cannot be combined with Glu or Gln variants")
    self.metabolites = sorted(self.variants)
    self.basis = Basis(metabolites=self.requested_metabolites, source=source, manufacturer=manufacturer,
                       omega=omega, linewidth=linewidth, pulse_sequence=pulse_sequence,
                       sample_rate=sample_rate, samples=samples)
    self.source = source
    self.manufacturer = manufacturer
    self.omega = omega
    self.pulse_sequence = pulse_sequence
    self.linewidth = self.basis.linewidth
    self.sample_rate = self.basis.sample_rate
    self.samples = self.basis.samples
    self.path = None
    self.search_paths = None
    self.global_normalise = 1.0
    self.acquisitions = None  # Indicates if setup or not and lists acquisitions
    self.spectra = {}  # spectra['METABOLITE']['ACQUISITION'] = [Spectrum, ...], one per variant

  def __str__(self):
    """Return a multi-line description of the basis."""
    return (f"MultiBasis:\n  Metabolites: {'-'.join(self.requested_metabolites)}\n  Source: {self.source}\n"
            f"  Manufacturer: {self.manufacturer}\n  Omega: {self.omega}\n  Linewidth: {self.linewidth}\n"
            f"  Pulse Sequence: {self.pulse_sequence}\n  Sample Rate: {self.sample_rate}\n  Samples: {self.samples}")

  def name(self):
    """Return a canonical name string for this multi-basis."""
    return "_".join(["-".join(self.requested_metabolites), self.source, self.manufacturer,
                     str(self.omega), str(self.linewidth), self.pulse_sequence,
                     str(self.sample_rate), str(self.samples)])

  def setup(self, path_basis=os.path.join('data','basis'), search_basis=[]):  # noqa: B006, B008
    """Load the variants as one Basis and group them by metabolite. Idempotent if already loaded."""
    if self.acquisitions is not None:
      return self
    self.basis.setup(path_basis, search_basis)
    self.sample_rate = self.basis.sample_rate
    self.samples = self.basis.samples
    self.path = self.basis.path
    self.search_paths = self.basis.search_paths
    self.global_normalise = self.basis.global_normalise
    self.acquisitions = self.basis.acquisitions
    self.spectra = {m: {a: [self.basis.spectra[v][a] for v in self.variants[m]] for a in self.acquisitions}
                    for m in self.metabolites}
    return self

  def get_gg_noise_model(self, verbose):
    """Return the GG noise model fitted to measured spectra for this basis (see mrsnet.gg_noise)."""
    return self.basis.get_gg_noise_model(verbose)

  def combine(self, concentrations, id):
    """Combine one randomly chosen variant per metabolite with the given concentrations.

    Parameters
    ----------
        concentrations (list or dict): Concentrations in the order of self.metabolites, or by metabolite name.
        id (str): Identifier for the combined spectra

    Returns
    -------
        tuple: (spectra_dict, concentrations_dict) as Basis.combine
    """
    if len(concentrations) != len(self.metabolites):
      raise RuntimeError(f"Concentrations ({len(concentrations)}) do not match number of metabolites in basis "
                         f"({len(self.metabolites)})")
    if isinstance(concentrations, dict):
      con = {m: concentrations[m] for m in self.metabolites}
    else:
      con = dict(zip(self.metabolites, concentrations, strict=True))
    choice = {m: np.random.randint(len(self.variants[m])) for m in self.metabolites}
    spectra = {}
    for a in self.acquisitions:
      spectra[a] = Spectrum.combs([con[m] for m in self.metabolites],
                                  [self.spectra[m][a][choice[m]] for m in self.metabolites], id, a)
    Spectrum.correct_b0_multi(spectra)
    if self.pulse_sequence == "megapress":
      if np.max(np.abs(spectra['edit_on'].get_f()[0] - spectra['edit_off'].get_f()[0]
                       - spectra['difference'].get_f()[0])) >= Cfg.val['num_eps']:
        raise RuntimeError("Combined difference spectrum differs from edit_on - edit_off")
    return spectra, con

  def plot(self, data='magnitude', type='fft'):  # noqa: A002
    """Plot every variant (see Basis.plot)."""
    return self.basis.plot(data=data, type=type)
