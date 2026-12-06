# simulators/fida/fida_simulator.py - MRSNet - generated simulated FID-A basis spectrum
#
# SPDX-FileCopyrightText: Copyright (C) 2019 Max Chandler, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2020-2025 Frank C Langbein <frank@langbein.org>, Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2021 S Shermer <lw1660@gmail.com> Swansea University
# SPDX-License-Identifier: BSD-3-Clause

"""FID-A simulator for MRSNet.

This module provides interfaces to the FID-A MATLAB toolbox for
simulating MRS basis spectra using various pulse sequences.
"""

import errno
import glob
import os
import shutil
import subprocess

from mrsnet.cfg import Cfg


def _find_matlab_executable():
  """Resolve a MATLAB executable path robustly across shells/IDEs.

  Search order:
  1. Explicit MATLAB_BIN environment variable
  2. `matlab` available on PATH
  3. Installed MATLABs under /usr/local/MATLAB/*/bin/matlab or /opt/MATLAB*/bin/matlab, newest first
  """
  candidates = []

  env_path = os.environ.get("MATLAB_BIN", "").strip()
  if env_path:
    candidates.append(env_path)

  path_hit = shutil.which("matlab")
  if path_hit:
    candidates.append(path_hit)

  # Installations under /usr/local/MATLAB/VERSION and /opt/MATLAB-VERSION, newest first
  installed = glob.glob("/usr/local/MATLAB/*/bin/matlab") + glob.glob("/opt/MATLAB*/bin/matlab")
  for candidate in sorted(installed, reverse=True):
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
      candidates.append(candidate)

  seen = set()
  ordered = []
  for candidate in candidates:
    if candidate not in seen:
      seen.add(candidate)
      ordered.append(candidate)

  for candidate in ordered:
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
      return candidate

  return None


def fida_spectra(metabolite_names, omega, linewidth, npts, sample_rate, source, save_dir,
                 pulse_sequence="megapress"):
  """Generate FID-A spectra using MATLAB.

  Args:
      metabolite_names (list): List of metabolite names to simulate
      omega (float): B0 field strength in Hz
      linewidth (float): Linewidth parameter
      npts (int): Number of points in the spectrum
      sample_rate (float): Sample rate in Hz
      source (str): FID-A source type ("fid-a" or "fid-a-2d")
      save_dir (str): Directory to save generated spectra
      pulse_sequence (str): Pulse sequence to simulate ("megapress" or "press")

  Raises
  ------
      RuntimeError: If source type or pulse sequence is unknown or MATLAB is not installed
  """
  scripts = {
    ("megapress", "fid-a"): "run_custom_simMegaPressShapedEdit",
    ("megapress", "fid-a-2d"): "run_custom_simMegaPress_2D",
    ("press", "fid-a"): "run_custom_simPressShaped",
    ("press", "fid-a-2d"): "run_custom_simPress_2D",
  }
  if source not in ("fid-a", "fid-a-2d"):
    raise RuntimeError(f"Unknown fid-a basis {source}")
  if (pulse_sequence, source) not in scripts:
    raise RuntimeError(f"No FID-A simulation for pulse sequence {pulse_sequence} and source {source}")
  script = scripts[(pulse_sequence, source)]

  matlab_command = "addpath(genpath(fullfile('"+Cfg.val['path_root']+"','mrsnet','simulators','fida')));"
  matlab_command += "mrsnet_omega="+str(omega)+";"
  matlab_command += "npts="+str(npts)+";"
  matlab_command += "sw="+str(sample_rate)+";"

  matlab_command += "metabolites={"
  for m in metabolite_names:
    matlab_command += "'"+fida_metabolite_name(m)+"',"
  matlab_command = matlab_command.rstrip(',')
  matlab_command += "};"

  matlab_command += "linewidths=["+str(linewidth)+"];"
  matlab_command += "save_dir='"+save_dir+"';"
  # Enable cached-unbroadened pathway for fid-a-2d and set cache_dir under basis path
  if source == "fid-a-2d":
    cache_dir = os.path.join(Cfg.val['path_basis'], 'fid-a-2d', 'cache_unbroadened')
    matlab_command += "use_cached_unbroadened=true;"
    matlab_command += "cache_dir='"+cache_dir+"';"
    # Construct basis_roots from Python config (path_basis + search_basis)
    basis_roots = []
    # path_basis may be None in some configs; guard it
    if Cfg.val.get('path_basis'):
      basis_roots.append(Cfg.val['path_basis'])
    for sb in Cfg.val.get('search_basis', []) or []:
      basis_roots.append(sb)
    # Build MATLAB cell array literal
    # Escape single quotes for MATLAB strings
    def _matlab_quote(p):
      return "'" + str(p).replace("'", "''") + "'"
    matlab_cells = ",".join(_matlab_quote(p) for p in basis_roots)
    matlab_command += "basis_roots={" + matlab_cells + "};"

  matlab_command += script+";exit;exit;"

  matlab_exe = _find_matlab_executable()

  try:
    if matlab_exe is None:
      raise OSError(errno.ENOENT, "No MATLAB executable found", "matlab")
    p = subprocess.Popen([matlab_exe, '-nosplash', '-nodisplay', '-r', matlab_command])  # noqa: S603, S607
  except OSError as e:
    if e.errno == errno.ENOENT:
      raise RuntimeError('Matlab is not installed on this system or could not be found from this process. '
                         'Set MATLAB_BIN or put matlab on PATH.\n'
                         'You can simulate them on another system, and put them into ' +
                         os.path.join('data', 'basis', source)) from e
    else:
      raise
  p.wait()

# See FID-A/simulationTools/metabolites
fida_metabolite_names = {
  'ala': 'Ala',
  'asp': 'Asp',
  'cho': 'Ch',
  'cr': 'Cr',
  'xcr1': 'xCr1',
  'gaba': 'GABA',
  'xgaba1': 'xGABA1',
  'xgaba2': 'xGABA2',
  'xgaba3': 'xGABA3',
  'xgaba4': 'xGABA4',
  'xgaba5': 'xGABA5',
  'xgaba6': 'xGABA6',
  'gpc': 'GPC',
  'glu': 'Glu',
  'xglu1': 'xGlu1',
  'xglu2': 'xGlu2',
  'gln': 'Gln',
  'xgln1': 'xGln1',
  'xgln2': 'xGln2',
  'gsh': 'GSH',
  'gly': 'Gly',
  'h2o': 'H2O',
  'lac': 'Lac',
  'myi': 'Ins',
  'naa': 'NAA',
  'xnaa1': 'xNAA1',
  'naag': 'NAAG',
  'pch': 'PCh',
  'pcr': 'PCr',
  'scyllo': 'Scyllo',
  'tau': 'Tau',
}

def fida_metabolite_name(name):
  """Convert metabolite name to FID-A expected format.

  Args:
      name (str): Metabolite name to convert

  Returns
  -------
      str: FID-A compatible metabolite name
  """
  # Converts to the expected value for FID-A. The x-variants are spin systems in
  # MRSNet-spinSystems.mat, the others those of FID-A.
  if name.lower() not in fida_metabolite_names:
    raise RuntimeError(f"No FID-A spin system for metabolite {name}")
  return fida_metabolite_names[name.lower()]
