#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later


"""
visulize_spectra.py — Discover and visualise NMR spectra in this repo.

Features
- Scans a root path and lists discovered spectra sets by file type
  - joblib dataset folders (default)
  - dicom/csv folders (recursively contains .IMA/.CSV)
  - optional FID-A .mat files (best-effort)
- Lets you choose one or more sets and specific spectra indices to plot
- Reuses project loaders (Dataset.load/ load_dicoms, Spectrum plotting)

Examples
- List all spectra types under ./data and ./:
    python visulize_spectra.py --root data . --list
- Visualize first 2 spectra from a joblib dataset folder:
    python visulize_spectra.py --paths data/sim-spectra-megapress/.../10000-1 --indices 0,1
- Visualize dicom spectra (specify metabolites if unknown):
    python visulize_spectra.py --type dicom --paths data/benchmark/E16/MEGA_RAW_Combi_WS_ON --metabolites Cr GABA Gln Glu NAA --indices 0

- Visualize spectra from a direct joblib file (outside repo structure):
    python visulize_spectra.py --paths /abs/path/to/spectra_clean.joblib --indices 0,1

- Save plots to files instead of opening windows:
    python visulize_spectra.py --paths /abs/path/to/spectra_clean.joblib --indices 0,1 \
        --save-dir ./plots
"""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))  # repository root

import argparse
import os
from typing import List, Dict, Any, Tuple, Optional
import joblib
import numpy as np
import matplotlib.pyplot as plt

from mrsnet.dataset import Dataset
from mrsnet.cfg import Cfg



path = _REPO + "/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/random/1.0-adc_normal-0.0-0.1/10000-1/spectra_clean.joblib"
data = joblib.load(path)

print(type(data))
if isinstance(data, dict):
  print("Keys:", list(data.keys())[:10])  # peek at the first 10 keys
elif isinstance(data, list):
  print("List length:", len(data))
  print("First element type:", type(data[0]))
else:
  print("Object details:", data)

def is_joblib_dataset_folder(path: str) -> bool:
  return (
      os.path.isdir(path)
      and os.path.isfile(os.path.join(path, "info.joblib"))
      and (
          os.path.isfile(os.path.join(path, "spectra_noisy.joblib"))
          or os.path.isfile(os.path.join(path, "spectra_clean.joblib"))
      )
  )


def is_joblib_spectra_file(path: str) -> bool:
  """True if path points to a spectra .joblib file (clean or noisy)."""
  if not os.path.isfile(path):
    return False
  base = os.path.basename(path).lower()
  return base in ("spectra_clean.joblib", "spectra_noisy.joblib") or base.endswith(".joblib")


def contains_dicom_or_csv(path: str) -> bool:
  if not os.path.isdir(path):
    return False
  for root, _dirs, files in os.walk(path):
    for f in files:
      ext = os.path.splitext(f)[1].lower()
      if ext in [".ima", ".csv"]:
        return True
  return False

def find_sets(roots: List[str], include_fida: bool = False) -> List[Dict[str, Any]]:
  """Find spectra sets under given roots.

  Returns a list of dicts with keys: type, path, info (optional, for joblib).
  """
  found: List[Dict[str, Any]] = []
  seen_dirs = set()
  for root in roots:
    if not os.path.exists(root):
      continue

    # Direct matches first
    if is_joblib_dataset_folder(root):
      try:
        info = Dataset.load(root, info_only=True)
      except Exception:
        info = None
      found.append({"type": "joblib", "path": os.path.abspath(root), "info": info})
      seen_dirs.add(os.path.abspath(root))
      continue
    # Direct joblib spectra file
    if is_joblib_spectra_file(root):
      found.append({"type": "joblib_file", "path": os.path.abspath(root)})
      seen_dirs.add(os.path.abspath(root))
      continue
    if contains_dicom_or_csv(root):
      found.append({"type": "dicom", "path": os.path.abspath(root)})
      seen_dirs.add(os.path.abspath(root))
      continue

    # Walk
    if os.path.isdir(root):
      for dirpath, dirnames, filenames in os.walk(root):
        abspath = os.path.abspath(dirpath)
        if abspath in seen_dirs:
          continue
        if is_joblib_dataset_folder(dirpath):
          try:
            info = Dataset.load(dirpath, info_only=True)
          except Exception:
            info = None
          found.append({"type": "joblib", "path": abspath, "info": info})
          seen_dirs.add(abspath)
          # Do not descend further into this dataset folder
          dirnames[:] = []
          continue
        # Spectra joblib files
        for f in filenames:
          fp = os.path.join(dirpath, f)
          if is_joblib_spectra_file(fp):
            found.append({"type": "joblib_file", "path": os.path.abspath(fp)})
            seen_dirs.add(os.path.abspath(fp))
        # Quick peek for dicom/csv under this dir
        exts = {os.path.splitext(f)[1].lower() for f in filenames}
        if any(e in exts for e in [".ima", ".csv"]):
          found.append({"type": "dicom", "path": abspath})
          seen_dirs.add(abspath)
          # No need to descend further to avoid duplicates
          dirnames[:] = []

    if include_fida:
      # Best-effort: mark .mat files (does not validate content here)
      if os.path.isfile(root) and root.lower().endswith(".mat"):
        found.append({"type": "fida", "path": os.path.abspath(root)})
      elif os.path.isdir(root):
        for dirpath, _dirnames, filenames in os.walk(root):
          mats = [f for f in filenames if f.lower().endswith(".mat")]
          for f in mats:
            found.append({"type": "fida", "path": os.path.abspath(os.path.join(dirpath, f))})

  # Stable order
  found.sort(key=lambda x: (x["type"], x["path"]))
  return found


def parse_indices(indices: str, max_n: int) -> List[int]:
  if indices.strip().lower() == "all":
    return list(range(max_n))
  out: List[int] = []
  for part in indices.split(","):
    part = part.strip()
    if not part:
      continue
    if "-" in part:
      a, b = part.split("-", 1)
      a_i = int(a)
      b_i = int(b)
      out.extend(list(range(a_i, b_i + 1)))
    else:
      out.append(int(part))
  # Clamp and de-dup in order
  uniq: List[int] = []
  for i in out:
    if 0 <= i < max_n and i not in uniq:
      uniq.append(i)
  return uniq


def visualise_joblib(paths: List[str], indices: str, domain: str, mode: str) -> None:
  for p in paths:
    ds = Dataset.load(p)
    n = len(ds.spectra)
    sel = parse_indices(indices, n)
    if not sel:
      print(f"[joblib] {p}: no matching indices")
      continue
    print(f"[joblib] {p}: plotting spectra indices {sel}")
    for i in sel:
      spec_dict = ds.spectra[i]
      for acq in spec_dict:
        fig, ax = plt.subplots(1, 1, dpi=Cfg.val['screen_dpi'])
        spec_dict[acq].plot(ax, type=domain, mode=mode)
        ax.set_title(f"{spec_dict[acq].id} — {acq}")
        plt.show()


def visualise_joblib_files(files: List[str], indices: str, domain: str, mode: str, save_dir: Optional[str]) -> None:
  """Visualise spectra from direct .joblib files (list of Spectrum dicts)."""
  for p in files:
    try:
      spectra = joblib.load(p)
    except Exception as e:
      print(f"[joblib-file] Failed to load {p}: {e}")
      continue
    if not isinstance(spectra, (list, tuple)):
      print(f"[joblib-file] {p}: unsupported format (expected list of spectra)")
      continue
    n = len(spectra)
    sel = parse_indices(indices, n)
    if not sel:
      print(f"[joblib-file] {p}: no matching indices")
      continue
    print(f"[joblib-file] {p}: plotting spectra indices {sel}")
    base = os.path.splitext(os.path.basename(p))[0]
    for i in sel:
      spec_dict = spectra[i]
      for acq in spec_dict:
        fig, ax = plt.subplots(1, 1, dpi=Cfg.val['screen_dpi'])
        spec_dict[acq].plot(ax, type=domain, mode=mode)
        ax.set_title(f"{spec_dict[acq].id} — {acq}")
        if save_dir:
          os.makedirs(save_dir, exist_ok=True)
          out = os.path.join(save_dir, f"{base}-idx{i}-{acq}.png")
          fig.savefig(out, dpi=Cfg.val['screen_dpi'], bbox_inches='tight')
          plt.close(fig)
          print(f"  saved {out}")
        else:
          plt.show()


def visualise_dicom(paths: List[str], indices: str, domain: str, mode: str, metabolites: List[str]) -> None:
  if not metabolites:
    # Use a sensible default commonly used throughout the repo
    metabolites = sorted(['Cr', 'GABA', 'Gln', 'Glu', 'NAA'])
    print(f"[dicom] No metabolites provided; using default: {metabolites}")
  for p in paths:
    # Try the standard loader first; if it fails on CSV v2, use a local fallback.
    try:
      ds = Dataset("dicom").load_dicoms(p, metabolites=metabolites)
      groups = ds.spectra
    except Exception as e:
      msg = str(e)
      if "Unknown csv field" in msg:
        print(f"[dicom] Falling back to CSV v2 parser for {p} ({msg})")
        groups = _load_csv_v2_groups(p, metabolites)
        if not groups:
          print(f"[dicom] {p}: no spectra parsed via CSV v2 fallback")
          continue
      else:
        raise

    n = len(groups)
    sel = parse_indices(indices, n)
    if not sel:
      print(f"[dicom] {p}: no matching indices")
      continue
    print(f"[dicom] {p}: plotting spectra indices {sel}")
    for i in sel:
      spec_dict = groups[i]
      for acq in spec_dict:
        fig, ax = plt.subplots(1, 1, dpi=Cfg.val['screen_dpi'])
        spec_dict[acq].plot(ax, type=domain, mode=mode)
        ax.set_title(f"{spec_dict[acq].id} — {acq}")
        plt.show()

def _load_csv_v2_groups(root: str, metabolites: List[str]):
  import csv
  from mrsnet.spectrum import Spectrum as _Spectrum
  groups = {}
  # Walk for CSV files and parse WriteSpec2asc-v2 format with FID_real/FID_imag
  for dirpath, _dirs, files in os.walk(root):
    for f in sorted(files):
      if not f.lower().endswith('.csv'):
        continue
      fp = os.path.join(dirpath, f)
      try:
        spec = _parse_csv_v2(fp, metabolites)
      except Exception:
        continue
      key = dirpath  # group acquisitions by containing folder
      if key not in groups:
        groups[key] = {}
      if spec.acquisition in groups[key]:
        raise RuntimeError(f"Duplicate spectrum id would overwrite spectra: {spec.id}-{spec.acquisition}")
      groups[key][spec.acquisition] = spec
  # Apply B0 correction per group if possible
  out = []
  for key in sorted(groups.keys()):
    g = groups[key]
    try:
      _Spectrum.correct_b0_multi(g)
    except Exception:
      pass
    out.append(g)
  return out

def _parse_csv_v2(file: str, metabolites: List[str]):
  import csv
  from mrsnet.spectrum import Spectrum as _Spectrum
  import numpy as _np
  if not os.path.exists(file):
    raise RuntimeError('CSV file does not exist: ' + file)
  pid = None
  pulse_sequence = None
  omega = None
  fs = None
  center_ppm = None
  real = None
  imag = None
  with open(file) as csvfile:
    rows = csv.reader(csvfile)
    for row in rows:
      if not row:
        continue
      k = row[0]
      if k.startswith('WriteSpec2asc'):
        continue
      if k == 'ID':
        pid = row[1]
      elif k == 'Pulse_sequence':
        pulse_sequence = row[1]
        ps = pulse_sequence.strip().upper()
        if ps in ["EJA_MPRESS", "MEGA_PRESS", "MEGAPRESS", "SVS_EDIT", "SVS_ED"]:
          pulse_sequence = 'megapress'
        else:
          raise RuntimeError(f"{file} - Unrecognised dicom pulse sequence: {pulse_sequence}")
      elif k == 'Transmitter_frequency':
        omega = float(row[1]) / 1_000_000.0
      elif k == 'Sampling_frequency':
        fs = float(row[1])
      elif k == 'Center_ppm':
        center_ppm = -float(row[1])
      elif k == 'FID_real':
        real = _np.array(row[1:], dtype=_np.float64)
      elif k == 'FID_imag':
        imag = _np.array(row[1:], dtype=_np.float64)
      else:
        # Ignore extra fields like t/TE/Samples in v2 files
        continue
  if pulse_sequence != 'megapress':
    raise RuntimeError('Pulse sequence not supported in CSV v2 parser')
  if real is None or imag is None or fs is None or omega is None or center_ppm is None:
    raise RuntimeError('CSV v2 parser: missing required fields')
  adc = real + 1j * imag
  # Determine acquisition from full path (case-insensitive)
  path_l = file.lower()
  if 'edit_off' in path_l:
    acquisition = 'edit_off'
  elif 'edit_on' in path_l:
    acquisition = 'edit_on'
  elif 'diff' in path_l or 'difference' in path_l:
    acquisition = 'difference'
  else:
    raise RuntimeError('Loaded csv file for MEGA-PRESS, but acquisition cannot be determined. '
                       'Add "EDIT_OFF", "EDIT_ON" or "DIFF" into the filepath anywhere.')
  parts = os.path.abspath(file).split(os.sep)
  if len(parts) > 4:
    parts = parts[-4:]
  idl = "/".join(parts[:-1])
  if pid:
    idl += pid
  spec = _Spectrum(id=idl,
                   pulse_sequence='megapress',
                   acquisition=acquisition,
                   omega=omega,
                   source='dicom',
                   metabolites=metabolites,
                   linewidth=None)
  spec.set_t(adc, fs, center_ppm=center_ppm, remove_water_peak=True, phase_correct=True)
  return spec


def visualise_fida(paths: List[str], domain: str, mode: str) -> None:
  from mrsnet.spectrum import Spectrum
  for mat_file in paths:
    try:
      spec, _ = Spectrum.load_fida(mat_file, id=os.path.basename(mat_file), source="fida")
    except Exception as e:
      print(f"[fida] Skipping {mat_file}: {e}")
      continue
    fig, ax = plt.subplots(1, 1, dpi=Cfg.val['screen_dpi'])
    spec.plot(ax, type=domain, mode=mode)
    ax.set_title(f"{spec.id}")
    plt.show()


def main():
  parser = argparse.ArgumentParser(description="Discover and visualise NMR spectra (joblib default)")
  parser.add_argument("--root", nargs="*", default=["."], help="Root paths to scan for spectra sets")
  parser.add_argument("--paths", nargs="*", default=[], help="Explicit paths to plot (folders/files)")
  parser.add_argument("--type", choices=["auto", "joblib", "dicom", "fida"], default="joblib", help="Restrict to a file type")
  parser.add_argument("--list", action="store_true", help="List discovered spectra sets and exit")
  parser.add_argument("--indices", default="0", help="Indices to plot within a set (e.g., 0,3-5,7 or all)")
  parser.add_argument("--domain", choices=["fft", "time"], default="fft", help="Plot domain (fft or time)")
  parser.add_argument("--mode", choices=["magnitude", "real", "imaginary", "phase"], default="magnitude", help="Plot mode")
  parser.add_argument("--metabolites", nargs="*", default=[], help="Metabolite short names for dicom/csv loading")
  parser.add_argument("--save-dir", default=None, help="If set, save plots to this directory instead of showing windows")
  args = parser.parse_args()

  # Discover sets if needed
  discovered = find_sets(args.root, include_fida=(args.type in ["auto", "fida"]))
  if args.type != "auto":
    # For joblib type, include both dataset folders and direct files
    if args.type == "joblib":
      discovered = [d for d in discovered if d["type"] in ("joblib", "joblib_file")]
    else:
      discovered = [d for d in discovered if d["type"] == args.type]

  if args.list or not args.paths:
    # Always print a summary of what we found
    print("Discovered spectra sets:")
    for idx, d in enumerate(discovered):
      if d["type"] == "joblib" and isinstance(d.get("info"), Dataset):
        info_ds: Dataset = d["info"]
        n_spec = len(info_ds.concentrations) if len(info_ds.concentrations) > 0 else "?"
        metab = getattr(info_ds, "metabolites", [])
        print(f"  [{idx:02d}] type=joblib   spectra≈{n_spec:>4}  metabolites={metab}  path={d['path']}")
      elif d["type"] == "joblib_file":
        print(f"  [{idx:02d}] type=joblib_file path={d['path']}")
      else:
        print(f"  [{idx:02d}] type={d['type']:<7} path={d['path']}")
    if args.list and not args.paths:
      return

  # Determine which paths to act on
  paths: List[str] = []
  if args.paths:
    paths = args.paths
  else:
    # Use all discovered sets of the selected type
    paths = [d["path"] for d in discovered]

  # Route by type
  if args.type in ["auto", "joblib"]:
    j_paths = [p for p in paths if is_joblib_dataset_folder(p)]
    jf_paths = [p for p in paths if os.path.isfile(p) and is_joblib_spectra_file(p)]
    if j_paths:
      visualise_joblib(j_paths, args.indices, args.domain, args.mode)
      if args.type == "joblib" and not jf_paths:
        return
    if jf_paths:
      visualise_joblib_files(jf_paths, args.indices, args.domain, args.mode, args.save_dir)
      if args.type == "joblib":
        return
  if args.type in ["auto", "dicom"]:
    d_paths = [p for p in paths if contains_dicom_or_csv(p)]
    if d_paths:
      visualise_dicom(d_paths, args.indices, args.domain, args.mode, args.metabolites)
      if args.type == "dicom":
        return
  if args.type in ["auto", "fida"]:
    f_paths = [p for p in paths if os.path.isfile(p) and p.lower().endswith(".mat")]
    if f_paths:
      visualise_fida(f_paths, args.domain, args.mode)


if __name__ == "__main__":
  main()
