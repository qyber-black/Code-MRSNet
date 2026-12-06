#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
generative_data.py

Single place for GAN-related data preprocessing utilities used across the repo.
Keep helpers minimal and reusable; other modules import from here.
"""

from __future__ import annotations

import os
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional
import json

import numpy as np
import torch

import mrsnet.dataset as dataset


# ---------- Generic helpers ----------

def normalize_data(data: List[np.ndarray] | np.ndarray, method: str = 'max', per_sample: bool = True, eps: float = 1e-8) -> np.ndarray:
  arr = np.stack(data, axis=0) if isinstance(data, list) else np.asarray(data)
  arr = arr.astype(np.float32)
  if per_sample:
    if method == 'max':
      m = np.max(np.abs(arr), axis=2, keepdims=True) + eps
      return arr / m
    if method == 'sumabs':
      s = np.sum(np.abs(arr), axis=2, keepdims=True) + eps
      return arr / s
    raise ValueError('method must be max or sumabs')
  else:
    if method == 'max':
      return arr / (np.max(np.abs(arr)) + eps)
    if method == 'sumabs':
      return arr / (np.sum(np.abs(arr)) + eps)
    raise ValueError('method must be max or sumabs')


def compute_fft_ppm(fid: np.ndarray, fs_hz: float, tx_hz: float, center_ppm: float) -> Tuple[np.ndarray, np.ndarray]:
  if fs_hz is None or tx_hz is None or tx_hz <= 0:
    raise RuntimeError('compute_fft_ppm requires valid fs and transmitter frequency')
  if center_ppm is None:
    center_ppm = 4.7
  spec = np.fft.fftshift(np.fft.fft(fid))
  n = spec.shape[0]
  hz = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs_hz))
  ppm = -center_ppm - (hz / (tx_hz / 1e6))
  return spec, ppm


def suppress_water_bridge(spec: np.ndarray, axis: np.ndarray, center: float = 4.7, width: float = 0.6,
                          fallback_frac: float = 0.02) -> np.ndarray:
  if spec is None or spec.size == 0:
    return spec
  y = np.array(spec, dtype=np.complex128, copy=True)
  n = y.size
  t = -abs(float(center))
  h = abs(float(width)) / 2.0
  lo = min(t - h, t + h)
  hi = max(t - h, t + h)
  m = (axis >= lo) & (axis <= hi)
  if not np.any(m):
    idx = int(np.argmax(np.abs(y)))
    half_w = max(3, int(n * abs(fallback_frac) / 2.0))
    a = max(0, idx - half_w)
    b = min(n, idx + half_w + 1)
    m = np.zeros(n, dtype=bool)
    m[a:b] = True
  if np.all(m):
    return y
  i = np.arange(n)
  k = ~m
  y.real[m] = np.interp(i[m], i[k], y.real[k])
  y.imag[m] = np.interp(i[m], i[k], y.imag[k])
  return y


def resample_complex_window(spec: np.ndarray, axis: np.ndarray, high_ppm: float, low_ppm: float, npts: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
  if npts is None or int(npts) <= 1:
    raise ValueError('npts must be > 1')
  npts = int(npts)
  if axis[0] > axis[-1]:
    x_inc = axis[::-1]
    spec_inc = spec[::-1]
  else:
    x_inc = axis
    spec_inc = spec
  grid = np.linspace(high_ppm, low_ppm, npts)
  if grid[0] < np.min(x_inc) or grid[-1] > np.max(x_inc):
    return None, None
  real_new = np.interp(grid, x_inc, np.real(spec_inc))
  imag_new = np.interp(grid, x_inc, np.imag(spec_inc))
  return real_new + 1j * imag_new, grid


# ---------- Dataset/CSV helpers ----------

def apply_2ch_normalization(arr: np.ndarray, method: str = 'none', eps: float = 1e-8) -> np.ndarray:
  method = str(method).lower()
  out = np.asarray(arr, dtype=np.float32)
  if method == 'none':
    return out
  if method in ('max', 'sumabs'):
    return normalize_data(out, method=method, per_sample=True, eps=eps).astype(np.float32)
  raise ValueError(f'Unknown 2ch normalization method: {method}')


def export_sim_mrsnet_style(
    ds: dataset.Dataset,
    mode: str,
    target_len: int,
    *,
    with_concentrations: bool = False,
    conc_norm: str = 'none',
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """MRSNet-equivalent SIM/benchmark export.

  Single `ds.export(normalise=True)` call with both edit_on and edit_off in
  one shot, so the per-sample denominator (max(|fft[edit_off]|)) is shared
  between on and off AND between real/imag channels (complex magnitude).
  Exactly mirrors `mrsnet/dataset.py::_export_spectra(normalise=True)`.

  Returns (on_arr, off_arr, conc_on, conc_off):
    - on_arr  : (N, 2, target_len), or (0, 2, target_len) when mode == 'off'
    - off_arr : (N, 2, target_len), or (0, 2, target_len) when mode == 'on'
    - conc_*  : (N, M) when with_concentrations else (0, M)
  """
  acqs: list[str] = []
  if mode in ('on', 'paired'):
    acqs.append('edit_on')
  if mode in ('off', 'paired'):
    acqs.append('edit_off')
  if not acqs:
    raise ValueError(f"export_sim_mrsnet_style: unknown mode {mode!r}")

  L = int(target_len)
  M = len(ds.metabolites)
  empty_spec = np.empty((0, 2, L), dtype=np.float32)
  empty_conc = np.empty((0, M), dtype=np.float32)

  d_inp, d_out = ds.export(
      metabolites=ds.metabolites if with_concentrations else None,
      norm=conc_norm,
      high_ppm=-4.5,
      low_ppm=-1,
      n_fft_pts=L,
      acquisitions=acqs,
      datatype=['real', 'imaginary'],
      normalise=True,
      export_concentrations=bool(with_concentrations),
      verbose=0,
  )

  on_arr = (
      d_inp[:, acqs.index('edit_on'), :, :].astype(np.float32)
      if 'edit_on' in acqs else empty_spec
  )
  off_arr = (
      d_inp[:, acqs.index('edit_off'), :, :].astype(np.float32)
      if 'edit_off' in acqs else empty_spec
  )

  if with_concentrations and d_out is not None and np.asarray(d_out).size > 0:
    conc = np.asarray(d_out, dtype=np.float32)
    conc_on = conc.copy() if 'edit_on' in acqs else empty_conc
    conc_off = conc.copy() if 'edit_off' in acqs else empty_conc
  else:
    conc_on = empty_conc
    conc_off = empty_conc

  return on_arr, off_arr, conc_on, conc_off


def export_ds_to_2ch(
    ds: dataset.Dataset,
    acquisition: str,
    n_fft_pts: int,
    *,
    normalise: bool = True,
    post_norm: str = 'none',
) -> np.ndarray:
  d_inp, _ = ds.export(
      high_ppm=-4.5,
      low_ppm=-1,
      n_fft_pts=n_fft_pts,
      acquisitions=[acquisition],
      datatype=['real', 'imaginary'],
      normalise=normalise,
      export_concentrations=False,
      verbose=0,
  )
  return apply_2ch_normalization(d_inp[:, 0, :, :], method=post_norm)


def export_ds_with_concentrations(
    ds: dataset.Dataset,
    acquisition: str,
    n_fft_pts: int,
    *,
    normalise: bool,
    norm: str = 'none',
) -> tuple[np.ndarray, np.ndarray]:
  d_inp, d_out = ds.export(
      metabolites=ds.metabolites,
      norm=norm,
      high_ppm=-4.5,
      low_ppm=-1,
      n_fft_pts=n_fft_pts,
      acquisitions=[acquisition],
      datatype=['real', 'imaginary'],
      normalise=normalise,
      export_concentrations=True,
      verbose=0,
  )
  return d_inp[:, 0, :, :].astype(np.float32), d_out.astype(np.float32)


def _sim_reg_cache_paths(
    sim_path: str,
    acquisition: str,
    target_len: int,
    *,
    force_clean: bool,
    normalise: bool,
    norm: str,
) -> tuple[Path, Path, Path]:
  # v2: bumped after preprocessing unification. The previous _reg_cache built
  # edit_on caches via a single-acquisition export, so its denominator was
  # max(|fft[edit_on]|) instead of MRSNet's max(|fft[edit_off]|). Old caches
  # are therefore not bit-identical to MRSNet's pipeline and must be rebuilt.
  base = Path(sim_path) / '_reg_cache_v2'
  clean_tag = 'clean' if force_clean else 'auto'
  norm_tag = 'normon' if normalise else 'normoff'
  stem = f'{acquisition}_{target_len}_{clean_tag}_{norm_tag}_{norm}'
  return (
      base / f'{stem}_input.npy',
      base / f'{stem}_conc.npy',
      base / f'{stem}_meta.json',
  )


def _write_sim_reg_cache_entry(
    inp_path: Path,
    conc_path: Path,
    meta_path: Path,
    spec_arr: np.ndarray,
    conc_arr: np.ndarray,
    *,
    sim_path: str,
    acquisition: str,
    target_len: int,
    force_clean: bool,
    normalise: bool,
    norm: str,
    metabolites: list[str],
) -> None:
  inp_path.parent.mkdir(parents=True, exist_ok=True)
  np.save(inp_path, np.asarray(spec_arr, dtype=np.float32))
  np.save(conc_path, np.asarray(conc_arr, dtype=np.float32))
  meta = {
      'sim_path': str(sim_path),
      'acquisition': str(acquisition),
      'target_len': int(target_len),
      'force_clean': bool(force_clean),
      'normalise': bool(normalise),
      'norm': str(norm),
      'num_samples': int(spec_arr.shape[0]),
      'metabolites': list(metabolites),
  }
  with open(meta_path, 'w') as f:
    json.dump(meta, f, indent=2)


def load_or_build_sim_reg_cache(
    sim_path: str,
    acquisition: str,
    target_len: int,
    *,
    force_clean: bool,
    normalise: bool,
    norm: str = 'none',
) -> tuple[np.ndarray, np.ndarray, dict]:
  inp_path, conc_path, meta_path = _sim_reg_cache_paths(
      sim_path, acquisition, target_len,
      force_clean=force_clean, normalise=normalise, norm=norm,
  )
  if inp_path.exists() and conc_path.exists() and meta_path.exists():
    with open(meta_path, 'r') as f:
      meta = json.load(f)
    return (
        np.load(inp_path, mmap_mode='r'),
        np.load(conc_path, mmap_mode='r'),
        meta,
    )

  ds = dataset.Dataset.load(sim_path, force_clean=force_clean)
  metabolites = list(ds.metabolites)

  if normalise:
    # MRSNet path: single paired export so on/off share denom = max(|edit_off|).
    # Cache both acquisitions atomically so the sibling lookup is a hit.
    on_arr, off_arr, conc_on, conc_off = export_sim_mrsnet_style(
        ds, 'paired', target_len, with_concentrations=True, conc_norm=norm,
    )
    for acq, spec_arr, conc_arr in (
        ('edit_on', on_arr, conc_on),
        ('edit_off', off_arr, conc_off),
    ):
      ip, cp, mp = _sim_reg_cache_paths(
          sim_path, acq, target_len,
          force_clean=force_clean, normalise=True, norm=norm,
      )
      _write_sim_reg_cache_entry(
          ip, cp, mp, spec_arr, conc_arr,
          sim_path=sim_path, acquisition=acq, target_len=target_len,
          force_clean=force_clean, normalise=True, norm=norm,
          metabolites=metabolites,
      )
    del ds
  else:
    # No-normalisation path: on/off are independent; per-acquisition build is fine.
    num_samples = len(ds.spectra)
    num_metabolites = len(metabolites)
    inp_path.parent.mkdir(parents=True, exist_ok=True)
    inp_mm = np.lib.format.open_memmap(
        inp_path, mode='w+', dtype=np.float32,
        shape=(num_samples, 2, int(target_len)),
    )
    conc_mm = np.lib.format.open_memmap(
        conc_path, mode='w+', dtype=np.float32,
        shape=(num_samples, num_metabolites),
    )
    for idx, spec in enumerate(ds.spectra):
      inp_mm[idx] = dataset.Dataset._export_spectra(
          spec, [acquisition], ['real', 'imaginary'],
          -4.5, -1, int(target_len), False,
      )[0].astype(np.float32)
      conc_mm[idx] = dataset.Dataset._export_concentrations(
          ds.concentrations[idx], metabolites, norm,
      ).astype(np.float32)
    meta = {
        'sim_path': str(sim_path),
        'acquisition': str(acquisition),
        'target_len': int(target_len),
        'force_clean': bool(force_clean),
        'normalise': False,
        'norm': str(norm),
        'num_samples': int(num_samples),
        'metabolites': metabolites,
    }
    with open(meta_path, 'w') as f:
      json.dump(meta, f, indent=2)
    del inp_mm, conc_mm, ds

  with open(meta_path, 'r') as f:
    meta_out = json.load(f)
  return (
      np.load(inp_path, mmap_mode='r'),
      np.load(conc_path, mmap_mode='r'),
      meta_out,
  )


def build_sim_reg_arrays(
    sim_path: str,
    mode: str,
    target_len: int,
    *,
    force_clean: bool,
    normalise: bool,
    norm: str = 'none',
) -> tuple[dataset.Dataset, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """SIM-domain spectra + concentrations for REG / Flow / quantizer.

  When `normalise=True` (default REG/Flow main lane), routes through
  `export_sim_mrsnet_style` for MRSNet-equivalent per-sample normalisation
  (on/off share max(|edit_off|), real/imag share complex-magnitude denom).
  When `normalise=False` (REG physics-basis lane, quantizer fit), uses the
  legacy per-acquisition export — no normalisation happens so on/off
  coupling is irrelevant.
  """
  ds = dataset.Dataset.load(sim_path, force_clean=force_clean)
  if normalise:
    on_arr, off_arr, conc_on, conc_off = export_sim_mrsnet_style(
        ds, mode, target_len, with_concentrations=True, conc_norm=norm,
    )
    return ds, on_arr, conc_on, off_arr, conc_off

  on_arr = np.empty((0, 2, target_len), dtype=np.float32)
  off_arr = np.empty((0, 2, target_len), dtype=np.float32)
  conc_on = np.empty((0, len(ds.metabolites)), dtype=np.float32)
  conc_off = np.empty((0, len(ds.metabolites)), dtype=np.float32)
  if mode in ('on', 'paired'):
    on_arr, conc_on = export_ds_with_concentrations(
        ds, 'edit_on', target_len, normalise=False, norm=norm,
    )
  if mode in ('off', 'paired'):
    off_arr, conc_off = export_ds_with_concentrations(
        ds, 'edit_off', target_len, normalise=False, norm=norm,
    )
  return ds, on_arr, conc_on, off_arr, conc_off


def build_benchmark_arrays(
    benchmark_root: str,
    metabolites: List[str],
    mode: str,
    target_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
  """Benchmark (phantom) arrays under MRSNet-equivalent normalisation.

  Always uses `export_sim_mrsnet_style` (single ds.export with both
  acquisitions, normalise=True). Eval-time pipeline matches what MRSNet
  sees at quantification time.
  """
  on_arr = np.empty((0, 2, target_len), dtype=np.float32)
  off_arr = np.empty((0, 2, target_len), dtype=np.float32)
  if not benchmark_root:
    return on_arr, off_arr
  bench_path = Path(benchmark_root)
  seq_path = bench_path / 'benchmark_sequences.json'
  if not bench_path.is_dir() or not seq_path.exists():
    return on_arr, off_arr
  try:
    with open(seq_path, 'r') as f:
      bench_seqs = json.load(f)
  except Exception:
    return on_arr, off_arr
  bench_ds = dataset.Dataset('benchmark')
  for b_id, variants in bench_seqs.items():
    for variant in variants:
      bench_ds.load_dicoms(
          str(bench_path / b_id / variant),
          concentrations=str(bench_path / b_id / 'concentrations.json'),
          metabolites=metabolites,
          verbose=0,
      )
  if len(bench_ds.spectra) == 0:
    return on_arr, off_arr
  on_arr, off_arr, _, _ = export_sim_mrsnet_style(
      bench_ds, mode, target_len, with_concentrations=False,
  )
  return on_arr, off_arr


# Default scanner-matched auxiliary phantom set (2026-05-15 curation).
# 5 phantoms × selected acquisition variant. See `experiments/flow/single/
# 2026-05-15_aux_phantom_curation.md` for the exclusion rationale (E10 quality flag,
# E5a/E5b 1%-concentration-overlap with official E3) and the paradigm justification
# (extras = realism for generative method). These IDs are NOT in benchmark_sequences.json
# and therefore never enter the official 144-sample test set.
DEFAULT_AUX_PHANTOM_SPECS: list[tuple[str, str]] = [
    ('E12a', 'MEGA_Combi_WS_ON'),
    ('E12b', 'MEGA_Combi_WS_ON'),
    ('E13', 'MEGA_Combi_WS_ON'),
    ('E15', 'MEGA_RAW_Combi_WS_ON'),
    ('E16', 'MEGA_Combi_WS_ON'),
]


def build_aux_phantom_arrays(
    benchmark_root: str,
    aux_phantom_specs: list[tuple[str, str]],
    metabolites: List[str],
    mode: str,
    target_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Auxiliary scanner-matched phantom arrays + GT concentrations.

  Mirrors `build_benchmark_arrays` (same DICOM loading + MRSNet-equivalent
  normalisation), but accepts an explicit `(phantom_id, variant)` list
  rather than reading `benchmark_sequences.json`. Returns concentrations
  alongside spectra so flow training can use them as supervised target-
  domain anchor (Option-3 supervised-aux design).

  Args:
      benchmark_root: typically `data/benchmark` — same root where
          `build_benchmark_arrays` reads the official 144.
      aux_phantom_specs: list of `(phantom_id, variant_dirname)` pairs
          (e.g. `[('E12a', 'MEGA_Combi_WS_ON'), ...]`).
          Default set: `DEFAULT_AUX_PHANTOM_SPECS` (5-phantom curation).
      metabolites: ordered metabolite list matching the model output.
      mode: 'on' | 'off' | 'paired'.
      target_len: FFT length (2048).

  Returns:
      (on_arr, off_arr, conc_arr) — each `(N_aux, 2, target_len)` for
      spectra and `(N_aux, M)` for concentrations. Empty arrays when
      no aux phantoms requested or loaded.
  """
  on_arr = np.empty((0, 2, target_len), dtype=np.float32)
  off_arr = np.empty((0, 2, target_len), dtype=np.float32)
  M = len(metabolites)
  conc_arr = np.empty((0, M), dtype=np.float32)
  if not benchmark_root or not aux_phantom_specs:
    return on_arr, off_arr, conc_arr
  bench_path = Path(benchmark_root)
  if not bench_path.is_dir():
    return on_arr, off_arr, conc_arr
  aux_ds = dataset.Dataset('aux_phantom')
  for phantom_id, variant in aux_phantom_specs:
    variant_dir = bench_path / phantom_id / variant
    conc_path = bench_path / phantom_id / 'concentrations.json'
    if not variant_dir.is_dir() or not conc_path.exists():
      print(f"[build_aux_phantom_arrays] skip {phantom_id}/{variant}: missing dir or concentrations.json")
      continue
    aux_ds.load_dicoms(
        str(variant_dir),
        concentrations=str(conc_path),
        metabolites=metabolites,
        verbose=0,
    )
  if len(aux_ds.spectra) == 0:
    return on_arr, off_arr, conc_arr
  on_arr, off_arr, conc_on, conc_off = export_sim_mrsnet_style(
      aux_ds, mode, target_len, with_concentrations=True, conc_norm='none',
  )
  # conc_on and conc_off are identical (same sample → same GT); take whichever is populated.
  conc_arr = conc_off if conc_off.shape[0] > 0 else conc_on
  return on_arr, off_arr, conc_arr


def _parse_fid_csv_kv(path: str):
  fs = omega = center_ppm = None
  fid_real = fid_imag = None
  with open(path, newline="") as f:
    rows = [row for row in csv.reader(f) if row]
  keys = {rows[i][0].strip(): i for i in range(len(rows)) if len(rows[i]) >= 2}

  def _try_float(key: str):
    if key in keys:
      try:
        return float(rows[keys[key]][1])
      except Exception:
        return None
    return None

  fs = _try_float('Sampling_frequency')
  omega = _try_float('Transmitter_frequency')
  center_ppm = _try_float('Center_ppm')

  if 'FID_real' in keys and 'FID_imag' in keys:
    try:
      fid_real = np.array([float(x) for x in rows[keys['FID_real']][1:] if x != ''], dtype=np.float64)
      fid_imag = np.array([float(x) for x in rows[keys['FID_imag']][1:] if x != ''], dtype=np.float64)
    except Exception:
      fid_real = fid_imag = None

  if fid_real is None or fid_imag is None:
    header = [c.strip().lower() for c in rows[0]]
    if ('real' in header and 'imag' in header) or ('fid_real' in header and 'fid_imag' in header):
      try:
        data = np.array(rows[1:], dtype=np.float64)
        fid_real = data[:, 0]
        fid_imag = data[:, 1]
      except Exception:
        nums = []
        for r in rows[1:]:
          try:
            nums.append([float(r[0]), float(r[1])])
          except Exception:
            continue
        if nums:
          data = np.array(nums, dtype=np.float64)
          fid_real = data[:, 0]
          fid_imag = data[:, 1]

  if fid_real is None or fid_imag is None:
    raise RuntimeError(f'cannot parse FID_real/FID_imag from {path}')
  if fid_real.shape[0] != fid_imag.shape[0]:
    m = min(fid_real.shape[0], fid_imag.shape[0])
    fid_real, fid_imag = fid_real[:m], fid_imag[:m]
  fid = fid_real + 1j * fid_imag
  return fid, fs, omega, center_ppm


def preprocess_csv_to_2ch(csv_path: str, npts: int, remove_water_peak: bool = False,
                          water_ppm: float = 4.7, window_ppm: float = 0.6,
                          high_ppm: float = -4.5, low_ppm: float = -1.0) -> Optional[np.ndarray]:
  fid, fs, tx, cppm = _parse_fid_csv_kv(csv_path)
  if fs is None or tx is None or tx <= 0:
    raise RuntimeError(f'missing fs/Transmitter_frequency in {csv_path}')
  if cppm is None:
    cppm = 4.7
  spec, ppm = compute_fft_ppm(fid, fs, tx, cppm)
  # Donor CSVs (the Osprey export and export_biggaba_lcmodel.py) store FIDs in the Osprey file convention.
  # Read through this transform their spectrum is the complex conjugate of the MRSNet simulations and the
  # phantom benchmark: peaks at the right ppm, dispersion mirrored. Conjugating the spectrum (not the FID,
  # which would mirror the frequency axis) restores the simulation convention; donor_convention.py checks
  # the NAA dispersion sign of every donor against the simulation bank and the phantom inputs.
  spec = np.conj(spec)
  if remove_water_peak:
    spec = suppress_water_bridge(spec, ppm, center=water_ppm, width=window_ppm)
  spec_rs, grid = resample_complex_window(spec, ppm, high_ppm, low_ppm, npts)
  if spec_rs is None:
    print(f"[BigGABA] warn {os.path.basename(csv_path)}: input ppm range [{np.min(ppm):.3f},{np.max(ppm):.3f}] does not cover [{high_ppm},{low_ppm}]; skipping")
    return None
  return np.stack([np.real(spec_rs), np.imag(spec_rs)], axis=0).astype(np.float32)


def _fid_csv_to_2ch(path: str, target_len: int, center_ppm_fallback: float = 4.7,
                    remove_water_peak: bool = False, water_ppm: float = 4.7, window_ppm: float = 0.6) -> Optional[np.ndarray]:
  return preprocess_csv_to_2ch(path, target_len, remove_water_peak=remove_water_peak,
                               water_ppm=water_ppm, window_ppm=window_ppm,
                               high_ppm=-4.5, low_ppm=-1.0)


def build_biggaba(biggaba_root: str, mode: str, target_len: int,
                  remove_water_peak: bool = False, water_ppm: float = 4.7, window_ppm: float = 0.6,
                  post_norm: str = 'max', off_sources: str = 'mp+press') -> Tuple[np.ndarray, np.ndarray]:
  # off_sources: which acquisitions form the OFF pool in mode='off'.
  #   'mp+press' (default, historical behaviour): 420 MEGA-PRESS OFF + 216 PRESS EDIT_OFF
  #   'mp'       : MEGA-PRESS OFF only      'press': PRESS EDIT_OFF only
  # ON / paired modes never included PRESS and are unaffected.
  if off_sources not in ('mp+press', 'mp', 'press'):
    raise ValueError(f"unknown off_sources {off_sources!r}")
  if not biggaba_root:
    return (np.empty((0, 2, target_len), dtype=np.float32),
            np.empty((0, 2, target_len), dtype=np.float32))
  import glob as _glob
  mega_root = Path(biggaba_root) / 'megapress_csv'
  press_root = Path(biggaba_root) / 'press_csv'
  on_list: List[np.ndarray] = []
  off_list: List[np.ndarray] = []
  if mega_root.is_dir():
    def _try_append(paths, dest_list):
      for p in paths:
        try:
          arr = _fid_csv_to_2ch(p, target_len, remove_water_peak=remove_water_peak,
                                 water_ppm=water_ppm, window_ppm=window_ppm)
          if arr is not None:
            dest_list.append(arr)
        except Exception as e:
          print(f"[BigGABA] skip {p}: {e}")
    if mode == 'paired':
      on_paths = sorted(_glob.glob(str(mega_root / '**' / 'MP_EDIT_ON.csv'), recursive=True))
      for on_p in on_paths:
        d = os.path.dirname(on_p)
        off_p = os.path.join(d, 'MP_EDIT_OFF.csv')
        if os.path.exists(off_p):
          try:
            on_arr = _fid_csv_to_2ch(on_p, target_len, remove_water_peak=remove_water_peak,
                                     water_ppm=water_ppm, window_ppm=window_ppm)
            off_arr = _fid_csv_to_2ch(off_p, target_len, remove_water_peak=remove_water_peak,
                                      water_ppm=water_ppm, window_ppm=window_ppm)
            if on_arr is not None and off_arr is not None:
              on_list.append(on_arr)
              off_list.append(off_arr)
          except Exception as e:
            print(f"[BigGABA] skip pair {d}: {e}")
    else:
      if mode in ('on',):
        on_paths = sorted(_glob.glob(str(mega_root / '**' / 'MP_EDIT_ON.csv'), recursive=True))
        _try_append(on_paths, on_list)
      if mode in ('off',) and off_sources in ('mp+press', 'mp'):
        off_paths = sorted(_glob.glob(str(mega_root / '**' / 'MP_EDIT_OFF.csv'), recursive=True))
        _try_append(off_paths, off_list)
  if mode == 'off' and press_root.is_dir() and off_sources in ('mp+press', 'press'):
    off_paths = sorted(_glob.glob(str(press_root / '**' / 'EDIT_OFF.csv'), recursive=True))
    for p in off_paths:
      try:
        arr = _fid_csv_to_2ch(p, target_len, remove_water_peak=remove_water_peak,
                               water_ppm=water_ppm, window_ppm=window_ppm)
        if arr is not None:
          off_list.append(arr)
      except Exception as e:
        print(f"[PRESS] skip {p}: {e}")
  on = apply_2ch_normalization(np.stack(on_list, axis=0), method=post_norm) if len(on_list) > 0 else np.empty((0, 2, target_len), dtype=np.float32)
  off = apply_2ch_normalization(np.stack(off_list, axis=0), method=post_norm) if len(off_list) > 0 else np.empty((0, 2, target_len), dtype=np.float32)
  return on, off


@dataclass
class RouteData:
  """Single container for everything any route loads from disk for training.

  Fields are populated based on the `want_*` flags passed to
  `load_route_data`; unset optional fields stay `None`. Empty arrays
  (shape (0, 2, L) or (0, M)) are used for "loaded but absent in this mode"
  (e.g. `sim_on` when `mode='off'`); callers should not need to check
  for None on the always-present fields.
  """

  ds: dataset.Dataset
  metabolites: List[str]
  mode: str
  target_len: int
  # SIM main lane — MRSNet-equivalent normalisation (see export_sim_mrsnet_style).
  sim_on: np.ndarray
  sim_off: np.ndarray
  conc_on: np.ndarray
  conc_off: np.ndarray
  # REG physics-basis lane — unnormalised; LLS over basis @ conc requires raw amplitude.
  sim_on_basis: Optional[np.ndarray] = None
  sim_off_basis: Optional[np.ndarray] = None
  # REG paired joint-Q auxiliary: ON spectra aligned with the OFF main lane.
  sim_on_paired: Optional[np.ndarray] = None
  # REG off_diff quantifier input: difference acquisition, single-acq normalise=True.
  diff: Optional[np.ndarray] = None
  # Real-B reference (CycleGAN, REG). Flow training does NOT load benchmark — eval-only.
  bench_on: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
  bench_off: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
  # BigGABA real-B. Loaded by all three routes via the CSV path (post_norm='max').
  biggaba_on: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
  biggaba_off: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
  # Auxiliary scanner-matched phantoms (Flow Option-3 supervised aux anchor).
  # Loaded via build_aux_phantom_arrays (DICOM path, MRSNet-equivalent normalisation).
  # Concentrations are GROUND TRUTH (from concentrations.json), NOT teacher pseudo-labels.
  aux_phantom_on: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
  aux_phantom_off: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
  aux_phantom_conc: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
  aux_phantom_specs: list[tuple[str, str]] = field(default_factory=list)


def load_route_data(
    *,
    sim_path: str,
    mode: str,
    target_len: int,
    force_clean: bool,
    benchmark_root: str = '',
    biggaba_root: str = '',
    biggaba_remove_water_peak: bool = False,
    biggaba_water_ppm: float = 4.7,
    biggaba_water_window_ppm: float = 0.6,
    biggaba_off_sources: str = 'mp+press',
    want_basis: bool = False,
    want_benchmark: bool = True,
    want_difference: bool = False,
    want_paired_sim_on: bool = False,
    want_aux_phantom: bool = False,
    aux_phantom_root: str = '',
    aux_phantom_specs: Optional[list[tuple[str, str]]] = None,
    conc_norm: str = 'none',
) -> RouteData:
  """Unified per-route data loader.

  All three generation routes (CycleGAN, REG, Flow) load training data
  through this single entry point. Route-specific choices are encoded as
  `want_*` flags; the underlying SIM/benchmark/BigGABA reads are identical:

    - SIM main lane           → MRSNet-equivalent normalise=True
    - SIM basis lane (REG)    → normalise=False  (physics LLS needs raw amplitude)
    - difference (REG opt-in) → single-acq normalise=True
    - paired sim_on (REG)     → MRSNet-equivalent normalise=True, mode='on'
    - benchmark               → MRSNet-equivalent normalise=True
    - BigGABA                 → CSV path, real/imag-independent max norm

  Args:
    sim_path: simulation dataset directory.
    mode: 'on' | 'off' | 'paired' — selects which SIM acquisitions to keep.
    target_len: FFT length (2048 or 4096).
    force_clean: load clean SIM joblib instead of noisy.
    benchmark_root, biggaba_root: real-B sources (empty string → skip).
    want_basis: load unnormalised basis lane for REG physics module.
    want_benchmark: load benchmark for training. Flow MUST pass False
      (benchmark is eval-only; loading it for training would leak).
    want_difference: load 'difference' acquisition for REG --reg_quantifier_input=off_diff.
    want_paired_sim_on: load aligned ON spectra for REG --reg_paired_joint_q.
      In 'off' mode this triggers a separate mode='on' load; in 'paired' mode
      the main-lane sim_on is reused.
    conc_norm: passed through to ds.export(norm=…); REG/Flow use 'none' (raw).
  """
  # SIM main lane: always loaded. Drives ds + metabolites used everywhere downstream.
  ds, sim_on, conc_on, sim_off, conc_off = build_sim_reg_arrays(
      sim_path, mode, target_len,
      force_clean=force_clean, normalise=True, norm=conc_norm,
  )
  metabolites = list(ds.metabolites)
  L = int(target_len)
  M = len(metabolites)
  empty_spec = np.empty((0, 2, L), dtype=np.float32)

  sim_on_basis: Optional[np.ndarray] = None
  sim_off_basis: Optional[np.ndarray] = None
  if want_basis:
    # REG physics path: try the clean joblib first (basis fit ideally sees clean
    # spectra). Some datasets ship only noisy; fall back to the requested cleanliness.
    try:
      _, sim_on_basis, _, sim_off_basis, _ = build_sim_reg_arrays(
          sim_path, mode, target_len,
          force_clean=True, normalise=False, norm=conc_norm,
      )
    except Exception:
      _, sim_on_basis, _, sim_off_basis, _ = build_sim_reg_arrays(
          sim_path, mode, target_len,
          force_clean=force_clean, normalise=False, norm=conc_norm,
      )

  diff: Optional[np.ndarray] = None
  if want_difference:
    if mode == 'on':
      raise RuntimeError(
          "load_route_data: want_difference requires --mode off or paired "
          "(difference acquisition is undefined on the ON lane alone)"
      )
    diff_arr, _ = export_ds_with_concentrations(
        ds, 'difference', target_len, normalise=True, norm=conc_norm,
    )
    diff = diff_arr

  sim_on_paired: Optional[np.ndarray] = None
  if want_paired_sim_on:
    if mode == 'on':
      raise RuntimeError(
          "load_route_data: want_paired_sim_on requires --mode off or paired "
          "(generator stays single-lane)"
      )
    if mode == 'off':
      _, sim_on_paired, _, _, _ = build_sim_reg_arrays(
          sim_path, 'on', target_len,
          force_clean=force_clean, normalise=True, norm=conc_norm,
      )
    else:  # paired
      sim_on_paired = sim_on

  bench_on = np.empty((0, 2, L), dtype=np.float32)
  bench_off = np.empty((0, 2, L), dtype=np.float32)
  if want_benchmark and benchmark_root:
    bench_on, bench_off = build_benchmark_arrays(
        benchmark_root, metabolites, mode, target_len,
    )

  biggaba_on = np.empty((0, 2, L), dtype=np.float32)
  biggaba_off = np.empty((0, 2, L), dtype=np.float32)
  if biggaba_root:
    biggaba_on, biggaba_off = build_biggaba(
        biggaba_root, mode, target_len,
        remove_water_peak=biggaba_remove_water_peak,
        water_ppm=biggaba_water_ppm,
        window_ppm=biggaba_water_window_ppm,
        off_sources=biggaba_off_sources,
    )

  aux_phantom_on = np.empty((0, 2, L), dtype=np.float32)
  aux_phantom_off = np.empty((0, 2, L), dtype=np.float32)
  aux_phantom_conc = np.empty((0, M), dtype=np.float32)
  resolved_aux_specs: list[tuple[str, str]] = []
  if want_aux_phantom:
    specs = aux_phantom_specs if aux_phantom_specs is not None else list(DEFAULT_AUX_PHANTOM_SPECS)
    aux_root = aux_phantom_root or benchmark_root  # default to same root as benchmark
    if not aux_root:
      raise RuntimeError(
          "load_route_data: want_aux_phantom=True requires aux_phantom_root or benchmark_root"
      )
    aux_phantom_on, aux_phantom_off, aux_phantom_conc = build_aux_phantom_arrays(
        aux_root, specs, metabolites, mode, target_len,
    )
    resolved_aux_specs = list(specs)

  return RouteData(
      ds=ds,
      metabolites=metabolites,
      mode=mode,
      target_len=L,
      sim_on=sim_on, sim_off=sim_off,
      conc_on=conc_on, conc_off=conc_off,
      sim_on_basis=sim_on_basis, sim_off_basis=sim_off_basis,
      sim_on_paired=sim_on_paired,
      diff=diff,
      bench_on=bench_on, bench_off=bench_off,
      biggaba_on=biggaba_on, biggaba_off=biggaba_off,
      aux_phantom_on=aux_phantom_on, aux_phantom_off=aux_phantom_off,
      aux_phantom_conc=aux_phantom_conc, aux_phantom_specs=resolved_aux_specs,
  )


def tile_to_target_np(x_arr: np.ndarray, target_len: int) -> np.ndarray:
  n = x_arr.shape[0]
  rep = (target_len // max(1, n)) + 1
  out = np.tile(x_arr, (rep, 1, 1))[:target_len]
  return out


def save_lane_weights_unified(model, dest_dir: str, prefix: str) -> None:
  os.makedirs(dest_dir, exist_ok=True)
  torch.save(model.G_sim_to_exp.state_dict(), Path(dest_dir) / f"{prefix}_EXP_G.pth")
  torch.save(model.G_exp_to_sim.state_dict(), Path(dest_dir) / f"{prefix}_SIM_G.pth")
  torch.save(model.D_exp.state_dict(), Path(dest_dir) / f"{prefix}_EXP_D.pth")
  torch.save(model.D_sim.state_dict(), Path(dest_dir) / f"{prefix}_SIM_D.pth")


__all__ = [
    'normalize_data', 'apply_2ch_normalization',
    'compute_fft_ppm', 'suppress_water_bridge', 'resample_complex_window',
    'export_sim_mrsnet_style',
    'export_ds_to_2ch', 'export_ds_with_concentrations',
    'load_or_build_sim_reg_cache',
    'build_sim_reg_arrays', 'build_benchmark_arrays',
    'build_aux_phantom_arrays', 'DEFAULT_AUX_PHANTOM_SPECS',
    'RouteData', 'load_route_data',
    '_parse_fid_csv_kv', 'preprocess_csv_to_2ch', '_fid_csv_to_2ch', 'build_biggaba',
    'tile_to_target_np', 'save_lane_weights_unified',
]
