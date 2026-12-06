#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
clean_fft_plot.py

Plot FFT of CSV FID files for the unified `gan_main.py --entry plot` path.

- Reads CSV format similar to WriteSpec2asc-v2 exported by save_megapress_fid.py
- Does NOT apply phase correction, B0 correction, filtering, or windowing
- Optional water-peak suppression, ppm-window resampling, and per-sample normalisation
- Direct FFT: fftshift(fft(fid))
- X axis: ppm if Transmitter_frequency and Center_ppm are provided, else Hz

Typical usage
  python gan_main.py --entry plot --plot_files /path/to/EDIT_OFF.csv --plot_mode real
  python gan_main.py --entry plot --plot_folders /path/to/sample_dir --plot_individual --plot_save_dir ./plots
"""

import csv as _csv
import os
from typing import List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import sys as _sys, pathlib as _pathlib  # repo-root on path (file moved to models/cyclegan/)
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
from mrsnet.generative_data import suppress_water_bridge, resample_complex_window


def _read_csv_fid(path: str) -> Tuple[np.ndarray, Optional[float], Optional[float], Optional[float]]:
  """Read a CSV FID file.

  Returns
    fid : complex64 array of shape (N,)
    fs  : sampling frequency in Hz (or None if unavailable)
    center_ppm : positive center ppm (or None if unavailable)
  """
  fid_real = None
  fid_imag = None
  fid_combined = None
  fs = None
  center_ppm = None
  tx = None  # Transmitter frequency (Hz), used later only to decide ppm

  with open(path, "r", encoding="utf-8") as f:
    reader = _csv.reader(f)
    for row in reader:
      if not row:
        continue
      key = row[0].strip()
      if key == "Sampling_frequency" and len(row) > 1 and row[1] != "":
        try:
          fs = float(row[1])
        except Exception:
          fs = None
      elif key == "Center_ppm" and len(row) > 1 and row[1] != "":
        try:
          center_ppm = float(row[1])
        except Exception:
          center_ppm = None
      elif key == "Transmitter_frequency" and len(row) > 1 and row[1] != "":
        try:
          tx = float(row[1])
        except Exception:
          tx = None
      elif key == "FID_real":
        try:
          fid_real = np.array([float(x) for x in row[1:]], dtype=np.float64)
        except Exception:
          fid_real = None
      elif key == "FID_imag":
        try:
          fid_imag = np.array([float(x) for x in row[1:]], dtype=np.float64)
        except Exception:
          fid_imag = None
      elif key == "FID":
        # v1 format fallback (single row with complex values is not expected; keep for compatibility)
        try:
          fid_combined = np.array([complex(x) for x in row[1:]], dtype=np.complex128)
        except Exception:
          fid_combined = None

  if fid_combined is not None:
    fid = fid_combined
  else:
    if fid_real is None or fid_imag is None:
      raise RuntimeError(f"{path}: missing FID_real/FID_imag")
    fid = fid_real + 1j * fid_imag

  # Return fs and center_ppm for axis; if tx is missing, ppm axis will fallback to Hz
  # We intentionally do not use tx here to compute ppm; the caller will decide based on availability
  return fid.astype(np.complex128), fs, center_ppm if (center_ppm is not None) else None, tx


def _fft_and_axis(fid: np.ndarray, fs: Optional[float], center_ppm: Optional[float], tx_hz: Optional[float]):
  """Compute fftshifted FFT and corresponding x-axis.

  If fs (Hz), center_ppm (>0), and tx_hz (Hz) exist, return ppm axis; else Hz axis.
  """
  spec = np.fft.fftshift(np.fft.fft(fid))
  n = fid.shape[-1]
  if fs is not None:
    freq_hz = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
  else:
    # fallback: index axis in arbitrary units
    freq_hz = np.arange(n) - n // 2

  use_ppm = (center_ppm is not None) and (tx_hz is not None) and (tx_hz > 0)
  if use_ppm:
    omega_mhz = tx_hz / 1e6
    x = -center_ppm - (freq_hz / omega_mhz)
    x_label = "ppm"
    # Conventional display: ppm decreasing left-to-right
    xlim = (np.max(x), np.min(x))
  else:
    x = freq_hz
    x_label = "Hz"
    xlim = (np.min(x), np.max(x))
  return spec, x, x_label, xlim


def _apply_mode(y: np.ndarray, mode: str) -> np.ndarray:
  if mode == "magnitude":
    return np.abs(y)
  if mode == "real":
    return np.real(y)
  if mode == "imaginary":
    return np.imag(y)
  if mode == "phase":
    return np.angle(y)
  raise ValueError("unknown mode")


def _make_output_name(path: str) -> str:
  parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
  stem = os.path.splitext(os.path.basename(path))[0]
  if parent:
    return f"{parent}_{stem}.png"
  return f"{stem}.png"


def _plot_one(x: np.ndarray, y: np.ndarray, mode: str, x_label: Optional[str], xlim, title: Optional[str],
              save_path: Optional[str]) -> None:
  plt.figure(figsize=(10, 5), dpi=120)
  plt.plot(x, y, lw=1.0)
  if title:
    plt.title(title)
  if x_label:
    plt.xlabel(x_label)
  plt.ylabel(mode.capitalize())
  if xlim is not None:
    plt.xlim(-4.5, -1)
  plt.grid(True, alpha=0.3)
  if save_path:
    os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved: {save_path}")
    plt.close()
  else:
    plt.show()


def plot_fft(files: List[str], folders: List[str], mode: str, resample_len: int,
             save: Optional[str], save_dir: Optional[str], individual: bool, title: Optional[str],
             normalize: bool, remove_water_peak: bool,
             water_ppm: float = 4.7, window_ppm: float = 0.6) -> int:
  files = list(files)
  files.extend(_collect_files(folders))
  files = [f for f in files if os.path.isfile(f)]
  if not files:
    print("No CSV files found to plot.")
    return 1
  if individual and save:
    print("[WARN] --plot_save is ignored when --plot_individual is set; use --plot_save_dir instead.")
  if individual and save_dir:
    os.makedirs(save_dir, exist_ok=True)
  if individual:
    saved = 0
    shown = 0
    for fp in files:
      try:
        fid, fs, center_ppm, tx_hz = _read_csv_fid(fp)
        spec, x, x_label, xl = _fft_and_axis(fid, fs, center_ppm, tx_hz)
        if remove_water_peak and x_label == 'ppm':
          spec = suppress_water_bridge(spec, x, center=water_ppm, width=window_ppm)
        if resample_len and resample_len > 0:
          if x.shape[0] != spec.shape[0]:
            raise RuntimeError("axis/spec length mismatch")
          if x_label != 'ppm':
            raise RuntimeError('ppm resample requires ppm axis (missing Transmitter_frequency/Center_ppm)')
          spec_rs, x_rs = resample_complex_window(spec, x, high_ppm=-4.5, low_ppm=-1, npts=int(resample_len))
          if spec_rs is None:
            raise RuntimeError('Input ppm coverage does not include [-4.5,-1]')
          spec, x = spec_rs, x_rs
          x_label = 'ppm'
          xl = (np.max(x), np.min(x))
        if normalize:
          denom = float(np.max(np.abs(spec))) if np.isfinite(np.max(np.abs(spec))) else 0.0
          if denom <= 0:
            denom = 1e-8
          spec = spec / denom
        y = _apply_mode(spec, mode)
      except Exception as e:
        print(f"[WARN] skip {fp}: {e}")
        continue
      save_path = None
      if save_dir:
        save_path = os.path.join(save_dir, _make_output_name(fp))
      plot_title = title if title else os.path.splitext(os.path.basename(fp))[0]
      _plot_one(x, y, mode, x_label, xl, plot_title, save_path)
      if save_path:
        saved += 1
      else:
        shown += 1
    print(f"Processed {saved + shown} file(s).")
    return 0
  plt.figure(figsize=(10, 5), dpi=120)
  legend = []
  x_axis_label = None
  xlim = None
  for fp in files:
    try:
      fid, fs, center_ppm, tx_hz = _read_csv_fid(fp)
      spec, x, x_label, xl = _fft_and_axis(fid, fs, center_ppm, tx_hz)
      if remove_water_peak and x_label == 'ppm':
        spec = suppress_water_bridge(spec, x, center=water_ppm, width=window_ppm)
      if resample_len and resample_len > 0:
        if x.shape[0] != spec.shape[0]:
          raise RuntimeError("axis/spec length mismatch")
        if x_label != 'ppm':
          raise RuntimeError('ppm resample requires ppm axis (missing Transmitter_frequency/Center_ppm)')
        spec_rs, x_rs = resample_complex_window(spec, x, high_ppm=-4.5, low_ppm=-1, npts=int(resample_len))
        if spec_rs is None:
          raise RuntimeError('Input ppm coverage does not include [-4.5,-1]')
        spec, x = spec_rs, x_rs
        x_label = 'ppm'
        xl = (np.max(x), np.min(x))
      if normalize:
        denom = float(np.max(np.abs(spec))) if np.isfinite(np.max(np.abs(spec))) else 0.0
        if denom <= 0:
          denom = 1e-8
        spec = spec / denom
      y = _apply_mode(spec, mode)
    except Exception as e:
      print(f"[WARN] skip {fp}: {e}")
      continue
    plt.plot(x, y, lw=1.0)
    legend.append(os.path.basename(fp))
    x_axis_label = x_label
    xlim = xl
  if legend:
    plt.legend(legend, fontsize=8)
  if title:
    plt.title(title)
  if x_axis_label:
    plt.xlabel(x_axis_label)
  plt.ylabel(mode.capitalize())
  if xlim is not None:
    plt.xlim(-4.5, -1)
  # plt.ylim(-0.1, 0.4)
  plt.grid(True, alpha=0.3)
  if save:
    os.makedirs(os.path.dirname(os.path.abspath(save) or "."), exist_ok=True)
    plt.savefig(save, bbox_inches="tight")
    print(f"Saved: {save}")
  else:
    plt.show()
  return 0


def _collect_files(folders: List[str]) -> List[str]:
  out: List[str] = []
  for d in folders:
    if os.path.isfile(d) and d.lower().endswith('.csv'):
      out.append(os.path.abspath(d))
    elif os.path.isdir(d):
      for root, _, files in os.walk(d):
        for fn in files:
          if fn.lower().endswith('.csv'):
            out.append(os.path.abspath(os.path.join(root, fn)))
  out.sort()
  return out


__all__ = ['plot_fft']
