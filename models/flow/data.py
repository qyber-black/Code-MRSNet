# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Data loading, masking, and synthetic residual generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from mrsnet.generative_data import load_route_data
from models.flow.config import DataConfig, SyntheticResidualConfig

DEFAULT_ROI_WINDOWS: dict[str, tuple[float, float]] = {
    "gaba_cr_3ppm": (-3.2, -2.8),
    "glx_3p75ppm": (-3.9, -3.6),
    "naa_2ppm": (-2.2, -1.8),
    "glu_gln_2p25ppm": (-2.4, -2.1),
    # Narrow Cr 3.03 ppm singlet window — overlaps with `gaba_cr_3ppm` but allows a metabolite-aware
    # boost specifically for Cr without raising the GABA shoulder. Used by `roi_weight_mask` when a
    # per-window boost dict targets `cr_3p03ppm` separately.
    "cr_3p03ppm": (-3.08, -2.98),
}


@dataclass
class SplitArrays:
  """Simple train/validation split container."""

  train_x: np.ndarray
  val_x: np.ndarray | None
  train_y: np.ndarray | None = None
  val_y: np.ndarray | None = None


def ppm_axis(length: int, high_ppm: float = -4.5, low_ppm: float = -1.0) -> np.ndarray:
  """Return the ppm axis used throughout the repo."""

  return np.linspace(float(high_ppm), float(low_ppm), int(length), dtype=np.float32)


def _split_indices(size: int, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
  if val_ratio <= 0.0 or size < 2:
    return np.arange(size), None
  val_count = int(round(size * val_ratio))
  val_count = max(1, min(val_count, size - 1))
  rng = np.random.default_rng(seed)
  idx = rng.permutation(size)
  return idx[val_count:], idx[:val_count]


def split_arrays(x: np.ndarray, y: np.ndarray | None, val_ratio: float, seed: int) -> SplitArrays:
  """Split paired arrays with a shared random permutation."""

  train_idx, val_idx = _split_indices(int(x.shape[0]), val_ratio, seed)
  if val_idx is None:
    return SplitArrays(train_x=x[train_idx], val_x=None, train_y=None if y is None else y[train_idx], val_y=None)
  return SplitArrays(
      train_x=x[train_idx],
      val_x=x[val_idx],
      train_y=None if y is None else y[train_idx],
      val_y=None if y is None else y[val_idx],
  )


def load_sim_data(
    cfg: DataConfig,
    *,
    normalise: bool = True,
    force_clean: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
  """Load SIM spectra and concentrations for the chosen mode.

  Thin wrapper over `load_route_data` for legacy flow callers
  (eval/export/qpm/autoencoder scripts). `normalise=False` is no longer
  a supported route into the generator; it remains as a parameter for
  callers (e.g. QPM basis fit) that explicitly want unnormalised
  spectra — those callers should use `load_route_data(want_basis=True)`
  or call `build_sim_reg_arrays` directly instead.
  """

  if not normalise:
    # Preserve legacy escape hatch via build_sim_reg_arrays for unnormalised path.
    from mrsnet.generative_data import build_sim_reg_arrays
    use_clean = cfg.sim_data == "clean" if force_clean is None else bool(force_clean)
    ds, sim_on, conc_on, sim_off, conc_off = build_sim_reg_arrays(
        cfg.sim_path,
        cfg.mode,
        cfg.target_spec_len,
        force_clean=use_clean,
        normalise=False,
        norm="none",
    )
    if cfg.mode == "on":
      return sim_on, conc_on, list(ds.metabolites)
    if cfg.mode == "off":
      return sim_off, conc_off, list(ds.metabolites)
    raise RuntimeError("flow framework currently supports --mode on/off only")

  use_clean = cfg.sim_data == "clean" if force_clean is None else bool(force_clean)
  route = load_route_data(
      sim_path=cfg.sim_path,
      mode=cfg.mode,
      target_len=cfg.target_spec_len,
      force_clean=use_clean,
      biggaba_root="",            # SIM only here
      want_basis=False,
      want_benchmark=False,
      want_difference=False,
      want_paired_sim_on=False,
  )
  if cfg.mode == "on":
    return route.sim_on, route.conc_on, route.metabolites
  if cfg.mode == "off":
    return route.sim_off, route.conc_off, route.metabolites
  raise RuntimeError("flow framework currently supports --mode on/off only")


def load_biggaba_data(cfg: DataConfig) -> np.ndarray:
  """Load unpaired BigGABA real-domain spectra (thin wrapper over `load_route_data`)."""

  route = load_route_data(
      sim_path=cfg.sim_path,
      mode=cfg.mode,
      target_len=cfg.target_spec_len,
      force_clean=(cfg.sim_data == "clean"),
      biggaba_root=cfg.biggaba_root,
      want_basis=False,
      want_benchmark=False,
      want_difference=False,
      want_paired_sim_on=False,
  )
  if cfg.mode == "on":
    return route.biggaba_on
  if cfg.mode == "off":
    return route.biggaba_off
  raise RuntimeError("flow framework currently supports --mode on/off only")


def roi_mask(
    length: int,
    windows: dict[str, tuple[float, float]] | None = None,
    *,
    invert: bool = False,
) -> np.ndarray:
  """Build a binary mask over metabolite-rich ppm regions."""

  ppm = ppm_axis(length)
  active = np.zeros(length, dtype=np.float32)
  for lo, hi in (windows or DEFAULT_ROI_WINDOWS).values():
    left = min(float(lo), float(hi))
    right = max(float(lo), float(hi))
    active[(ppm >= left) & (ppm <= right)] = 1.0
  return 1.0 - active if invert else active


def mask_peak_regions(x: np.ndarray, windows: dict[str, tuple[float, float]] | None = None) -> np.ndarray:
  """Zero the metabolite-rich regions and keep nuisance-heavy parts."""

  mask = roi_mask(int(x.shape[-1]), windows=windows, invert=True)
  return np.asarray(x, dtype=np.float32) * mask.reshape(1, -1)


def build_style_view(x: np.ndarray, residual_like: np.ndarray | None = None) -> np.ndarray:
  """Construct a style input that avoids giving the encoder full peak access."""

  source = residual_like if residual_like is not None else x
  return mask_peak_regions(np.asarray(source, dtype=np.float32))


def _gaussian_kernel1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
  sigma = max(float(sigma), 1e-3)
  radius = max(1, int(round(truncate * sigma)))
  xs = np.arange(-radius, radius + 1, dtype=np.float32)
  kernel = np.exp(-(xs**2) / (2.0 * sigma**2))
  kernel /= np.sum(kernel)
  return kernel.astype(np.float32)


def _smooth_channel(channel: np.ndarray, sigma: float) -> np.ndarray:
  kernel = _gaussian_kernel1d(sigma)
  pad = len(kernel) // 2
  padded = np.pad(channel, (pad, pad), mode="reflect")
  return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _phase_ramp(length: int, phase0: float, phase1: float) -> np.ndarray:
  pos = np.linspace(-1.0, 1.0, int(length), dtype=np.float32)
  return phase0 + (phase1 * pos)


def _apply_complex_phase(x: np.ndarray, phase0: float, phase1: float) -> np.ndarray:
  theta = _phase_ramp(x.shape[-1], phase0, phase1)
  c = np.cos(theta)
  s = np.sin(theta)
  real = x[0] * c - x[1] * s
  imag = x[0] * s + x[1] * c
  return np.stack([real, imag], axis=0).astype(np.float32)


def _apply_shift(x: np.ndarray, shift: float) -> np.ndarray:
  grid = np.arange(x.shape[-1], dtype=np.float32)
  shifted = np.empty_like(x, dtype=np.float32)
  for idx in range(x.shape[0]):
    shifted[idx] = np.interp(
        grid,
        np.clip(grid - float(shift), 0.0, float(x.shape[-1] - 1)),
        x[idx],
    ).astype(np.float32)
  return shifted


def _random_baseline(length: int, knots: int, scale: float, rng: np.random.Generator) -> np.ndarray:
  knots = max(4, int(knots))
  xs = np.linspace(0.0, 1.0, knots, dtype=np.float32)
  ys = rng.normal(loc=0.0, scale=float(scale), size=knots).astype(np.float32)
  dense = np.linspace(0.0, 1.0, int(length), dtype=np.float32)
  return np.interp(dense, xs, ys).astype(np.float32)


def _colored_noise(length: int, scale: float, rng: np.random.Generator) -> np.ndarray:
  freq = np.fft.rfftfreq(int(length), d=1.0)
  power = 1.0 / np.maximum(freq, 1.0 / float(length))
  real = rng.normal(size=power.shape[0])
  imag = rng.normal(size=power.shape[0])
  coeff = (real + 1j * imag) * power
  noise = np.fft.irfft(coeff, n=int(length)).astype(np.float32)
  noise /= max(np.std(noise), 1e-6)
  return noise * float(scale)


def apply_synthetic_residual(
    content: np.ndarray,
    cfg: SyntheticResidualConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
  """Apply controlled nuisance transforms to build a synthetic residual pair."""

  x = np.asarray(content, dtype=np.float32).copy()
  sigma = rng.uniform(cfg.line_broadening_sigma_min, cfg.line_broadening_sigma_max)
  x = np.stack([_smooth_channel(x[0], sigma), _smooth_channel(x[1], sigma)], axis=0)
  x = _apply_complex_phase(
      x,
      phase0=rng.uniform(-cfg.phase0_limit, cfg.phase0_limit),
      phase1=rng.uniform(-cfg.phase1_limit, cfg.phase1_limit),
  )
  x = _apply_shift(x, shift=rng.uniform(-cfg.shift_limit, cfg.shift_limit))
  x = x * np.float32(1.0 + rng.uniform(-cfg.gain_limit, cfg.gain_limit))
  baseline = _random_baseline(x.shape[-1], cfg.baseline_knots, cfg.baseline_scale, rng)
  x[0] += baseline
  x[1] += 0.15 * baseline
  x[0] += _colored_noise(x.shape[-1], cfg.colored_noise_scale, rng)
  x[1] += _colored_noise(x.shape[-1], cfg.colored_noise_scale, rng)
  x += rng.normal(loc=0.0, scale=cfg.white_noise_scale, size=x.shape).astype(np.float32)
  residual = x - np.asarray(content, dtype=np.float32)
  return x.astype(np.float32), residual.astype(np.float32)


def batch_synthetic_residuals(
    contents: np.ndarray,
    cfg: SyntheticResidualConfig,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Vectorized helper to generate synthetic residuals for a batch."""

  rng = np.random.default_rng(seed)
  augmented = np.empty_like(contents, dtype=np.float32)
  residuals = np.empty_like(contents, dtype=np.float32)
  for idx in range(contents.shape[0]):
    augmented[idx], residuals[idx] = apply_synthetic_residual(contents[idx], cfg, rng)
  return augmented, residuals


def to_torch(x: np.ndarray, device: torch.device) -> torch.Tensor:
  """Move a numpy batch to the target device."""

  return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)


def chunk_iterable(size: int, batch_size: int, *, seed: int) -> Iterable[np.ndarray]:
  """Yield shuffled index batches."""

  rng = np.random.default_rng(seed)
  indices = rng.permutation(size)
  for start in range(0, size, batch_size):
    yield indices[start:start + batch_size]
