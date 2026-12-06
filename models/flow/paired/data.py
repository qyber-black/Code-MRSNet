# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Paired off/on data helpers for experimental flow training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrsnet.generative_data import load_route_data
from models.flow.config import DataConfig
from models.flow.data import build_style_view, split_arrays


@dataclass
class PairedDataConfig:
  """Configuration for paired off/on experiments."""

  sim_path: str
  biggaba_root: str
  target_spec_len: int = 2048
  sim_data: str = "clean"
  val_ratio: float = 0.1
  val_seed: int = 42

  @classmethod
  def from_single_lane(cls, cfg: DataConfig) -> "PairedDataConfig":
    return cls(
        sim_path=cfg.sim_path,
        biggaba_root=cfg.biggaba_root,
        target_spec_len=cfg.target_spec_len,
        sim_data=cfg.sim_data,
        val_ratio=cfg.val_ratio,
        val_seed=cfg.val_seed,
    )


@dataclass
class PairedSimData:
  """Paired SIM tensors."""

  edit_on: np.ndarray
  edit_off: np.ndarray
  concentrations: np.ndarray
  metabolites: list[str]

  @property
  def difference(self) -> np.ndarray:
    return self.edit_on - self.edit_off

  def stacked_lanes(self) -> np.ndarray:
    return np.stack([self.edit_off, self.edit_on], axis=1).astype(np.float32)

  def split(self, val_ratio: float, seed: int) -> tuple["PairedSimData", "PairedSimData | None"]:
    pair = self.stacked_lanes()
    split = split_arrays(pair, self.concentrations, val_ratio, seed)
    train = PairedSimData(
        edit_on=split.train_x[:, 1],
        edit_off=split.train_x[:, 0],
        concentrations=split.train_y,
        metabolites=list(self.metabolites),
    )
    if split.val_x is None or split.val_y is None:
      return train, None
    val = PairedSimData(
        edit_on=split.val_x[:, 1],
        edit_off=split.val_x[:, 0],
        concentrations=split.val_y,
        metabolites=list(self.metabolites),
    )
    return train, val


@dataclass
class PairedBigGABA:
  """Paired real spectra from BigGABA."""

  edit_on: np.ndarray
  edit_off: np.ndarray

  @property
  def difference(self) -> np.ndarray:
    return self.edit_on - self.edit_off

  def stacked_lanes(self) -> np.ndarray:
    return np.stack([self.edit_off, self.edit_on], axis=1).astype(np.float32)

  def style_view(self) -> np.ndarray:
    off_view = build_style_view(self.edit_off)
    on_view = build_style_view(self.edit_on)
    diff_view = build_style_view(self.difference)
    return np.concatenate([off_view, on_view, diff_view], axis=1).astype(np.float32)


def load_paired_sim_data(
    cfg: PairedDataConfig,
    *,
    normalise: bool = True,
    force_clean: bool | None = None,
) -> PairedSimData:
  """Load paired SIM spectra with aligned concentrations.

  Thin wrapper over `load_route_data(mode='paired')`. `normalise` is kept
  in the signature for backward compatibility but the unified pipeline
  always uses MRSNet-equivalent normalisation; passing `normalise=False`
  is rejected (the basis lane has its own loader path).
  """

  if not normalise:
    raise RuntimeError(
        "load_paired_sim_data(normalise=False) is no longer supported. "
        "Use load_route_data(want_basis=True) for the unnormalised REG basis lane."
    )
  use_clean = cfg.sim_data == "clean" if force_clean is None else bool(force_clean)
  route = load_route_data(
      sim_path=cfg.sim_path,
      mode="paired",
      target_len=cfg.target_spec_len,
      force_clean=use_clean,
      biggaba_root="",            # SIM only here
      want_basis=False,
      want_benchmark=False,
      want_difference=False,
      want_paired_sim_on=False,
  )
  sim_on, sim_off = route.sim_on, route.sim_off
  conc_on, conc_off = route.conc_on, route.conc_off
  if sim_on.shape[0] != sim_off.shape[0]:
    raise RuntimeError(f"Paired SIM length mismatch: on={sim_on.shape[0]} off={sim_off.shape[0]}")
  if conc_on.shape != conc_off.shape:
    raise RuntimeError(f"Paired concentration shape mismatch: on={conc_on.shape} off={conc_off.shape}")
  if not np.allclose(conc_on, conc_off, atol=1e-6):
    raise RuntimeError("Paired SIM concentrations diverged between edit_on and edit_off")
  return PairedSimData(
      edit_on=np.asarray(sim_on, dtype=np.float32),
      edit_off=np.asarray(sim_off, dtype=np.float32),
      concentrations=np.asarray(conc_on, dtype=np.float32),
      metabolites=list(route.metabolites),
  )


def load_paired_biggaba_data(cfg: PairedDataConfig) -> PairedBigGABA:
  """Load true paired BigGABA edit_on/edit_off examples (wrapper over `load_route_data`)."""

  route = load_route_data(
      sim_path=cfg.sim_path,
      mode="paired",
      target_len=cfg.target_spec_len,
      force_clean=(cfg.sim_data == "clean"),
      biggaba_root=cfg.biggaba_root,
      want_basis=False,
      want_benchmark=False,
      want_difference=False,
      want_paired_sim_on=False,
  )
  bg_on, bg_off = route.biggaba_on, route.biggaba_off
  if bg_on.shape[0] != bg_off.shape[0]:
    raise RuntimeError(f"Paired BigGABA length mismatch: on={bg_on.shape[0]} off={bg_off.shape[0]}")
  return PairedBigGABA(
      edit_on=np.asarray(bg_on, dtype=np.float32),
      edit_off=np.asarray(bg_off, dtype=np.float32),
  )


def build_paired_style_view(edit_off: np.ndarray, edit_on: np.ndarray) -> np.ndarray:
  """Build a nuisance-heavy style view from off, on, and their difference."""

  off_view = build_style_view(np.asarray(edit_off, dtype=np.float32))
  on_view = build_style_view(np.asarray(edit_on, dtype=np.float32))
  diff_view = build_style_view(np.asarray(edit_on, dtype=np.float32) - np.asarray(edit_off, dtype=np.float32))
  return np.concatenate([off_view, on_view, diff_view], axis=1).astype(np.float32)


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


def apply_paired_synthetic_residual(
    content_off: np.ndarray,
    content_on: np.ndarray,
    rng: np.random.Generator,
    *,
    shared_noise_scale: float = 0.02,
    lane_noise_scale: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
  """Apply mostly shared nuisance transforms to an off/on pair."""

  sigma = rng.uniform(0.5, 4.0)
  phase0 = rng.uniform(-0.25, 0.25)
  phase1 = rng.uniform(-0.12, 0.12)
  shift = rng.uniform(-4.0, 4.0)
  gain = np.float32(1.0 + rng.uniform(-0.12, 0.12))
  baseline = _random_baseline(content_off.shape[-1], 17, 0.04, rng)
  shared_real = _colored_noise(content_off.shape[-1], shared_noise_scale, rng)
  shared_imag = _colored_noise(content_off.shape[-1], shared_noise_scale, rng)

  def _transform(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32).copy()
    y = np.stack([_smooth_channel(y[0], sigma), _smooth_channel(y[1], sigma)], axis=0)
    y = _apply_complex_phase(y, phase0=phase0, phase1=phase1)
    y = _apply_shift(y, shift=shift)
    y = y * gain
    y[0] += baseline
    y[1] += 0.15 * baseline
    y[0] += shared_real
    y[1] += shared_imag
    y += rng.normal(loc=0.0, scale=lane_noise_scale, size=y.shape).astype(np.float32)
    return y.astype(np.float32)

  aug_off = _transform(content_off)
  aug_on = _transform(content_on)
  pair = np.stack([aug_off, aug_on], axis=0).astype(np.float32)
  residual = pair - np.stack([content_off, content_on], axis=0).astype(np.float32)
  return pair, residual


def batch_paired_synthetic_residuals(
    content_off: np.ndarray,
    content_on: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Generate shared-nuisance synthetic residuals for a batch of paired content."""

  if content_off.shape != content_on.shape:
    raise ValueError(f"Paired content shape mismatch: off={content_off.shape} on={content_on.shape}")
  rng = np.random.default_rng(seed)
  augmented = np.empty((content_off.shape[0], 2, *content_off.shape[1:]), dtype=np.float32)
  residuals = np.empty_like(augmented)
  for idx in range(content_off.shape[0]):
    augmented[idx], residuals[idx] = apply_paired_synthetic_residual(content_off[idx], content_on[idx], rng)
  return augmented, residuals
