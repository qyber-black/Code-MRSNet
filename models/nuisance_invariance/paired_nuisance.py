# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Label-preserving paired nuisance interventions for MEGA-PRESS spectra.

The input convention is ``[sample, acquisition, datatype, frequency]`` with
``datatype=(imaginary, real)``.  All spectral-coordinate transformations are
shared between edit-OFF and edit-ON for a given counterfactual view.  Additive
noise is drawn independently by acquisition and channel.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NuisancePrior:
  """Uniform prior over label-preserving acquisition and processing nuisance."""

  phase0_limit: float = 0.25
  phase1_limit: float = 0.20
  shift_limit: float = 4.0
  gain_limit: float = 0.20
  line_broadening_sigma_min: float = 0.3
  line_broadening_sigma_max: float = 8.0
  baseline_knots: int = 17
  baseline_scale_min: float = 0.005
  baseline_scale_max: float = 0.06
  colored_noise_scale_min: float = 0.005
  colored_noise_scale_max: float = 0.04
  white_noise_scale_min: float = 0.005
  white_noise_scale_max: float = 0.03

  def validate(self) -> None:
    """Reject invalid ranges before a view bank is generated."""

    nonnegative = {
      "phase0_limit": self.phase0_limit,
      "phase1_limit": self.phase1_limit,
      "shift_limit": self.shift_limit,
      "gain_limit": self.gain_limit,
      "line_broadening_sigma_min": self.line_broadening_sigma_min,
      "line_broadening_sigma_max": self.line_broadening_sigma_max,
      "baseline_scale_min": self.baseline_scale_min,
      "baseline_scale_max": self.baseline_scale_max,
      "colored_noise_scale_min": self.colored_noise_scale_min,
      "colored_noise_scale_max": self.colored_noise_scale_max,
      "white_noise_scale_min": self.white_noise_scale_min,
      "white_noise_scale_max": self.white_noise_scale_max,
    }
    bad = [name for name, value in nonnegative.items() if value < 0]
    if bad:
      raise ValueError(f"Nuisance ranges must be non-negative: {', '.join(bad)}")
    range_pairs = (
      ("line broadening", self.line_broadening_sigma_min, self.line_broadening_sigma_max),
      ("baseline scale", self.baseline_scale_min, self.baseline_scale_max),
      ("colored-noise scale", self.colored_noise_scale_min, self.colored_noise_scale_max),
      ("white-noise scale", self.white_noise_scale_min, self.white_noise_scale_max),
    )
    for name, lower, upper in range_pairs:
      if lower > upper:
        raise ValueError(f"Invalid {name} range: {lower} > {upper}")
    if self.baseline_knots < 4:
      raise ValueError("baseline_knots must be at least 4")
    if self.gain_limit >= 1:
      raise ValueError("gain_limit must be smaller than 1 to keep gain positive")

  def to_dict(self) -> dict[str, Any]:
    """Return a JSON-serializable representation."""

    return asdict(self)


@dataclass(frozen=True)
class NuisanceDraw:
  """One realized shared nuisance state."""

  phase0: float
  phase1: float
  shift: float
  gain: float
  line_broadening_sigma: float
  baseline_scale: float
  colored_noise_scale: float
  white_noise_scale: float


def sample_nuisance(prior: NuisancePrior, rng: np.random.Generator) -> NuisanceDraw:
  """Draw one nuisance state from ``prior``."""

  prior.validate()
  return NuisanceDraw(
    phase0=float(rng.uniform(-prior.phase0_limit, prior.phase0_limit)),
    phase1=float(rng.uniform(-prior.phase1_limit, prior.phase1_limit)),
    shift=float(rng.uniform(-prior.shift_limit, prior.shift_limit)),
    gain=float(1.0 + rng.uniform(-prior.gain_limit, prior.gain_limit)),
    line_broadening_sigma=float(
      rng.uniform(prior.line_broadening_sigma_min, prior.line_broadening_sigma_max)
    ),
    baseline_scale=float(rng.uniform(prior.baseline_scale_min, prior.baseline_scale_max)),
    colored_noise_scale=float(
      rng.uniform(prior.colored_noise_scale_min, prior.colored_noise_scale_max)
    ),
    white_noise_scale=float(rng.uniform(prior.white_noise_scale_min, prior.white_noise_scale_max)),
  )


def _smooth(channel: np.ndarray, sigma: float) -> np.ndarray:
  if sigma <= 0:
    return np.asarray(channel, dtype=np.float32).copy()
  radius = max(1, int(round(3.0 * sigma)))
  grid = np.arange(-radius, radius + 1, dtype=np.float32)
  kernel = np.exp(-(grid**2) / (2.0 * sigma**2))
  kernel /= np.sum(kernel)
  padded = np.pad(channel, (radius, radius), mode="reflect")
  return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _shift(channel: np.ndarray, shift: float) -> np.ndarray:
  grid = np.arange(channel.shape[-1], dtype=np.float32)
  return np.interp(
    grid,
    np.clip(grid - float(shift), 0.0, float(channel.shape[-1] - 1)),
    channel,
  ).astype(np.float32)


def _baseline(length: int, knots: int, scale: float, rng: np.random.Generator) -> np.ndarray:
  knot_x = np.linspace(0.0, 1.0, knots, dtype=np.float32)
  knot_y = rng.normal(0.0, scale, size=knots).astype(np.float32)
  dense_x = np.linspace(0.0, 1.0, length, dtype=np.float32)
  return np.interp(dense_x, knot_x, knot_y).astype(np.float32)


def _colored_noise(length: int, scale: float, rng: np.random.Generator) -> np.ndarray:
  if scale <= 0:
    return np.zeros(length, dtype=np.float32)
  freq = np.fft.rfftfreq(length, d=1.0)
  power = 1.0 / np.maximum(freq, 1.0 / float(length))
  coeff = (rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size)) * power
  noise = np.fft.irfft(coeff, n=length).astype(np.float32)
  noise /= max(float(np.std(noise)), 1e-6)
  return noise * np.float32(scale)


def normalize_by_off_max(spectra: np.ndarray, *, off_index: int = 0) -> np.ndarray:
  """Normalize a paired real/imag tensor by the edit-OFF complex maximum."""

  spectra = np.asarray(spectra, dtype=np.float32)
  if spectra.ndim != 3 or spectra.shape[1] != 2:
    raise ValueError(f"Expected [acquisition, datatype, frequency] with two datatypes, got {spectra.shape}")
  magnitude = np.sqrt(np.sum(np.square(spectra[off_index]), axis=0))
  denom = float(np.max(magnitude))
  if denom <= 0 or not np.isfinite(denom):
    raise ValueError(f"Invalid edit-OFF normalization denominator: {denom}")
  return (spectra / np.float32(denom)).astype(np.float32)


def apply_paired_nuisance(
  spectra: np.ndarray,
  draw: NuisanceDraw,
  rng: np.random.Generator,
  *,
  imaginary_index: int = 0,
  real_index: int = 1,
  off_index: int = 0,
  baseline_knots: int = 17,
  renormalize: bool = True,
) -> np.ndarray:
  """Apply one shared nuisance draw to all acquisitions in a sample."""

  x = np.asarray(spectra, dtype=np.float32)
  if x.ndim != 3 or x.shape[1] != 2:
    raise ValueError(f"Expected [acquisition, datatype, frequency], got {x.shape}")
  if imaginary_index == real_index or {imaginary_index, real_index} != {0, 1}:
    raise ValueError("imaginary_index and real_index must be the two distinct datatype indices")

  output = np.empty_like(x, dtype=np.float32)
  position = np.linspace(-1.0, 1.0, x.shape[-1], dtype=np.float32)
  theta = np.float32(draw.phase0) + np.float32(draw.phase1) * position
  cos_theta = np.cos(theta)
  sin_theta = np.sin(theta)
  shared_baseline = _baseline(x.shape[-1], baseline_knots, draw.baseline_scale, rng)

  for acquisition in range(x.shape[0]):
    real = _smooth(x[acquisition, real_index], draw.line_broadening_sigma)
    imag = _smooth(x[acquisition, imaginary_index], draw.line_broadening_sigma)
    phased_real = real * cos_theta - imag * sin_theta
    phased_imag = imag * cos_theta + real * sin_theta
    phased_real = _shift(phased_real, draw.shift) * np.float32(draw.gain)
    phased_imag = _shift(phased_imag, draw.shift) * np.float32(draw.gain)

    phased_real += shared_baseline
    phased_imag += np.float32(0.15) * shared_baseline
    phased_real += _colored_noise(x.shape[-1], draw.colored_noise_scale, rng)
    phased_imag += _colored_noise(x.shape[-1], draw.colored_noise_scale, rng)
    if draw.white_noise_scale > 0:
      phased_real += rng.normal(0.0, draw.white_noise_scale, size=x.shape[-1]).astype(np.float32)
      phased_imag += rng.normal(0.0, draw.white_noise_scale, size=x.shape[-1]).astype(np.float32)

    output[acquisition, real_index] = phased_real
    output[acquisition, imaginary_index] = phased_imag

  if renormalize:
    output = normalize_by_off_max(output, off_index=off_index)
  return output.astype(np.float32)


def generate_view_bank(
  clean_spectra: np.ndarray,
  *,
  views: int,
  seed: int,
  prior: NuisancePrior | None = None,
) -> np.ndarray:
  """Generate fixed counterfactual views with shape ``[N, K, A, D, F]``."""

  clean = np.asarray(clean_spectra, dtype=np.float32)
  if clean.ndim != 4 or clean.shape[2] != 2:
    raise ValueError(f"Expected clean spectra [N, A, D, F] with D=2, got {clean.shape}")
  if views < 2:
    raise ValueError("Counterfactual training requires at least two nuisance views")
  prior = prior or NuisancePrior()
  prior.validate()
  rng = np.random.default_rng(seed)
  bank = np.empty((clean.shape[0], views, *clean.shape[1:]), dtype=np.float32)
  for sample_idx in range(clean.shape[0]):
    for view_idx in range(views):
      draw = sample_nuisance(prior, rng)
      bank[sample_idx, view_idx] = apply_paired_nuisance(
        clean[sample_idx],
        draw,
        rng,
        baseline_knots=prior.baseline_knots,
      )
  return bank
