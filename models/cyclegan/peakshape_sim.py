# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CycleGAN-local component-wise stochastic peak-shape renderer.

This module is deliberately independent of the shared MRSNet simulator while
the ROI peak-shape hypothesis is still upstream-only.  It renders each
metabolite in the time domain before concentration mixing, uses one shared
sample-level width latent plus small component deviations, and applies the
same nuisance parameters to MEGA-PRESS ON/OFF acquisitions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def physical_acquisition_envelope(
    time_s: np.ndarray,
    *,
    lorentz_hz: float = 0.0,
    gaussian_hz: float = 0.0,
    phase_rad: float = 0.0,
    shift_hz: float = 0.0,
    eddy_amplitude_rad: float = 0.0,
    eddy_tau_s: float = 0.05,
) -> np.ndarray:
  """Shared ON/OFF damping and phase, including one transient field term.

  ``gaussian_hz`` is Gaussian FWHM.  The transient phase starts at zero
  and approaches ``eddy_amplitude_rad``; its derivative is an exponentially
  decaying frequency offset.  This is a diagnostic model, not evidence that
  an observed distortion was caused by eddy currents.
  """

  t = np.asarray(time_s, dtype=np.float64)
  values = (
      lorentz_hz, gaussian_hz, phase_rad, shift_hz,
      eddy_amplitude_rad, eddy_tau_s,
  )
  if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(t < 0):
    raise ValueError("time_s must be a finite non-negative vector")
  if not np.isfinite(values).all():
    raise ValueError("acquisition parameters must be finite")
  if lorentz_hz < 0 or gaussian_hz < 0 or eddy_tau_s <= 0:
    raise ValueError("damping must be non-negative and eddy_tau_s positive")
  decay = -np.pi * lorentz_hz * t - 2.0 * np.square(
      np.pi * gaussian_hz * FWHM_TO_SIGMA * t
  )
  phase = phase_rad + 2.0 * np.pi * shift_hz * t + eddy_amplitude_rad * (
      -np.expm1(-t / eddy_tau_s)
  )
  return np.exp(decay + 1j * phase)


@dataclass(frozen=True)
class BasisTimeDomain:
  """Time-domain metabolite basis for aligned MEGA-PRESS acquisitions."""

  metabolites: tuple[str, ...]
  acquisitions: dict[str, np.ndarray]
  sample_rate: float
  omega: float
  center_ppm: float
  b0_shift_ppm: float
  base_lorentz_fwhm_hz: float


def sample_peakshape_parameters(
    global_sigma_bins: np.ndarray,
    component_scales: np.ndarray,
    *,
    seed: int,
    bin_hz: float,
    base_lorentz_fwhm_hz: float = 2.0,
    component_log_sd: float = 0.08,
    gaussian_share_range: tuple[float, float] = (0.55, 0.75),
    tail_weight_range: tuple[float, float] = (0.10, 0.25),
    tail_ratio_range: tuple[float, float] = (1.6, 2.0),
    double_voigt: bool = False,
) -> dict[str, np.ndarray]:
  """Sample hierarchical peak shapes without changing concentrations.

  ``global_sigma_bins`` is the donor-derived shared width latent used by the
  existing ROI physics probes.  The same value drives every metabolite in a
  sample; fixed component scales and a small log-normal deviation provide
  metabolite-specific widths.  The conversion to target FWHM is made on the
  exported frequency grid, but rendering itself happens on the full FID.
  """

  global_sigma_bins = np.asarray(global_sigma_bins, dtype=np.float64)
  component_scales = np.asarray(component_scales, dtype=np.float64)
  if global_sigma_bins.ndim != 1 or len(global_sigma_bins) == 0:
    raise ValueError("global_sigma_bins must be a non-empty vector")
  if component_scales.ndim != 1 or len(component_scales) == 0:
    raise ValueError("component_scales must be a non-empty vector")
  if np.any(global_sigma_bins <= 0) or np.any(component_scales <= 0):
    raise ValueError("width latents and component scales must be positive")
  if bin_hz <= 0 or base_lorentz_fwhm_hz <= 0:
    raise ValueError("bin_hz and base linewidth must be positive")
  if component_log_sd < 0:
    raise ValueError("component_log_sd must be non-negative")

  rng = np.random.default_rng(seed)
  n_samples = len(global_sigma_bins)
  n_metabolites = len(component_scales)
  component_jitter = np.exp(
      rng.normal(0.0, component_log_sd, size=(n_samples, n_metabolites))
  )
  target_fwhm_hz = (
      2.0
      * np.sqrt(2.0 * np.log(2.0))
      * global_sigma_bins[:, None]
      * float(bin_hz)
      * component_scales[None, :]
      * component_jitter
  )
  target_fwhm_hz = np.maximum(target_fwhm_hz, base_lorentz_fwhm_hz)

  lo_share, hi_share = gaussian_share_range
  if not 0.0 <= lo_share <= hi_share <= 1.0:
    raise ValueError("gaussian_share_range must lie inside [0, 1]")
  shared_gaussian = rng.uniform(lo_share, hi_share, size=(n_samples, 1))
  gaussian_share = np.broadcast_to(
      shared_gaussian, (n_samples, n_metabolites)
  ).copy()

  if double_voigt:
    lo_weight, hi_weight = tail_weight_range
    lo_ratio, hi_ratio = tail_ratio_range
    if not 0.0 <= lo_weight <= hi_weight < 1.0:
      raise ValueError("tail_weight_range must lie inside [0, 1)")
    if not 1.0 <= lo_ratio <= hi_ratio:
      raise ValueError("tail_ratio_range must be >= 1")
    shared_weight = rng.uniform(lo_weight, hi_weight, size=(n_samples, 1))
    shared_ratio = rng.uniform(lo_ratio, hi_ratio, size=(n_samples, 1))
    tail_weight = np.broadcast_to(
        shared_weight, (n_samples, n_metabolites)
    ).copy()
    tail_ratio = np.broadcast_to(
        shared_ratio, (n_samples, n_metabolites)
    ).copy()
  else:
    tail_weight = np.zeros((n_samples, n_metabolites), dtype=np.float64)
    tail_ratio = np.ones((n_samples, n_metabolites), dtype=np.float64)

  return {
      "target_fwhm_hz": target_fwhm_hz,
      "gaussian_share": gaussian_share,
      "tail_weight": tail_weight,
      "tail_ratio": tail_ratio,
      "component_jitter": component_jitter,
      "global_sigma_bins": global_sigma_bins.copy(),
      "global_phase_deg": np.zeros(n_samples, dtype=np.float64),
      "global_shift_hz": np.zeros(n_samples, dtype=np.float64),
  }


def identity_peakshape_parameters(
    n_samples: int,
    n_metabolites: int,
    base_lorentz_fwhm_hz: float = 2.0,
) -> dict[str, np.ndarray]:
  """Parameters that reproduce the input FID exactly."""

  if n_samples <= 0 or n_metabolites <= 0:
    raise ValueError("identity parameter dimensions must be positive")
  shape = (n_samples, n_metabolites)
  return {
      "target_fwhm_hz": np.full(shape, base_lorentz_fwhm_hz, dtype=np.float64),
      "gaussian_share": np.full(shape, 0.65, dtype=np.float64),
      "tail_weight": np.zeros(shape, dtype=np.float64),
      "tail_ratio": np.ones(shape, dtype=np.float64),
      "component_jitter": np.ones(shape, dtype=np.float64),
      "global_sigma_bins": np.zeros(n_samples, dtype=np.float64),
      "global_phase_deg": np.zeros(n_samples, dtype=np.float64),
      "global_shift_hz": np.zeros(n_samples, dtype=np.float64),
  }


def _voigt_extra_components(
    target_fwhm_hz: np.ndarray,
    gaussian_share: np.ndarray,
    base_lorentz_fwhm_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
  """Solve extra Lorentz/Gauss widths for an approximate target Voigt FWHM."""

  target = np.maximum(np.asarray(target_fwhm_hz, dtype=np.float64), base_lorentz_fwhm_hz)
  share = np.clip(np.asarray(gaussian_share, dtype=np.float64), 0.0, 1.0)
  lo = np.zeros_like(target)
  hi = np.maximum(target * 4.0, 1.0)
  for _ in range(60):
    scale = 0.5 * (lo + hi)
    lorentz = base_lorentz_fwhm_hz + scale * (1.0 - share)
    gauss = scale * share
    approx = 0.5346 * lorentz + np.sqrt(
        0.2166 * np.square(lorentz) + np.square(gauss)
    )
    lo = np.where(approx < target, scale, lo)
    hi = np.where(approx >= target, scale, hi)
  scale = 0.5 * (lo + hi)
  return scale * (1.0 - share), scale * share


def peakshape_decay(
    time_s: np.ndarray,
    target_fwhm_hz: float,
    gaussian_share: float,
    *,
    base_lorentz_fwhm_hz: float = 2.0,
    tail_weight: float = 0.0,
    tail_ratio: float = 1.0,
) -> np.ndarray:
  """Area-preserving single/double-Voigt time-domain decay envelope."""

  time_s = np.asarray(time_s, dtype=np.float64)
  if time_s.ndim != 1 or len(time_s) == 0 or np.any(time_s < 0):
    raise ValueError("time_s must be a non-empty non-negative vector")
  if target_fwhm_hz < base_lorentz_fwhm_hz:
    raise ValueError("target linewidth cannot be below the cached basis linewidth")
  if not 0.0 <= gaussian_share <= 1.0:
    raise ValueError("gaussian_share must lie inside [0, 1]")
  if not 0.0 <= tail_weight < 1.0 or tail_ratio < 1.0:
    raise ValueError("invalid double-Voigt tail parameters")

  def one(target: float) -> np.ndarray:
    extra_l, gauss_fwhm = _voigt_extra_components(
        np.asarray(target), np.asarray(gaussian_share), base_lorentz_fwhm_hz
    )
    gaussian_sigma_hz = float(gauss_fwhm) * FWHM_TO_SIGMA
    return np.exp(
        -np.pi * float(extra_l) * time_s
        -2.0 * np.square(np.pi * gaussian_sigma_hz * time_s)
    )

  primary = one(float(target_fwhm_hz))
  if tail_weight == 0.0:
    return primary
  broad = one(float(target_fwhm_hz) * float(tail_ratio))
  return (1.0 - float(tail_weight)) * primary + float(tail_weight) * broad


def _validate_render_inputs(
    concentrations: np.ndarray,
    basis: BasisTimeDomain,
    parameters: dict[str, np.ndarray],
) -> None:
  concentrations = np.asarray(concentrations)
  if concentrations.ndim != 2:
    raise ValueError("concentrations must have shape (N, M)")
  n_samples, n_metabolites = concentrations.shape
  if n_metabolites != len(basis.metabolites):
    raise ValueError("concentration and basis metabolite counts differ")
  expected = (n_samples, n_metabolites)
  for key in ("target_fwhm_hz", "gaussian_share", "tail_weight", "tail_ratio"):
    if np.asarray(parameters[key]).shape != expected:
      raise ValueError(f"{key} must have shape {expected}")
  for key in ("global_phase_deg", "global_shift_hz"):
    if np.asarray(parameters[key]).shape != (n_samples,):
      raise ValueError(f"{key} must have shape {(n_samples,)}")
  for key in ("eddy_amplitude_rad", "eddy_tau_s", "extra_lorentz_hz", "extra_gaussian_hz"):
    if key in parameters and np.asarray(parameters[key]).shape != (n_samples,):
      raise ValueError(f"{key} must have shape {(n_samples,)}")
  lengths = {value.shape for value in basis.acquisitions.values()}
  if len(lengths) != 1 or next(iter(lengths))[0] != n_metabolites:
    raise ValueError("all acquisition bases must have shape (M, T)")


def _rescale_adc(
    adc: np.ndarray,
    basis: BasisTimeDomain,
    n_freqs: int,
    high_ppm: float,
    low_ppm: float,
) -> np.ndarray:
  """Use the repository Spectrum implementation for exact export resampling."""

  from mrsnet.spectrum import Spectrum

  spec = Spectrum(
      id="peakshape",
      pulse_sequence="megapress",
      acquisition="rendered",
      omega=basis.omega,
      source="fid-a-2d",
      metabolites=list(basis.metabolites),
      linewidth=None,
  )
  spec.set_t(
      adc,
      basis.sample_rate,
      center_ppm=basis.center_ppm,
      b0_shift_ppm=basis.b0_shift_ppm,
  )
  out, _ = spec.rescale_fft(high_ppm=high_ppm, low_ppm=low_ppm, npts=n_freqs)
  return out


def render_megapress_batch(
    concentrations: np.ndarray,
    basis: BasisTimeDomain,
    parameters: dict[str, np.ndarray],
    *,
    n_freqs: int = 2048,
    high_ppm: float = -4.5,
    low_ppm: float = -1.0,
    normalise: bool = True,
) -> dict[str, np.ndarray]:
  """Render aligned ON/OFF spectra with one shared nuisance row per sample."""

  concentrations = np.asarray(concentrations, dtype=np.float64)
  _validate_render_inputs(concentrations, basis, parameters)
  required = {"edit_off", "edit_on"}
  if not required.issubset(basis.acquisitions):
    raise ValueError("MEGA-PRESS rendering requires edit_off and edit_on bases")

  n_samples, n_metabolites = concentrations.shape
  time_s = np.arange(
      basis.acquisitions["edit_off"].shape[1], dtype=np.float64
  ) / float(basis.sample_rate)
  rendered = {
      acquisition: np.empty((n_samples, 2, n_freqs), dtype=np.float32)
      for acquisition in sorted(required)
  }
  for sample_idx in range(n_samples):
    phase = np.deg2rad(float(parameters["global_phase_deg"][sample_idx]))
    shift_hz = float(parameters["global_shift_hz"][sample_idx])
    # Preserve the original computation when no physical extension is given.
    if any(key in parameters for key in (
        "eddy_amplitude_rad", "eddy_tau_s", "extra_lorentz_hz", "extra_gaussian_hz"
    )):
      def optional_value(key: str, default: float) -> float:
        return float(parameters[key][sample_idx]) if key in parameters else default

      acquisition_phase = physical_acquisition_envelope(
          time_s,
          lorentz_hz=optional_value("extra_lorentz_hz", 0.0),
          gaussian_hz=optional_value("extra_gaussian_hz", 0.0),
          phase_rad=phase,
          shift_hz=shift_hz,
          eddy_amplitude_rad=optional_value("eddy_amplitude_rad", 0.0),
          eddy_tau_s=optional_value("eddy_tau_s", 0.05),
      )
    else:
      acquisition_phase = np.exp(1j * (phase + 2.0 * np.pi * shift_hz * time_s))
    decays = []
    for metabolite_idx in range(n_metabolites):
      decays.append(
          peakshape_decay(
              time_s,
              float(parameters["target_fwhm_hz"][sample_idx, metabolite_idx]),
              float(parameters["gaussian_share"][sample_idx, metabolite_idx]),
              base_lorentz_fwhm_hz=basis.base_lorentz_fwhm_hz,
              tail_weight=float(parameters["tail_weight"][sample_idx, metabolite_idx]),
              tail_ratio=float(parameters["tail_ratio"][sample_idx, metabolite_idx]),
          )
      )
    decay_matrix = np.asarray(decays)
    for acquisition in required:
      adc = np.sum(
          concentrations[sample_idx, :, None]
          * basis.acquisitions[acquisition]
          * decay_matrix,
          axis=0,
      )
      fft = _rescale_adc(
          adc * acquisition_phase, basis, n_freqs, high_ppm, low_ppm
      )
      rendered[acquisition][sample_idx, 0] = np.real(fft)
      rendered[acquisition][sample_idx, 1] = np.imag(fft)

  if normalise:
    off_magnitude = np.sqrt(
        np.square(rendered["edit_off"][:, 0])
        + np.square(rendered["edit_off"][:, 1])
    )
    denom = off_magnitude.max(axis=1)
    denom = denom[:, None, None] + 1e-12
    rendered = {
        acquisition: (value / denom).astype(np.float32)
        for acquisition, value in rendered.items()
    }
  rendered["difference"] = (
      rendered["edit_on"] - rendered["edit_off"]
  ).astype(np.float32)
  return rendered


def load_fida_basis_time_domain(
    metabolites: list[str] | tuple[str, ...],
    *,
    linewidth: float = 2.0,
    sample_rate: int = 2000,
    samples: int = 4096,
    omega: float = 123.23,
) -> BasisTimeDomain:
  """Load the repository FID-A basis without duplicating simulator logic."""

  from pathlib import Path

  import mrsnet.basis as basis_module
  from mrsnet.cfg import Cfg

  root = Path(__file__).resolve().parents[2]
  if Cfg.val["path_basis"] is None:
    Cfg.init(str(root / "mrsnet.py"))
  obj = basis_module.Basis(
      metabolites=list(metabolites),
      source="fid-a-2d",
      manufacturer="siemens",
      omega=omega,
      linewidth=linewidth,
      pulse_sequence="megapress",
      sample_rate=sample_rate,
      samples=samples,
  ).setup(Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])

  acquisitions: dict[str, np.ndarray] = {}
  template = obj.spectra[list(metabolites)[0]]["edit_off"]
  for acquisition in ("edit_off", "edit_on"):
    rows = []
    for metabolite in metabolites:
      spec = obj.spectra[metabolite][acquisition]
      # Spectrum.rescale_fft operates on the stored, unscaled FFT.  Use
      # its exact inverse here rather than get_t(), which multiplies by
      # Spectrum.scale and would break the identity-render invariant.
      adc = np.fft.ifft(np.fft.ifftshift(spec.fft))
      rows.append(np.asarray(adc, dtype=np.complex128))
    acquisitions[acquisition] = np.asarray(rows)
  return BasisTimeDomain(
      metabolites=tuple(metabolites),
      acquisitions=acquisitions,
      sample_rate=float(template.sample_rate),
      omega=float(template.omega),
      center_ppm=float(template.center_ppm),
      b0_shift_ppm=float(template.b0_shift_ppm),
      base_lorentz_fwhm_hz=float(linewidth),
  )
