# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the CycleGAN-local stochastic peak-shape renderer."""

from __future__ import annotations

import numpy as np

from models.cyclegan.peakshape_sim import (
    BasisTimeDomain,
    identity_peakshape_parameters,
    peakshape_decay,
    physical_acquisition_envelope,
    render_megapress_batch,
    sample_peakshape_parameters,
)


def _synthetic_basis() -> BasisTimeDomain:
  n_time = 128
  sample_rate = 2000.0
  t = np.arange(n_time) / sample_rate
  off = np.stack(
      [
          np.exp(2j * np.pi * 120.0 * t),
          0.7 * np.exp(2j * np.pi * -80.0 * t),
      ]
  )
  on = np.stack(
      [
          1.1 * np.exp(2j * np.pi * 120.0 * t),
          0.5 * np.exp(2j * np.pi * -80.0 * t),
      ]
  )
  return BasisTimeDomain(
      metabolites=("Cr", "NAA"),
      acquisitions={"edit_off": off, "edit_on": on},
      sample_rate=sample_rate,
      omega=123.23,
      center_ppm=0.0,
      b0_shift_ppm=0.0,
      base_lorentz_fwhm_hz=2.0,
  )


def test_sampling_is_seed_reproducible_and_hierarchical():
  sigma = np.asarray([4.0, 8.0, 12.0])
  scales = np.asarray([1.75, 1.25])
  first = sample_peakshape_parameters(
      sigma, scales, seed=17, bin_hz=0.21, double_voigt=True
  )
  second = sample_peakshape_parameters(
      sigma, scales, seed=17, bin_hz=0.21, double_voigt=True
  )
  for key in first:
    assert np.array_equal(first[key], second[key]), key
  assert np.all(first["target_fwhm_hz"][:, 0] > first["target_fwhm_hz"][:, 1])
  assert np.allclose(first["gaussian_share"][:, 0], first["gaussian_share"][:, 1])
  assert np.allclose(first["tail_weight"][:, 0], first["tail_weight"][:, 1])


def test_identity_decay_and_zero_tail_reduction():
  t = np.arange(256) / 2000.0
  identity = peakshape_decay(t, 2.0, 0.65, base_lorentz_fwhm_hz=2.0)
  assert np.array_equal(identity, np.ones_like(identity))
  single = peakshape_decay(t, 9.0, 0.65, tail_weight=0.0, tail_ratio=1.9)
  no_tail = peakshape_decay(t, 9.0, 0.65)
  assert np.array_equal(single, no_tail)
  assert single[0] == 1.0
  assert np.all(np.diff(single) <= 0.0)


def test_identity_render_matches_direct_mixture_and_difference():
  basis = _synthetic_basis()
  concentrations = np.asarray([[0.4, 0.8], [1.0, 0.2]])
  params = identity_peakshape_parameters(len(concentrations), 2)
  rendered = render_megapress_batch(
      concentrations, basis, params, n_freqs=64, normalise=False
  )
  for sample_idx in range(len(concentrations)):
    for acquisition in ("edit_off", "edit_on"):
      direct_adc = np.sum(
          concentrations[sample_idx, :, None]
          * basis.acquisitions[acquisition],
          axis=0,
      )
      # The renderer and direct path use the same repository resampler;
      # compare through a one-sample identity render with isolated weights.
      isolated = np.zeros_like(concentrations[[sample_idx]])
      isolated[0] = concentrations[sample_idx]
      check = render_megapress_batch(
          isolated, basis, identity_peakshape_parameters(1, 2),
          n_freqs=64, normalise=False,
      )[acquisition][0]
      direct_complex = check[0] + 1j * check[1]
      assert np.isfinite(direct_adc).all()
      assert np.allclose(
          rendered[acquisition][sample_idx, 0]
          + 1j * rendered[acquisition][sample_idx, 1],
          direct_complex,
          atol=1e-6,
      )
  assert np.array_equal(
      rendered["difference"], rendered["edit_on"] - rendered["edit_off"]
  )


def test_render_is_linear_in_concentration_before_normalisation():
  basis = _synthetic_basis()
  params = sample_peakshape_parameters(
      np.asarray([8.0]), np.asarray([1.75, 1.25]),
      seed=5, bin_hz=0.21, double_voigt=True,
  )
  concentrations = np.asarray([[0.3, 0.7]])
  once = render_megapress_batch(
      concentrations, basis, params, n_freqs=64, normalise=False
  )
  twice = render_megapress_batch(
      2.0 * concentrations, basis, params, n_freqs=64, normalise=False
  )
  for acquisition in ("edit_off", "edit_on", "difference"):
    assert np.allclose(twice[acquisition], 2.0 * once[acquisition], atol=1e-6)


def test_common_off_normalisation_preserves_difference_identity():
  basis = _synthetic_basis()
  concentrations = np.asarray([[0.3, 0.7], [0.6, 0.2]])
  params = sample_peakshape_parameters(
      np.asarray([7.0, 10.0]), np.asarray([1.75, 1.25]),
      seed=11, bin_hz=0.21, double_voigt=True,
  )
  rendered = render_megapress_batch(
      concentrations, basis, params, n_freqs=64, normalise=True
  )
  assert np.array_equal(
      rendered["difference"], rendered["edit_on"] - rendered["edit_off"]
  )
  off_magnitude = np.sqrt(
      np.square(rendered["edit_off"][:, 0])
      + np.square(rendered["edit_off"][:, 1])
  )
  assert np.allclose(off_magnitude.max(axis=1), 1.0, atol=1e-6)
  assert np.isfinite(np.concatenate(list(rendered.values()), axis=0)).all()


def test_physical_envelope_transient_frequency_and_decay():
  t = np.linspace(0.0, 0.2, 1001)
  identity = physical_acquisition_envelope(t)
  assert np.array_equal(identity, np.ones_like(identity))
  amplitude, tau, shift = 0.25, 0.03, 1.5
  effect = physical_acquisition_envelope(
      t, lorentz_hz=1.0, gaussian_hz=2.0, phase_rad=0.1,
      shift_hz=shift, eddy_amplitude_rad=amplitude, eddy_tau_s=tau,
  )
  assert np.isclose(effect[0], np.exp(0.1j))
  assert np.all(np.diff(np.abs(effect)) < 0)
  # The phase derivative must be the specified decaying frequency error.
  frequency = np.gradient(np.unwrap(np.angle(effect)), t) / (2 * np.pi)
  expected = shift + amplitude * np.exp(-t / tau) / (2 * np.pi * tau)
  assert np.allclose(frequency[1:-1], expected[1:-1], atol=1e-4)


def test_optional_physical_renderer_preserves_paired_scaling_and_zero_effect():
  basis = _synthetic_basis()
  c = np.array([[0.3, 0.7]])
  params = identity_peakshape_parameters(1, 2)
  old = render_megapress_batch(c, basis, params, n_freqs=64, normalise=False)
  extended = dict(params, eddy_amplitude_rad=np.array([0.0]), eddy_tau_s=np.array([0.03]))
  zero = render_megapress_batch(c, basis, extended, n_freqs=64, normalise=False)
  for lane in old:
    assert np.array_equal(old[lane], zero[lane])
  extended["eddy_amplitude_rad"] = np.array([0.2])
  one = render_megapress_batch(c, basis, extended, n_freqs=64, normalise=False)
  two = render_megapress_batch(2 * c, basis, extended, n_freqs=64, normalise=False)
  for lane in one:
    assert np.allclose(two[lane], 2 * one[lane], atol=1e-6)
  assert np.array_equal(one["difference"], one["edit_on"] - one["edit_off"])
