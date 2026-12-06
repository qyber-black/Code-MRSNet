# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The NAA dispersion sign separates a spectrum from its complex conjugate and ignores scale and phase."""

import numpy as np

from models.cyclegan import donor_convention as dc


def _naa_rows(n=6, conjugate=False, seed=0):
  """Bank-order rows [n, 2, 2048] with a Lorentzian NAA line, random phase and scale, lane0 + 1j lane1 = spectrum."""
  rng = np.random.default_rng(seed)
  f = np.arange(2048, dtype=np.float64)
  rows = []
  for _ in range(n):
    centre = dc.naa_bin() + rng.uniform(-3, 3)
    z = rng.uniform(0.5, 2.0) * np.exp(1j * rng.uniform(-np.pi, np.pi)) / (4.0 + 1j * (f - centre))
    z = np.conj(z) if conjugate else z
    rows.append(np.stack([z.real, z.imag]))
  return np.array(rows)


def test_conjugate_flips_sign():
  s, k = dc.dispersion_signs(_naa_rows())
  sc, kc = dc.dispersion_signs(_naa_rows(conjugate=True))
  assert len(set(s)) == 1 and len(set(sc)) == 1 and s[0] == -sc[0] != 0
  assert np.array_equal(k, kc)


def test_check_passes_and_fails():
  same = dc.check(_naa_rows(seed=1), _naa_rows(seed=2), _naa_rows(seed=3))
  assert same["pass"] and same["donor_share_matching_simulation"] == 1.0
  flipped = dc.check(_naa_rows(seed=1, conjugate=True), _naa_rows(seed=2), _naa_rows(seed=3))
  assert not flipped["pass"] and flipped["donor_share_matching_simulation"] == 0.0


def _native_rows(n=8, phase_deg=0.0, seed=0, noise=0.0):
  """Native-order OFF rows [n, 2, 2048]: absorption-phased NAA and Cr Lorentzians (4 bins wide), a common phase."""
  rng = np.random.default_rng(seed)
  f = np.arange(2048, dtype=np.float64)
  rows = []
  for _ in range(n):
    z = np.zeros(2048, complex)
    for ppm, amp in ((2.01, 1.0), (3.03, 0.7)):
      centre = dc.ppm_bin(ppm) + rng.uniform(-3, 3)
      z += amp * rng.uniform(0.5, 2.0) / (4.0 + 1j * (f - centre))  # absorption = real part at zero phase
    z *= np.exp(1j * np.radians(np.atleast_1d(phase_deg)[len(rows) % np.size(phase_deg)]))
    z += noise * (rng.standard_normal(2048) + 1j * rng.standard_normal(2048))
    rows.append(np.stack([z.real, z.imag]))
  return np.array(rows)


def test_phase_gate_fails_dephased_donor_and_correction_restores_it():
  sim, phantom = _native_rows(seed=2), _native_rows(seed=3)
  donors = _native_rows(seed=1, phase_deg=[0.0, 0.0, 120.0, -95.0, 40.0, 0.0, 170.0, 0.0])
  bad = dc.phase_check(donors, sim, phantom)
  assert not bad["pass"]
  assert set(bad["NAA_phase_deg"]["donors_beyond_bound"]) == {2, 3, 4, 6}
  assert dc.phase_check(_native_rows(seed=1), sim, phantom)["pass"]
  fixed = dc.rotate(donors, dc.zero_order_phase(donors))
  good = dc.phase_check(fixed, sim, phantom)
  assert good["pass"] and max(abs(v) for v in good["NAA_phase_deg"]["donor"]) < 5


def test_phase_pair_applies_the_off_phase_to_on_and_estimates_it():
  off = _native_rows(n=1, phase_deg=75.0, seed=4, noise=0.002)[0]
  on = _native_rows(n=1, phase_deg=75.0, seed=5)[0]
  off2, on2, phase = dc.phase_pair(off, on)
  assert abs(np.degrees(phase) - 75.0) < 5
  z_on, z_on2 = on[0] + 1j * on[1], on2[0] + 1j * on2[1]
  assert np.allclose(z_on2, z_on * np.exp(-1j * phase), atol=1e-5)
  assert off2.shape == off.shape and off2.dtype == off.dtype


def test_position_gate_flags_shifted_singlet():
  sim, phantom = _native_rows(seed=2), _native_rows(seed=3)
  shifted = np.roll(_native_rows(n=2, seed=6), 20, axis=-1)  # 20 bins, beyond the simulated range + 10
  out = dc.phase_check(shifted, sim, phantom)
  assert not out["pass"] and out["Cr_peak_bin"]["donor_max_bins_outside_simulation_range"] > dc.POSITION_BOUND_BINS


def test_native_to_bank_swaps_lanes():
  native = np.arange(2 * 2 * 4, dtype=float).reshape(2, 2, 4)
  bank = dc.native_to_bank(native)
  assert np.array_equal(bank[:, 0], native[:, 1]) and np.array_equal(bank[:, 1], native[:, 0])
