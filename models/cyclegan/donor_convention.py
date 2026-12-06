# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Spectral sign convention of donors against the simulations and the phantom benchmark.

A complex spectrum and its conjugate have the same magnitude and peak positions but mirrored
dispersion. The NAA singlet (2.01 ppm) shows which convention a spectrum is in: phase the row so
the NAA peak is real and positive, then compare the imaginary part just above and just below the
peak bin; for a Lorentzian line the dispersion is odd, so the sign of (right - left) is the sign of
the convention. Donors must have the sign of the simulation bank and of the phantom inputs in every
row; anything else means a conjugated (or otherwise mis-signed) donor reached the augmentation.

The sign test is invariant to the zero-order phase, so the phase has its own correction and gate.
Donor acquisitions arrive with arbitrary zero-order phase (site-systematic in Big GABA), while the
simulations and phantoms are absorption-phased. zero_order_phase() gives one phase per acquisition from
its OFF spectrum: the angle of the summed complex NAA 2.01 ppm and Cr 3.03 ppm singlet windows (PHASE_
HALFWIDTH_PPM around each located peak). Rotating by its negative maximises the real (absorptive) area of
the two singlets; the simulations' own value of this estimator has median -1.2 deg (block01 rows), so a
target of zero is their convention. The pairing step applies the OFF phase to OFF and ON alike.
phase_check() gates the result with measures the correction does not set directly: the NAA and the Cr
singlet phase separately (PHASE_BOUND_DEG) and the singlet peak positions against the simulations
(POSITION_BOUND_BINS outside the simulated range).

The sign check takes bank representation (MRSNet lane order after matched_inputs._mrsnet_order:
lane 0 imaginary, lane 1 real; z = lane0 + 1j * lane1 for every source, so only the relative sign
matters). The phase functions take native order (lane 0 real, lane 1 imaginary; z = real + 1j imag),
where an absorption-phased line has zero phase.
"""

from __future__ import annotations

import numpy as np

NAA_PPM = 2.01
SEARCH_BINS = 40
SIDE_BINS = 5
SINGLETS = {"NAA": 2.01, "Cr": 3.03}
PEAK_SEARCH_BINS = 25
PHASE_HALFWIDTH_PPM = 0.04
# Bound on each singlet's phase after correction. Simulated rows (noise, lineshape) spread to NAA q05 -30
# and Cr q95 +15 deg on this measure, the phantoms' joint estimator to +-38 deg; unphased donors reach 180.
PHASE_BOUND_DEG = 30.0
POSITION_BOUND_BINS = 10


def naa_bin(n_bins: int = 2048) -> int:
  """Bin of the NAA singlet on the 4.5-1.0 ppm grid."""
  return int(round((4.5 - NAA_PPM) / 3.5 * (n_bins - 1)))


def dispersion_signs(bank_off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """NAA dispersion sign (+1/-1/0) and NAA peak bin per row; bank_off [rows, 2 lanes, F] (bank order)."""
  a = np.asarray(bank_off, dtype=np.float64)
  z = a[:, 0] + 1j * a[:, 1]
  c = naa_bin(z.shape[-1])
  w = np.abs(z[:, c - SEARCH_BINS:c + SEARCH_BINS + 1])
  k = np.argmax(w, axis=1) + c - SEARCH_BINS
  rows = np.arange(len(z))
  r = z * np.exp(-1j * np.angle(z[rows, k]))[:, None]
  right = np.stack([r[rows, k + j].imag for j in range(1, SIDE_BINS + 1)]).sum(axis=0)
  left = np.stack([r[rows, k - j].imag for j in range(1, SIDE_BINS + 1)]).sum(axis=0)
  return np.sign(right - left).astype(int), k


def native_to_bank(native: np.ndarray) -> np.ndarray:
  """Donor rows in native lane order [rows, 2 (real, imag), F] -> bank lane order [rows, 2 (imag, real), F]."""
  return np.ascontiguousarray(np.asarray(native)[:, [1, 0], :])


def check(donor_off_bank: np.ndarray, sim_off_bank: np.ndarray, phantom_off_bank: np.ndarray) -> dict:
  """Signs of the three sources; passes only if every donor matches the (unanimous) simulation and phantom sign."""
  d, dk = dispersion_signs(donor_off_bank)
  s, _ = dispersion_signs(sim_off_bank)
  p, _ = dispersion_signs(phantom_off_bank)
  sim_sign = int(np.sign(s.sum()))
  phantom_sign = int(np.sign(p.sum()))
  out = {"donors": int(len(d)), "donor_share_matching_simulation": float(np.mean(d == sim_sign)),
         "simulation_rows": int(len(s)), "simulation_share_majority": float(np.mean(s == sim_sign)),
         "phantom_rows": int(len(p)), "phantom_share_majority": float(np.mean(p == phantom_sign)),
         "simulation_sign": sim_sign, "phantom_sign": phantom_sign,
         "donor_naa_bin_min_median_max": [int(dk.min()), float(np.median(dk)), int(dk.max())]}
  out["pass"] = bool(sim_sign == phantom_sign and sim_sign != 0 and out["donor_share_matching_simulation"] == 1.0
                     and out["simulation_share_majority"] == 1.0 and out["phantom_share_majority"] == 1.0)
  return out


def _complex_native(native: np.ndarray) -> np.ndarray:
  a = np.asarray(native, dtype=np.float64)
  if a.ndim == 2:
    a = a[None]
  return a[:, 0] + 1j * a[:, 1]


def ppm_bin(ppm: float, n_bins: int = 2048) -> int:
  """Bin of a ppm position on the 4.5-1.0 ppm grid."""
  return int(round((4.5 - ppm) / 3.5 * (n_bins - 1)))


def singlet_peaks(z: np.ndarray, ppm: float) -> np.ndarray:
  """Bin of the largest magnitude within PEAK_SEARCH_BINS of the nominal singlet position, per row."""
  c = ppm_bin(ppm, z.shape[-1])
  return np.argmax(np.abs(z[:, c - PEAK_SEARCH_BINS:c + PEAK_SEARCH_BINS + 1]), axis=1) + c - PEAK_SEARCH_BINS


def singlet_sums(z: np.ndarray, ppm: float) -> np.ndarray:
  """Complex sum over the window of PHASE_HALFWIDTH_PPM around the located singlet peak, per row."""
  hw = int(round(PHASE_HALFWIDTH_PPM / 3.5 * (z.shape[-1] - 1)))
  idx = singlet_peaks(z, ppm)[:, None] + np.arange(-hw, hw + 1)[None]
  return np.take_along_axis(z, idx, axis=1).sum(axis=1)


def zero_order_phase(off_native: np.ndarray) -> np.ndarray:
  """Zero-order phase (radians) per acquisition from its OFF spectrum [rows, 2, F] or [2, F] (native order)."""
  z = _complex_native(off_native)
  return np.angle(sum(singlet_sums(z, p) for p in SINGLETS.values()))


def rotate(native: np.ndarray, phase: np.ndarray) -> np.ndarray:
  """Multiply native-order spectra [rows, 2, F] or [2, F] by exp(-1j * phase); same shape and dtype."""
  a = np.asarray(native)
  z = _complex_native(a) * np.exp(-1j * np.atleast_1d(phase))[:, None]
  out = np.stack([z.real, z.imag], axis=1).astype(a.dtype)
  return out[0] if a.ndim == 2 else out


def phase_pair(off_native: np.ndarray, on_native: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
  """Phase one acquisition: the OFF phase applied to OFF and ON; returns (off, on, phase in radians)."""
  phase = float(zero_order_phase(off_native)[0])
  return rotate(off_native, phase), rotate(on_native, phase), phase


def _q(x: np.ndarray) -> list:
  return [round(float(v), 2) for v in np.quantile(x, (0.0, 0.05, 0.5, 0.95, 1.0))]


def phase_check(donor_off_native: np.ndarray, sim_off_native: np.ndarray, phantom_off_native: np.ndarray,
                donor_on_native: np.ndarray | None = None) -> dict:
  """Phase and position gate of (corrected) donors against the simulations; phantoms and donor ON reported.

  Passes when every donor's NAA and Cr singlet phase (OFF) is within PHASE_BOUND_DEG and no donor singlet
  peak lies more than POSITION_BOUND_BINS outside the simulated range of that peak.
  """
  d, s, p = (_complex_native(a) for a in (donor_off_native, sim_off_native, phantom_off_native))
  out = {"phase_bound_deg": PHASE_BOUND_DEG, "position_bound_bins": POSITION_BOUND_BINS, "donors": int(len(d)),
         "quantiles": "min, q05, median, q95, max"}
  ok = True
  for name, ppm in SINGLETS.items():
    dp = np.degrees(np.angle(singlet_sums(d, ppm)))
    beyond = np.flatnonzero(np.abs(dp) > PHASE_BOUND_DEG)
    out[f"{name}_phase_deg"] = {"donor": _q(dp), "simulation": _q(np.degrees(np.angle(singlet_sums(s, ppm)))),
                                "phantom": _q(np.degrees(np.angle(singlet_sums(p, ppm)))),
                                "donors_beyond_bound": beyond.tolist()}
    dk, sk, pk = singlet_peaks(d, ppm), singlet_peaks(s, ppm), singlet_peaks(p, ppm)
    outside = np.maximum(sk.min() - dk, dk - sk.max()).clip(min=0)
    far = np.flatnonzero(outside > POSITION_BOUND_BINS)
    out[f"{name}_peak_bin"] = {"donor": _q(dk), "simulation": _q(sk), "phantom": _q(pk),
                               "donor_max_bins_outside_simulation_range": int(outside.max()),
                               "donors_beyond_bound": far.tolist()}
    ok = ok and len(beyond) == 0 and len(far) == 0
  out["joint_phase_deg"] = {"donor": _q(np.degrees(zero_order_phase(np.stack([d.real, d.imag], axis=1)))),
                            "simulation": _q(np.degrees(zero_order_phase(np.stack([s.real, s.imag], axis=1)))),
                            "phantom": _q(np.degrees(zero_order_phase(np.stack([p.real, p.imag], axis=1))))}
  if donor_on_native is not None:
    on = _complex_native(donor_on_native)
    out["Cr_phase_deg_ON_reported"] = _q(np.degrees(np.angle(singlet_sums(on, SINGLETS["Cr"]))))
  out["pass"] = bool(ok)
  return out
