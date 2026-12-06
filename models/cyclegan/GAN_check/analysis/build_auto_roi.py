#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Derive and audit CycleGAN ROI windows from metabolite basis spectra.

The legacy level-set and FWHM methods are retained for reproducibility. The
robust_energy method is upstream-only: it uses the simulated metabolite basis
plus linewidth/frequency-shift distributions fitted on training donors, then
constructs the smallest sampled support retaining a fixed fraction of each
transformed basis spectrum's complex energy. It never loads phantom spectra or
downstream concentration errors.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from mrsnet import basis as basis_mod  # noqa: E402
from realism.lcm_probe import gaussian_broaden_columns  # noqa: E402

MANUAL = [(-3.95, -3.65), (-3.35, -2.85), (-2.55, -1.80)]  # pipeline convention (negative, lo<hi)
HIGH_PPM, LOW_PPM, NPTS = -4.5, -1.0, 2048


def load_basis(mets, source, manufacturer, omega, linewidth, pulse, sample_rate, samples, path_basis):
  b = basis_mod.Basis(metabolites=mets, source=source, manufacturer=manufacturer,
                      omega=omega, linewidth=linewidth, pulse_sequence=pulse,
                      sample_rate=sample_rate, samples=samples).setup(path_basis, search_basis=[])
  return b


def met_amplitude(spec):
  """|FFT| of one metabolite Spectrum on the pipeline grid; ppm axis (nu) returned too."""
  fft, nu = spec.rescale_fft(high_ppm=HIGH_PPM, low_ppm=LOW_PPM, npts=NPTS)
  return np.abs(np.asarray(fft)), np.asarray(nu)


def detect_peaks(amp, ppm, peak_frac):
  """Local maxima above peak_frac of this metabolite's own max. Returns indices."""
  h = amp.max()
  thr = peak_frac * h
  idx = []
  for i in range(1, len(amp) - 1):
    if amp[i] >= thr and amp[i] >= amp[i - 1] and amp[i] > amp[i + 1]:
      idx.append(i)
  return idx


def peak_fwhm_ppm(amp, ppm, pk_i, max_half_ppm=0.10):
  """FWHM in ppm of the peak at index pk_i (half-max walk, capped)."""
  h = amp[pk_i]
  half = 0.5 * h
  step = abs(ppm[1] - ppm[0])
  cap = int(max_half_ppm / step)
  lo = pk_i
  while lo > 0 and amp[lo] >= half and (pk_i - lo) < cap:
    lo -= 1
  hi = pk_i
  while hi < len(amp) - 1 and amp[hi] >= half and (hi - pk_i) < cap:
    hi += 1
  return abs(ppm[hi] - ppm[lo])


def fwhm_windows(amps, ppm, mets, k_fwhm, peak_frac):
  """ROI = union over metabolites of [peak +/- k*FWHM] for each detected peak."""
  windows = []
  for m in mets:
    a = amps[m]
    for pk in detect_peaks(a, ppm, peak_frac):
      fw = peak_fwhm_ppm(a, ppm, pk)
      c = ppm[pk]
      windows.append((c - k_fwhm * fw, c + k_fwhm * fw))
  # merge overlapping (ppm ascending, negative convention)
  windows.sort()
  merged = []
  for lo, hi in windows:
    if merged and lo <= merged[-1][1]:
      merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
    else:
      merged.append((lo, hi))
  return merged


def intervals_from_mask(mask, ppm):
  """Contiguous True runs -> list of (lo, hi) in ppm (lo<hi)."""
  out = []
  idx = np.where(mask)[0]
  if not len(idx):
    return out
  s = idx[0]; p = idx[0]
  for i in idx[1:]:
    if i == p + 1:
      p = i
    else:
      out.append((float(min(ppm[s], ppm[p])), float(max(ppm[s], ppm[p]))))
      s = i; p = i
  out.append((float(min(ppm[s], ppm[p])), float(max(ppm[s], ppm[p]))))
  return out


def coverage(intervals):
  return sum(hi - lo for lo, hi in intervals)


def jaccard(a_ivs, b_ivs, ppm):
  """Interval-set IoU on the ppm grid."""
  def to_mask(ivs):
    m = np.zeros(len(ppm), dtype=bool)
    for lo, hi in ivs:
      m |= (ppm >= lo) & (ppm <= hi)
    return m
  ma, mb = to_mask(a_ivs), to_mask(b_ivs)
  inter = (ma & mb).sum(); union = (ma | mb).sum()
  return inter / union if union else 0.0


def fmt_ranges(intervals):
  """Pipeline convention string, descending positive ppm: 'hi:lo, ...'."""
  parts = []
  for lo, hi in intervals:  # lo<hi in negative convention
    parts.append(f"{-lo:.2f}:{-hi:.2f}")  # -lo is the higher positive ppm
  return ", ".join(parts)


def _shift_vector(vec, shift_bins):
  """Shift one complex spectrum by a possibly fractional number of FFT bins."""
  if shift_bins == 0:
    return vec
  grid = np.arange(len(vec), dtype=np.float64)
  sample_at = np.clip(grid - float(shift_bins), 0.0, float(len(vec) - 1))
  return (
      np.interp(sample_at, grid, np.real(vec))
      + 1j * np.interp(sample_at, grid, np.imag(vec))
  )


def _energy_support_mask(vec, energy_keep):
  """Smallest sampled bin set retaining energy_keep of complex L2 energy."""
  if not 0.0 < energy_keep <= 1.0:
    raise ValueError("--energy_keep must be in (0, 1]")
  energy = np.abs(vec) ** 2
  total = float(energy.sum())
  if total <= 0.0:
    raise ValueError("basis spectrum has zero energy")
  order = np.argsort(energy)[::-1]
  n_keep = int(np.searchsorted(np.cumsum(energy[order]), energy_keep * total) + 1)
  mask = np.zeros(len(vec), dtype=bool)
  mask[order[:n_keep]] = True
  return mask


def _close_short_gaps(mask, max_gap_bins):
  """Fill only internal False runs no longer than max_gap_bins."""
  out = np.asarray(mask, dtype=bool).copy()
  if max_gap_bins <= 0 or not out.any():
    return out
  true_idx = np.flatnonzero(out)
  for left, right in zip(true_idx[:-1], true_idx[1:]):
    gap = int(right - left - 1)
    if 0 < gap <= max_gap_bins:
      out[left + 1:right] = True
  return out


def robust_energy_roi(basis_cols, ppm, metabolites, nuisance_params, energy_keep, quantiles):
  """Build clean core and nuisance-robust outer support without downstream data."""
  params = np.load(nuisance_params)
  if "sigma" not in params or "shift_bins" not in params:
    raise ValueError(
        f"{nuisance_params} must contain sigma and shift_bins; rerun "
        "models.nuisance.fit_nuisance with an explicit --shifts grid"
    )
  qs = np.asarray(quantiles, dtype=float)
  if qs.ndim != 1 or len(qs) == 0 or np.any((qs < 0.0) | (qs > 100.0)):
    raise ValueError("--nuisance_quantiles must be comma-separated values in [0, 100]")
  sigmas = np.unique(np.percentile(params["sigma"], qs))
  shift_center = float(np.median(params["shift_bins"]))
  shift_deviation = params["shift_bins"] - shift_center
  shifts = np.unique(np.percentile(shift_deviation, qs))

  core = np.zeros(len(ppm), dtype=bool)
  outer = np.zeros(len(ppm), dtype=bool)
  sensitivity = np.zeros(len(ppm), dtype=np.float64)
  transformed = []
  for met in metabolites:
    clean = np.asarray(basis_cols[met])
    core |= _energy_support_mask(clean, energy_keep)
    for sigma in sigmas:
      broadened = gaussian_broaden_columns(clean[:, None], float(sigma))[:, 0]
      for shift in shifts:
        vec = _shift_vector(broadened, float(shift))
        outer |= _energy_support_mask(vec, energy_keep)
        energy = np.abs(vec) ** 2
        sensitivity = np.maximum(sensitivity, energy / max(float(energy.max()), 1e-12))
        transformed.append((met, float(sigma), float(shift), vec))

  raw_sensitivity = sensitivity.copy()
  raw_core = core.copy()
  raw_outer = outer | core
  merge_gap_bins = int(np.ceil(2.355 * float(sigmas.max()))) if len(sigmas) else 0
  core = _close_short_gaps(raw_core, merge_gap_bins)
  outer = _close_short_gaps(raw_outer, merge_gap_bins)
  sensitivity[~outer] = 0.0
  sensitivity[core] = 1.0
  collar = outer & ~core

  retention = []
  for met, sigma, shift, vec in transformed:
    energy = np.abs(vec) ** 2
    total = max(float(energy.sum()), 1e-12)
    retention.append({
        "metabolite": met,
        "sigma_bins": sigma,
        "shift_bins": shift,
        "core_energy_fraction": float(energy[core].sum() / total),
        "outer_energy_fraction": float(energy[outer].sum() / total),
    })

  return {
      "raw_core_mask": raw_core,
      "raw_outer_mask": raw_outer,
      "core_mask": core,
      "collar_mask": collar,
      "outer_mask": outer,
      "raw_sensitivity_weight": raw_sensitivity,
      "protection_weight": sensitivity,
      "core_ranges": intervals_from_mask(core, ppm),
      "outer_ranges": intervals_from_mask(outer, ppm),
      "sigma_bins": sigmas,
      "shift_center_bins": shift_center,
      "shift_bins": shifts,
      "merge_gap_bins": merge_gap_bins,
      "retention": retention,
  }


def derive_roi_ranges(metabolites, source="fid-a-2d", manufacturer="siemens",
                      omega=123.23, linewidth=2.0, pulse_sequence="megapress",
                      sample_rate=2000, samples=2048, path_basis=None, acq="edit_off",
                      method="fwhm", k_fwhm=1.0, peak_frac=0.15):
  """Parameter-free ROI ppm-ranges string derived from the metabolite basis.

  Returns the pipeline-convention string (e.g. '3.95:3.68, 3.19:2.85, 2.64:1.71')
  ready for --cyc_keep_roi_ppm_ranges. method='fwhm' uses peak +/- k_fwhm*FWHM
  (the reviewer-defence rule that reproduces the manual windows, IoU 0.785, and
  lands the Cr CH2 top edge in the jitter-safe zone). method='levelset' uses an
  amplitude threshold (k_fwhm reinterpreted as T) -- NOT recommended (over-runs
  the Cr CH2 tail into the poison zone).
  """
  if path_basis is None:
    path_basis = str(REPO_ROOT / "data" / "basis")
  b = load_basis(list(metabolites), source, manufacturer, omega, linewidth,
                 pulse_sequence, sample_rate, samples, path_basis)
  amps = {}
  ppm = None
  for m in metabolites:
    a, nu = met_amplitude(b.spectra[m][acq])
    amps[m] = a / (a.max() + 1e-12)
    ppm = nu
  ppm = np.asarray(ppm)
  if method == "levelset":
    ivs = intervals_from_mask(np.maximum.reduce([amps[m] for m in metabolites]) > k_fwhm, ppm)
  else:
    ivs = fwhm_windows(amps, ppm, list(metabolites), k_fwhm, peak_frac)
  return fmt_ranges(ivs)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--metabolites", nargs="+", default=["Cr", "GABA", "Gln", "Glu", "NAA"])
  ap.add_argument("--source", default="fid-a-2d")
  ap.add_argument("--manufacturer", default="siemens")
  ap.add_argument("--omega", type=float, default=123.23)
  ap.add_argument("--linewidth", type=float, default=2.0)
  ap.add_argument("--pulse_sequence", default="megapress")
  ap.add_argument("--sample_rate", type=int, default=2000)
  ap.add_argument("--samples", type=int, default=2048)
  ap.add_argument("--path_basis", default=str(REPO_ROOT / "data" / "basis"))
  ap.add_argument("--acq", default="edit_off")
  ap.add_argument("--thresholds", nargs="+", type=float, default=[0.02, 0.03, 0.05, 0.08])
  ap.add_argument("--method", default="both",
                  choices=["levelset", "fwhm", "both", "robust_energy"])
  ap.add_argument("--nuisance_params", default="outputs/nuisance/donor_params_shift.npz",
                  help="Training-donor NPZ containing sigma and shift_bins")
  ap.add_argument("--energy_keep", type=float, default=0.99,
                  help="Per-metabolite complex-energy fraction retained by each support")
  ap.add_argument("--nuisance_quantiles", default="5,50,95",
                  help="Percentiles of fitted sigma/shift distributions used for the bank")
  ap.add_argument("--robust_audit_json",
                  default="outputs/roi_design/robust_energy_audit.json")
  ap.add_argument("--robust_mask_npz",
                  default="outputs/roi_design/robust_energy_masks.npz")
  ap.add_argument("--k_fwhm", nargs="+", type=float, default=[1.0, 1.5, 2.0, 2.5])
  ap.add_argument("--peak_frac", type=float, default=0.15,
                  help="Peak detection height as fraction of each metabolite's own max.")
  args = ap.parse_args()

  print(f"[auto-roi] loading basis {args.metabolites} src={args.source} lw={args.linewidth} "
        f"sr={args.sample_rate} n={args.samples}")
  b = load_basis(args.metabolites, args.source, args.manufacturer, args.omega,
                 args.linewidth, args.pulse_sequence, args.sample_rate, args.samples, args.path_basis)

  amps = {}
  basis_cols = {}
  ppm = None
  for m in args.metabolites:
    spec = b.spectra[m][args.acq]
    fft, nu = spec.rescale_fft(high_ppm=HIGH_PPM, low_ppm=LOW_PPM, npts=NPTS)
    basis_cols[m] = np.asarray(fft)
    a = np.abs(basis_cols[m])
    amps[m] = a / (a.max() + 1e-12)
    ppm = nu
  ppm = np.asarray(ppm)
  print(f"[auto-roi] grid: {len(ppm)} pts, ppm {ppm.min():.3f}..{ppm.max():.3f} "
        f"(pipeline convention, negative)")

  if args.method == "robust_energy":
    quantiles = [float(v) for v in args.nuisance_quantiles.split(",") if v.strip()]
    robust = robust_energy_roi(
        basis_cols, ppm, args.metabolites, args.nuisance_params,
        args.energy_keep, quantiles,
    )
    audit_path = Path(args.robust_audit_json)
    mask_path = Path(args.robust_mask_npz)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        mask_path,
        ppm=ppm,
        raw_core_mask=robust["raw_core_mask"],
        raw_outer_mask=robust["raw_outer_mask"],
        core_mask=robust["core_mask"],
        collar_mask=robust["collar_mask"],
        outer_mask=robust["outer_mask"],
        raw_sensitivity_weight=robust["raw_sensitivity_weight"],
        protection_weight=robust["protection_weight"],
    )
    min_core = min(v["core_energy_fraction"] for v in robust["retention"])
    min_outer = min(v["outer_energy_fraction"] for v in robust["retention"])
    grid_bins = len(ppm)
    raw_core_fraction = float(robust["raw_core_mask"].mean())
    raw_outer_fraction = float(robust["raw_outer_mask"].mean())
    core_fraction = float(robust["core_mask"].mean())
    outer_fraction = float(robust["outer_mask"].mean())
    audit = {
        "method": "robust_energy",
        "uses_downstream_data": False,
        "metabolites": list(args.metabolites),
        "acquisition": args.acq,
        "energy_keep": float(args.energy_keep),
        "nuisance_params": str(args.nuisance_params),
        "nuisance_quantiles": quantiles,
        "sigma_bins": robust["sigma_bins"].tolist(),
        "shift_center_bins": float(robust["shift_center_bins"]),
        "shift_deviation_bins": robust["shift_bins"].tolist(),
        "merge_gap_bins": int(robust["merge_gap_bins"]),
        "grid_bins": grid_bins,
        "raw_core_coverage_fraction": raw_core_fraction,
        "raw_outer_coverage_fraction": raw_outer_fraction,
        "core_coverage_fraction": core_fraction,
        "outer_coverage_fraction": outer_fraction,
        "hard_outer_support_degenerate": outer_fraction > 0.8,
        "raw_sensitivity_weight_quantiles": {
            str(q): float(np.percentile(robust["raw_sensitivity_weight"], q))
            for q in (0, 25, 50, 75, 90, 95, 99, 100)
        },
        "core_ranges": [[float(a), float(b)] for a, b in robust["core_ranges"]],
        "outer_ranges": [[float(a), float(b)] for a, b in robust["outer_ranges"]],
        "core_ranges_pipeline": fmt_ranges(robust["core_ranges"]),
        "outer_ranges_pipeline": fmt_ranges(robust["outer_ranges"]),
        "minimum_core_energy_fraction_over_bank": min_core,
        "minimum_outer_energy_fraction_over_bank": min_outer,
        "retention": robust["retention"],
        "mask_npz": str(mask_path),
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"[robust-energy] core:  {audit['core_ranges_pipeline']}")
    print(f"[robust-energy] outer: {audit['outer_ranges_pipeline']}")
    print(
        f"[robust-energy] coverage raw/core={raw_core_fraction:.3f}/{core_fraction:.3f}, "
        f"raw/outer={raw_outer_fraction:.3f}/{outer_fraction:.3f}"
    )
    print(f"[robust-energy] bank min retained: core={min_core:.5f}, outer={min_outer:.5f}")
    if audit["hard_outer_support_degenerate"]:
      print("[robust-energy] WARNING: hard outer support covers >80% of the grid; "
            "use the continuous protection weight rather than treating this as a usable hard ROI")
    print(f"[robust-energy] wrote {audit_path} and {mask_path}")
    return

  env = np.maximum.reduce([amps[m] for m in args.metabolites])  # per-bin max over metabolites

  print(f"\n[auto-roi] MANUAL windows: {fmt_ranges(MANUAL)}  (coverage {coverage(MANUAL):.3f} ppm)")
  manual_top = max(-lo for lo, _ in MANUAL)  # highest positive-ppm edge (3.95)
  SAFE_LO, SAFE_HI = 3.93, 3.96  # Cr CH2 top-edge safe zone from jitter (peak+1..2xFWHM)
  print(f"[auto-roi] manual window-1 TOP edge = {manual_top:.3f} ppm; "
        f"jitter-safe zone = [{SAFE_LO}, {SAFE_HI}] (>{SAFE_HI} poisons Cr)")

  if args.method in ("levelset", "both"):
    print(f"\n== LEVEL-SET method (amplitude threshold T) ==")
    print(f"{'T':>6} | {'auto windows (positive ppm hi:lo)':52} | cov ppm | IoU | win1-top | safe?")
    print("-" * 108)
    for T in args.thresholds:
      ivs = intervals_from_mask(env > T, ppm)
      top = max((-lo for lo, _ in ivs), default=float("nan"))
      safe = "YES" if SAFE_LO <= top <= SAFE_HI else "no"
      print(f"{T:6.3f} | {fmt_ranges(ivs):52} | {coverage(ivs):7.3f} | {jaccard(ivs, MANUAL, ppm):.3f} "
            f"| {top:8.3f} | {safe}")

  if args.method in ("fwhm", "both"):
    print(f"\n== FWHM method (peak +/- k*FWHM, peak_frac={args.peak_frac}) ==")
    print(f"{'k':>6} | {'auto windows (positive ppm hi:lo)':52} | cov ppm | IoU | win1-top | safe?")
    print("-" * 108)
    for k in args.k_fwhm:
      ivs = fwhm_windows(amps, ppm, args.metabolites, k, args.peak_frac)
      top = max((-lo for lo, _ in ivs), default=float("nan"))
      safe = "YES" if SAFE_LO <= top <= SAFE_HI else "no"
      print(f"{k:6.2f} | {fmt_ranges(ivs):52} | {coverage(ivs):7.3f} | {jaccard(ivs, MANUAL, ppm):.3f} "
            f"| {top:8.3f} | {safe}")

  # per-metabolite peak ppm (for annotation)
  print("\n[auto-roi] dominant peak ppm per metabolite (positive):")
  for m in args.metabolites:
    a = amps[m]
    # local maxima above 0.15 of own max
    pk = [(-ppm[i]) for i in range(1, len(a) - 1)
          if a[i] > 0.15 and a[i] >= a[i - 1] and a[i] > a[i + 1]]
    pk = sorted(set(round(x, 2) for x in pk), reverse=True)
    print(f"  {m:5}: {pk}")


if __name__ == "__main__":
  main()
