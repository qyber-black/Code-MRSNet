#!/usr/bin/env python3
#
# diagnose_window_coverage.py - MRSNet - signal coverage of the reference windows
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""How much metabolite signal lies inside the reference windows, and near their edges.

The quantifier inputs span 1.0-4.5 ppm (2048 bins; matched_inputs.build_roi_mask). The
reference windows W10 are ROI_RANGES (3.95-3.65, 3.35-2.85, 2.55-1.80 ppm); W05/W15/W20
scale each window about its centre by 0.5/1.5/2 (run_roi_window_width_curve.width_ranges).

Part 1, basis: for each FID-A 2D basis metabolite (EDITOFF, EDITON and DIFF = ON - OFF),
at the training linewidth (2 Hz) and at the basis linewidth whose NAA FWHM matches the
median phantom NAA FWHM, the fraction of signal energy (|S|^2) and of absolute real area
(|Re S|) of the 1.0-4.5 ppm band inside each window set, the fraction within 0.05 ppm of a
window edge, and the local maxima (>= 10% of the band maximum of |S|) outside W10.

Part 2, phantoms: for the 144 phantom inputs (one block's phantom_full.npy; fractions are
scale-invariant), the same fractions for OFF, ON and DIFF, the NAA (2.0) and Cr (3.0)
peak offsets from the basis positions (parabolic peak interpolation on |OFF|), and the
NAA FWHM in Hz (real part after zero-order phasing on the NAA peak).

  python diagnose_window_coverage.py --basis-dir BASIS --phantom phantom_full.npy --out DIR
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io as sio

W10 = ((3.95, 3.65), (3.35, 2.85), (2.55, 1.80))
MULTIPLIERS = {"W05": 0.5, "W10": 1.0, "W15": 1.5, "W20": 2.0}
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
BAND = (1.0, 4.5)
EDGE = 0.05
OMEGA = 123.23  # MHz, basis and phantom field
GRID = -np.linspace(-4.5, -1.0, num=2048)  # ppm of the 2048 input bins (index 0 = 4.5 ppm)


def windows(multiplier):
  """Window (upper, lower) ppm pairs scaled about their centres."""
  out = []
  for upper, lower in W10:
    c, h = (upper + lower) / 2.0, (upper - lower) * multiplier / 2.0
    out.append((c + h, c - h))
  return tuple(out)


def inside(ppm, wins):
  return np.any([(ppm >= lo) & (ppm <= hi) for hi, lo in wins], axis=0)


def near_edge(ppm, wins):
  edges = np.array([e for w in wins for e in w])
  return np.min(np.abs(ppm[:, None] - edges[None]), axis=1) <= EDGE


def fractions(ppm, spec):
  """Energy and absolute-real-area fractions of the 1.0-4.5 ppm band per window set, plus edge share."""
  band = (ppm >= BAND[0]) & (ppm <= BAND[1])
  e = np.abs(spec[band]) ** 2
  a = np.abs(np.real(spec[band]))
  p = ppm[band]
  out = {}
  for name, m in MULTIPLIERS.items():
    w = windows(m)
    ins = inside(p, w)
    out[f"energy_in_{name}"] = float(e[ins].sum() / e.sum())
    out[f"area_in_{name}"] = float(a[ins].sum() / a.sum())
  out["energy_near_W10_edge"] = float(e[near_edge(p, windows(1.0))].sum() / e.sum())
  return out


def peaks_outside(ppm, spec, wins, rel=0.1):
  """Local maxima of |S| in the band, >= rel of the band maximum, that lie outside the windows."""
  band = (ppm >= BAND[0]) & (ppm <= BAND[1])
  p, s = ppm[band], np.abs(spec[band])
  thr = rel * s.max()
  idx = [i for i in range(1, len(s) - 1) if s[i] >= thr and s[i] >= s[i - 1] and s[i] >= s[i + 1]]
  return [round(float(p[i]), 3) for i in idx if not inside(np.array([p[i]]), wins)[0]]


LEVELS = (0.90, 0.95, 0.99)
MERGE_PPM = 0.02


def signal_set(ppm, spec, measure, level):
  """Smallest set of band bins holding `level` of the band's energy (|S|^2) or absolute real area.

  Bins are taken greedily by decreasing contribution, which gives the smallest set for an
  additive measure. Returns the total width in ppm, the set as merged ppm intervals (gaps
  below MERGE_PPM bridged for the description only), and the band's share of the whole
  spectrum's measure.
  """
  band = (ppm >= BAND[0]) & (ppm <= BAND[1])
  v = np.abs(spec) ** 2 if measure == "energy" else np.abs(np.real(spec))
  p, c = ppm[band], v[band]
  order = np.argsort(c)[::-1]
  k = int(np.searchsorted(np.cumsum(c[order]) / c.sum(), level) + 1)
  chosen = np.sort(p[order[:k]])
  step = float(np.median(np.abs(np.diff(np.sort(p)))))
  intervals, lo, prev = [], chosen[0], chosen[0]
  for x in chosen[1:]:
    if x - prev > MERGE_PPM:
      intervals.append((lo, prev))
      lo = x
    prev = x
  intervals.append((lo, prev))
  text = " ".join(f"{a:.2f}-{b:.2f}" for a, b in sorted(intervals, reverse=True))
  return k * step, text, float(c.sum() / v.sum())


def cumulative(ppm, spec, step=0.01):
  """Cumulative energy and area fractions over the band, ascending ppm, every `step` ppm."""
  band = (ppm >= BAND[0]) & (ppm <= BAND[1])
  o = np.argsort(ppm[band])
  p = ppm[band][o]
  e = np.cumsum((np.abs(spec[band]) ** 2)[o])
  a = np.cumsum(np.abs(np.real(spec[band]))[o])
  grid = np.arange(BAND[0], BAND[1] + 1e-9, step)
  return zip(grid, np.interp(grid, p, e / e[-1]), np.interp(grid, p, a / a[-1]), strict=True)


def load_basis(basis_dir, met, state, lw):
  f = Path(basis_dir) / f"FIDA2D_{met}_MEGAPRESS_{state}_{lw:.2f}_2000_4096_123.23.mat"
  m = sio.loadmat(f, squeeze_me=True)
  return np.asarray(m["nu"], float), np.asarray(m["fft"], complex), f


def fwhm_hz(ppm, re, lo, hi):
  """FWHM in Hz of the largest real peak between lo and hi ppm (linear interpolation at half maximum)."""
  o = np.argsort(ppm)
  ppm, re = ppm[o], re[o]
  m = np.where((ppm > lo) & (ppm < hi))[0]
  i = m[np.argmax(re[m])]
  h = re[i] / 2.0
  left = i
  while left > 0 and re[left] > h:
    left -= 1
  right = i
  while right < len(re) - 1 and re[right] > h:
    right += 1
  xl = ppm[left] + (h - re[left]) * (ppm[left + 1] - ppm[left]) / (re[left + 1] - re[left])
  xr = ppm[right - 1] + (h - re[right - 1]) * (ppm[right] - ppm[right - 1]) / (re[right] - re[right - 1])
  return float((xr - xl) * OMEGA)


def peak_ppm(ppm, mag, lo, hi):
  """Parabolically interpolated position of the largest |S| between lo and hi ppm."""
  m = np.where((ppm > lo) & (ppm < hi))[0]
  i = m[np.argmax(mag[m])]
  y0, y1, y2 = mag[i - 1], mag[i], mag[i + 1]
  d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
  return float(ppm[i] + d * (ppm[i + 1] - ppm[i - 1]) / 2.0)


def phased_real(spec, ppm, lo, hi):
  m = (ppm > lo) & (ppm < hi)
  ph = np.angle(spec[m][np.argmax(np.abs(spec[m]))])
  return np.real(spec * np.exp(-1j * ph))


def sha(p):
  return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--basis-dir", type=Path, required=True)
  ap.add_argument("--phantom", type=Path, required=True, help="phantom_full.npy (rows, OFF/ON, imag/real, 2048)")
  ap.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=False)
  hashes = {"code": sha(__file__), "phantom": sha(args.phantom)}

  # Phantoms: MRSNet order is [row, OFF/ON, imaginary/real, frequency].
  ph = np.load(args.phantom)
  assert ph.shape[1:] == (2, 2, 2048), ph.shape
  off = ph[:, 0, 1] + 1j * ph[:, 0, 0]
  on = ph[:, 1, 1] + 1j * ph[:, 1, 0]
  rows = []
  for k in range(len(ph)):
    o, n = off[k], on[k]
    r = {"row": k}
    for lane, s in (("OFF", o), ("ON", n), ("DIFF", n - o)):
      r |= {f"{lane}_{key}": v for key, v in fractions(GRID, s).items()}
    r["NAA_ppm"] = peak_ppm(GRID, np.abs(o), 1.9, 2.1)
    r["Cr_ppm"] = peak_ppm(GRID, np.abs(o), 2.95, 3.1)
    r["NAA_FWHM_Hz"] = fwhm_hz(GRID, phased_real(o, GRID, 1.9, 2.1), 1.9, 2.1)
    rows.append(r)
  naa_fwhm = float(np.median([r["NAA_FWHM_Hz"] for r in rows]))

  # Basis: NAA FWHM per available linewidth, choose the one matching the phantoms.
  lws = sorted({float(p.name.split("_")[4]) for p in args.basis_dir.glob("FIDA2D_NAA_MEGAPRESS_EDITOFF_*_2000_4096_123.23.mat")})
  basis_fwhm = {}
  for lw in lws:
    nu, s, f = load_basis(args.basis_dir, "NAA", "EDITOFF", lw)
    basis_fwhm[lw] = fwhm_hz(nu, phased_real(s, nu, 1.9, 2.1), 1.9, 2.1)
  matched = min(lws, key=lambda lw: abs(basis_fwhm[lw] - naa_fwhm))
  nu, s, _ = load_basis(args.basis_dir, "NAA", "EDITOFF", 2.0)
  naa_ref = peak_ppm(nu, np.abs(s), 1.9, 2.1)
  nu, s, _ = load_basis(args.basis_dir, "Cr", "EDITOFF", 2.0)
  cr_ref = peak_ppm(nu, np.abs(s), 2.95, 3.1)
  for r in rows:
    r["NAA_offset_ppm"] = r["NAA_ppm"] - naa_ref
    r["Cr_offset_ppm"] = r["Cr_ppm"] - cr_ref

  # Signal ranges: smallest ppm set holding 90/95/99% of energy and area, per linewidth.
  range_rows, cum_rows = [], []
  for lw in sorted({2.0, matched, 5.0, 8.0, 10.0}):
    for met in METABOLITES:
      nu, s_off, f_off = load_basis(args.basis_dir, met, "EDITOFF", lw)
      _, s_on, f_on = load_basis(args.basis_dir, met, "EDITON", lw)
      hashes[f_off.name], hashes[f_on.name] = sha(f_off), sha(f_on)
      for state, s in (("OFF", s_off), ("ON", s_on), ("DIFF", s_on - s_off)):
        cap = fractions(nu, s)
        for measure in ("energy", "area"):
          for level in LEVELS:
            width, intervals, in_band = signal_set(nu, s, measure, level)
            range_rows.append({"metabolite": met, "state": state, "linewidth_param": lw,
                               "basis_NAA_FWHM_Hz": round(basis_fwhm[lw], 3), "measure": measure, "level": level,
                               "width_ppm": round(width, 3), "intervals_ppm": intervals,
                               "band_share_of_total": round(in_band, 4),
                               **{f"{m}_in_{w}": round(cap[f"{m}_in_{w}"], 4)
                                  for m in ("energy", "area") for w in MULTIPLIERS}})
        for p, ce, ca in cumulative(nu, s):
          cum_rows.append({"metabolite": met, "state": state, "linewidth_param": lw, "ppm": round(p, 4),
                           "cum_energy": round(ce, 5), "cum_area": round(ca, 5)})
  for name, data in (("signal_ranges.csv", range_rows), ("signal_cumulative.csv", cum_rows)):
    with open(args.out / name, "w", newline="") as fh:
      w = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
      w.writeheader()
      w.writerows(data)

  basis_rows = []
  for lw in sorted({2.0, matched}):
    for met in METABOLITES:
      nu, s_off, f_off = load_basis(args.basis_dir, met, "EDITOFF", lw)
      _, s_on, f_on = load_basis(args.basis_dir, met, "EDITON", lw)
      hashes[f_off.name], hashes[f_on.name] = sha(f_off), sha(f_on)
      for state, s in (("OFF", s_off), ("ON", s_on), ("DIFF", s_on - s_off)):
        r = {"metabolite": met, "state": state, "linewidth_param": lw, "NAA_FWHM_Hz_of_basis": basis_fwhm[lw]}
        r |= fractions(nu, s)
        r["peaks_outside_W10"] = " ".join(map(str, peaks_outside(nu, s, windows(1.0))))
        basis_rows.append(r)

  for name, data in (("basis_coverage.csv", basis_rows), ("phantom_coverage.csv", rows)):
    with open(args.out / name, "w", newline="") as fh:
      w = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
      w.writeheader()
      w.writerows(data)
  q = lambda key: [round(float(v), 4) for v in np.percentile([r[key] for r in rows], [5, 50, 95])]  # noqa: E731
  summary = {
      "windows_ppm": {k: windows(v) for k, v in MULTIPLIERS.items()},
      "phantom_NAA_FWHM_Hz_p5_p50_p95": q("NAA_FWHM_Hz"),
      "basis_NAA_FWHM_Hz_by_linewidth_param": basis_fwhm, "matched_linewidth_param": matched,
      "phantom_NAA_offset_ppm_p5_p50_p95": q("NAA_offset_ppm"), "phantom_Cr_offset_ppm_p5_p50_p95": q("Cr_offset_ppm"),
      "phantom_fraction_p5_p50_p95": {f"{lane}_{k}": q(f"{lane}_{k}") for lane in ("OFF", "ON", "DIFF")
                                      for k in ("energy_in_W05", "energy_in_W10", "energy_in_W15", "energy_in_W20",
                                                "energy_near_W10_edge")},
      "sha256": hashes,
  }
  (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
  print(json.dumps({k: v for k, v in summary.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
  main()
