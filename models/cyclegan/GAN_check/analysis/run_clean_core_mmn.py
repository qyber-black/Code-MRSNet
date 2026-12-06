#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Macromolecule and nuisance augmentation on the clean 10K core design.

No existing arm shows the quantifiers macromolecule (MM) signal: the donor texture inside the
reference windows is 0.5 x HP33 (a high-pass of about 7 Hz), which removes broad MM lines, and the
simulations carry none. In vivo MEGA-PRESS at TE 68 ms carries MM lines in OFF and a co-edited MM line
at 3.0 ppm in ON - OFF, together with broader, non-Lorentzian lines, residual OFF/ON misalignment,
lipids and residual water. This run adds such content to the training rows while keeping their labels
(GABA, not GABA+): the network has to learn to ignore it. The added content carries no metabolite label
by construction; the label-preservation projection of each new bank is recorded as a check (the
co-edited MM line at 3.0 ppm overlaps the GABA DIFF signal, so a nonzero GABA projection is expected
and is exactly what the network must learn to discount).

Construction, per block and row r of the core banks (clean_core_20261130_v1, bank units, i.e. after the
row's matched divisor, which is unchanged; adding in bank units equals adding at the native scale
before the same divisor):
  clean_r = c_r T_r, T_r the row's clean target (full_target.npy), c_r = <S_r, T_r> / <T_r, T_r>;
  base_r  = S_r (Simulation) or G_r (core GAN_e bank); noise and donor content = base_r - clean_r.
  MM arm:   row = base_r + MM_r.
  N arm:    row = (base_r - clean_r + mismatch_ON(broaden(clean_r + MM_r) + lipid_r + water_r)) x k_r,
            k_r = (window OFF peak of S_r) / (window OFF peak of the Simulation_N row); i.e. the divisor is
            recomputed on the constructed Simulation_N row (its window OFF peak x the row's unchanged factor),
            because broadening lowers the peak (about 2x) while phantom and in vivo inputs are divided by
            their own window peak; the same k_r is used for GAN_e_N, so the N arms stay paired. The MM arms
            keep the core divisor (MM changes the window peak by under 3%).
The same per-row draws are used for the Simulation and GAN_e versions, so arms differ only in the base.

MM_r (assumptions, not measured; stated in launch.json):
  * present in 75% of rows (25% none), jointly for OFF and DIFF;
  * OFF lines at 0.91, 1.21, 1.43, 1.72, 2.05 and 3.00 ppm, Lorentzian, one width per row drawn from
    15-25 Hz, each line's absorption integral 10% of the row's NAA OFF singlet integral times a per-line
    factor from U(0.5, 1.5) and a per-row factor from U(0.25, 2.0) (the 10% central value is the
    parametric model of the earlier in vivo simulation test);
  * co-edited MM at 3.00 ppm in ON - OFF with the absorption integral of the GABA DIFF signal
    (2.80-3.20 ppm) at an in vivo-like GABA/Cr of 0.12 for the row's Cr label, times U(0.5, 1.5)
    (MM about half of GABA+ at TE 68 ms);
  * lines take the row's fitted zero-order phase and frequency shift (label-preservation row fits) and
    the absorption convention of the basis NAA singlet.
Nuisances of the N arm (ranges measured on the block's training donors where possible):
  * linewidth: target NAA FWHM drawn from the training donors' QC NAA_FWHM_Hz; 20% of rows keep the
    training width; extra width dw = target - 2 Hz as a Voigt kernel, Lorentzian fraction U(0, 1),
    Gaussian part from the Olivero approximation (assumption);
  * OFF/ON mismatch: frequency shift and zero-order phase of ON relative to OFF drawn from the
    training donors' measured Cr 3.03 ppm alignment (bootstrap);
  * lipid lines at 0.90 and 1.30 ppm (widths 20-40 Hz, equal amplitude, the row's phase plus
    U(-0.3, 0.3) rad; assumptions), scaled so that their maximum over 1.00-1.80 ppm relative to the
    row's OFF window peak equals a draw from the training donors' excess over the simulations in that
    band; 25% of rows none;
  * residual water: a Lorentzian at 4.70 ppm (width 5-20 Hz, random phase; assumptions) scaled the
    same way to the donors' excess in 3.95-4.50 ppm, independent OFF/ON amplitude factor U(0.8, 1.2);
    25% of rows none.

Arms (CAEQ letters in this run's folder): Simulation_MM (A), GAN_e_MM (C), Simulation_N (D), GAN_e_N (F);
FCNN and CAEQ, 3 blocks x 5 seeds, core splits, labels, clean CAEQ targets (the autoencoder still
reconstructs the clean spectrum), seeds, initial weights and phantom inputs. Analysis: core bootstrap
and exact Wilcoxon/Holm, per quantifier two families of three: {Simulation_MM - Simulation,
GAN_e_MM - GAN_e, GAN_e_MM - Simulation_MM} and {Simulation_N - Simulation, GAN_e_N - GAN_e,
GAN_e_N - Simulation_N}; GABA slopes; descriptive in vivo predictions of the TE 68 ms validation donors.

  freeze | fcnn --block B --arm A --repeat Q | caeq --block B --arm L --repeat Q | analyse | slopes | invivo
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
MMN = ROOT / "outputs/cycle_gan_run/clean_core_mmn_20261203_v1"
DIAGNOSTIC = core.CORE / "label_preservation"
QUALITY = ROOT.parent / "inputs/quality_v2.csv"
S2R_LCMODEL = ROOT.parent / "inputs/sim2real/lcmodel_fida_basis_phantom_predictions.csv"
LCMODEL_INPUTS = ROOT.parent / "inputs/lcmodel_results"
ARMS = {"Simulation_MM": ("S", "A"), "GAN_e_MM": ("G", "C"), "Simulation_N": ("S", "D"), "GAN_e_N": ("G", "F")}
LETTER = {arm: v[1] for arm, v in ARMS.items()}
CORE_LETTER = {"Simulation": "S", "GAN_e": "G"}
FAMILIES = {"MM": (("Simulation_MM", "Simulation"), ("GAN_e_MM", "GAN_e"), ("GAN_e_MM", "Simulation_MM")),
            "N": (("Simulation_N", "Simulation"), ("GAN_e_N", "GAN_e"), ("GAN_e_N", "Simulation_N"))}
F = 2048
HZ_PER_BIN = 3.5 * 123.23 / (F - 1)
PPM = 4.5 - 3.5 * np.arange(F) / (F - 1)
PARAMS = {
    "mm_present_share": 0.75, "mm_lines_ppm": [0.91, 1.21, 1.43, 1.72, 2.05, 3.00], "mm_width_hz": [15.0, 25.0],
    "mm_line_share_of_naa": 0.10, "mm_line_factor": [0.5, 1.5], "mm_row_factor": [0.25, 2.0],
    "mm_coedited_gaba_cr": 0.12, "mm_coedited_factor": [0.5, 1.5],
    "keep_training_width_share": 0.20, "basis_width_hz": 2.0,
    "lipid_ppm": [0.90, 1.30], "lipid_width_hz": [20.0, 40.0], "lipid_phase_rad": 0.3, "lipid_band_ppm": [1.00, 1.80],
    "water_ppm": 4.70, "water_width_hz": [5.0, 20.0], "water_band_ppm": [3.95, 4.50], "water_on_factor": [0.8, 1.2],
    "nuisance_absent_share": 0.25, "cr_align_ppm": 3.03, "cr_align_halfwidth_ppm": 0.10}
ASSUMPTIONS = ("MM line positions, widths, sizes and presence share; co-edited MM size (in vivo GABA/Cr 0.12, MM "
               "about half of GABA+ at TE 68 ms); Voigt split of the extra width; lipid positions, widths and "
               "phase; residual water position, width and phase; absent shares. Measured on the training donors: "
               "NAA FWHM, OFF/ON Cr alignment (shift, phase), excess band maxima for lipid and water.")

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "diagnose_label_preservation.py", "run_matched_five_arm.py", "run_roi_second_quantifier.py",
      "analyse_clean_gaba_slopes.py"))]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def ppm_bin(p: float) -> float:
  return (4.5 - p) / 3.5 * (F - 1)


def lorentz(f0_bin: float, fwhm_hz, sgn: int) -> np.ndarray:
  """Complex Lorentzian (rows x F for array widths) with absorption integral pi (Hz units) per unit amplitude."""
  fw = np.atleast_1d(np.asarray(fwhm_hz, dtype=float))[:, None]
  f = (np.arange(F)[None, :] - f0_bin) * HZ_PER_BIN
  return 1.0 / (fw / 2 + 1j * sgn * f)


def band(lo: float, hi: float) -> np.ndarray:
  return (PPM >= lo) & (PPM <= hi)


def voigt(z: np.ndarray, wl: np.ndarray, wg: np.ndarray) -> np.ndarray:
  """Broaden complex spectra [R, 2, F] by a Voigt kernel (time-domain Lorentzian wl and Gaussian wg, Hz)."""
  k = np.arange(F)
  t = np.minimum(k, F - k) / (F * HZ_PER_BIN)
  w = np.exp(-np.pi * wl[:, None] * t[None, :]) * np.exp(-((np.pi * wg[:, None] * t[None, :]) ** 2) / (4 * np.log(2)))
  return np.fft.fft(np.fft.ifft(z, axis=-1) * w[:, None, :], axis=-1)


def basis_constants(bid: str) -> dict:
  """Absorption convention of the basis NAA singlet and the GABA DIFF integral per unit label."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  receipt = read(DIAGNOSTIC / "receipt.json")
  path = DIAGNOSTIC / f"basis_{bid}.npy"
  require(sha(path) == receipt["input_sha256"][path.name], f"{bid}: diagnostic basis changed")
  basis = np.load(path)
  mets = list(mi.METABOLITES)
  naa = basis[mets.index("NAA"), 0]
  c0 = int(np.argmax(np.abs(naa) * mi.protected_mask(F)))
  best = None
  sl = slice(c0 - 40, c0 + 41)
  for sgn in (1, -1):
    for w in np.linspace(1.0, 4.0, 31):
      shape = lorentz(c0, w, sgn)[0]
      a = np.vdot(shape[sl], naa[sl]) / np.vdot(shape[sl], shape[sl])
      err = np.linalg.norm(naa[sl] - a * shape[sl]) / np.linalg.norm(naa[sl])
      if best is None or err < best[0]:
        best = (err, sgn, w, a)
  err, sgn, w_naa, a_naa = best
  ph = a_naa / abs(a_naa)
  gaba_diff = basis[mets.index("GABA"), 1] - basis[mets.index("GABA"), 0]
  reg = band(2.80, 3.20)
  gaba_int = float((np.conj(ph) * gaba_diff[reg]).real.sum() * HZ_PER_BIN)
  require(err < 0.25 and gaba_int > 0, f"{bid}: basis lineshape fit failed (err {err}, GABA DIFF {gaba_int})")
  return {"basis": basis, "sgn": int(sgn), "ph": complex(ph), "naa_int": float(abs(a_naa) * np.pi),
          "gaba_int": gaba_int, "naa_fit_error": float(err), "naa_fit_fwhm_hz": float(w_naa)}


def bank_complex(a) -> np.ndarray:
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  return lp.complexify(a)


def to_bank(z: np.ndarray) -> np.ndarray:
  return np.stack([z.real, z.imag], axis=2).astype(np.float32)


def donor_measurements(bid: str) -> dict:
  """Training-donor NAA FWHM, OFF/ON Cr alignment and lipid/water band excess (bank convention)."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  mask = mi.protected_mask(F)
  gan = core.CORE / bid / "gan"
  with np.load(gan / "paired_donors.npz") as z:
    raw_off, raw_on, tvi = z["raw_off"], z["raw_on"], np.asarray(z["train_indices"])
  with (gan / "paired_donor_manifest.csv").open(newline="") as f:
    manifest = list(csv.DictReader(f))
  require(all(manifest[i]["role"] == "DONOR_TRAIN" for i in tvi), f"{bid}: non-training donor in train_indices")
  names = [Path(manifest[i]["OFF_path"]).parent.name for i in tvi]
  with QUALITY.open(newline="") as f:
    quality = {r["sample"]: r for r in csv.DictReader(f)}
  fwhm = np.array([float(quality[n]["NAA_FWHM_Hz"]) for n in names])
  pairs = np.stack([raw_off[tvi], raw_on[tvi]], axis=1).astype(np.float64)
  peak = np.hypot(pairs[:, 0, 0, mask], pairs[:, 0, 1, mask]).max(axis=1)
  dz = lp.complexify(mi._mrsnet_order((pairs / peak[:, None, None, None]).astype(np.float32)))
  sim = np.load(core.CORE / bid / "caeq/banks/S_input.npy", mmap_mode="r")
  rows = np.sort(np.random.default_rng(20261203).choice(len(sim), 2000, replace=False))
  sz = lp.complexify(np.asarray(sim[rows]))
  sz = sz / np.abs(sz[:, 0, mask]).max(axis=1)[:, None, None]
  out = {"donors": len(tvi), "naa_fwhm_hz": fwhm}
  for name, (lo, hi) in (("lipid", PARAMS["lipid_band_ppm"]), ("water", PARAMS["water_band_ppm"])):
    b = band(lo, hi)
    d = np.abs(dz[:, 0, b]).max(axis=1)
    s = float(np.median(np.abs(sz[:, 0, b]).max(axis=1)))
    out[f"{name}_donor_band_max"] = d
    out[f"{name}_sim_band_max_median"] = s
    out[f"{name}_excess"] = np.clip(d - s, 0.0, None)
  c = ppm_bin(PARAMS["cr_align_ppm"])
  hw = int(round(PARAMS["cr_align_halfwidth_ppm"] / 3.5 * (F - 1)))
  sl = slice(int(round(c)) - hw, int(round(c)) + hw + 1)
  grid = np.arange(-3.0, 3.0001, 0.05)
  shifts, phases = [], []
  for off, on in zip(dz[:, 0], dz[:, 1]):
    best, best_s = -np.inf, 0.0
    for s in grid:
      cand = lp.shifted(on, -s)
      score = np.abs(np.vdot(off[sl], cand[sl]))
      if score > best:
        best, best_s = score, s
    aligned = lp.shifted(on, -best_s)
    shifts.append(best_s)
    phases.append(float(np.angle(np.vdot(off[sl], aligned[sl]))))
  out["on_shift_bins"] = np.array(shifts)
  out["on_phase_rad"] = np.array(phases)
  # the same alignment measure on simulated rows (no mismatch by construction) as a check of the method
  sshift, sphase = [], []
  for off, on in zip(sz[:100, 0], sz[:100, 1]):
    best, best_s = -np.inf, 0.0
    for s in grid:
      score = np.abs(np.vdot(off[sl], lp.shifted(on, -s)[sl]))
      if score > best:
        best, best_s = score, s
    sshift.append(best_s)
    sphase.append(float(np.angle(np.vdot(off[sl], lp.shifted(on, -best_s)[sl]))))
  out["sim_on_shift_bins"] = np.array(sshift)
  out["sim_on_phase_rad"] = np.array(sphase)
  return out


def row_fits(bid: str, const: dict) -> dict:
  """Per-row shift index, phase, gain (label-preservation model) and bank-unit scale of the clean target."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  banks = core.CORE / bid / "caeq" / "banks"
  targets = np.load(banks / "full_target.npy", mmap_mode="r")
  labels = np.load(banks / "labels_sum.npy").astype(np.float64)
  sim = np.load(banks / "S_input.npy", mmap_mode="r")
  grid = [lp.shifted(const["basis"], s) for s in lp.SHIFT_GRID]
  n = len(targets)
  idx, phi, gain, scale, resid = np.zeros(n, dtype=np.int64), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
  for a in range(0, n, lp.CHUNK):
    sl = slice(a, min(a + lp.CHUNK, n))
    z = lp.complexify(targets[sl])
    i, p, g = lp.fit_rows(z, labels[sl], grid)
    idx[sl], phi[sl], gain[sl] = i, p, g
    model = np.stack([np.einsum("k,kcf->cf", labels[r], grid[i[r - a]]) for r in range(sl.start, sl.stop)])
    model *= (g * np.exp(1j * p))[:, None, None]
    resid[sl] = np.sqrt((np.abs(z - model) ** 2).sum((1, 2)) / (np.abs(z) ** 2).sum((1, 2)))
    s = lp.complexify(sim[sl])
    scale[sl] = np.einsum("rcf,rcf->r", z.conj(), s).real / np.einsum("rcf,rcf->r", z.conj(), z).real
  return {"idx": idx, "phi": phi, "gain": gain, "scale": scale, "resid": resid, "labels": labels,
          "shift_bins": lp.SHIFT_GRID[idx]}


def draws(bid: str, record: dict, n: int, donors: dict) -> dict:
  """All per-row random parameters of a block (seeded from the block's split seed)."""
  rng = np.random.default_rng(core.derived_seed(record["split_seed"], "mmn-augmentation"))
  P = PARAMS
  d = {"mm_present": rng.random(n) < P["mm_present_share"],
       "mm_width": rng.uniform(*P["mm_width_hz"], n),
       "mm_line_factor": rng.uniform(*P["mm_line_factor"], (n, len(P["mm_lines_ppm"]))),
       "mm_row_factor": rng.uniform(*P["mm_row_factor"], n),
       "mm_coedited_factor": rng.uniform(*P["mm_coedited_factor"], n),
       "keep_width": rng.random(n) < P["keep_training_width_share"],
       "target_fwhm": rng.choice(donors["naa_fwhm_hz"], n),
       "lorentz_fraction": rng.random(n),
       "on_shift": rng.choice(donors["on_shift_bins"], n),
       "on_phase": rng.choice(donors["on_phase_rad"], n),
       "lipid_present": rng.random(n) >= P["nuisance_absent_share"],
       "lipid_target": rng.choice(donors["lipid_excess"], n),
       "lipid_width": rng.uniform(*P["lipid_width_hz"], n),
       "lipid_phase": rng.uniform(-P["lipid_phase_rad"], P["lipid_phase_rad"], n),
       "water_present": rng.random(n) >= P["nuisance_absent_share"],
       "water_target": rng.choice(donors["water_excess"], n),
       "water_width": rng.uniform(*P["water_width_hz"], n),
       "water_phase": rng.uniform(0.0, 2 * np.pi, n),
       "water_on_factor": rng.uniform(*P["water_on_factor"], n)}
  dw = np.where(d["keep_width"], 0.0, np.clip(d["target_fwhm"] - P["basis_width_hz"], 0.0, None))
  wl = d["lorentz_fraction"] * dw
  wg = np.sqrt(np.clip((dw - 0.5346 * wl) ** 2 - 0.2166 * wl ** 2, 0.0, None))
  d["extra_width"], d["wl"], d["wg"] = dw, wl, wg
  return d


def mm_rows(rows: np.ndarray, fits: dict, const: dict, d: dict) -> np.ndarray:
  """MM content [R, 2, F] (OFF, ON) in bank units for the given rows."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  mets = list(mi.METABOLITES)
  lab = fits["labels"][rows]
  sgn, ph = const["sgn"], const["ph"]
  width = d["mm_width"][rows]
  off = np.zeros((len(rows), F), complex)
  for j, p in enumerate(PARAMS["mm_lines_ppm"]):
    amp = PARAMS["mm_line_share_of_naa"] * lab[:, mets.index("NAA")] * const["naa_int"] / np.pi
    amp = amp * d["mm_line_factor"][rows, j] * d["mm_row_factor"][rows]
    off += amp[:, None] * lorentz(ppm_bin(p), width, sgn) * ph
  co = PARAMS["mm_coedited_gaba_cr"] * lab[:, mets.index("Cr")] * const["gaba_int"] / np.pi * d["mm_coedited_factor"][rows]
  diff = co[:, None] * lorentz(ppm_bin(3.00), width, sgn) * ph
  out = np.stack([off, off + diff], axis=1)
  out = np.stack([lp.shifted(o, float(s)) for o, s in zip(out, fits["shift_bins"][rows])])
  amp = (fits["scale"][rows] * fits["gain"][rows] * np.exp(1j * fits["phi"][rows]))
  out *= amp[:, None, None]
  out[~d["mm_present"][rows] | (fits["resid"][rows] > 0.20)] = 0.0
  return out


def line_scaled(f0_ppm: float, width: np.ndarray, phase: np.ndarray, target: np.ndarray, peak: np.ndarray,
                band_ppm, sgn: int) -> np.ndarray:
  """Lorentzian rows [R, F] scaled so that max |.| over the band equals target x peak."""
  shape = lorentz(ppm_bin(f0_ppm), width, sgn) * np.exp(1j * phase)[:, None]
  bm = np.abs(shape[:, band(*band_ppm)]).max(axis=1)
  return shape * (target * peak / np.maximum(bm, 1e-30))[:, None]


def nuisance_rows(rows: np.ndarray, clean: np.ndarray, mm: np.ndarray, fits: dict, const: dict, d: dict) -> np.ndarray:
  """mismatch_ON(broaden(clean + MM) + lipid + water) for the given rows, bank units."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  mask = mi.protected_mask(F)
  z = voigt(clean + mm, d["wl"][rows], d["wg"][rows])
  peak = np.abs(clean[:, 0, mask]).max(axis=1)
  sgn = const["sgn"]
  base_phase = fits["phi"][rows] + np.angle(const["ph"])
  lip = np.zeros((len(rows), F), complex)
  for p in PARAMS["lipid_ppm"]:
    lip += line_scaled(p, d["lipid_width"][rows], base_phase + d["lipid_phase"][rows], d["lipid_target"][rows] / 2,
                       peak, PARAMS["lipid_band_ppm"], sgn)
  lip[~d["lipid_present"][rows]] = 0.0
  wat = line_scaled(PARAMS["water_ppm"], d["water_width"][rows], d["water_phase"][rows], d["water_target"][rows],
                    peak, PARAMS["water_band_ppm"], sgn)
  wat[~d["water_present"][rows]] = 0.0
  z[:, 0] += lip + wat
  z[:, 1] += lip + wat * d["water_on_factor"][rows][:, None]
  on = np.stack([lp.shifted(o, float(s)) for o, s in zip(z[:, 1], d["on_shift"][rows])])
  z[:, 1] = on * np.exp(1j * d["on_phase"][rows])[:, None]
  return z


def label_check(bid: str, names: dict, fits: dict, const: dict) -> dict:
  """Label-preservation projection (JOINT, full band) of each new bank on the diagnostic's analysis rows.

  Uses the diagnostic's saved basis and the row fits of this run (the diagnostic's model), and its
  analysis-row rule (seeded subsample of the well-fitted rows).
  """
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  base = core.CORE / bid / "caeq" / "banks"
  comp = {"grid": [lp.shifted(const["basis"], s) for s in lp.SHIFT_GRID], "idx": fits["idx"], "phi": fits["phi"],
          "gain": fits["gain"], "scale": fits["scale"], "labels": fits["labels"]}
  good = np.flatnonzero(fits["resid"] <= lp.MAX_FIT_RESIDUAL)
  rows = np.sort(np.random.default_rng(20261201).choice(good, size=min(lp.ANALYSIS_ROWS, len(good)), replace=False))
  full = np.ones(F, dtype=bool)
  poly = lp.legendre(full, F)
  out = {}
  for name, (aug, ref) in names.items():
    a = np.load(aug, mmap_mode="r")
    r = np.load(base / ref, mmap_mode="r")
    xs = []
    for k in range(0, len(rows), lp.CHUNK):
      rr = rows[k:k + lp.CHUNK]
      inc = lp.complexify(a[rr]) - lp.complexify(r[rr])
      x, _ = lp.project(lp.view_features(inc, "JOINT"), lp.view_features(lp.row_columns(comp, rr), "JOINT"), full, poly)
      xs.append(x)
    x = np.concatenate(xs)
    out[name] = {m: float(np.median(x[:, j])) for j, m in enumerate(lp.METABOLITES)}
  return out


def freeze(root: Path) -> None:
  """Donor measurements, per-row draws, the four banks per block, CAEQ folders and FCNN cells; CPU only."""
  from models.cyclegan import matched_inputs as mi
  require(root == MMN.resolve() and not (root / "launch.json").exists(), "MM/nuisance run already frozen")
  core_launch = read(core.CORE / "launch.json")
  mask = mi.protected_mask(F)
  fcnn_cells, report = {}, {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    const = basis_constants(bid)
    donors = donor_measurements(bid)
    fits = row_fits(bid, const)
    core_caeq = core.CORE / bid / "caeq"
    accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    for name in ("S_input.npy", "G_input.npy", "full_target.npy", "labels_sum.npy"):
      require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
    S = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
    G = np.load(core_caeq / "banks/G_input.npy", mmap_mode="r")
    T = np.load(core_caeq / "banks/full_target.npy", mmap_mode="r")
    n = len(S)
    d = draws(bid, record, n, donors)
    caeq = MMN / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    out = {arm: np.lib.format.open_memmap(caeq / "banks" / f"{letter}_input.npy", mode="w+", dtype=np.float32,
                                          shape=S.shape) for arm, (_, letter) in ARMS.items()}
    stats = {"mm_absorption_share_of_off_peak": [], "nuisance_rel_change": [], "n_rescale": [], "window_area_ratio": []}
    for a0 in range(0, n, 200):
      rows = np.arange(a0, min(a0 + 200, n))
      s = bank_complex(S[rows])
      g = bank_complex(G[rows])
      clean = bank_complex(T[rows]) * fits["scale"][rows][:, None, None]
      mm = mm_rows(rows, fits, const, d)
      nz = nuisance_rows(rows, clean, mm, fits, const, d)
      peak = np.abs(s[:, 0, mask]).max(axis=1)
      k = peak / np.abs((s - clean + nz)[:, 0, mask]).max(axis=1)
      for arm, (base_letter, _) in ARMS.items():
        base = s if base_letter == "S" else g
        row = base + mm if arm.endswith("_MM") else (base - clean + nz) * k[:, None, None]
        require(np.isfinite(row).all(), f"{bid}/{arm}: nonfinite rows")
        out[arm][rows] = to_bank(row)
      br = voigt(clean, d["wl"][rows], d["wg"][rows])
      area = lambda x: np.abs((x[:, 0] * np.conj(const["ph"]) * np.exp(-1j * fits["phi"][rows])[:, None]).real[:, mask].sum(axis=1))
      stats["n_rescale"].append(k)
      stats["window_area_ratio"].append(area(br) / np.maximum(area(clean), 1e-30))
      stats["mm_absorption_share_of_off_peak"].append(np.abs(mm[:, 0]).max(axis=1) / peak)
      stats["nuisance_rel_change"].append(np.linalg.norm((nz - clean).reshape(len(rows), -1), axis=1)
                                          / np.linalg.norm(clean.reshape(len(rows), -1), axis=1))
    for arr in out.values():
      arr.flush()
    del out
    # the MM arms differ from their base by exactly the MM rows; the N arms keep the base's non-clean part
    chk = np.random.default_rng(1).choice(n, 50, replace=False)
    mmc = mm_rows(chk, fits, const, d)
    for arm, (base_letter, letter) in ARMS.items():
      new = bank_complex(np.load(caeq / "banks" / f"{letter}_input.npy", mmap_mode="r")[chk])
      base = bank_complex((S if base_letter == "S" else G)[chk])
      if arm.endswith("_MM"):
        err = np.abs(new - base - mmc).max() / np.abs(base).max()
        require(err < 1e-5, f"{bid}/{arm}: MM rows not base + MM ({err})")
    for name in ("full_target.npy", "labels_sum.npy"):
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    np.savez(MMN / bid / "draws.npz", **{k: v for k, v in d.items()},
             **{f"fit_{k}": v for k, v in fits.items() if k != "labels"})
    np.savez(MMN / bid / "donor_measurements.npz", **{k: np.asarray(v) for k, v in donors.items()})
    labels_check = label_check(bid, {
        "Simulation_MM vs S": (caeq / "banks/A_input.npy", "S_input.npy"),
        "GAN_e_MM vs G": (caeq / "banks/C_input.npy", "G_input.npy"),
        "Simulation_N vs S": (caeq / "banks/D_input.npy", "S_input.npy"),
        "GAN_e_N vs G": (caeq / "banks/F_input.npy", "G_input.npy"),
        "GAN_e (core) vs S": (core_caeq / "banks/G_input.npy", "S_input.npy")}, fits, const)
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    rep = {"rows": n, "basis_naa_fit_error": const["naa_fit_error"], "basis_naa_fwhm_hz": const["naa_fit_fwhm_hz"],
           "rows_unfitted_no_mm": int((fits["resid"] > 0.20).sum()), "mm_present": int(d["mm_present"].sum()),
           "donors": donors["donors"],
           "donor_naa_fwhm_hz_p5_p50_p95": np.percentile(donors["naa_fwhm_hz"], [5, 50, 95]).round(2).tolist(),
           "donor_on_shift_bins_p5_p50_p95": np.percentile(donors["on_shift_bins"], [5, 50, 95]).round(3).tolist(),
           "donor_on_phase_rad_p5_p50_p95": np.percentile(donors["on_phase_rad"], [5, 50, 95]).round(3).tolist(),
           "sim_on_shift_bins_p5_p50_p95": np.percentile(donors["sim_on_shift_bins"], [5, 50, 95]).round(3).tolist(),
           "sim_on_phase_rad_p5_p50_p95": np.percentile(donors["sim_on_phase_rad"], [5, 50, 95]).round(3).tolist(),
           "donor_lipid_excess_p5_p50_p95": np.percentile(donors["lipid_excess"], [5, 50, 95]).round(4).tolist(),
           "donor_water_excess_p5_p50_p95": np.percentile(donors["water_excess"], [5, 50, 95]).round(4).tolist(),
           "sim_band_max_median": {"lipid": donors["lipid_sim_band_max_median"], "water": donors["water_sim_band_max_median"]},
           "extra_width_hz_p5_p50_p95": np.percentile(d["extra_width"], [5, 50, 95]).round(2).tolist(),
           "mm_max_over_off_peak_p50_p95_of_present": np.percentile(
               np.concatenate(stats["mm_absorption_share_of_off_peak"])[d["mm_present"]], [50, 95]).round(4).tolist(),
           "nuisance_rel_change_p50_p95": np.percentile(np.concatenate(stats["nuisance_rel_change"]), [50, 95]).round(4).tolist(),
           "n_rescale_p5_p50_p95": np.percentile(np.concatenate(stats["n_rescale"]), [5, 50, 95]).round(3).tolist(),
           "broadening_window_area_ratio_p5_p50_p95": np.percentile(np.concatenate(stats["window_area_ratio"]), [5, 50, 95]).round(4).tolist(),
           "label_projection_note": "N arms: the projection's basis model has no broadening, so its coefficients are not "
                                    "label changes; the window area ratio of the broadened clean signal is the check",
           "label_projection_median_JOINT_full": labels_check}
    report[bid] = rep
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_MMN_ACCEPTED", "artifact_sha256": artifacts,
                                                  "core_sha256": {k: accepted_core[k] for k in (
                                                      "S_input.npy", "G_input.npy", "full_target.npy", "labels_sum.npy")},
                                                  "report": rep})
    inputs = {str(caeq / "banks" / k): h for k, h in artifacts.items()}
    inputs |= {str(caeq / k): sha(caeq / k) for k in ("membership_labels.npz", "benchmark_native.npz")}
    phantom = core.CORE / bid / "phantom_full.npy"
    inputs[str(phantom)] = sha(phantom)
    write(caeq / "launch.json", {"status": "CLEAN_CORE_MMN_CAEQ_FROZEN", "block": record,
                                 "arms": {letter: arm for arm, (_, letter) in ARMS.items()},
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    for arm, (_, letter) in ARMS.items():
      paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": caeq / "banks" / "labels_sum.npy",
               "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
      fcnn_cells[f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                    "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (MMN / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    print(f"[mmn-freeze] {bid}: {rep}", flush=True)
  write(MMN / "fcnn/launch.json", {"status": "CLEAN_CORE_MMN_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                   "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(), "cells": fcnn_cells})
  write(MMN / "launch.json", {"status": "CLEAN_CORE_MMN_FROZEN", "core_launch_sha256": sha(core.CORE / "launch.json"),
                              "design": __doc__, "parameters": PARAMS, "assumptions": ASSUMPTIONS,
                              "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in FAMILIES.items()},
                              "report": report, "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit; initial weights must match the core block's file."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = MMN / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = MMN / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(MMN / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on this run's folder)."""
  own = MMN / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  phantom = MMN / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  core.caeq_cell(MMN, bid, letter, repeat)


def arm_glob(q: str, arm: str) -> str:
  """Official-file glob (formatted with block and repeat) of an arm of this run or of the core."""
  if arm in CORE_LETTER:
    if q == "FCNN":
      return str(core.CORE / "fcnn/{block}" / arm / "Q{repeat}/attempt*" / core.OFFICIAL)
    return str(core.CORE / "{block}/caeq/CAEQ/Q{repeat}" / CORE_LETTER[arm] / core.OFFICIAL)
  if q == "FCNN":
    return str(MMN / "fcnn/{block}" / arm / "Q{repeat}/attempt*" / core.OFFICIAL)
  return str(MMN / "{block}/caeq/CAEQ/Q{repeat}" / LETTER[arm] / core.OFFICIAL)


def fit_folders(q: str, arm: str) -> list:
  """3 x 5 official-output folders of an arm (FCNN: the attempt its evaluation_completion.json names)."""
  out = []
  for b in core.BLOCKS:
    row = []
    for r in core.REPEATS:
      if q == "FCNN":
        cell = (core.CORE if arm in CORE_LETTER else MMN) / "fcnn" / b / arm / f"Q{r}"
        folder = cell / read(cell / "evaluation_completion.json")["attempt"]
      else:
        folder = (core.CORE / b / "caeq/CAEQ" / f"Q{r}" / CORE_LETTER[arm] if arm in CORE_LETTER
                  else MMN / b / "caeq/CAEQ" / f"Q{r}" / LETTER[arm])
      require((folder / core.OFFICIAL).is_file(), f"{folder}: no official file")
      row.append(folder)
    out.append(row)
  return out


def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of the MM and nuisance arms against the core arms."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  error_files, by = {}, {}
  for q in ("FCNN", "CAEQ"):
    for arm in (*CORE_LETTER, *ARMS):
      folders = fit_folders(q, arm)
      error_files.update({str(f / core.OFFICIAL): sha(f / core.OFFICIAL) for row in folders for f in row})
      by[f"{q}_{arm}"] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])
  for b in core.BLOCKS:
    for r in core.REPEATS:
      for kind, here, there in (("FCNN", MMN / "fcnn" / b, core.CORE / "fcnn" / b),
                                ("CAEQ", MMN / b / "caeq", core.CORE / b / "caeq")):
        mine, theirs = here / f"Q{r}_initial_weights.json", there / f"Q{r}_initial_weights.json"
        require(read(mine)["sha256"] == read(theirs)["sha256"], f"{kind} {b} Q{r}: initial weights differ from core")
  families = {f"{q}_{name}": [(f"{q}_{a}", f"{q}_{c}") for a, c in pairs] for q in ("FCNN", "CAEQ")
              for name, pairs in FAMILIES.items()}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = MMN / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_MMN_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": error_files})
  tests = {}
  for family, pairs in families.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{c}" for a, c in pairs]
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      holm, running = np.empty(len(p)), 0.0
      for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        holm[i] = running
      for n, raw_p, adj in zip(names, p, holm, strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"method": "exact two-sided Wilcoxon on the ten experiment means; Holm within "
                                               "family and endpoint", "tests": tests})
  write(out / "analysis_complete.json", {"status": "CLEAN_CORE_MMN_ANALYSIS_COMPLETE"})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def slopes() -> None:
  """GABA slopes of the new arms with the families of the analysis (analyse_clean_gaba_slopes)."""
  args = [sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(MMN / "gaba_slopes"), "--s2r", str(S2R_LCMODEL)]
  for q in ("FCNN", "CAEQ"):
    for arm in ARMS:
      fam = "MM" if arm.endswith("_MM") else "N"
      args += ["--arm", f"{q}_{arm}:{q}_mmn_{fam}:{arm_glob(q, arm)}"]
    for name, pairs in FAMILIES.items():
      for a, c in pairs:
        args += ["--contrast", f"{q}_mmn_{name}:{q}_{a}:{q}_{c}"]
  subprocess.run(args, check=True)


def invivo() -> None:
  """Descriptive GABA/Cr of each block's TE 68 ms validation donors with the new and the core 10K models."""
  from models.cyclegan import matched_inputs as mi
  mask = mi.protected_mask(F)
  subjects = {}
  with (LCMODEL_INPUTS / "biggaba_subject_results.csv").open(newline="") as f:
    for r in csv.DictReader(f):
      subjects[(r["site"], r["subject"])] = r
  rows = []
  for bi, bid in enumerate(core.BLOCKS):
    gan = core.CORE / bid / "gan"
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    with np.load(gan / "paired_donors.npz") as z:
      raw_off, raw_on, dvi = z["raw_off"], z["raw_on"], np.asarray(z["validation_indices"])
    with (gan / "paired_donor_manifest.csv").open(newline="") as f:
      manifest = list(csv.DictReader(f))
    take = [i for i in dvi if Path(manifest[i]["OFF_path"]).parent.name.endswith("_GABA_68")]
    require(all(manifest[i]["role"] == "DONOR_VALIDATION" for i in take), f"{bid}: non-validation donor")
    pairs = np.stack([raw_off[take], raw_on[take]], axis=1).astype(np.float32)
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      ratio = d["pair0_ratio"]
    factor = np.random.default_rng(core.derived_seed(record["challenge_seed"], "invivo")).choice(ratio, size=len(take))
    divisor = np.hypot(pairs[:, 0, 0, mask], pairs[:, 0, 1, mask]).max(axis=1).astype(np.float64) * factor
    full = mi._mrsnet_order((pairs.astype(np.float64) / divisor[:, None, None, None]).astype(np.float32))
    preds = {}
    for q in ("FCNN", "CAEQ"):
      for arm in (*CORE_LETTER, *ARMS):
        seeds = []
        for folder in fit_folders(q, arm)[bi]:
          if q == "FCNN":
            from mrsnet.fcnn import FoundationalCNN
            seeds.append(FoundationalCNN.load(str(folder)).predict(full))
          else:
            from mrsnet.ae_quantifier import AutoencoderQuantifier
            seeds.append(AutoencoderQuantifier.load(str(folder)).predict(full, verbose=0))
        preds[f"{q}_{arm}"] = np.mean(seeds, axis=0)
    for k, i in enumerate(take):
      name = Path(manifest[i]["OFF_path"]).parent.name
      site, subject = name.split("_")[0] + "_MP", name.split("_")[2]
      lc = subjects.get((site, subject), {})
      row = {"block": bid, "acquisition": name, "vendor": name[0], "LCModel_gaba_cr": lc.get("gaba_cr", ""),
             "LCModel_QC": lc.get("qc_pass", "")}
      for model, p in preds.items():
        cr, gaba, _gln, glu, _naa = p[k]
        row[f"{model}_GABA_over_Cr"] = float(gaba / cr) if cr > 0 else float("nan")
        row[f"{model}_Glu_over_Cr"] = float(glu / cr) if cr > 0 else float("nan")
      rows.append(row)
  out = MMN / "invivo"
  out.mkdir(parents=True, exist_ok=True)
  with (out / "invivo_predictions.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  summary = {}
  for model in [k[: -len("_GABA_over_Cr")] for k in rows[0] if k.endswith("_GABA_over_Cr")]:
    for v in "GPS":
      sel = [r for r in rows if r["vendor"] == v]
      ok = [r for r in sel if r["LCModel_QC"] == "1" and r["LCModel_gaba_cr"] not in ("", "nan")]
      net = np.array([r[f"{model}_GABA_over_Cr"] for r in sel], dtype=float)
      pn = np.array([r[f"{model}_GABA_over_Cr"] for r in ok], dtype=float)
      pl = np.array([float(r["LCModel_gaba_cr"]) for r in ok])
      summary[f"{model}/{v}"] = {"acquisitions": len(sel), "network_GABA_over_Cr_median": float(np.nanmedian(net)),
                                 "network_GABA_over_Cr_CV": float(np.nanstd(net) / np.nanmean(net)),
                                 "LCModel_QC_pairs": len(ok), "LCModel_GABA_over_Cr_median": float(np.median(pl)) if len(pl) else None,
                                 "pearson_with_LCModel_GABA_Cr": float(np.corrcoef(pn, pl)[0, 1]) if len(ok) > 2 else None}
  write(out / "summary.json", {"status": "CLEAN_CORE_MMN_INVIVO_DESCRIPTIVE", "no_ground_truth": True,
                               "donors": "TE 68 ms DONOR_VALIDATION of each block only", "per_model_vendor": summary,
                               "source_sha256": code_hashes()})


def steps():
  """Scheduler steps: fits, then analysis, slopes and in vivo."""
  base = "outputs/cycle_gan_run/clean_core_mmn_20261203_v1"
  me = A + "run_clean_core_mmn"
  s = [whole("mmn-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_mmn freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for arm, (_, letter) in ARMS.items():
        s.append(whole(f"mmn-fcnn:{b}/{arm}/Q{q}", ("mmn-freeze",), py(me, "fcnn", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{base}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
        s.append(whole(f"mmn-caeq:{b}/{letter}/Q{q}", ("mmn-freeze",), py(me, "caeq", "--block", b, "--arm", letter, "--repeat", q),
                       ((f"{base}/{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json", None),)))
  cells = tuple(st.name for st in s if st.name != "mmn-freeze")
  s.append(whole("mmn-analyse", cells, py(me, "analyse"), ((f"{base}/analysis/analysis_complete.json", None),), gpu=False))
  s.append(whole("mmn-slopes", cells, py(me, "slopes"), ((f"{base}/gaba_slopes/receipt.json", None),), gpu=False))
  s.append(whole("mmn-invivo", cells, py(me, "invivo"), ((f"{base}/invivo/summary.json", None),)))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "caeq", "analyse", "slopes", "invivo"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(MMN.resolve())
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  elif args.stage == "analyse":
    analyse()
  elif args.stage == "slopes":
    slopes()
  else:
    invivo()
