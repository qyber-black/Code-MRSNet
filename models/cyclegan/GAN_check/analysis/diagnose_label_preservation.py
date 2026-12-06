#!/usr/bin/env python3
#
# diagnose_label_preservation.py - MRSNet - does an augmentation change the metabolite signal its labels describe?
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Concentration preservation of the clean-rerun training banks (CPU only, no training).

Every augmented bank is the Simulation bank of the same rows plus an increment D (same rows, same
matched divisor). If D contains metabolite signal, the row's labels no longer describe its spectrum.
This script estimates, per row and metabolite, the concentration change D implies:

1. Basis. The clean targets (full_target.npy, noise-free, OFF peak 1 per row) are modelled as
   T_r = g_r exp(i phi_r) shift(sum_m l_rm B_m, delta_r), with l the sum-normalised labels, a fixed
   complex OFF/ON basis B_m per metabolite, and a per-row gain, zero-order phase and frequency shift
   (sub-bin, shared by OFF and ON). B, g, phi, delta are fitted by alternating least squares on a
   subset of rows; then g, phi, delta are fitted for every row with B fixed. Rows the model does
   not fit (relative residual > MAX_FIT_RESIDUAL) are excluded and counted.
2. Bank units. The clean part of the Simulation bank row is c_r T_r, c_r = <S_r, T_r> / <T_r, T_r>.
3. Projection. For each row, columns C_rm = c_r g_r exp(i phi_r) l_rm shift(B_m, delta_r) are the
   row's own metabolite components in bank units, so the least-squares coefficient x_rm of D on
   [C_r1..C_r5, baseline] is the implied relative concentration change (0.05 = +5%). Nuisance
   columns are Legendre polynomials of degree <= 3 per channel and real/imaginary lane. Views: OFF,
   ON, DIFF (ON - OFF) and JOINT (OFF and ON together); regions: inside the reference windows,
   outside, full band. A metabolite is reported in a view/region only if its basis carries at least
   MIN_ENERGY_FRACTION of its view energy there (otherwise the coefficient is not identifiable).
4. Labels. From the JOINT full-band coefficients, l'_rm = l_rm (1 + x_rm) / sum_k l_rk (1 + x_rk);
   the label change is l' - l (absolute, in label units).
5. Validation. Synthetic increments of +10% NAA and +5% GABA added to Simulation rows must be
   recovered in every view where those metabolites are identifiable, and the arms' outside-window
   coefficients of the Gaussian and smooth controls are reported as near-zero references.

Arms: masked arms (window and width banks) are compared with the Simulation bank under the same
mask, inside that mask only. Arms whose banks do not exist yet are listed as pending; rerun the
script when they exist (the outputs are rewritten, never appended).

  cd code-mrsnet/outputs/cycle_gan_run
  python -m models.cyclegan.GAN_check.analysis.diagnose_label_preservation \
      --runs . --out clean_core_20261130_v1/label_preservation
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
VIEWS = ("OFF", "ON", "DIFF", "JOINT")
REGIONS = ("inside", "outside", "full")
MAX_FIT_RESIDUAL = 0.20
MIN_ENERGY_FRACTION = 0.02
SHIFT_GRID = np.arange(-10.0, 10.001, 0.25)
BASIS_ROWS = 3000
BASIS_ITERATIONS = 16
CHUNK = 200
POLY_DEGREE = 3
ANALYSIS_ROWS = 2000  # seeded subsample of well-fitted rows per block for the projections

# arm -> (root, bank, reference bank, mask name or None); paths relative to --runs
ARMS = {
  "Paste_e": ("clean_core_20261130_v1", "P", "S", None),
  "GAN_e": ("clean_core_20261130_v1", "G", "S", None),
  "Paste_e_simDIFF": ("clean_core_20261130_v1", "Q", "S", None),
  "GAN_e_simDIFF": ("clean_core_20261130_v1", "K", "S", None),
  "Paste_ROI": ("clean_core_20261130_v1", "E", "B", "W10"),
  "Gaussian_outer": ("clean_core_controls_20261130_v1", "X", "S", None),
  "Texture_only": ("clean_core_controls_20261130_v1", "T", "S", None),
  "Smooth_outer": ("clean_core_outside_20261201_v1", "M", "S", None),
  "Residual_outer": ("clean_core_residual_20261201_v1", "R", "S", None),
  "Paste_pair": ("clean_core_paired_20261201_v1", "Y", "S", None),
  "Paste_e_W05": ("clean_core_width_20261201_v1/W05", "P", "S", "W05"),
  "Paste_e_W15": ("clean_core_width_20261201_v1/W15", "P", "S", "W15"),
  "Paste_e_W20": ("clean_core_width_20261201_v1/W20", "P", "S", "W20"),
  "Joint_J": ("clean_core_channels_20261201_v1", "J", "S", None),
  "Guided_H": ("clean_core_channels_20261201_v1", "H", "S", None),
  "Preserving_L": ("clean_core_channels_20261201_v1", "L", "S", None),
  "Dose_U": ("clean_core_channels_20261201_v1", "U", "S", None),
  "Dose_V": ("clean_core_channels_20261201_v1", "V", "S", None),
}
CORE = "clean_core_20261130_v1"
# channel banks are complete only once their export receipt exists (U and V come with L)
EXPORT_RECEIPT = {"J": "J_export.json", "H": "H_export.json", "L": "L_export.json", "U": "L_export.json",
                  "V": "L_export.json"}


def sha256(path):
  """Hex sha256 of a file."""
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for block in iter(lambda: f.read(1 << 24), b""):
      h.update(block)
  return h.hexdigest()


def masks(n):
  """Reference-window masks W05/W10/W15/W20 on an n-bin grid."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
  out = {"W10": mi.protected_mask(n)}
  for name in ("W05", "W15", "W20"):
    out[name] = width.arm_mask(name)
  return out


def complexify(a):
  """[row, OFF/ON, re/im, f] float -> [row, OFF/ON, f] complex128."""
  a = np.asarray(a, dtype=np.float64)
  return a[:, :, 0] + 1j * a[:, :, 1]


def shifted(spec, d):
  """Shift spectra along the last axis by d bins (sub-bin, via a time-domain phase ramp)."""
  n = spec.shape[-1]
  ramp = np.exp(-2j * np.pi * d * np.arange(n) / n)
  return np.fft.fft(np.fft.ifft(spec, axis=-1) * ramp, axis=-1)


def fit_rows(z, lab, basis_by_shift):
  """Per-row shift index, phase and gain maximising the normalised correlation with the model."""
  r = len(z)
  best = np.full(r, -np.inf)
  idx = np.zeros(r, dtype=np.int64)
  phi = np.zeros(r)
  gain = np.zeros(r)
  for j, bj in enumerate(basis_by_shift):
    m = np.einsum("rk,kcf->rcf", lab, bj)
    c = np.einsum("rcf,rcf->r", m.conj(), z)
    nn = np.einsum("rcf,rcf->r", m.conj(), m).real
    score = np.abs(c) / np.sqrt(nn)
    upd = score > best
    best[upd], idx[upd] = score[upd], j
    phi[upd], gain[upd] = np.angle(c[upd]), (np.abs(c) / nn)[upd]
  return idx, phi, gain


def estimate_basis(targets, labels, rng):
  """Estimate a fixed complex basis [5, 2, F] with per-row shift/phase/gain by alternating least squares."""
  rows = rng.choice(len(targets), size=min(BASIS_ROWS, len(targets)), replace=False)
  rows.sort()
  z = complexify(targets[rows])
  lab = labels[rows].astype(np.float64)
  n, f = z.shape[0], z.shape[-1]
  d, phi, g = np.zeros(n), np.zeros(n), np.ones(n)
  for _ in range(BASIS_ITERATIONS):
    aligned = shifted(z * np.exp(-1j * phi)[:, None, None], -d[:, None, None]) / g[:, None, None]
    basis = np.linalg.lstsq(lab, aligned.reshape(n, -1), rcond=None)[0].reshape(5, 2, f)
    grid = [shifted(basis, s) for s in SHIFT_GRID]
    idx, phi, g = fit_rows(z, lab, grid)
    d = SHIFT_GRID[idx]
  return basis


def legendre(region_bins, n_bins):
  """Legendre polynomials of degree <= POLY_DEGREE over the region, zero elsewhere."""
  x = np.zeros(n_bins)
  pos = np.flatnonzero(region_bins)
  x[pos] = np.linspace(-1, 1, len(pos))
  cols = [np.polynomial.legendre.Legendre.basis(k)(x) * region_bins for k in range(POLY_DEGREE + 1)]
  return np.stack(cols)  # [deg+1, F]


def view_features(comp, view):
  """Select the view: comp [..., 2, F] complex -> [..., channels, F] complex for the view."""
  if view == "OFF":
    return comp[..., 0:1, :]
  if view == "ON":
    return comp[..., 1:2, :]
  if view == "DIFF":
    return comp[..., 1:2, :] - comp[..., 0:1, :]
  return comp


def project(inc, cols, region, poly):
  """Least-squares coefficients of inc [R, ch, F] on cols [R, 5, ch, F] plus baseline, inside region.

  Real formulation: features are the real and imaginary lanes of every channel in the region.
  Returns x [R, 5] and the per-metabolite column energy [R, 5] in the region.
  """
  r, ch = inc.shape[0], inc.shape[1]
  sel = np.flatnonzero(region)
  y = np.concatenate([inc[:, :, sel].real, inc[:, :, sel].imag], axis=1).reshape(r, -1)
  mcols = np.concatenate([cols[:, :, :, sel].real, cols[:, :, :, sel].imag], axis=2).reshape(r, 5, -1)
  nuis = []
  p = poly[:, sel]
  for lane in range(2 * ch):
    block = np.zeros((p.shape[0], 2 * ch, len(sel)))
    block[:, lane] = p
    nuis.append(block.reshape(p.shape[0], -1))
  nuis = np.concatenate(nuis)  # [n_nuis, features]
  x_all = np.concatenate([mcols, np.broadcast_to(nuis, (r, *nuis.shape))], axis=1)  # [R, k, feat]
  gram = np.einsum("rkf,rlf->rkl", x_all, x_all)
  rhs = np.einsum("rkf,rf->rk", x_all, y)
  gram += 1e-12 * np.trace(gram, axis1=1, axis2=2)[:, None, None] * np.eye(gram.shape[1])
  coef = np.linalg.solve(gram, rhs[..., None])[..., 0]
  energy = np.einsum("rkf,rkf->rk", mcols, mcols)
  return coef[:, :5], energy


_CACHE = {}


def block_components(root, block, rng, log):
  """Basis, per-row fits and bank-unit scale for one block."""
  banks = root / CORE / block / "caeq" / "banks"
  targets = np.load(banks / "full_target.npy", mmap_mode="r")
  labels = np.load(banks / "labels_sum.npy").astype(np.float64)
  sim = np.load(banks / "S_input.npy", mmap_mode="r")
  t0 = time.time()
  key = (sha256(banks / "full_target.npy"), sha256(banks / "labels_sum.npy"))
  if key in _CACHE:
    comp = dict(_CACHE[key])
    scale = np.zeros(len(targets))
    for a in range(0, len(targets), CHUNK):
      sl = slice(a, min(a + CHUNK, len(targets)))
      z, s = complexify(targets[sl]), complexify(sim[sl])
      scale[sl] = np.einsum("rcf,rcf->r", z.conj(), s).real / np.einsum("rcf,rcf->r", z.conj(), z).real
    comp["scale"] = scale
    log(f"{block}: clean targets identical to an earlier block; reused basis and row fits, new scale")
    return comp
  basis = estimate_basis(targets, labels, rng)
  grid = [shifted(basis, s) for s in SHIFT_GRID]
  n = len(targets)
  idx = np.zeros(n, dtype=np.int64)
  phi, gain, scale, resid = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
  for a in range(0, n, CHUNK):
    sl = slice(a, min(a + CHUNK, n))
    z = complexify(targets[sl])
    i, p, g = fit_rows(z, labels[sl], grid)
    idx[sl], phi[sl], gain[sl] = i, p, g
    model = np.stack([np.einsum("k,kcf->cf", labels[r], grid[i[r - a]]) for r in range(sl.start, sl.stop)])
    model *= (g * np.exp(1j * p))[:, None, None]
    resid[sl] = np.sqrt((np.abs(z - model) ** 2).sum((1, 2)) / (np.abs(z) ** 2).sum((1, 2)))
    s = complexify(sim[sl])
    scale[sl] = np.einsum("rcf,rcf->r", z.conj(), s).real / np.einsum("rcf,rcf->r", z.conj(), z).real
  log(f"{block}: basis and row fits in {time.time() - t0:.0f} s; fit residual median "
      f"{np.median(resid):.4f}, p90 {np.percentile(resid, 90):.4f}, rows above {MAX_FIT_RESIDUAL}: "
      f"{int((resid > MAX_FIT_RESIDUAL).sum())}")
  good = np.flatnonzero(resid <= MAX_FIT_RESIDUAL)
  sub = np.sort(np.random.default_rng(20261201).choice(good, size=min(ANALYSIS_ROWS, len(good)), replace=False))
  comp = {"basis": basis, "grid": grid, "idx": idx, "phi": phi, "gain": gain, "scale": scale, "resid": resid, "labels": labels,
              "analysis_rows": sub}
  _CACHE[key] = comp
  return comp


def row_columns(comp, rows):
  """Bank-unit metabolite components [R, 5, 2, F] of the given rows."""
  out = []
  for r in rows:
    b = comp["grid"][comp["idx"][r]]
    amp = comp["scale"][r] * comp["gain"][r] * np.exp(1j * comp["phi"][r]) * comp["labels"][r]
    out.append(amp[:, None, None] * b)
  return np.stack(out)


def analyse_arm(root, block, arm, spec, comp, mask_set, log):
  """Project one arm's increments over the block's analysis rows; None if the bank does not exist."""
  rel, bank, ref, mask_name = spec
  bdir = root / rel / block / "caeq" / "banks"
  aug_path, ref_path = bdir / f"{bank}_input.npy", bdir / f"{ref}_input.npy"
  if not ref_path.is_file():  # runs without their own Simulation bank use the core bank of the block (same divisor)
    ref_path = root / CORE / block / "caeq" / "banks" / f"{ref}_input.npy"
  if not aug_path.is_file() or not ref_path.is_file():
    return None, {}
  export = EXPORT_RECEIPT.get(bank) if rel.startswith("clean_core_channels") else None
  if export and not (bdir / export).is_file():  # bank still being written by the channel export
    return None, {}
  aug = np.load(aug_path, mmap_mode="r")
  base = np.load(ref_path, mmap_mode="r")
  n_bins = aug.shape[-1]
  window = mask_set["W10"]
  arm_mask = mask_set[mask_name] if mask_name else None
  if arm_mask is not None:
    regions = {"inside": arm_mask}
  else:
    regions = {"inside": window, "outside": ~window, "full": np.ones(n_bins, dtype=bool)}
  good = comp["analysis_rows"]
  polys = {name: legendre(reg, n_bins) for name, reg in regions.items()}
  acc = {(v, g): [] for v in VIEWS for g in regions}
  eng = {(v, g): [] for v in VIEWS for g in regions}
  label_change = []
  for a in range(0, len(good), CHUNK):
    rows = good[a:a + CHUNK]
    inc = complexify(aug[rows]) - complexify(base[rows])
    cols = row_columns(comp, rows)
    if arm_mask is not None:
      cols = cols * arm_mask  # the masked bank sees the components only inside its mask
    for v in VIEWS:
      vi = view_features(inc, v)
      vc = view_features(cols, v)
      for g, reg in regions.items():
        x, e = project(vi, vc, reg, polys[g])
        acc[(v, g)].append(x)
        eng[(v, g)].append(e)
    xj = acc[("JOINT", "full" if "full" in regions else "inside")][-1]
    lab = comp["labels"][rows]
    new = lab * (1 + xj)
    new = new / new.sum(axis=1, keepdims=True)
    label_change.append(new - lab)
  hashes = {str(aug_path.relative_to(root)): sha256(aug_path), str(ref_path.relative_to(root)): sha256(ref_path)}
  out = {}
  for (v, g), parts in acc.items():
    x = np.concatenate(parts)
    e = np.concatenate(eng[(v, g)])
    # identifiability: share of each metabolite's view energy that lies in this region
    full_energy = None
    out[(v, g)] = (x, e, full_energy)
  out["label_change"] = np.concatenate(label_change)
  out["rows"] = len(good)
  log(f"{block}/{arm}: {len(good)} rows")
  return out, hashes


def energy_fractions(comp, mask_set, n_rows=500):
  """Share of each metabolite's total (OFF + ON) energy in each view and W10 region (median over rows).

  Relative to the total, so an edited-out signal (e.g. Cr in DIFF) is not identifiable in that view.
  """
  rows = np.flatnonzero(comp["resid"] <= MAX_FIT_RESIDUAL)[:n_rows]
  cols = row_columns(comp, rows)
  window = mask_set["W10"]
  frac = {}
  for v in VIEWS:
    vc = view_features(cols, v)
    tot = (np.abs(cols) ** 2).sum(axis=(2, 3))
    for g, reg in (("inside", window), ("outside", ~window), ("full", np.ones_like(window))):
      part = (np.abs(vc[..., reg]) ** 2).sum(axis=(2, 3))
      frac[(v, g)] = np.median(part / np.maximum(tot, 1e-30), axis=0)
  return frac


def validate(comp, root, block, mask_set, log):
  """Synthetic +10% NAA and +5% GABA increments must be recovered."""
  rows = np.flatnonzero(comp["resid"] <= MAX_FIT_RESIDUAL)[:400]
  cols = row_columns(comp, rows)
  truth = np.zeros(5)
  truth[METABOLITES.index("NAA")] = 0.10
  truth[METABOLITES.index("GABA")] = 0.05
  inc = np.einsum("k,rkcf->rcf", truth, cols)
  sim = np.load(root / CORE / block / "caeq" / "banks" / "S_input.npy", mmap_mode="r")
  noise_sd = np.std(complexify(sim[rows[:50]]) - np.einsum("rkcf->rcf", cols[:50]))
  rng = np.random.default_rng(7)
  noisy = inc + 0.1 * noise_sd * (rng.standard_normal(inc.shape) + 1j * rng.standard_normal(inc.shape))
  window = mask_set["W10"]
  res = {}
  for v in VIEWS:
    for g, reg in (("inside", window), ("outside", ~window), ("full", np.ones_like(window))):
      poly = legendre(reg, inc.shape[-1])
      for tag, data in (("exact", inc), ("noisy", noisy)):
        x, _ = project(view_features(data, v), view_features(cols, v), reg, poly)
        res[f"{v}/{g}/{tag}"] = {m: [float(np.median(x[:, i])), float(np.percentile(np.abs(x[:, i] - truth[i]), 90))]
                                 for i, m in enumerate(METABOLITES)}
  log(f"{block}: validation done on {len(rows)} rows")
  return res


def summarise(results, fractions):
  """Per arm, view, region and metabolite: distribution of implied relative changes, and label changes."""
  rows = []
  for arm, per_block in results.items():
    keys = [k for k in next(iter(per_block.values())) if isinstance(k, tuple)]
    for (v, g) in keys:
      x = np.concatenate([pb[(v, g)][0] for pb in per_block.values()])
      for i, m in enumerate(METABOLITES):
        frac = float(np.mean([fractions[b][(v, g)][i] for b in per_block])) if (v, g) in fractions[next(iter(per_block))] else float("nan")
        ident = bool(frac >= MIN_ENERGY_FRACTION) if frac == frac else True
        xi = x[:, i]
        rows.append({"arm": arm, "view": v, "region": g, "metabolite": m, "identifiable": ident,
                         "basis_energy_fraction": round(frac, 4) if frac == frac else "",
                         "median": float(np.median(xi)), "mean_abs": float(np.mean(np.abs(xi))),
                         "p10": float(np.percentile(xi, 10)), "p90": float(np.percentile(xi, 90)),
                         "share_abs_gt_5pct": float(np.mean(np.abs(xi) > 0.05)), "rows": len(xi)})
    lc = np.concatenate([pb["label_change"] for pb in per_block.values()])
    for i, m in enumerate(METABOLITES):
      rows.append({"arm": arm, "view": "LABEL", "region": "joint-full", "metabolite": m, "identifiable": True,
                       "basis_energy_fraction": "", "median": float(np.median(lc[:, i])),
                       "mean_abs": float(np.mean(np.abs(lc[:, i]))), "p10": float(np.percentile(lc[:, i], 10)),
                       "p90": float(np.percentile(lc[:, i], 90)), "share_abs_gt_5pct": float(np.mean(np.abs(lc[:, i]) > 0.05)),
                       "rows": len(lc)})
  return rows


def contrasts(root):
  """Arm - Simulation MAE contrasts (equal-experiment) for NAA, GABA, from the analyses of record."""
  files = [root / CORE / "analysis_full" / "paired_contrasts.csv",
           root / "clean_core_controls_20261130_v1" / "analysis" / "paired_contrasts.csv",
           root / "clean_core_outside_20261201_v1" / "analysis" / "paired_contrasts.csv",
           root / "clean_core_residual_20261201_v1" / "analysis_record" / "paired_contrasts.csv",
           root / "clean_core_paired_20261201_v1" / "analysis" / "paired_contrasts.csv"]
  names = {"Synthetic_outer": "Gaussian_outer"}
  out = {}
  for f in files:
    if not f.is_file():
      continue
    with open(f, newline="") as s:
      for r in csv.DictReader(s):
        c = r["contrast"]
        for q in ("FCNN", "CAEQ"):
          tail = f"_minus_{q}_Simulation"
          if c.startswith(q + "_") and c.endswith(tail) and r["endpoint"] in ("NAA", "GABA"):
            arm = c[len(q) + 1:-len(tail)]
            out[(q, names.get(arm, arm), r["endpoint"])] = float(r["equal_experiment"])
  return out


def spearman(a, b):
  """Spearman rank correlation (no ties correction)."""
  a, b = np.asarray(a, float), np.asarray(b, float)
  ra, rb = a.argsort().argsort(), b.argsort().argsort()
  return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def main():
  """Command line entry point."""
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--runs", type=Path, default=Path("."), help="outputs/cycle_gan_run")
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--blocks", nargs="+", default=["block01", "block02", "block03"])
  ap.add_argument("--arms", nargs="*", default=list(ARMS))
  args = ap.parse_args()
  root = args.runs.resolve()
  out = args.out if args.out.is_absolute() else root / args.out
  out.mkdir(parents=True, exist_ok=True)
  logf = open(out / "log.txt", "w")

  def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()

  rng = np.random.default_rng(20261201)
  results, hashes, fractions, validation, fit = {}, {}, {}, {}, {}
  mask_set = None
  pending = []
  for block in args.blocks:
    comp = block_components(root, block, rng, log)
    if mask_set is None:
      mask_set = masks(comp["basis"].shape[-1])
    fit[block] = {"fit_residual_median": float(np.median(comp["resid"])),
                  "fit_residual_p90": float(np.percentile(comp["resid"], 90)),
                  "rows_excluded": int((comp["resid"] > MAX_FIT_RESIDUAL).sum()),
                  "shift_bins_p5_p95": np.percentile(SHIFT_GRID[comp["idx"]], [5, 95]).tolist()}
    np.save(out / f"basis_{block}.npy", comp["basis"])
    hashes[f"basis_{block}.npy"] = sha256(out / f"basis_{block}.npy")
    fractions[block] = energy_fractions(comp, mask_set)
    validation[block] = validate(comp, root, block, mask_set, log)
    for arm in args.arms:
      res, h = analyse_arm(root, block, arm, ARMS[arm], comp, mask_set, log)
      if res is None:
        if arm not in pending:
          pending.append(arm)
        continue
      results.setdefault(arm, {})[block] = res
      hashes.update(h)
  rows = summarise(results, fractions)
  with open(out / "label_preservation.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  # correlation of implied NAA / GABA change with the MAE contrasts against Simulation
  mae = contrasts(root)
  corr = {}
  for q in ("FCNN", "CAEQ"):
    for m, view, region in (("NAA", "JOINT", "full"), ("GABA", "DIFF", "full"), ("GABA", "JOINT", "full")):
      xs, ys, arms = [], [], []
      for r in rows:
        if r["view"] == view and r["region"] == region and r["metabolite"] == m and (q, r["arm"], m) in mae:
          xs.append(abs(r["median"]))
          ys.append(mae[(q, r["arm"], m)])
          arms.append(r["arm"])
      corr[f"{q}/{m}/{view}-{region}"] = {"spearman_abs_change_vs_mae_contrast": spearman(xs, ys), "arms": arms}
  code = Path(__file__).resolve()
  summary = {"status": "LABEL_PRESERVATION_DIAGNOSTIC", "pending_arms": pending, "fit": fit,
             "validation": validation, "correlations": corr,
             "basis_energy_fraction_W10": {b: {f"{v}/{g}": dict(zip(METABOLITES, map(float, fr), strict=False))
                                               for (v, g), fr in fractions[b].items()} for b in fractions},
             "settings": {"MAX_FIT_RESIDUAL": MAX_FIT_RESIDUAL, "MIN_ENERGY_FRACTION": MIN_ENERGY_FRACTION,
                          "shift_grid": [float(SHIFT_GRID[0]), float(SHIFT_GRID[-1]), 0.25],
                          "basis_rows": BASIS_ROWS, "basis_iterations": BASIS_ITERATIONS,
                          "poly_degree": POLY_DEGREE}}
  with open(out / "summary.json", "w") as f:
    json.dump(summary, f, indent=1)
  receipt = {"status": "COMPLETE", "code_sha256": {str(code): sha256(code)}, "input_sha256": hashes,
             "output_sha256": {p.name: sha256(p) for p in (out / "label_preservation.csv", out / "summary.json")},
             "python": sys.version.split()[0], "numpy": np.__version__,
             "written_unix": time.time()}
  with open(out / "receipt.json", "w") as f:
    json.dump(receipt, f, indent=1)
  log(f"done; pending arms: {pending}")


if __name__ == "__main__":
  main()
