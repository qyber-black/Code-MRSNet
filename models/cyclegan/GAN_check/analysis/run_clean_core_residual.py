#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Measured LCModel fit-residual outside comparator on the clean core banks (axis B), FCNN and CAEQ.

Same matched design as the Gaussian-outer and smooth-baseline controls: inside the
reference windows the OFF is the core Paste_e OFF (Paste texture, both lanes), the ON is
the core Simulation ON, and only the outside content differs. Outside the windows:

  real lane of OFF       core Simulation OFF real lane + measured residual (below),
                         RMS-matched per row to the real lane of the donor outside residual
                         (core Paste_e OFF minus Simulation OFF, real lane, outside the windows)
  imaginary lane of OFF  core Simulation OFF imaginary lane, unchanged

Residual (real part only, as LCModel fits it): LCModel's phased data minus the metabolite
part of its fit, data - (fit - background), on the 0.2-4.0 ppm fit range of the TE 68 ms
edit-OFF fits of the Big GABA LCModel run (code-mrs-megapress-lcmodel 51a3788,
megapress-biggaba profile, out.coord). It keeps the measured baseline, residual water
tail, lineshape misfit and noise and no fitted metabolite signal, in LCModel's absorption
phase; the simulated OFF real lane is absorption mode with positive peaks as well, so the
residual is added without any phase transfer. TE 80 ms has no fit (its basis would be
TE 68 ms), so only TE 68 ms donors supply residuals.

Mapping (stage map, CPU, per TE 68 ms paired donor): only the ppm alignment is taken from
our spectrum. A ppm shift is found by least squares of the phased data on Re(c(ppm + shift)
w), w = w0 + w1 (ppm - 3) complex, c the donor's complex raw OFF on our 2048-bin grid
(paired_donors.npz raw_off); the residual r(ppm) is placed at ppm + shift on our grid by
linear interpolation, zero outside the fit range (4.0-4.5 ppm of our grid). A donor is
usable if the alignment fit has R^2 >= 0.90 (enough to fix the shift; an earlier complex
version that transferred the residual into our frame needed 0.99) and LCModel's misfit
(data minus the full fit) stays below 15% of the data peak at NAA (1.95-2.07 ppm) and Cr
(2.97-3.09 ppm), i.e. no metabolite signal is left unfitted; at least 85% of the TE 68 ms
donors must be usable.

Donor per row (choose_residual_donors): the row's Paste donor if it is a usable TE 68 ms
donor; otherwise the same subject's TE 68 ms acquisition (same site/subject group, hence
the same DONOR_TRAIN role) if usable; otherwise a draw from the block's usable TE 68 ms
DONOR_TRAIN donors with default_rng([20261202, block]). Every chosen donor is checked to
be TE 68 ms and DONOR_TRAIN in its block.

Arm Residual_outer (CAEQ letter R), 5 seeds x 3 blocks per quantifier, labels, splits,
phantom inputs, block records and initial weights of the core (re-checked in the
analysis). The analysis of record is analyse_clean_residual.py (Holm families of at most
three); analyse() here corrects five contrasts per quantifier in one family.

  map | freeze | fcnn --block B --repeat Q | caeq --block B --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
RESIDUAL = ROOT / "outputs/cycle_gan_run/clean_core_residual_20261201_v1"
CONTROLS = ROOT / "outputs/cycle_gan_run/clean_core_controls_20261130_v1"
OUTSIDE = ROOT / "outputs/cycle_gan_run/clean_core_outside_20261201_v1"
COORD_ROOT = ROOT.parent / "inputs/lcmodel_coord"
VENDOR = {"G": "GE", "P": "Philips", "S": "Siemens"}
SEED = 20261202
ARM, LETTER = "Residual_outer", "R"
CONTRASTS = ((ARM, "Simulation"), (ARM, "Paste_e"), ("GAN_e", ARM), (ARM, "Synthetic_outer"), (ARM, "Smooth_outer"))
GRID_PPM = np.linspace(4.5, 1.0, 2048)  # actual ppm of the 2048 bins (generative_data grid -4.5 .. -1.0)
REAL, IMAG = 1, 0  # lanes of a bank OFF row (matched_inputs._mrsnet_order: imaginary, real)
R2_MIN, PEAK_MAX, USABLE_MIN = 0.90, 0.15, 0.85
read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_residual.py", "run_caeq_matched_regional_controls.py", "run_clean_core_controls.py",
      "run_clean_core_outside.py")]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def parse_coord(path: Path) -> dict:
  """Return the ppm axis, phased data, fit and background of an LCModel COORD file."""
  lines = path.read_text().splitlines()
  number = re.compile(r"-?\d+\.\d*(?:[EeDd][-+]?\d+)?")
  ny = int(next(int(m.group(1)) for line in lines if (m := re.search(r"(\d+) points on ppm-axis", line))))

  def block(marker):
    i = next(k for k, line in enumerate(lines) if marker in line)
    values, k = [], i + 1
    while len(values) < ny:
      values += [float(x.replace("D", "E").replace("d", "E")) for x in number.findall(lines[k])]
      k += 1
    require(len(values) == ny, f"{path}: {marker} has {len(values)} values, expected {ny}")
    return np.array(values)

  return {"ppm": block("points on ppm-axis"), "data": block("phased data points follow"),
          "fit": block("points of the fit to the data follow"), "background": block("background values follow")}


def map_donor(raw_off: np.ndarray, coord: dict) -> tuple[np.ndarray, dict]:
  """Real residual (2048,) on our grid in LCModel units and absorption phase, and diagnostics."""
  c = raw_off[0].astype(np.float64) + 1j * raw_off[1].astype(np.float64)
  x, y = coord["ppm"], coord["data"]
  inc = np.argsort(GRID_PPM)
  gp, cr, ci = GRID_PPM[inc], c.real[inc], c.imag[inc]

  def fit(shift):
    u = x + shift
    keep = (u >= gp[0]) & (u <= gp[-1])
    cu = np.interp(u[keep], gp, cr) + 1j * np.interp(u[keep], gp, ci)
    t = x[keep] - 3.0
    design = np.stack([cu.real, -cu.imag, t * cu.real, -t * cu.imag], axis=1)
    coef, *_ = np.linalg.lstsq(design, y[keep], rcond=None)
    ss = float(np.sum((y[keep] - y[keep].mean()) ** 2))
    return 1.0 - float(np.sum((y[keep] - design @ coef) ** 2)) / ss, coef

  best = max(np.arange(-0.06, 0.0601, 0.002), key=lambda s: fit(s)[0])
  shift = float(max(np.arange(best - 0.002, best + 0.0021, 0.0002), key=lambda s: fit(s)[0]))
  r2, coef = fit(shift)
  r = y - (coord["fit"] - coord["background"])
  misfit = y - coord["fit"]
  u = x + shift
  order = np.argsort(u)
  out = np.zeros(2048, dtype=np.float64)
  inside = (GRID_PPM >= u.min()) & (GRID_PPM <= u.max())
  out[inside] = np.interp(GRID_PPM[inside], u[order], r[order])

  def peak_ratio(values, lo, hi):
    m = (x >= lo) & (x <= hi)
    return float(np.abs(values[m]).max() / max(np.abs(y[m]).max(), 1e-30))

  diag = {"shift_ppm": shift, "R2": r2, "phase_deg_at_3ppm": float(np.degrees(np.angle(coef[0] + 1j * coef[1]))),
          "NAA_misfit_ratio": peak_ratio(misfit, 1.95, 2.07), "Cr_misfit_ratio": peak_ratio(misfit, 2.97, 3.09),
          "NAA_residual_ratio": peak_ratio(r, 1.95, 2.07), "Cr_residual_ratio": peak_ratio(r, 2.97, 3.09),
          "residual_over_data_rms": float(np.sqrt(np.mean(r ** 2)) / np.sqrt(np.mean(y ** 2))),
          "covered_bins": int(inside.sum())}
  diag["usable"] = bool(diag["R2"] >= R2_MIN and diag["NAA_misfit_ratio"] <= PEAK_MAX
                        and diag["Cr_misfit_ratio"] <= PEAK_MAX)
  return out, diag


def donor_names(manifest: Path) -> list[dict]:
  """Paired donor rows with acquisition name, TE, group, role and COORD path."""
  rows = []
  with manifest.open(newline="") as f:
    for r in csv.DictReader(f):
      name = Path(r["OFF_path"]).parent.name
      parts = name.split("_")
      require(len(parts) == 5 and parts[1] == "MP" and parts[3] == "GABA" and parts[4] in ("68", "80"),
              f"unexpected donor name {name}")
      site, subject = f"{parts[0]}_MP", parts[2]
      rows.append({"position": int(r["paired_position"]), "name": name, "te": parts[4], "group": r["group"],
                   "role": r["role"], "OFF_sha256": r["OFF_sha256"],
                   "coord": COORD_ROOT / VENDOR[parts[0][0]] / site / subject / "off/out.coord"})
  require([r["position"] for r in rows] == list(range(len(rows))), f"{manifest}: positions not 0..n-1")
  return rows


def map_stage() -> None:
  """Real-part residual library for every TE 68 ms paired donor, with the mapping checks; CPU only."""
  lib = RESIDUAL / "library"
  require(not (lib / "receipt.json").exists(), "residual library already built")
  raw = {}
  for bid in core.BLOCKS:
    with np.load(core.CORE / bid / "gan/paired_donors.npz") as z:
      raw[bid] = np.asarray(z["raw_off"])
  for bid in core.BLOCKS[1:]:
    np.testing.assert_array_equal(raw[bid], raw[core.BLOCKS[0]], err_msg=f"{bid}: raw donors differ")
  rows = donor_names(core.CORE / core.BLOCKS[0] / "gan/paired_donor_manifest.csv")
  for bid in core.BLOCKS[1:]:
    other = donor_names(core.CORE / bid / "gan/paired_donor_manifest.csv")
    require([(a["name"], a["OFF_sha256"]) for a in rows] == [(b["name"], b["OFF_sha256"]) for b in other],
            f"{bid}: donor list differs")
  residual = np.zeros((len(rows), 2048), dtype=np.float64)
  usable = np.zeros(len(rows), dtype=bool)
  report, coords = [], {}
  for r in rows:
    if r["te"] != "68":
      continue
    require(r["coord"].is_file(), f"missing LCModel fit {r['coord']}")
    coords[str(r["coord"])] = sha(r["coord"])
    residual[r["position"]], diag = map_donor(raw[core.BLOCKS[0]][r["position"]], parse_coord(r["coord"]))
    usable[r["position"]] = diag["usable"]
    report.append({"position": r["position"], "name": r["name"], **diag})
  n68 = len(report)
  require(n68 and usable.sum() / n68 >= USABLE_MIN, f"only {usable.sum()}/{n68} TE 68 ms donors usable")
  lib.mkdir(parents=True)
  np.savez(lib / "residual_library.npz", residual_real=residual.astype(np.float32), usable=usable)
  with (lib / "mapping_report.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(report[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(report)
  keys = ("shift_ppm", "R2", "phase_deg_at_3ppm", "NAA_misfit_ratio", "Cr_misfit_ratio", "NAA_residual_ratio",
          "Cr_residual_ratio", "residual_over_data_rms")
  summary = {k: [float(np.min([d[k] for d in report])), float(np.median([d[k] for d in report])),
                 float(np.max([d[k] for d in report]))] for k in keys}
  by_site = {}
  for d in report:
    site = d["name"].split("_")[0]
    by_site.setdefault(site, [0, 0])
    by_site[site][0] += int(d["usable"])
    by_site[site][1] += 1
  write(lib / "receipt.json", {"status": "RESIDUAL_LIBRARY_BUILT", "definition": "real part only",
                               "te68_donors": n68, "usable": int(usable.sum()), "usable_by_site": by_site,
                               "thresholds": {"R2_min": R2_MIN, "misfit_peak_ratio_max": PEAK_MAX,
                                              "usable_fraction_min": USABLE_MIN},
                               "min_median_max": summary, "coord_sha256": coords,
                               "lcmodel_commit": "51a3788 (code-mrs-megapress-lcmodel)",
                               "outputs_sha256": {p.name: sha(p) for p in (lib / "residual_library.npz",
                                                                           lib / "mapping_report.csv")},
                               "source_sha256": code_hashes()})
  print(f"[residual-map] {int(usable.sum())}/{n68} TE 68 ms donors usable; by site {by_site}; "
        f"min/median/max {summary}", flush=True)


def choose_residual_donors(rows: list[dict], assignment: np.ndarray, train: set, usable: np.ndarray,
                           bid: str) -> tuple[np.ndarray, dict]:
  """Residual donor per row (rule in the module docstring), checked TE 68 ms and DONOR_TRAIN."""
  require(set(assignment.tolist()) <= train, f"{bid}: Paste assignment outside DONOR_TRAIN")
  te68_of_group = {r["group"]: r["position"] for r in rows if r["te"] == "68"}
  pool = np.array(sorted(p for p in train if usable[p]))
  require(len(pool), f"{bid}: no usable TE 68 ms train donor")
  rng = np.random.default_rng([SEED, int(bid.removeprefix("block"))])
  chosen = np.empty(len(assignment), dtype=np.int64)
  how = {"same_donor": 0, "same_subject_TE68": 0, "drawn": 0}
  for i, d in enumerate(assignment.tolist()):
    if usable[d]:
      chosen[i], key = d, "same_donor"
    elif rows[d]["group"] in te68_of_group and usable[te68_of_group[rows[d]["group"]]]:
      chosen[i], key = te68_of_group[rows[d]["group"]], "same_subject_TE68"
    else:
      chosen[i], key = rng.choice(pool), "drawn"
    how[key] += 1
  require(all(rows[p]["role"] == "DONOR_TRAIN" and p in train for p in set(chosen.tolist())),
          f"{bid}: residual donor outside DONOR_TRAIN")
  require(all(rows[p]["te"] == "68" for p in set(chosen.tolist())), f"{bid}: non-TE 68 ms residual donor")
  return chosen, how


def residual_rows(s: np.ndarray, p: np.ndarray, residual_real: np.ndarray, roi: np.ndarray) -> tuple[np.ndarray, float,
                                                                                                    np.ndarray]:
  """Residual_outer rows from Simulation and Paste_e bank rows and the chosen real residuals (rows, 2048).

  Returns the rows, the largest per-row RMS-matching error and the matched outside RMS per row.
  """
  outside = np.flatnonzero(~roi)
  np.testing.assert_array_equal(s[:, 1], p[:, 1])
  reference = s[:, 0, REAL][:, outside].astype(np.float64)
  power = np.sqrt(np.mean((p[:, 0, REAL][:, outside].astype(np.float64) - reference) ** 2, axis=1))
  added = residual_real[:, outside].astype(np.float64)
  norm = np.sqrt(np.mean(added ** 2, axis=1))
  require(np.all(norm > 0), "zero residual outside the windows")
  added *= (power / norm)[:, None]
  row = s.copy()
  row[:, 0][..., roi] = p[:, 0][..., roi]
  row[:, 0, REAL, outside] = (reference + added).astype(np.float32)
  achieved = np.sqrt(np.mean((row[:, 0, REAL][:, outside].astype(np.float64) - reference) ** 2, axis=1))
  require(np.isfinite(row).all(), "nonfinite residual input")
  np.testing.assert_array_equal(row[:, 0][..., roi], p[:, 0][..., roi])
  np.testing.assert_array_equal(row[:, 0, IMAG][:, outside], s[:, 0, IMAG][:, outside])
  np.testing.assert_array_equal(row[:, 1], s[:, 1])
  return row, float(np.max(np.abs(achieved - power))), power


def build_block(bid: str, out_bank, library: dict) -> dict:
  """Residual_outer bank of one block from the core Simulation and Paste_e banks."""
  from models.cyclegan import matched_inputs as mi
  core_caeq = core.CORE / bid / "caeq"
  accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
  for name in ("S_input.npy", "P_input.npy"):
    require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
  rows = donor_names(core.CORE / bid / "gan/paired_donor_manifest.csv")
  with np.load(core.CORE / bid / "gan/paired_donors.npz") as z:
    assignment, train = np.asarray(z["assignment"]), set(np.asarray(z["train_indices"]).tolist())
  chosen, how = choose_residual_donors(rows, assignment, train, library["usable"], bid)
  sim = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
  paste = np.load(core_caeq / "banks/P_input.npy", mmap_mode="r")
  roi = mi.protected_mask(2048)
  max_rms_error, amplitude = 0.0, []
  for start in range(0, len(sim), 256):
    sl = slice(start, start + 256)
    row, error, power = residual_rows(np.asarray(sim[sl]), np.asarray(paste[sl]),
                                      library["residual_real"][chosen[sl]], roi)
    out_bank[sl] = row
    max_rms_error = max(max_rms_error, error)
    amplitude.extend(power.tolist())
  out_bank.flush()
  require(max_rms_error <= 1e-6, f"{bid}: RMS matching error {max_rms_error}")
  return {"maximum_per_row_RMS_error": max_rms_error, "outside_real_RMS_min": min(amplitude),
          "outside_real_RMS_max": max(amplitude), "residual_donor_choice": how,
          "distinct_residual_donors": len(set(chosen.tolist()))}


def freeze() -> None:
  """Residual_outer banks, CAEQ folders and FCNN cells; CPU only."""
  require(not (RESIDUAL / "launch.json").exists(), "residual comparator already frozen")
  lib = RESIDUAL / "library"
  receipt = read(lib / "receipt.json")
  for name, digest in receipt["outputs_sha256"].items():
    require(sha(lib / name) == digest, f"residual library {name} changed")
  with np.load(lib / "residual_library.npz") as z:
    library = {k: np.asarray(z[k]) for k in z.files}
  core_launch = read(core.CORE / "launch.json")
  fcnn_cells, report = {}, {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    core_caeq = core.CORE / bid / "caeq"
    caeq = RESIDUAL / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    bank = np.lib.format.open_memmap(caeq / "banks" / f"{LETTER}_input.npy", mode="w+", dtype="float32",
                                     shape=(10000, 2, 2, 2048))
    report[bid] = build_block(bid, bank, library)
    del bank
    for name in ("full_target.npy", "labels_sum.npy"):
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    (RESIDUAL / bid / "phantom_full.npy").hardlink_to(core.CORE / bid / "phantom_full.npy")
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
    inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
    inputs[str(RESIDUAL / bid / "phantom_full.npy")] = sha(RESIDUAL / bid / "phantom_full.npy")
    inputs[str(lib / "residual_library.npz")] = sha(lib / "residual_library.npz")
    write(caeq / "launch.json", {"status": "CLEAN_CORE_RESIDUAL_CAEQ_FROZEN", "block": record, "arm": ARM,
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    paths = {"spectrum": caeq / "banks" / f"{LETTER}_input.npy", "labels": caeq / "banks/labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
             "phantom": RESIDUAL / bid / "phantom_full.npy"}
    fcnn_cells[f"{bid}/{ARM}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                  "sha256": {k: sha(v) for k, v in paths.items()},
                                  "seeds": {"initialisation": record["quantifier_initialisation_seeds"],
                                            "shuffle": record["quantifier_shuffle_seeds"]}}
    (RESIDUAL / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    # Written last for the block: marks the block's banks and launch as complete.
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_RESIDUAL_ACCEPTED",
                                                  "artifact_sha256": artifacts, "construction": report[bid]})
    print(f"[residual-freeze] {bid}: {report[bid]}", flush=True)
  write(RESIDUAL / "fcnn/launch.json", {"status": "CLEAN_CORE_RESIDUAL_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                       "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                       "cells": fcnn_cells})
  write(RESIDUAL / "launch.json", {"status": "CLEAN_CORE_RESIDUAL_FROZEN", "report": report, "seed": SEED,
                                   "definition": "real part only; imaginary OFF lane outside the windows is the "
                                   "Simulation OFF imaginary lane", "library_receipt_sha256": sha(lib / "receipt.json"),
                                   "core_launch_sha256": sha(core.CORE / "launch.json"),
                                   "source_sha256": code_hashes()})


def fcnn_cell(bid: str, repeat: int) -> None:
  """One FCNN fit from the core block's initial weights."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = RESIDUAL / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  cell = RESIDUAL / "fcnn" / bid / ARM / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(RESIDUAL / "fcnn", bid, ARM, repeat, attempt)


def caeq_cell(bid: str, repeat: int) -> None:
  """One CAEQ fit and evaluation from the core block's initial weights."""
  own = RESIDUAL / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(RESIDUAL, bid, LETTER, repeat)


def analyse() -> None:
  """Residual_outer against the core arms and controls in one family per quantifier (see analyse_clean_residual)."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  require(sha(draws_path) == read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name],
          "index draws changed")
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  error_files = {}

  def collect(folders):
    error_files.update({str(f / core.OFFICIAL): sha(f / core.OFFICIAL) for row in folders for f in row})
    return np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])

  def fcnn(root, arm):
    cells = [[root / "fcnn" / b / arm / f"Q{q}" for q in core.REPEATS] for b in core.BLOCKS]
    return collect([[c / read(c / "evaluation_completion.json")["attempt"] for c in row] for row in cells])

  def caeq(root, letter):
    return collect([[root / b / "caeq/CAEQ" / f"Q{q}" / letter for q in core.REPEATS] for b in core.BLOCKS])

  by = {}
  for arm, letter in (("Simulation", "S"), ("Paste_e", "P"), ("GAN_e", "G")):
    by["FCNN_" + arm], by["CAEQ_" + arm] = fcnn(core.CORE, arm), caeq(core.CORE, letter)
  by["FCNN_Synthetic_outer"], by["CAEQ_Synthetic_outer"] = fcnn(CONTROLS, "Synthetic_outer"), caeq(CONTROLS, "X")
  by["FCNN_Smooth_outer"], by["CAEQ_Smooth_outer"] = fcnn(OUTSIDE, "Smooth_outer"), caeq(OUTSIDE, "M")
  by["FCNN_" + ARM], by["CAEQ_" + ARM] = fcnn(RESIDUAL, ARM), caeq(RESIDUAL, LETTER)
  families = {f"{q}_Residual_outer": [(f"{q}_{a}", f"{q}_{c}") for a, c in CONTRASTS] for q in ("FCNN", "CAEQ")}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = RESIDUAL / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_RESIDUAL_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "note": "not the analysis of record (one family of five); see analyse_clean_residual.py",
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
  write(out / "wilcoxon_holm.json", {"families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                                     "tests": tests})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def steps():
  """Scheduler steps: the Residual_outer cells and the analysis (map and freeze are run by hand)."""
  base = "outputs/cycle_gan_run/clean_core_residual_20261201_v1"
  me = A + "run_clean_core_residual"
  s = [whole("residual-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_residual map, then freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      s.append(whole(f"residual-fcnn:{b}/Q{q}", ("residual-freeze",), py(me, "fcnn", "--block", b, "--repeat", q),
                     ((f"{base}/fcnn/{b}/{ARM}/Q{q}/evaluation_completion.json", None),)))
      s.append(whole(f"residual-caeq:{b}/Q{q}", ("residual-freeze",), py(me, "caeq", "--block", b, "--repeat", q),
                     ((f"{base}/{b}/caeq/CAEQ/Q{q}/{LETTER}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "residual-freeze"]
  s.append(whole("residual-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
                 gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("map", "freeze", "fcnn", "caeq", "analyse"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "map":
    map_stage()
  elif args.stage == "freeze":
    freeze()
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.repeat)
  else:
    analyse()
