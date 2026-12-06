#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""GAN_e with labels corrected for the metabolite signal the CycleGAN increment carries.

The label-preservation diagnostic (diagnose_label_preservation.py) finds that the GAN_e bank
row is the Simulation row plus an increment D that carries metabolite signal (JOINT full-band
GABA +3% median, NAA -6%), so the row's labels no longer describe its spectrum. This run asks
how much of the GAN_e gain over Simulation remains when the labels follow the spectrum.

Labels: for every row of the core GAN_e bank (G, matched divisor, all 10,000 rows of a
block), D = G - S is projected on the row's own metabolite components plus a cubic baseline
per channel and lane (JOINT view, full band; the diagnostic's basis_<block>.npy, row fits and
projection, unchanged), and the sum-normalised labels become l' = l (1 + x) / sum(l (1 + x)).
Rows the basis model does not fit (relative residual > MAX_FIT_RESIDUAL) and rows with a
non-positive corrected label keep l; both are counted. The freeze recomputes the diagnostic's
label change on its own analysis rows and requires its recorded median GABA change.

Everything else is the core GAN_e arm: bank, clean targets (the CAEQ autoencoder target),
splits, seeds, initial weights, phantom inputs, evaluation. Arm GAN_e_relabel, CAEQ letter G
in this run's own folder. Analysis: the core ten-experiment x three-block bootstrap and exact
Wilcoxon/Holm, per quantifier one family: GAN_e_relabel minus GAN_e and minus Simulation.

  freeze | fcnn --block B --arm GAN_e_relabel --repeat Q | caeq --block B --arm G --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_controls as controls
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
LABELFIX = ROOT / "outputs/cycle_gan_run/clean_core_labelfix_20261201_v1"
DIAGNOSTIC = core.CORE / "label_preservation"
ARM, LETTER = "GAN_e_relabel", "G"
CONTRASTS = ((ARM, "GAN_e"), (ARM, "Simulation"))

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_controls.py", "diagnose_label_preservation.py", "run_matched_five_arm.py",
      "run_roi_second_quantifier.py"))]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def corrected_labels(bid: str) -> tuple[np.ndarray, dict, dict]:
  """Corrected sum-normalised labels of every GAN_e row of a block, the per-row record and a report."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  banks = core.CORE / bid / "caeq" / "banks"
  receipt = read(DIAGNOSTIC / "receipt.json")
  basis_path = DIAGNOSTIC / f"basis_{bid}.npy"
  require(sha(basis_path) == receipt["input_sha256"][basis_path.name], f"{bid}: diagnostic basis changed")
  for name in ("S_input.npy", "G_input.npy"):
    key = f"{core.CORE.name}/{bid}/caeq/banks/{name}"
    require(sha(banks / name) == receipt["input_sha256"][key], f"{bid}: {name} differs from the diagnosed bank")
  targets = np.load(banks / "full_target.npy", mmap_mode="r")
  labels = np.load(banks / "labels_sum.npy").astype(np.float64)
  sim = np.load(banks / "S_input.npy", mmap_mode="r")
  gan = np.load(banks / "G_input.npy", mmap_mode="r")
  grid = [lp.shifted(np.load(basis_path), s) for s in lp.SHIFT_GRID]
  n, n_bins = len(targets), targets.shape[-1]
  full = np.ones(n_bins, dtype=bool)
  poly = lp.legendre(full, n_bins)
  comp = {"grid": grid, "labels": labels, "idx": np.zeros(n, dtype=np.int64), "phi": np.zeros(n),
          "gain": np.zeros(n), "scale": np.zeros(n)}
  resid, x = np.zeros(n), np.zeros((n, 5))
  for a in range(0, n, lp.CHUNK):
    sl = slice(a, min(a + lp.CHUNK, n))
    z = lp.complexify(targets[sl])
    i, p, g = lp.fit_rows(z, labels[sl], grid)
    comp["idx"][sl], comp["phi"][sl], comp["gain"][sl] = i, p, g
    model = np.stack([np.einsum("k,kcf->cf", labels[r], grid[i[r - a]]) for r in range(sl.start, sl.stop)])
    model *= (g * np.exp(1j * p))[:, None, None]
    resid[sl] = np.sqrt((np.abs(z - model) ** 2).sum((1, 2)) / (np.abs(z) ** 2).sum((1, 2)))
    s = lp.complexify(sim[sl])
    comp["scale"][sl] = np.einsum("rcf,rcf->r", z.conj(), s).real / np.einsum("rcf,rcf->r", z.conj(), z).real
    rows = np.arange(sl.start, sl.stop)
    inc = lp.complexify(gan[sl]) - s
    x[sl], _ = lp.project(lp.view_features(inc, "JOINT"), lp.view_features(lp.row_columns(comp, rows), "JOINT"),
                          full, poly)
  scaled = labels * (1 + x)
  fitted = resid <= lp.MAX_FIT_RESIDUAL
  positive = (scaled > 0).all(axis=1)
  use = fitted & positive
  new = labels.copy()
  new[use] = scaled[use] / scaled[use].sum(axis=1, keepdims=True)
  # the diagnostic's analysis rows of this block (same seeded subsample of well-fitted rows)
  good = np.flatnonzero(fitted)
  sub = np.sort(np.random.default_rng(20261201).choice(good, size=min(lp.ANALYSIS_ROWS, len(good)), replace=False))
  check = scaled[sub] / scaled[sub].sum(axis=1, keepdims=True) - labels[sub]
  change = new - labels
  report = {"rows": n, "corrected": int(use.sum()), "kept_unfitted": int((~fitted).sum()),
            "kept_nonpositive": int((fitted & ~positive).sum()),
            "label_change_median": {m: float(np.median(change[:, j])) for j, m in enumerate(lp.METABOLITES)},
            "label_change_p10_p90": {m: [float(np.percentile(change[:, j], 10)), float(np.percentile(change[:, j], 90))]
                                     for j, m in enumerate(lp.METABOLITES)},
            "relative_change_median_JOINT_full": {m: float(np.median(x[use, j])) for j, m in enumerate(lp.METABOLITES)}}
  record = {"x": x, "resid": resid, "corrected": use, "labels_sum_core": labels, "labels_sum_corrected": new}
  return new.astype(np.float32), record, {"report": report, "diagnostic_rows_label_change": check}


def freeze(root: Path) -> None:
  """Corrected labels, CAEQ folders and FCNN cells for all blocks; CPU only."""
  require(root == LABELFIX.resolve() and not (root / "launch.json").exists(), "label-fix run already frozen")
  core_launch = read(core.CORE / "launch.json")
  fcnn_cells, report, checks = {}, {}, []
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    labels, rows, info = corrected_labels(bid)
    checks.append(info["diagnostic_rows_label_change"])
    report[bid] = info["report"]
    core_caeq = core.CORE / bid / "caeq"
    caeq = LABELFIX / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    np.save(caeq / "banks" / "labels_sum.npy", labels)
    np.savez(LABELFIX / bid / "label_correction.npz", **rows)
    accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    for name in ("G_input.npy", "full_target.npy"):
      require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_LABELFIX_ACCEPTED", "artifact_sha256": artifacts,
                                                  "core_labels_sum_sha256": accepted_core["labels_sum.npy"],
                                                  "correction": report[bid]})
    inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
    inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
    phantom = core.CORE / bid / "phantom_full.npy"
    inputs[str(phantom)] = sha(phantom)
    write(caeq / "launch.json", {"status": "CLEAN_CORE_LABELFIX_CAEQ_FROZEN", "block": record, "arms": {LETTER: ARM},
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    paths = {"spectrum": caeq / "banks" / "G_input.npy", "labels": caeq / "banks" / "labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    fcnn_cells[f"{bid}/{ARM}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                  "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (LABELFIX / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    print(f"[labelfix-freeze] {bid}: {report[bid]}", flush=True)
  reproduced = float(np.median(np.concatenate(checks)[:, 1]))
  from models.cyclegan.GAN_check.analysis import clean_recorded
  recorded = clean_recorded.gan_e_label_gaba()  # GAN_e LABEL GABA median of the core diagnostic
  require(abs(reproduced - recorded) < 1e-6,
          f"diagnostic GABA label-change median not reproduced: {reproduced} vs {recorded}")
  write(LABELFIX / "fcnn/launch.json", {"status": "CLEAN_CORE_LABELFIX_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                        "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                        "cells": fcnn_cells})
  write(LABELFIX / "launch.json", {"status": "CLEAN_CORE_LABELFIX_FROZEN", "core_launch_sha256": sha(core.CORE / "launch.json"),
                                   "diagnostic_receipt_sha256": sha(DIAGNOSTIC / "receipt.json"),
                                   "diagnostic_GABA_median_reproduced": reproduced, "report": report,
                                   "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit; initial weights must match the core block's file."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = LABELFIX / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = LABELFIX / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(LABELFIX / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on this run's folder)."""
  own = LABELFIX / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  phantom = LABELFIX / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  core.caeq_cell(LABELFIX, bid, letter, repeat)


def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of GAN_e_relabel against the core GAN_e and Simulation arms."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  error_files = {}

  def collect(folders):
    error_files.update({str(f / core.OFFICIAL): sha(f / core.OFFICIAL) for row in folders for f in row})
    return np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])

  def fcnn_errors(root, arm):
    cells = [[root / "fcnn" / b / arm / f"Q{q}" for q in core.REPEATS] for b in core.BLOCKS]
    return collect([[c / read(c / "evaluation_completion.json")["attempt"] for c in row] for row in cells])

  def caeq_errors(root, letter):
    return collect([[root / b / "caeq/CAEQ" / f"Q{q}" / letter for q in core.REPEATS] for b in core.BLOCKS])

  by = {}
  for arm, letter in (("Simulation", "S"), ("GAN_e", "G")):
    by["FCNN_" + arm] = fcnn_errors(core.CORE, arm)
    by["CAEQ_" + arm] = caeq_errors(core.CORE, letter)
  by["FCNN_" + ARM] = fcnn_errors(LABELFIX, ARM)
  by["CAEQ_" + ARM] = caeq_errors(LABELFIX, LETTER)
  weights = {}
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for kind, here, there in (("FCNN", LABELFIX / "fcnn" / b, core.CORE / "fcnn" / b),
                                ("CAEQ", LABELFIX / b / "caeq", core.CORE / b / "caeq")):
        mine, theirs = here / f"Q{q}_initial_weights.json", there / f"Q{q}_initial_weights.json"
        require(read(mine)["sha256"] == read(theirs)["sha256"], f"{kind} {b} Q{q}: initial weights differ from core")
        weights[f"{kind}/{b}/Q{q}"] = read(mine)["sha256"]
  families = {f"{q}_labelfix": [(f"{q}_{a}", f"{q}_{c}") for a, c in CONTRASTS] for q in ("FCNN", "CAEQ")}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = LABELFIX / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_LABELFIX_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "initial_weights_equal_to_core": weights,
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
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def steps():
  """Scheduler steps: label-fix cells, then the analysis."""
  base = "outputs/cycle_gan_run/clean_core_labelfix_20261201_v1"
  me = A + "run_clean_core_labelfix"
  s = [whole("labelfix-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_labelfix freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      s.append(whole(f"labelfix-fcnn:{b}/{ARM}/Q{q}", ("labelfix-freeze",),
                     py(me, "fcnn", "--block", b, "--arm", ARM, "--repeat", q),
                     ((f"{base}/fcnn/{b}/{ARM}/Q{q}/evaluation_completion.json", None),)))
      s.append(whole(f"labelfix-caeq:{b}/{LETTER}/Q{q}", ("labelfix-freeze",),
                     py(me, "caeq", "--block", b, "--arm", LETTER, "--repeat", q),
                     ((f"{base}/{b}/caeq/CAEQ/Q{q}/{LETTER}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "labelfix-freeze"]
  s.append(whole("labelfix-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
                 gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "caeq", "analyse"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(LABELFIX.resolve())
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  else:
    analyse()
