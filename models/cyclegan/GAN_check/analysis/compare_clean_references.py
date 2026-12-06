#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare clean-rerun arms with the training-free references on the phantom benchmark.

References (as in results-mrs-gen checks/references_and_slopes.py): the design-informed
constant (per experiment, the median max-normalised composition of the other nine
experiments) and the four automated LCModel fits of the sim2real results
(OFF and DIFF, FID-A and Purdue basis; lcmodel-fida-basis/phantom_predictions.csv).
LCModel-DIFF reports no Cr: its predictions are divided by their maximum over the four
reported metabolites and it enters only the GABA, Gln, Glu and NAA endpoints.

GABA MAE is the primary endpoint and is reported first; the five-metabolite MAE is
secondary (a constant predictor reaches it closely on these phantoms). GABA slopes of the
same arms and references are in analyse_clean_gaba_slopes.py.

Each arm is 3 blocks x 5 seeds of official benchmark error files. Differences arm minus
reference are averaged per phantom experiment (seeds and acquisitions within an
experiment), the estimate weights the ten experiments equally, and the 95% interval uses
the released data-independent block/experiment index draws (the same draws as the core
analysis). Exact two-sided Wilcoxon signed-rank on the ten experiment means; Holm within
families of at most three: per quantifier, endpoint and reference, the Table 1 arms together
and the window arms together (ten experiments allow p = 0.00195 at best).

  --set core   the clean core OFF-only arms and window arms (FCNN Simulation, Paste_e,
               GAN_e; CAEQ Simulation, Paste_e, GAN_e, Simulation_ROI, Paste_ROI)
  --arm Q:NAME:GLOB   further arms (e.g. selected 100K configurations): GLOB is formatted
               with block and repeat and must name each fit's official error file
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core

METS = ("Cr", "GABA", "Gln", "Glu", "NAA")
ENDPOINTS = ("5met", *METS)
# the repository copy if present, else the run host's input copy of the same file
S2R_DEFAULT = next((p for p in (core.ROOT / "data/sim2real/paper-sim2real/lcmodel-fida-basis/phantom_predictions.csv",
                                core.ROOT.parent / "inputs/sim2real/lcmodel_fida_basis_phantom_predictions.csv")
                    if p.is_file()), core.ROOT / "data/sim2real/paper-sim2real/lcmodel-fida-basis/phantom_predictions.csv")


def references(ids, truth, series, experiment_of, s2r_csv):
  """Per-acquisition absolute errors (144 x 6, NaN where a reference has no value) of each reference."""
  refs = {}
  exps = np.array([experiment_of[s] for s in series])
  const = np.zeros_like(truth)
  for e in np.unique(exps):
    m = exps == e
    med = np.median(truth[~m], axis=0)
    const[m] = med / med.max()
  refs["Constant"] = const
  rows = {}
  with open(s2r_csv, newline="") as f:
    for r in csv.DictReader(f):
      rows.setdefault(r["set"], {})[r["spectrum_id"].rstrip("/")] = r
  for name, by_id in sorted(rows.items()):
    missing = [i for i in ids if i not in by_id]
    core.require(not missing, f"{name}: {len(missing)} benchmark ids missing")
    pred = np.array([[float(by_id[i]["pred_" + m] or "nan") for m in METS] for i in ids])
    tr = np.array([[float(by_id[i]["truth_" + m]) for m in METS] for i in ids])
    np.testing.assert_allclose(tr / tr.max(axis=1, keepdims=True), truth, atol=1e-6,
                               err_msg=f"{name}: reference truth differs from the benchmark")
    if name.startswith("DIFF"):
      pred[:, 0] = np.nan
      refs["LCModel-" + name] = pred / np.nanmax(pred, axis=1, keepdims=True)
    else:
      refs["LCModel-" + name] = pred / pred.max(axis=1, keepdims=True)
  out = {}
  for name, pn in refs.items():
    err = np.abs(pn - truth)
    out[name] = np.concatenate([err.mean(axis=1, keepdims=True), err], axis=1)  # NaN 5met if any NaN
  return out


def core_arms(root, ids, truth):
  """Official error tensors (3, 5, 144, 6) of the clean core OFF-only and window arms."""
  by, files = {}, {}
  for arm in core.FCNN_ARMS:
    cells = [[root / "fcnn" / b / arm / f"Q{q}" for q in core.REPEATS] for b in core.BLOCKS]
    folders = [[c / core.read(c / "evaluation_completion.json")["attempt"] for c in row] for row in cells]
    by["FCNN_" + arm] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])
    files |= {str(f / core.OFFICIAL): core.sha(f / core.OFFICIAL) for row in folders for f in row}
  for letter, arm in core.CAEQ_ARMS.items():
    folders = [[root / b / "caeq/CAEQ" / f"Q{q}" / letter for q in core.REPEATS] for b in core.BLOCKS]
    by["CAEQ_" + arm] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])
    files |= {str(f / core.OFFICIAL): core.sha(f / core.OFFICIAL) for row in folders for f in row}
  return by, files


def glob_arm(pattern, ids, truth):
  """Error tensor (3, 5, 144, 6) of an arm whose official files follow PATTERN.format(block=, repeat=)."""
  files, rows = {}, []
  for b in core.BLOCKS:
    row = []
    for q in core.REPEATS:
      matches = sorted(Path("/").glob(pattern.format(block=b, repeat=q).lstrip("/")))
      core.require(len(matches) == 1, f"{pattern} {b} Q{q}: {len(matches)} official files")
      row.append(core.errors(matches[0].parent, ids, truth))
      files[str(matches[0])] = core.sha(matches[0])
    rows.append(np.stack(row))
  return np.stack(rows), files


def experiment_means(err, exps, labels):
  """(3, 10, 6) block x experiment means of a (3, 5, 144, 6) tensor (seeds and acquisitions averaged)."""
  return np.stack([err[:, :, exps == e].mean(axis=(1, 2)) for e in labels], axis=1)


def holm(p):
  """Holm step-down adjusted p-values."""
  out, running = np.empty(len(p)), 0.0
  for rank, i in enumerate(np.argsort(p)):
    running = max(running, min(1.0, (len(p) - rank) * p[i]))
    out[i] = running
  return out


def main():
  """Command line entry point."""
  from scipy.stats import wilcoxon
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--root", type=Path, default=core.CORE)
  ap.add_argument("--set", default="core", choices=("core", "none"))
  ap.add_argument("--arm", action="append", default=[], help="Q:NAME:GLOB")
  ap.add_argument("--s2r", type=Path, default=S2R_DEFAULT)
  ap.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  root = args.root.resolve()
  core.require(not args.out.exists(), f"{args.out} exists; choose a new folder")
  with np.load(root / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = [str(i) for i in native["ids"]], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  core.require(core.sha(draws_path) == core.read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name],
               "index draws changed")
  with np.load(draws_path) as d:
    labels, draw_b, draw_e = [str(e) for e in d["experiments"]], d["blocks"], d["draws"]
  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups
  experiment_of = {s: g for g, members in groups.GROUPS.items() for s in members}
  core.require(sorted(groups.GROUPS) == sorted(labels), "experiment labels differ from the index draws")
  exps = np.array([experiment_of[s] for s in series])
  arms, files = (core_arms(root, ids, truth) if args.set == "core" else ({}, {}))
  for spec in args.arm:
    q, name, pattern = spec.split(":", 2)
    arms[f"{q}_{name}"], f = glob_arm(pattern, ids, truth)
    files |= f
  refs = references(ids, truth, series, experiment_of, args.s2r)
  rows = []
  for arm, err in sorted(arms.items()):
    quant = arm.split("_", 1)[0]
    for ref, rerr in refs.items():
      diff = err - rerr[None, None]
      means = experiment_means(diff, exps, labels)
      arm_e = experiment_means(err, exps, labels).mean(axis=0)
      ref_e = np.stack([rerr[exps == e].mean(axis=0) for e in labels])
      for j, ep in enumerate(ENDPOINTS):
        if not np.isfinite(means[..., j]).all():
          continue
        draws = means[draw_b[:, :, None], draw_e[:, None, :], j].mean(axis=(1, 2))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        dexp = means[..., j].mean(axis=0)
        p = float(wilcoxon(dexp, method="exact").pvalue)
        rows.append({"quantifier": quant, "arm": arm, "reference": ref, "endpoint": ep,
                     "arm_MAE": float(arm_e[:, j].mean()), "reference_MAE": float(ref_e[:, j].mean()),
                     "difference": float(dexp.mean()), "CI95_lower": float(lo), "CI95_upper": float(hi),
                     "experiments_lower": int((dexp < 0).sum()), "wilcoxon_p": p})
  # Holm families of at most three: per quantifier, endpoint and reference, the Table 1 arms
  # (Simulation, Paste_e, GAN_e) together, the window arms together, extra arms on their own.
  def group(arm):
    name = arm.split("_", 1)[1]
    if name in ("Simulation", "Paste_e", "GAN_e"):
      return "Table1"
    return "ROI" if name in ("Simulation_ROI", "Paste_ROI") else name
  keys = {(r["quantifier"], r["endpoint"], r["reference"], group(r["arm"])) for r in rows}
  for key in keys:
    fam = [r for r in rows if (r["quantifier"], r["endpoint"], r["reference"], group(r["arm"])) == key]
    for r, h in zip(fam, holm([r["wilcoxon_p"] for r in fam]), strict=True):
      r["holm_p"] = float(h)
      r["holm_family"] = "/".join(key) + f" ({len(fam)})"
  primary = {"GABA": 0, "5met": 1}  # GABA first (primary measure), five-metabolite MAE second
  rows.sort(key=lambda r: (primary.get(r["endpoint"], 2), r["quantifier"], r["arm"], r["reference"]))
  args.out.mkdir(parents=True)
  with open(args.out / "references.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  here = Path(__file__).resolve()
  (args.out / "receipt.json").write_text(json.dumps({
      "status": "CLEAN_REFERENCE_COMPARISON", "set": args.set, "extra_arms": args.arm,
      "references_csv_sha256": core.sha(args.out / "references.csv"),
      "s2r_predictions": {str(args.s2r): core.sha(args.s2r)},
      "index_draws": {str(draws_path): core.sha(draws_path)},
      "code_sha256": {str(here): core.sha(here), str(Path(core.__file__).resolve()): core.sha(Path(core.__file__).resolve())},
      "official_error_files_sha256": files}, indent=2) + "\n")
  for r in rows:  # GABA rows first
    if r["endpoint"] in ("GABA", "5met"):
      print(f"{r['arm']:22s} {r['reference']:20s} {r['endpoint']:5s} {r['arm_MAE']:.4f} vs {r['reference_MAE']:.4f}: "
            f"{r['difference']:+.4f} [{r['CI95_lower']:+.4f}, {r['CI95_upper']:+.4f}] {r['experiments_lower']}/10 "
            f"Holm p {r['holm_p']:.3f}")


if __name__ == "__main__":
  main()
