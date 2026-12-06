#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""GABA slope of every clean-rerun arm and of the training-free references, with paired intervals.

GABA slope: least-squares slope of predicted on prepared GABA (both max-normalised as in
the official benchmark files) over the 144 phantom acquisitions; 1 is ideal, a constant
predictor gives 0. Primary estimator: weighted least squares with acquisition weights
1 / (acquisitions of its experiment), so each of the ten experiments counts equally, as
in the experiment-weighted MAE. The unweighted OLS slope (the estimator of
results-mrs-gen checks/references_and_slopes.py, released slopes CAEQ 0.59-0.69, FCNN
0.45-0.51) is reported alongside. Per fit, then seeds averaged within block and blocks
averaged.

Intervals use the released data-independent index draws (blocks and experiments, the
draws of the MAE analyses): for each draw the slope of every fit is recomputed on the
resampled experiments (per-experiment weighted sufficient statistics summed with
multiplicity), averaged over seeds and over the drawn blocks. References have no blocks
or seeds and use the experiment draws only. Paired slope differences arm a minus arm b
(positive = a has the larger slope; all slopes are below 1 here, so larger is closer to
the ideal) get a 95% percentile interval and a two-sided bootstrap p-value,
(1 + #draws on the far side of zero) * 2 / (1 + draws), capped at 1; Holm within each
family. Families mirror the MAE analyses: core Table 1, core ROI and simulated-DIFF per
quantifier, controls, runs b and c, smooth outside, measured residual, window width,
channel arms (extra arms), and core Table 1 arms against each reference; at most three
contrasts per family (families() and the receipt list them).

Arms are included only when all 15 official evaluations exist; missing arms are listed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core

CTRL = core.ROOT / "outputs/cycle_gan_run/clean_core_controls_20261130_v1"
OUTS = core.ROOT / "outputs/cycle_gan_run/clean_core_outside_20261201_v1"
WIDTH = core.ROOT / "outputs/cycle_gan_run/clean_core_width_20261201_v1"
RESID = core.ROOT / "outputs/cycle_gan_run/clean_core_residual_20261201_v1"
CHAN = core.ROOT / "outputs/cycle_gan_run/clean_core_channels_20261201_v1"
CHANNEL_ARMS = {"Joint_J": "J", "Guided_H": "H", "Preserving_L": "L", "Preserving_L010": "U", "Preserving_L020": "V"}
S2R_DEFAULT = core.ROOT.parent / "inputs/sim2real/lcmodel_fida_basis_phantom_predictions.csv"
METS = ("Cr", "GABA", "Gln", "Glu", "NAA")


def fcnn_folders(root, arm):
  """Official FCNN output folders (3 x 5) of an arm, or None while incomplete."""
  cells = [[root / "fcnn" / b / arm / f"Q{q}" for q in core.REPEATS] for b in core.BLOCKS]
  if not all((c / "evaluation_completion.json").is_file() for row in cells for c in row):
    return None
  return [[c / core.read(c / "evaluation_completion.json")["attempt"] for c in row] for row in cells]


def caeq_folders(root, letter):
  """Official CAEQ output folders (3 x 5) of an arm letter, or None while incomplete."""
  folders = [[root / b / "caeq/CAEQ" / f"Q{q}" / letter for q in core.REPEATS] for b in core.BLOCKS]
  if not all((f / "evaluation_completion.json").is_file() for row in folders for f in row):
    return None
  return folders


def registry():
  """Arm name -> official-output folders (3 x 5), for every arm whose fits are complete."""
  arms = {}
  for arm in core.FCNN_ARMS | core.SIMDIFF_FCNN:
    arms["FCNN_" + arm] = fcnn_folders(core.CORE, arm)
  for letter, arm in (core.CAEQ_ARMS | core.SIMDIFF_CAEQ).items():
    arms["CAEQ_" + arm] = caeq_folders(core.CORE, letter)
  for arm in ("Synthetic_outer", "Texture_only", "RunB_1to10Hz_10k", "RunC_2Hz_100k"):
    arms["FCNN_" + arm] = fcnn_folders(CTRL, arm)
  for arm, letter in (("Synthetic_outer", "X"), ("Texture_only", "T")):
    arms["CAEQ_" + arm] = caeq_folders(CTRL, letter)
  arms["FCNN_Smooth_outer"], arms["CAEQ_Smooth_outer"] = fcnn_folders(OUTS, "Smooth_outer"), caeq_folders(OUTS, "M")
  arms["FCNN_Residual_outer"], arms["CAEQ_Residual_outer"] = fcnn_folders(RESID, "Residual_outer"), caeq_folders(RESID, "R")
  for arm, letter in CHANNEL_ARMS.items():
    arms["FCNN_" + arm], arms["CAEQ_" + arm] = fcnn_folders(CHAN, arm), caeq_folders(CHAN, letter)
  for arm, letter in (("Simulation", "S"), ("Paste_e", "P")):
    for w in ("W05", "W15", "W20"):
      arms[f"FCNN_{arm}_{w}"] = fcnn_folders(WIDTH, f"{arm}_{w}")
      arms[f"CAEQ_{arm}_{w}"] = caeq_folders(WIDTH / w, letter)
  return arms


def families():
  """Contrast families (arm a minus arm b), at most three contrasts each, fixed before the results.

  Exact tests on ten experiments reach p = 0.00195 at best, so a Holm family of more than
  three or four contrasts can only reject unanimous results; families are therefore split
  per quantifier into groups of at most three.
  """
  fam = {}
  for q in ("FCNN", "CAEQ"):
    fam[f"{q}_Table1"] = [(f"{q}_{a}", f"{q}_{b}") for a, b in core.CONTRASTS]
    fam[f"{q}_simDIFF_vs_OFFonly"] = [(f"{q}_Paste_e_simDIFF", f"{q}_Paste_e"), (f"{q}_GAN_e_simDIFF", f"{q}_GAN_e")]
    fam[f"{q}_simDIFF_vs_Simulation"] = [(f"{q}_Paste_e_simDIFF", f"{q}_Simulation"),
                                         (f"{q}_GAN_e_simDIFF", f"{q}_Simulation")]
    fam[f"{q}_Gaussian"] = [(f"{q}_{a}", f"{q}_{b}") for a, b in (
        ("Synthetic_outer", "Simulation"), ("Synthetic_outer", "Paste_e"), ("GAN_e", "Synthetic_outer"))]
    fam[f"{q}_Texture"] = [(f"{q}_Texture_only", f"{q}_Simulation")]
    fam[f"{q}_Smooth"] = [(f"{q}_{a}", f"{q}_{b}") for a, b in (
        ("Smooth_outer", "Simulation"), ("Smooth_outer", "Paste_e"), ("GAN_e", "Smooth_outer"))]
    fam[f"{q}_Smooth_vs_Gaussian"] = [(f"{q}_Smooth_outer", f"{q}_Synthetic_outer")]
    fam[f"{q}_Residual"] = [(f"{q}_{a}", f"{q}_{b}") for a, b in (
        ("Residual_outer", "Simulation"), ("Residual_outer", "Paste_e"), ("GAN_e", "Residual_outer"))]
    fam[f"{q}_Residual_vs_controls"] = [(f"{q}_Residual_outer", f"{q}_Synthetic_outer"),
                                        (f"{q}_Residual_outer", f"{q}_Smooth_outer")]
    # channel axis, as pre-specified by run_clean_core_channels (three contrasts each)
    main = ("Joint_J", "Guided_H", "Preserving_L")
    fam[f"{q}_channels_vs_GAN_e"] = [(f"{q}_{a}", f"{q}_GAN_e") for a in main]
    fam[f"{q}_channels_vs_Simulation"] = [(f"{q}_{a}", f"{q}_Simulation") for a in main]
    fam[f"{q}_channels_vs_GAN_e_simDIFF"] = [(f"{q}_{a}", f"{q}_GAN_e_simDIFF") for a in main]
    fam[f"{q}_L_dose"] = [(f"{q}_{a}", f"{q}_GAN_e_simDIFF") for a in ("Preserving_L", "Preserving_L010",
                                                                     "Preserving_L020")]
  fam["CAEQ_ROI"] = [("CAEQ_" + a, "CAEQ_" + b) for a, b in core.ROI_CONTRASTS]
  for r in ("RunB_1to10Hz_10k", "RunC_2Hz_100k"):
    fam[f"FCNN_{r}"] = [(f"FCNN_{r}", f"FCNN_{a}") for a in ("Simulation", "Paste_e", "GAN_e")]
  for arm in ("Simulation", "Paste_e"):
    fam[f"FCNN_{arm}_width"] = [(f"FCNN_{arm}_{w}", f"FCNN_{arm}") for w in ("W05", "W15", "W20")]
  # CAEQ widths against W10 of the core (Simulation_ROI, Paste_ROI); FULL against W10 is in CAEQ_ROI
  fam["CAEQ_Simulation_width"] = [(f"CAEQ_Simulation_{w}", "CAEQ_Simulation_ROI") for w in ("W05", "W15", "W20")]
  fam["CAEQ_Paste_e_width"] = [(f"CAEQ_Paste_e_{w}", "CAEQ_Paste_ROI") for w in ("W05", "W15", "W20")]
  return fam


def predictions(folder, truth):
  """Max-normalised GABA predictions (144,) of one official output; truth checked."""
  raw = core.read(folder / core.OFFICIAL)
  np.testing.assert_allclose(raw["true"], truth, rtol=0, atol=1e-12)
  return np.asarray(raw["predicted"], dtype=np.float64)[:, 1]


def stats(y, x, groups, labels, weighted):
  """Per-experiment weighted sums (experiments, 5): w, wx, wy, wxx, wxy."""
  out = np.zeros((len(labels), 5))
  for k, e in enumerate(labels):
    m = groups == e
    w = np.full(m.sum(), 1.0 / m.sum() if weighted else 1.0)
    out[k] = (w.sum(), (w * x[m]).sum(), (w * y[m]).sum(), (w * x[m] ** 2).sum(), (w * x[m] * y[m]).sum())
  return out


def slope_of(s):
  """Slope from summed statistics (..., 5)."""
  w, sx, sy, sxx, sxy = np.moveaxis(s, -1, 0)
  return (w * sxy - sx * sy) / (w * sxx - sx ** 2)


def main():
  """Command line entry point."""
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--s2r", type=Path, default=S2R_DEFAULT)
  ap.add_argument("--arm", action="append", default=[], help="extra arm Q_NAME:FAMILY:GLOB (GLOB formatted with "
                  "block, repeat; must match one official file per fit), e.g. channel arms")
  ap.add_argument("--contrast", action="append", default=[], help="extra contrast FAMILY:A:B")
  args = ap.parse_args()
  core.require(not args.out.exists(), f"{args.out} exists; choose a new folder")
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = [str(i) for i in native["ids"]], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  x = truth[:, 1]
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  core.require(core.sha(draws_path) == core.read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name],
               "index draws changed")
  with np.load(draws_path) as d:
    labels, draw_b, draw_e = [str(e) for e in d["experiments"]], d["blocks"], d["draws"]
  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups
  experiment_of = {s: g for g, members in groups.GROUPS.items() for s in members}
  exps = np.array([experiment_of[s] for s in series])
  folders = registry()
  fam = families()
  for spec in args.arm:
    name, family, pattern = spec.split(":", 2)
    rows = []
    for b in core.BLOCKS:
      row = []
      for q in core.REPEATS:
        hits = sorted(Path("/").glob(pattern.format(block=b, repeat=q).lstrip("/")))
        core.require(len(hits) == 1, f"{name} {b} Q{q}: {len(hits)} official files")
        row.append(hits[0].parent)
      rows.append(row)
    folders[name] = rows
  for spec in args.contrast:
    family, a, b = spec.split(":")
    fam.setdefault(family, []).append((a, b))
  missing = sorted(k for k, v in folders.items() if v is None)
  folders = {k: v for k, v in folders.items() if v is not None}
  files, arm_stats = {}, {}
  for name, rows in folders.items():
    per = {"weighted": np.zeros((3, 5, len(labels), 5)), "unweighted": np.zeros((3, 5, len(labels), 5))}
    for i, row in enumerate(rows):
      for j, f in enumerate(row):
        y = predictions(f, truth)
        files[str(f / core.OFFICIAL)] = core.sha(f / core.OFFICIAL)
        for key in per:
          per[key][i, j] = stats(y, x, exps, labels, key == "weighted")
    arm_stats[name] = per

  # references (constant and LCModel), predictions as in references_and_slopes.py
  ref_pred = {}
  const = np.zeros_like(truth)
  for e in labels:
    m = exps == e
    med = np.median(truth[~m], axis=0)
    const[m] = med / med.max()
  ref_pred["Constant"] = const[:, 1]
  lc = {}
  with open(args.s2r, newline="") as f:
    for r in csv.DictReader(f):
      lc.setdefault(r["set"], {})[r["spectrum_id"].rstrip("/")] = r
  for name, by_id in sorted(lc.items()):
    pred = np.array([[float(by_id[i]["pred_" + m] or "nan") for m in METS] for i in ids])
    if name.startswith("DIFF"):
      pred[:, 0] = np.nan
      pn = pred / np.nanmax(pred, axis=1, keepdims=True)
    else:
      pn = pred / pred.max(axis=1, keepdims=True)
    ref_pred["LCModel-" + name] = pn[:, 1]
  ref_stats = {k: {w: stats(v, x, exps, labels, w == "weighted") for w in ("weighted", "unweighted")}
               for k, v in ref_pred.items()}

  def arm_draws(name, key="weighted"):
    s = arm_stats[name][key]  # (3, 5, E, 5)
    summed = s[:, :, draw_e].sum(axis=3)  # (3, 5, D, 5)
    per_block = slope_of(summed).mean(axis=1)  # (3, D)
    return per_block[draw_b, np.arange(len(draw_b))[:, None]].mean(axis=1)

  def arm_point(name, key="weighted"):
    return float(slope_of(arm_stats[name][key].sum(axis=2)).mean())

  def ref_draws(name, key="weighted"):
    return slope_of(ref_stats[name][key][draw_e].sum(axis=1))

  def ref_point(name, key="weighted"):
    return float(slope_of(ref_stats[name][key].sum(axis=0)))

  slopes = []
  for name in sorted(arm_stats):
    d = arm_draws(name)
    lo, hi = np.percentile(d, [2.5, 97.5])
    slopes.append({"arm": name, "slope_weighted": arm_point(name), "CI95_lower": float(lo), "CI95_upper": float(hi),
                   "slope_unweighted_OLS": arm_point(name, "unweighted")})
  for name in sorted(ref_stats):
    d = ref_draws(name)
    lo, hi = np.percentile(d, [2.5, 97.5])
    slopes.append({"arm": name, "slope_weighted": ref_point(name), "CI95_lower": float(lo), "CI95_upper": float(hi),
                   "slope_unweighted_OLS": ref_point(name, "unweighted")})
  for q in ("FCNN", "CAEQ"):  # one family of three per quantifier and reference: the Table 1 arms against it
    for r in sorted(ref_stats):
      fam[f"{q}_vs_{r}"] = [(f"{q}_{a}", r) for a in ("Simulation", "Paste_e", "GAN_e")]

  contrasts = []
  for family, pairs in fam.items():
    rows = []
    for a, b in pairs:
      known = set(arm_stats) | set(ref_stats)
      if a not in known or b not in known:
        continue
      da = arm_draws(a) if a in arm_stats else ref_draws(a)
      db = arm_draws(b) if b in arm_stats else ref_draws(b)
      diff = da - db
      point = (arm_point(a) if a in arm_stats else ref_point(a)) - (arm_point(b) if b in arm_stats else ref_point(b))
      lo, hi = np.percentile(diff, [2.5, 97.5])
      far = min((diff <= 0).sum(), (diff >= 0).sum())
      p = min(1.0, 2.0 * (1 + far) / (1 + len(diff)))
      rows.append({"family": family, "contrast": f"{a}_minus_{b}", "slope_difference": point, "CI95_lower": float(lo),
                   "CI95_upper": float(hi), "bootstrap_p": p})
    if rows:
      order = np.argsort([r["bootstrap_p"] for r in rows])
      running = 0.0
      for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i]["bootstrap_p"]))
        rows[i]["holm_p"] = running
      contrasts += rows
  args.out.mkdir(parents=True)
  for name, table in (("gaba_slopes.csv", slopes), ("gaba_slope_contrasts.csv", contrasts)):
    with open(args.out / name, "w", newline="") as f:
      w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
      w.writeheader()
      w.writerows(table)
  here = Path(__file__).resolve()
  (args.out / "receipt.json").write_text(json.dumps({
      "status": "CLEAN_GABA_SLOPES", "estimator": "weighted least squares, acquisition weight 1/(acquisitions of its "
      "experiment); unweighted OLS reported alongside", "missing_arms": missing, "extra_arms": args.arm,
      "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in fam.items()},
      "outputs_sha256": {n: core.sha(args.out / n) for n in ("gaba_slopes.csv", "gaba_slope_contrasts.csv")},
      "index_draws": {str(draws_path): core.sha(draws_path)}, "s2r_predictions": {str(args.s2r): core.sha(args.s2r)},
      "code_sha256": {str(here): core.sha(here)}, "official_error_files_sha256": files}, indent=2) + "\n")
  for r in slopes:
    print(f"{r['arm']:28s} {r['slope_weighted']:.3f} [{r['CI95_lower']:.3f}, {r['CI95_upper']:.3f}]  "
          f"OLS {r['slope_unweighted_OLS']:.3f}")
  for r in contrasts:
    print(f"{r['family']:22s} {r['contrast']:52s} {r['slope_difference']:+.3f} [{r['CI95_lower']:+.3f}, "
          f"{r['CI95_upper']:+.3f}] Holm p {r['holm_p']:.3f}")
  if missing:
    print("not yet complete:", ", ".join(missing))


if __name__ == "__main__":
  main()
