#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Glu/Gln separation of every clean-rerun arm on the 144 phantom acquisitions.

Inputs per fit: the official benchmark_all_max_quantify.csv (max-normalised predicted and
prepared values per acquisition) next to its evaluation_completion.json; the CSV is
checked against the official JSON (predicted and true), against the prepared values of
benchmark_native.npz and against the per-metabolite MAE of the completion file.

Per fit, with e_Glu = predicted - prepared Glu, e_Gln likewise and e_Glx = e_Glu + e_Gln,
each of the ten experiments weighted equally (acquisition weight 1/(acquisitions of its
experiment); E4a-d form E4, E9a-b form E9):
  MAE_Glu, MAE_Gln, MAE_Glx  experiment-weighted mean absolute errors;
  SI = MAE_Glx / (MAE_Glu + MAE_Gln)  separation index; 1 when the two errors always
       have the same sign, about 0.71 for independent errors of equal size, 0 when the
       errors cancel exactly (Glx right, the split between Glu and Gln wrong);
  corr_pooled  weighted Pearson correlation of e_Glu and e_Gln over all acquisitions;
  corr_within  the same after centring the errors within each experiment (pooled
       within-experiment covariance), which removes experiment-level offsets; strongly
       negative means Glu and Gln trade off at fixed prepared values;
  slope_Glu, slope_Gln  weighted least-squares slope of predicted on prepared (as the
       clean GABA slope), with the unweighted OLS slope alongside;
  E9_*  the same correlation and SI on E9 alone, and the OLS coefficients of predicted
       Glu and Gln on prepared Glu and Gln jointly (with intercept) over the E9
       acquisitions: b_X_on_Y is the coefficient of prepared Y for predicted X.
Metrics are computed per fit, then averaged over seeds within block and over blocks.

Glu and Gln are varied independently only where the prepared mM design within an
experiment has rank 2; design.csv lists this per experiment.

Paired contrasts (arm a minus arm b, same quantifier): GAN_e - Simulation and
GAN_e - Paste_e (family Table1); Joint_J, Guided_H and Preserving_L - GAN_e (family
channels). Interval: experiment-level bootstrap, the ten experiments resampled with
replacement, 10,000 draws, fixed seed; blocks and seeds are not resampled. Each draw
recomputes every fit's metrics from per-experiment sufficient statistics summed with
multiplicity. 95% percentile interval, two-sided bootstrap p (1 + #draws on the far
side of zero) * 2 / (1 + draws), capped at 1, Holm within family per measure.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import analyse_clean_gaba_slopes as gs
from models.cyclegan.GAN_check.analysis import run_clean_core as core

PAIRED = core.ROOT / "outputs/cycle_gan_run/clean_core_paired_20261201_v1"
OUT_DEFAULT = core.CORE / "glu_gln_separation"
QUANTIFY = "benchmark_all_max_quantify.csv"
METS = ("Cr", "GABA", "Gln", "Glu", "NAA")
GLN, GLU = METS.index("Gln"), METS.index("Glu")
LABELS = ("E1", "E2", "E3", "E4", "E6", "E7", "E8", "E9", "E11", "E14")
SEED = 20261201
DRAWS = 10000
# per-experiment statistics (each a mean over the experiment's acquisitions)
STATS = ("n", "abs_glu", "abs_gln", "abs_glx", "e_glu", "e_gln", "e_glu2", "e_gln2", "e_glu_gln",
         "w_glu2", "w_gln2", "w_glu_gln", "x_glu", "y_glu", "xx_glu", "xy_glu", "x_gln", "y_gln", "xx_gln",
         "xy_gln")
S = {k: i for i, k in enumerate(STATS)}
MEASURES = ("MAE_Glu", "MAE_Gln", "MAE_Glx", "SI", "corr_pooled", "corr_within", "slope_Glu", "slope_Gln")
FAMILIES = {"Table1": (("GAN_e", "Simulation"), ("GAN_e", "Paste_e")),
            "channels": (("Joint_J", "GAN_e"), ("Guided_H", "GAN_e"), ("Preserving_L", "GAN_e"))}


def registry():
  """(quantifier, arm) -> (root name, official-output folders 3 x 5) for the requested roots."""
  arms = {}
  for arm in core.FCNN_ARMS | core.SIMDIFF_FCNN:
    arms[("FCNN", arm)] = (core.CORE, gs.fcnn_folders(core.CORE, arm))
  for letter, arm in (core.CAEQ_ARMS | core.SIMDIFF_CAEQ).items():
    arms[("CAEQ", arm)] = (core.CORE, gs.caeq_folders(core.CORE, letter))
  for arm in ("Synthetic_outer", "Texture_only", "RunB_1to10Hz_10k", "RunC_2Hz_100k"):
    arms[("FCNN", arm)] = (gs.CTRL, gs.fcnn_folders(gs.CTRL, arm))
  for arm, letter in (("Synthetic_outer", "X"), ("Texture_only", "T")):
    arms[("CAEQ", arm)] = (gs.CTRL, gs.caeq_folders(gs.CTRL, letter))
  for root, arm, letter in ((gs.OUTS, "Smooth_outer", "M"), (gs.RESID, "Residual_outer", "R"),
                            (PAIRED, "Paste_pair", "Y")):
    arms[("FCNN", arm)] = (root, gs.fcnn_folders(root, arm))
    arms[("CAEQ", arm)] = (root, gs.caeq_folders(root, letter))
  for arm, letter in gs.CHANNEL_ARMS.items():
    arms[("FCNN", arm)] = (gs.CHAN, gs.fcnn_folders(gs.CHAN, arm))
    arms[("CAEQ", arm)] = (gs.CHAN, gs.caeq_folders(gs.CHAN, letter))
  return arms


def read_quantify(path, ids):
  """Predicted and prepared values (144, 5) of an official quantify CSV, in the order of ids."""
  rows, cur = {}, None
  with open(path) as f:
    for line in f:
      line = line.strip()
      if line.startswith("Spectrum: "):
        cur = line[len("Spectrum: "):].rstrip("/")
        core.require(cur not in rows, f"{path}: duplicate {cur}")
        rows[cur] = {}
        continue
      parts = line.split(",")
      if cur is not None and len(parts) == 4 and parts[0] in METS:
        core.require(parts[0] not in rows[cur], f"{path}: duplicate {parts[0]} in {cur}")
        rows[cur][parts[0]] = (float(parts[1]), float(parts[2]))
  core.require(set(rows) == set(ids), f"{path}: acquisition ids differ from benchmark_native")
  core.require(all(set(rows[i]) == set(METS) for i in ids), f"{path}: missing metabolites")
  pred = np.array([[rows[i][m][0] for m in METS] for i in ids])
  true = np.array([[rows[i][m][1] for m in METS] for i in ids])
  return pred, true


def experiment_stats(pred, truth, exps):
  """Per-experiment statistics (experiments, len(STATS))."""
  eg, eq = pred[:, GLU] - truth[:, GLU], pred[:, GLN] - truth[:, GLN]
  out = np.zeros((len(LABELS), len(STATS)))
  for k, e in enumerate(LABELS):
    m = exps == e
    a, b = eg[m], eq[m]
    xg, yg, xq, yq = truth[m, GLU], pred[m, GLU], truth[m, GLN], pred[m, GLN]
    v = {"n": m.sum(), "abs_glu": np.abs(a).mean(), "abs_gln": np.abs(b).mean(), "abs_glx": np.abs(a + b).mean(),
         "e_glu": a.mean(), "e_gln": b.mean(), "e_glu2": (a * a).mean(), "e_gln2": (b * b).mean(),
         "e_glu_gln": (a * b).mean(), "w_glu2": ((a - a.mean()) ** 2).mean(), "w_gln2": ((b - b.mean()) ** 2).mean(),
         "w_glu_gln": ((a - a.mean()) * (b - b.mean())).mean(), "x_glu": xg.mean(), "y_glu": yg.mean(),
         "xx_glu": (xg * xg).mean(), "xy_glu": (xg * yg).mean(), "x_gln": xq.mean(), "y_gln": yq.mean(),
         "xx_gln": (xq * xq).mean(), "xy_gln": (xq * yq).mean()}
    out[k] = [v[s] for s in STATS]
  return out


def metrics(summed, count):
  """Measures from statistics summed over (drawn) experiments; count = experiments summed."""
  g = lambda k: summed[..., S[k]] / count  # noqa: E731
  out = {"MAE_Glu": g("abs_glu"), "MAE_Gln": g("abs_gln"), "MAE_Glx": g("abs_glx")}
  out["SI"] = out["MAE_Glx"] / (out["MAE_Glu"] + out["MAE_Gln"])
  cov = g("e_glu_gln") - g("e_glu") * g("e_gln")
  out["corr_pooled"] = cov / np.sqrt((g("e_glu2") - g("e_glu") ** 2) * (g("e_gln2") - g("e_gln") ** 2))
  out["corr_within"] = g("w_glu_gln") / np.sqrt(g("w_glu2") * g("w_gln2"))
  for m in ("glu", "gln"):
    out["slope_" + m.capitalize()] = (g("xy_" + m) - g("x_" + m) * g("y_" + m)) / (g("xx_" + m) - g("x_" + m) ** 2)
  return out


def ols_slopes(stats):
  """Unweighted OLS slopes of Glu and Gln from per-experiment statistics (experiments, STATS)."""
  n = stats[:, S["n"]]
  res = {}
  for m in ("glu", "gln"):
    sw, sx, sy = n.sum(), (n * stats[:, S["x_" + m]]).sum(), (n * stats[:, S["y_" + m]]).sum()
    sxx, sxy = (n * stats[:, S["xx_" + m]]).sum(), (n * stats[:, S["xy_" + m]]).sum()
    res["slope_" + m.capitalize() + "_OLS"] = (sw * sxy - sx * sy) / (sw * sxx - sx ** 2)
  return res


def e9_measures(pred, truth, exps):
  """E9 only: error correlation, SI and joint OLS coefficients."""
  m = exps == "E9"
  a, b = pred[m, GLU] - truth[m, GLU], pred[m, GLN] - truth[m, GLN]
  design = np.column_stack([np.ones(m.sum()), truth[m, GLU], truth[m, GLN]])
  coef, *_ = np.linalg.lstsq(design, np.column_stack([pred[m, GLU], pred[m, GLN]]), rcond=None)
  return {"E9_corr": float(np.corrcoef(a, b)[0, 1]),
          "E9_SI": float(np.abs(a + b).mean() / (np.abs(a).mean() + np.abs(b).mean())),
          "E9_b_Glu_on_Glu": float(coef[1, 0]), "E9_b_Glu_on_Gln": float(coef[2, 0]),
          "E9_b_Gln_on_Glu": float(coef[1, 1]), "E9_b_Gln_on_Gln": float(coef[2, 1])}


def design_table(reference, series, exps):
  """Per experiment: is the prepared (Glu, Gln) mM design of rank 2 (independent variation)?"""
  rows = []
  for e in LABELS:
    m = exps == e
    glu, gln = reference[m, GLU], reference[m, GLN]
    centred = np.column_stack([glu - glu.mean(), gln - gln.mean()])
    sv = np.linalg.svd(centred, compute_uv=False)
    rank = int((sv > 1e-9 * max(1.0, sv.max())).sum()) if sv.max() > 0 else 0
    pos = glu > 0
    ratios = sorted({round(float(r), 4) for r in gln[pos] / glu[pos]})
    corr = float(np.corrcoef(glu, gln)[0, 1]) if rank == 2 else float("nan")
    rows.append({"experiment": e, "series": "+".join(sorted(set(series[m].tolist()))), "acquisitions": int(m.sum()),
                 "distinct_Glu_Gln_pairs": len({(float(x), float(y)) for x, y in zip(glu, gln)}),
                 "Glu_mM_min": float(glu.min()), "Glu_mM_max": float(glu.max()), "Gln_mM_min": float(gln.min()),
                 "Gln_mM_max": float(gln.max()), "Gln_over_Glu_ratios": ";".join(f"{r:g}" for r in ratios),
                 "design_rank": rank, "Glu_Gln_mM_corr": corr, "independent": rank == 2})
  return rows


def write_csv(path, table):
  """Write a list of dicts as CSV."""
  with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)


def main():
  """Command line entry point."""
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
  args = ap.parse_args()
  core.require(not args.out.exists(), f"{args.out} exists; choose a new folder")
  native_path = core.CORE / "block01/caeq/benchmark_native.npz"
  with np.load(native_path) as native:
    ids, series, reference = [str(i).rstrip("/") for i in native["ids"]], native["series"].astype(str), native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  exps = np.array([re.sub(r"[a-z]$", "", s) for s in series])
  core.require(set(exps.tolist()) == set(LABELS), "experiment labels changed")

  inputs = {str(native_path): core.sha(native_path)}
  reg = registry()
  missing = sorted(f"{q}_{a}" for (q, a), (_, v) in reg.items() if v is None)
  per_fit, arm_rows, arm_stats = [], [], {}
  rng = np.random.default_rng(SEED)
  draws = rng.integers(0, len(LABELS), size=(DRAWS, len(LABELS)))
  counts = np.stack([np.bincount(d, minlength=len(LABELS)) for d in draws]).astype(np.float64)  # (D, E)
  boot_means = {}
  for (q, arm), (root, rows) in sorted(reg.items()):
    if rows is None:
      continue
    st = np.zeros((len(core.BLOCKS), len(core.REPEATS), len(LABELS), len(STATS)))
    point, ols, e9 = [], [], []
    for i, row in enumerate(rows):
      for j, f in enumerate(row):
        pred, true = read_quantify(f / QUANTIFY, ids)
        np.testing.assert_allclose(true, truth, rtol=0, atol=1e-12)
        raw = core.read(f / core.OFFICIAL)
        np.testing.assert_allclose(np.asarray(raw["predicted"]), pred, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(raw["true"]), truth, rtol=0, atol=1e-12)
        comp_path = f / "evaluation_completion.json"
        if not comp_path.is_file():  # FCNN: completion file sits above the attempt folder
          comp_path = f.parent / "evaluation_completion.json"
        comp = core.read(comp_path)
        for m in ("Glu", "Gln"):
          k = METS.index(m)
          core.require(abs(np.abs(pred[:, k] - truth[:, k]).mean() - comp["per_metabolite_MAE"][m]) < 1e-9,
                       f"{f}: {m} MAE differs from completion file")
        for p in (f / QUANTIFY, f / core.OFFICIAL, comp_path):
          inputs[str(p)] = core.sha(p)
        st[i, j] = experiment_stats(pred, truth, exps)
        pm = {k: float(v) for k, v in metrics(st[i, j].sum(axis=0), len(LABELS)).items()}
        po = {k: float(v) for k, v in ols_slopes(st[i, j]).items()}
        pe = e9_measures(pred, truth, exps)
        point.append(pm)
        ols.append(po)
        e9.append(pe)
        per_fit.append({"quantifier": q, "arm": arm, "block": core.BLOCKS[i], "repeat": core.REPEATS[j]} | pm | po | pe)
    arm_stats[(q, arm)] = st
    boot = metrics(np.einsum("de,brek->brdk", counts, st), len(LABELS))  # (3, 5, D) each
    boot_means[(q, arm)] = {k: v.mean(axis=(0, 1)) for k, v in boot.items()}  # seeds and blocks averaged
    avg = lambda dicts, k: float(np.mean([d[k] for d in dicts]))  # noqa: E731  (3 x 5 equal: seed then block mean)
    out = {"quantifier": q, "arm": arm, "root": Path(root).name, "fits": len(point)}
    for k in MEASURES:
      out[k] = avg(point, k)
      if k in ("SI", "corr_within"):
        lo, hi = np.nanpercentile(boot_means[(q, arm)][k], [2.5, 97.5])
        out[k + "_CI95_lower"], out[k + "_CI95_upper"] = float(lo), float(hi)
    for k in ("slope_Glu_OLS", "slope_Gln_OLS"):
      out[k] = avg(ols, k)
    for k in e9[0]:
      out[k] = avg(e9, k)
    arm_rows.append(out)

  contrasts = []
  for q in ("FCNN", "CAEQ"):
    for family, pairs in FAMILIES.items():
      for measure in MEASURES:
        rows = []
        for a, b in pairs:
          if (q, a) not in arm_stats or (q, b) not in arm_stats:
            continue
          diff = boot_means[(q, a)][measure] - boot_means[(q, b)][measure]
          nan = int(np.isnan(diff).sum())
          diff = diff[~np.isnan(diff)]
          pa = next(r[measure] for r in arm_rows if (r["quantifier"], r["arm"]) == (q, a))
          pb = next(r[measure] for r in arm_rows if (r["quantifier"], r["arm"]) == (q, b))
          lo, hi = np.percentile(diff, [2.5, 97.5])
          far = min((diff <= 0).sum(), (diff >= 0).sum())
          rows.append({"quantifier": q, "family": family, "measure": measure, "contrast": f"{a}_minus_{b}",
                       "a": pa, "b": pb, "difference": pa - pb, "CI95_lower": float(lo), "CI95_upper": float(hi),
                       "bootstrap_p": min(1.0, 2.0 * (1 + far) / (1 + len(diff))), "nan_draws": nan})
        if rows:
          order = np.argsort([r["bootstrap_p"] for r in rows], kind="stable")
          running = 0.0
          for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(rows) - rank) * rows[i]["bootstrap_p"]))
            rows[i]["holm_p"] = running
          contrasts += rows

  design = design_table(reference, series, exps)
  args.out.mkdir(parents=True)
  outputs = {"glu_gln_separation.csv": arm_rows, "glu_gln_contrasts.csv": contrasts, "glu_gln_per_fit.csv": per_fit,
             "design.csv": design}
  for name, table in outputs.items():
    write_csv(args.out / name, table)
  here = Path(__file__).resolve()
  qualifying = [r for r in design if r["independent"]]
  (args.out / "receipt.json").write_text(json.dumps({
      "status": "GLU_GLN_SEPARATION", "estimator": "per fit, experiments weighted equally; seeds averaged within "
      "block, blocks averaged; see the script docstring",
      "bootstrap": {"kind": "experiments resampled with replacement; blocks and seeds fixed", "draws": DRAWS,
                    "seed": SEED, "generator": "numpy.random.default_rng(seed).integers(0, 10, (draws, 10))"},
      "experiments": list(LABELS), "independent_experiments": [r["experiment"] for r in qualifying],
      "independent_acquisitions": sum(r["acquisitions"] for r in qualifying),
      "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in FAMILIES.items()}, "measures": list(MEASURES),
      "missing_arms": missing, "numpy": np.__version__,
      "outputs_sha256": {n: core.sha(args.out / n) for n in outputs},
      "code_sha256": {str(here): core.sha(here)}, "inputs_sha256": inputs}, indent=2) + "\n")

  for r in design:
    print(f"{r['experiment']:4s} n={r['acquisitions']:2d} pairs={r['distinct_Glu_Gln_pairs']:2d} "
          f"rank={r['design_rank']} ratios={r['Gln_over_Glu_ratios']}")
  print(f"independent: {[r['experiment'] for r in qualifying]}, "
        f"{sum(r['acquisitions'] for r in qualifying)} acquisitions")
  for r in arm_rows:
    print(f"{r['quantifier']} {r['arm']:18s} Glu {r['MAE_Glu']:.4f} Gln {r['MAE_Gln']:.4f} Glx {r['MAE_Glx']:.4f} "
          f"SI {r['SI']:.3f} rp {r['corr_pooled']:+.3f} rw {r['corr_within']:+.3f} "
          f"sGlu {r['slope_Glu']:.3f} sGln {r['slope_Gln']:.3f} E9 r {r['E9_corr']:+.3f} SI {r['E9_SI']:.3f}")
  for r in contrasts:
    print(f"{r['quantifier']} {r['family']:8s} {r['measure']:11s} {r['contrast']:30s} {r['difference']:+.4f} "
          f"[{r['CI95_lower']:+.4f}, {r['CI95_upper']:+.4f}] p {r['bootstrap_p']:.4f} Holm {r['holm_p']:.4f}")
  if missing:
    print("not complete:", ", ".join(missing))


if __name__ == "__main__":
  main()
