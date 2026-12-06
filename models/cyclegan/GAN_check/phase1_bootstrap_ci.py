#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase-1 metabolite-wise bootstrap 95% CIs for the ablation table.

For each method row we have 3 seeds x 5 folds = 15 MRSNet models, each benchmarked
on the SAME 144-recipe phantom set. The per-fold benchmark JSON stores the raw
signed per-recipe error vector (`error`: 144 x [Cr,GABA,Gln,Glu,NAA]).

Statistic: per-phantom (per-subject) non-parametric bootstrap over the 144 recipes.
For each recipe we average the absolute error across the 15 models, giving 144
per-recipe values whose mean equals the reported point estimate exactly (balanced
design). We then bootstrap-resample those 144 values 10,000x and take the 2.5/97.5
percentiles of the resampled mean. Seed/fold (model) variability is captured
separately by the aggregate mean+/-SD columns; this CI reflects phantom-to-phantom
(potentially skewed, non-Gaussian) variability of the reported mean.

Output: prints main-table cells `mean [lo, hi]` and a supplementary distributional
summary (mean, SD, median, IQR, 95% CI, min-max), and dumps everything to JSON.
"""
import argparse
import hashlib
import json, os
from pathlib import Path
import numpy as np

MD = ("data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/"
      "Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/"
      "fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_"
      "sobol_1.0-adc_normal-0.0-0.03_10000-1")
MET = ["Cr", "GABA", "Gln", "Glu"]          # NAA excluded (near-degenerate under max-norm)
MET_IDX = [0, 1, 2, 3]
N_BOOT = 10000
RNG = np.random.default_rng(20260705)

ROWS = [
    ("no-flow baseline",                 [93, 94, 95]),
    ("ROI-noise-only (no G)",            [104, 105, 106]),
    ("fixed-template-only (no G)",       [107, 108, 109]),
    ("G-non-ROI-only",                   [110, 111, 112]),
    ("ROI-noise + fixed-template",       [87, 96, 97]),
    ("CycleGAN (real ROI texture)",      [84, 98, 99]),
    ("ROI -> white Gaussian",            [86, 100, 101]),
    ("ROI -> PSD-matched",               [85, 102, 103]),
    ("ROI -> smooth",                    [119, 120, 121]),
    ("ROI -> narrow-atten",              [122, 123, 124]),
    ("smooth (standalone)",              [113, 114, 115]),
    ("narrow-atten (standalone)",        [116, 117, 118]),
]
FNAME = "benchmark_all_max_concentration_errors.json"


def per_recipe_abserr(seeds):
  """Return (144, 4) per-recipe abs error averaged over the 15 models."""
  stacks = []
  for s in seeds:
    for fold in range(5):
      p = f"{MD}/KFold_5-{s}/fold-{fold}/{FNAME}"
      if not os.path.exists(p):
        raise FileNotFoundError(p)
      err = np.asarray(json.load(open(p))["error"], dtype=float)  # (144, 5)
      stacks.append(np.abs(err[:, MET_IDX]))                       # (144, 4)
  arr = np.stack(stacks, axis=0)          # (15, 144, 4)
  return arr.mean(axis=0)                  # (144, 4)  per-recipe mean |error|


def bootstrap_ci(vals):
  """vals: (144,) -> (mean, lo95, hi95) via 10k non-parametric bootstrap of the mean."""
  n = vals.shape[0]
  idx = RNG.integers(0, n, size=(N_BOOT, n))
  boot_means = vals[idx].mean(axis=1)
  lo, hi = np.percentile(boot_means, [2.5, 97.5])
  return float(vals.mean()), float(lo), float(hi)



def manifest_results(manifest_path):
  """Apply the historical acquisition-row bootstrap to explicit benchmark groups.

  These are conditional intervals for fixed fitted models, not preparation-cluster
  intervals or intervals covering training randomness. The manifest fixes row order
  and metabolite order, which also fixes consumption of the original RNG stream.
  """
  manifest = json.loads(manifest_path.read_text())
  metabolites = manifest.get("metabolites", MET)
  indices = [["Cr", "GABA", "Gln", "Glu", "NAA"].index(m) for m in metabolites]
  results, hashes = {}, {}
  for group in manifest["groups"]:
    label = group["label"]
    if label in results:
      raise ValueError(f"Duplicate group: {label}")
    stacks, means, truth, identities = [], [], None, set()
    for record in group["files"]:
      identity = (record["run"], record["fold"])
      if identity in identities:
        raise ValueError(f"Duplicate run/fold: {label} {identity}")
      identities.add(identity)
      path = Path(record["path"])
      payload = path.read_bytes()
      hashes[str(path)] = hashlib.sha256(payload).hexdigest()
      data = json.loads(payload)
      if data["norm"] != "max":
        raise ValueError(f"Wrong normalization: {path}")
      error = np.asarray(data["error"], dtype=float)
      reference = np.asarray(data["true"], dtype=float)
      predicted = np.asarray(data["predicted"], dtype=float)
      if error.shape != (144, 5) or reference.shape != error.shape:
        raise ValueError(f"Wrong benchmark shape: {path}")
      if not np.isfinite(error).all():
        raise ValueError(f"Nonfinite errors: {path}")
      np.testing.assert_allclose(np.abs(error), np.abs(predicted-reference), rtol=0, atol=1e-12)
      if truth is None:
        truth = reference
      np.testing.assert_array_equal(reference, truth)
      values = np.abs(error[:, indices])
      summary = [data[m]["abserror"]["mean"] for m in metabolites]
      np.testing.assert_allclose(values.mean(0), summary, rtol=0, atol=1e-12)
      stacks.append(values)
      means.append(summary)
    runs = sorted({run for run, _ in identities})
    if not runs or identities != {(run, fold) for run in runs for fold in range(5)}:
      raise ValueError(f"Expected all five folds for each run: {label}")
    per_row = np.stack(stacks).mean(0)
    point_means = np.mean(means, axis=0)
    np.testing.assert_allclose(per_row.mean(0), point_means, rtol=0, atol=1e-12)
    row = {"runs": runs, "n_models": len(stacks), "metabolites": {}}
    for j, metabolite in enumerate(metabolites):
      values = per_row[:, j]
      mean, lo, hi = bootstrap_ci(values)
      row["metabolites"][metabolite] = {"mean": mean, "ci95": [lo, hi], "n_rows": 144}
    results[label] = row
  return {"method": "Historical Phase-1 percentile bootstrap: average absolute error over fitted models per acquisition row; resample 144 rows with replacement; 10000 draws; 2.5th/97.5th percentiles.",
          "scope": "Conditional on the fitted models; acquisition-row intervals, not preparation-cluster intervals; training variation is reported separately.",
          "rng_seed": 20260705, "n_resamples": N_BOOT,
          "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
          "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "numpy_version": np.__version__, "source_sha256": hashes, "groups": results}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", type=Path,
                      help="JSON with ordered groups, explicit run/fold/path records and optional metabolites.")
  parser.add_argument("--output", type=Path,
                      default=Path("outputs/analysis/phase1_bootstrap_ci.json"))
  args = parser.parse_args()
  if args.manifest:
    results = manifest_results(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {len(results['groups'])} groups to {args.output}")
    return

  out = {}
  print(f"{'row':<32} " + " ".join(f"{m:>26}" for m in MET))
  for label, seeds in ROWS:
    pr = per_recipe_abserr(seeds)   # (144,4)
    row = {"seeds": seeds, "metabolites": {}}
    cells = []
    for j, m in enumerate(MET):
      v = pr[:, j]
      mean, lo, hi = bootstrap_ci(v)
      q1, med, q3 = np.percentile(v, [25, 50, 75])
      row["metabolites"][m] = {
          "mean": mean, "ci95": [lo, hi], "sd": float(v.std(ddof=1)),
          "median": float(med), "iqr": [float(q1), float(q3)],
          "min": float(v.min()), "max": float(v.max()), "n": int(v.shape[0]),
      }
      cells.append(f"{mean:.3f} [{lo:.3f}, {hi:.3f}]")
    out[label] = row
    print(f"{label:<32} " + " ".join(f"{c:>26}" for c in cells))

  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open("w") as f:
    json.dump(out, f, indent=2)
  print(f"\nwrote {args.output}")

  # sanity: point means must match the previously reported per-metabolite means
  print("\n== sanity: point mean (bootstrap) vs simple grand mean ==")
  for label, seeds in ROWS[:3]:
    pr = per_recipe_abserr(seeds)
    print(label, {m: round(float(pr[:, j].mean()), 3) for j, m in enumerate(MET)})


if __name__ == "__main__":
  main()
