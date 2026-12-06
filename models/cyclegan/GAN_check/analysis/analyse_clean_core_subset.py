#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Analyse the clean core arms: OFF-only Table 1 and window arms early, or all arms at the end.

run_clean_core.analyse needs every arm, including the simulated-DIFF ones, and its
file is hash-bound by the frozen core launches. This script reuses its functions
unchanged (errors, the released-index-draw bootstrap of
run_caeq_matched_regional_controls and the exact Wilcoxon/Holm rule) on the
arms that are complete, writing to a separate folder, so the full analysis is not
affected.

  --subset offonly   Table 1 (Simulation, Paste_e, GAN_e) and the window arms
  --subset full      also the simulated-DIFF arms (the final core analysis)

Holm families (each corrected on its own, per endpoint): FCNN_Table1 and CAEQ_Table1
(Paste-Sim, CycleGAN-Sim, CycleGAN-Paste; comparable with the released Table 1),
CAEQ_ROI (Paste_ROI-Simulation_ROI, Simulation_ROI-Simulation, Paste_ROI-Paste_e),
FCNN_simDIFF and CAEQ_simDIFF (four contrasts each). run_clean_core.analyse, which is
hash-bound by the frozen launches, corrects CAEQ Table 1 and ROI together; this script
is the analysis of record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core


def main(root: Path, subset: str) -> None:
  """Bootstrap and Wilcoxon/Holm for the chosen subset of arms."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  require = core.require
  if subset not in ("offonly", "full"):
    raise SystemExit("--subset offonly or full")
  with np.load(root / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  require(core.sha(draws_path) == core.read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name],
          "index draws changed")
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  fcnn_arms = core.FCNN_ARMS | (core.SIMDIFF_FCNN if subset == "full" else {})
  caeq_arms = core.CAEQ_ARMS | (core.SIMDIFF_CAEQ if subset == "full" else {})
  by, error_files = {}, {}
  for arm in fcnn_arms:
    cells = [[root / "fcnn" / b / arm / f"Q{q}" for q in core.REPEATS] for b in core.BLOCKS]
    folders = [[c / core.read(c / "evaluation_completion.json")["attempt"] for c in row] for row in cells]
    by["FCNN_" + arm] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])
    error_files |= {str(f / core.OFFICIAL): core.sha(f / core.OFFICIAL) for row in folders for f in row}
  for letter, arm in caeq_arms.items():
    folders = [[root / b / "caeq/CAEQ" / f"Q{q}" / letter for q in core.REPEATS] for b in core.BLOCKS]
    by["CAEQ_" + arm] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])
    error_files |= {str(f / core.OFFICIAL): core.sha(f / core.OFFICIAL) for row in folders for f in row}
  families = {"FCNN_Table1": [("FCNN_" + a, "FCNN_" + b) for a, b in core.CONTRASTS],
              "CAEQ_Table1": [("CAEQ_" + a, "CAEQ_" + b) for a, b in core.CONTRASTS],
              "CAEQ_ROI": [("CAEQ_" + a, "CAEQ_" + b) for a, b in core.ROI_CONTRASTS]}
  if subset == "full":
    families["FCNN_simDIFF"] = [("FCNN_" + a, "FCNN_" + b) for a, b in core.SIMDIFF_CONTRASTS]
    families["CAEQ_simDIFF"] = [("CAEQ_" + a, "CAEQ_" + b) for a, b in core.SIMDIFF_CONTRASTS]
  tensors = {f"{a}_minus_{b}": boot.experiment_means(by[a] - by[b], series, data["experiments"])
             for pairs in families.values() for a, b in pairs}
  out = root / f"analysis_{subset}"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): core.sha(draws_path)},
                        f"CLEAN_CORE_SUBSET_{subset.upper()}",
                        {"arms_block_mean_5met": {k: v.mean(axis=(1, 2))[:, 0].tolist() for k, v in by.items()},
                         "subset": subset, "holm_families": {k: [f"{a}_minus_{b}" for a, b in v]
                                                             for k, v in families.items()},
                         "analysis_code_sha256": {str(Path(m.__file__).resolve()): core.sha(Path(m.__file__).resolve())
                                                  for m in (core, boot)} | {
                             str(Path(__file__).resolve()): core.sha(Path(__file__).resolve())},
                         "official_error_files_sha256": error_files})
  tests = {}
  for family, pairs in families.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{b}" for a, b in pairs]
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      holm, running = np.empty(len(p)), 0.0
      for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        holm[i] = running
      for n, raw_p, adj in zip(names, p, holm, strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  (out / "wilcoxon_holm.json").write_text(json.dumps({
      "method": "exact two-sided Wilcoxon signed-rank on the ten experiment means (block means averaged); "
                "Holm within each family and endpoint",
      "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in families.items()}, "tests": tests},
      indent=2) + "\n")
  arms = {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()}
  print("mean 5-met MAE:", {k: round(v, 4) for k, v in arms.items()})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] neg {r[6]}/10 "
          f"Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--root", type=Path, default=core.CORE)
  parser.add_argument("--subset", default="offonly")
  args = parser.parse_args()
  main(args.root.resolve(), args.subset)
