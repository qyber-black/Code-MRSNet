#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Analysis of record of the measured LCModel fit-residual comparator (Residual_outer).

run_clean_core_residual.analyse is bound by the frozen residual launch and corrects five
contrasts per quantifier in one Holm family. With exact Wilcoxon tests on ten experiment
means the smallest attainable p is 0.00195, so a family of five can only reject unanimous
results. This script, fixed before any residual fit, uses the same official error files,
released index draws and bootstrap, with families of at most three per quantifier:

  Residual:           Residual_outer - Simulation, Residual_outer - Paste_e, GAN_e - Residual_outer
  Residual_controls:  Residual_outer - Synthetic_outer (Gaussian), Residual_outer - Smooth_outer

GABA MAE is the primary endpoint (printed first); the GABA slope of the arm is in
analyse_clean_gaba_slopes.py. Output: clean_core_residual_20261201_v1/analysis_record/.
"""

from __future__ import annotations

import json

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_residual as residual

FAMILIES = {
    "Residual": (("Residual_outer", "Simulation"), ("Residual_outer", "Paste_e"), ("GAN_e", "Residual_outer")),
    "Residual_controls": (("Residual_outer", "Synthetic_outer"), ("Residual_outer", "Smooth_outer")),
}


def main() -> None:
  """Bootstrap and exact Wilcoxon/Holm with families of at most three."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  read, sha, require = core.read, core.sha, core.require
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
  by["FCNN_Synthetic_outer"], by["CAEQ_Synthetic_outer"] = fcnn(residual.CONTROLS, "Synthetic_outer"), caeq(
      residual.CONTROLS, "X")
  by["FCNN_Smooth_outer"], by["CAEQ_Smooth_outer"] = fcnn(residual.OUTSIDE, "Smooth_outer"), caeq(residual.OUTSIDE, "M")
  by["FCNN_Residual_outer"], by["CAEQ_Residual_outer"] = fcnn(residual.RESIDUAL, residual.ARM), caeq(
      residual.RESIDUAL, residual.LETTER)
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for here, there in ((residual.RESIDUAL / "fcnn" / b, core.CORE / "fcnn" / b),
                          (residual.RESIDUAL / b / "caeq", core.CORE / b / "caeq")):
        name = f"Q{q}_initial_weights.json"
        require(read(here / name)["sha256"] == read(there / name)["sha256"], f"{here}/{name}: differs from core")
  families = {f"{q}_{name}": [(f"{q}_{a}", f"{q}_{c}") for a, c in pairs]
              for q in ("FCNN", "CAEQ") for name, pairs in FAMILIES.items()}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = residual.RESIDUAL / "analysis_record"
  require(not out.exists(), f"{out} exists")
  here = residual.ROOT / "models/cyclegan/GAN_check/analysis/analyse_clean_residual.py"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)},
                        "CLEAN_CORE_RESIDUAL_ANALYSIS_OF_RECORD",
                        {"arms_mean": {k: {"5met": float(v.mean(axis=(0, 1, 2))[0]),
                                           "GABA": float(v.mean(axis=(0, 1, 2))[2])} for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "analysis_code_sha256": residual.code_hashes() | {str(here): sha(here)},
                         "official_error_files_sha256": error_files})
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
  (out / "wilcoxon_holm.json").write_text(json.dumps(
      {"families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()}, "tests": tests}, indent=2) + "\n")
  for endpoint in ("GABA", "5met"):  # GABA first
    for r in rows:
      if r[1] == endpoint:
        print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


if __name__ == "__main__":
  main()
