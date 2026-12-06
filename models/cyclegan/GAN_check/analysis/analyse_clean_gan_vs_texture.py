#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CycleGAN minus Texture only on the clean core: the missing cell of the outside-window table.

Texture only (inside-window donor texture, simulated OFF outside; run_clean_core_controls, CAEQ
letter T) and GAN_e (the same texture inside, generator output outside; run_clean_core) share
splits, labels, seeds, initial weights, divisors and phantom inputs, so their difference isolates
the generated outside-window content. Analysis as run_clean_core_controls.analyse: the
ten-experiment x three-block paired bootstrap over the released index draws and exact two-sided
Wilcoxon tests on the ten experiment means, Holm within each quantifier and endpoint over the
family {Texture_only minus Simulation, GAN_e minus Texture_only} (the controls analysis tested the
first alone). Reads only existing official evaluations; writes paired_contrasts.csv,
wilcoxon_holm.json and receipt.json to --out.

  python -m models.cyclegan.GAN_check.analysis.analyse_clean_gan_vs_texture --out DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_controls as controls

CONTRASTS = (("Texture_only", "Simulation"), ("GAN_e", "Texture_only"))


def main() -> None:
  """Bootstrap and Wilcoxon/Holm of the two contrasts for both quantifiers."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  core.require(not args.out.exists(), f"{args.out} exists; choose a new folder")
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  files = {}

  def collect(folders):
    files.update({str(f / core.OFFICIAL): core.sha(f / core.OFFICIAL) for row in folders for f in row})
    return np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])

  def fcnn(root, arm):
    cells = [[root / "fcnn" / b / arm / f"Q{q}" for q in core.REPEATS] for b in core.BLOCKS]
    return collect([[c / core.read(c / "evaluation_completion.json")["attempt"] for c in row] for row in cells])

  def caeq(root, letter):
    return collect([[root / b / "caeq/CAEQ" / f"Q{q}" / letter for q in core.REPEATS] for b in core.BLOCKS])

  by = {"FCNN_Simulation": fcnn(core.CORE, "Simulation"), "FCNN_GAN_e": fcnn(core.CORE, "GAN_e"),
        "FCNN_Texture_only": fcnn(controls.CONTROLS, "Texture_only"),
        "CAEQ_Simulation": caeq(core.CORE, "S"), "CAEQ_GAN_e": caeq(core.CORE, "G"),
        "CAEQ_Texture_only": caeq(controls.CONTROLS, "T")}
  families = {f"{q}_texture": [(f"{q}_{a}", f"{q}_{c}") for a, c in CONTRASTS] for q in ("FCNN", "CAEQ")}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  rows = boot.bootstrap(tensors, series, data, args.out, {str(draws_path): core.sha(draws_path)},
                        "CLEAN_GAN_VS_TEXTURE_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "official_error_files_sha256": files,
                         "analysis_code_sha256": {str(Path(__file__).resolve()): core.sha(Path(__file__).resolve())}})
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
  core.write(args.out / "wilcoxon_holm.json", {"method": "exact two-sided Wilcoxon on the ten experiment means; Holm "
                                                         "within family and endpoint", "tests": tests})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


if __name__ == "__main__":
  main()
