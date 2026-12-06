#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""FCNN Simulation, Paste_e and GAN_e (OFF-only) on 100,000 simulations, clean data.

Completes the 100K comparison of the core constructions for FCNN with the clean final 100K
machinery (run_clean_final.py): the public 2 Hz 100000-1 set, run c's split and divisor
factors, the 100K donor assignment and mean simulated OFF of construction_100k.npz, the block's
10K OFF generator applied to the 100K rows (no generator retrained), the core seeds and FCNN
initial weights, the 144 phantom inputs. Arms:

  Simulation_100K  run c (clean_core_controls RunC_2Hz_100k), the FCNN Simulation arm of the
                   final run: the final freeze proved its Simulation bank equal to run c's byte
                   for byte, so it is reused, not refitted;
  GAN_e_100K       the final run's G bank (built for CAEQ GAN_e by run_clean_final.core_rows),
                   fitted with FCNN;
  Paste_e_100K     a new P bank from run_clean_final.core_rows with the final run's donors,
                   divisor and mean OFF; checked: masked P equals masked G (the shared
                   inside-window texture) and P's ON equals the Simulation bank's ON.

Analysis: the core ten-experiment x three-block bootstrap and exact Wilcoxon/Holm; families of
three: Paste_e_100K minus Simulation_100K, GAN_e_100K minus Simulation_100K, GAN_e_100K minus
Paste_e_100K; and each 100K arm minus its 10K core arm. GABA slopes by analyse_clean_gaba_slopes
(step c100k-slopes). GABA MAE and slope lead, 5-met secondary.

  freeze | fcnn --block B --arm A --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_final as final
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
C100 = ROOT / "outputs/cycle_gan_run/clean_final_c100k_20261202_v1"
LCMODEL_PREDICTIONS = ROOT.parent / "inputs/sim2real/lcmodel_fida_basis_phantom_predictions.csv"
ARMS = {"Paste_e": "P", "GAN_e": "G"}  # fitted here; Simulation is run c
FAMILY = (("Paste_e_100K", "Simulation_100K"), ("GAN_e_100K", "Simulation_100K"), ("GAN_e_100K", "Paste_e_100K"))
VS_10K = (("Simulation_100K", "Simulation"), ("Paste_e_100K", "Paste_e"), ("GAN_e_100K", "GAN_e"))

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_final.py", "run_roi_second_quantifier.py", "run_clean_core_controls.py"))]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def freeze(root: Path) -> None:
  """P banks of the three blocks and the FCNN launch; CPU only."""
  from models.cyclegan import matched_inputs as mi
  require(root == C100.resolve() and not (root / "launch.json").exists(), "c100k already frozen")
  require(read(final.FINAL / "analysis/receipt.json") is not None, "final 100K run not analysed")
  noisy = np.load(final.CONTROLS / "simulations" / final.RUNC / "noisy_native.npy", mmap_mode="r")
  core_launch = read(core.CORE / "launch.json")
  mask = mi.protected_mask(2048)
  cells, report = {}, {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    fin = final.FINAL / bid / "caeq"
    accepted_final = read(fin / "suite_export_acceptance.json")["artifact_sha256"]
    for name in ("S_input.npy", "G_input.npy", "labels_sum.npy"):
      require(sha(fin / "banks" / name) == accepted_final[name], f"{bid}: final {name} changed")
    sim = np.load(fin / "banks/S_input.npy", mmap_mode="r")
    gan = np.load(fin / "banks/G_input.npy", mmap_mode="r")
    with np.load(core.CORE / bid / "gan/paired_donors.npz") as data:
      donor_off = np.asarray(data["scaled_off"])
    construction = final.FINAL / bid / "construction_100k.npz"
    with np.load(construction) as c:
      mean_off, divisor, assigned = c["mean_sim_off"], c["divisor"], c["assignment"]
    n = len(sim)
    out = root / bid
    out.mkdir(parents=True)
    bank = np.lib.format.open_memmap(out / "P_input.npy", mode="w+", dtype="float32", shape=(n, 2, 2, 2048))
    for start in range(0, n, 64):
      sl = slice(start, min(start + 64, n))
      made = final.core_rows(np.asarray(noisy[sl]), divisor[sl], np.ascontiguousarray(donor_off[assigned[sl]]),
                             mean_off, None, mask, {"P"})
      p = made["P"]
      require(np.isfinite(p).all(), f"{bid}: nonfinite P")
      require(np.array_equal(np.where(mask, p, np.float32(0)), np.where(mask, np.asarray(gan[sl]), np.float32(0))),
              f"{bid}/{start}: masked Paste differs from the final CycleGAN bank")
      require(np.array_equal(p[:, 1], np.asarray(sim[sl])[:, 1]), f"{bid}/{start}: Paste ON differs from Simulation")
      bank[sl] = p
    bank.flush()
    paths_common = {"labels": fin / "banks/labels_sum.npy", "membership": fin / "membership_labels.npz",
                    "native": fin / "benchmark_native.npz", "phantom": final.FINAL / bid / "phantom_full.npy"}
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    for arm, spectrum in (("Paste_e", out / "P_input.npy"), ("GAN_e", fin / "banks/G_input.npy")):
      paths = {"spectrum": spectrum, **paths_common}
      cells[f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                               "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (root / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    report[bid] = {"rows": n, "P_sha256": sha(out / "P_input.npy"), "masked_P_equals_masked_final_G": True,
                   "P_ON_equals_Simulation_ON": True, "construction_sha256": sha(construction)}
    print(f"[c100k-freeze] {bid}: {report[bid]}", flush=True)
  write(root / "fcnn/launch.json", {"status": "CLEAN_C100K_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                    "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(), "cells": cells})
  write(root / "launch.json", {"status": "CLEAN_C100K_FROZEN", "final_launch_sha256": sha(final.FINAL / "launch.json"),
                               "simulation_100K": "run c (clean_core_controls RunC_2Hz_100k), reused",
                               "report": report, "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit from the core block's initial weights."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = C100 / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = C100 / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(C100 / "fcnn", bid, arm, repeat, attempt)


def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of the 100K FCNN arms."""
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

  by = {"Simulation_100K": fcnn_errors(final.CONTROLS, final.RUNC)}
  for arm in ARMS:
    by[arm + "_100K"] = fcnn_errors(C100, arm)
  for arm in ("Simulation", "Paste_e", "GAN_e"):
    by[arm] = fcnn_errors(core.CORE, arm)
  by = {"FCNN_" + k: v for k, v in by.items()}
  weights = {}
  for b in core.BLOCKS:
    for q in core.REPEATS:
      mine, theirs = C100 / "fcnn" / b / f"Q{q}_initial_weights.json", core.CORE / "fcnn" / b / f"Q{q}_initial_weights.json"
      require(read(mine)["sha256"] == read(theirs)["sha256"], f"FCNN {b} Q{q}: initial weights differ from core")
      weights[f"FCNN/{b}/Q{q}"] = read(mine)["sha256"]
  families = {"FCNN_c100k": [(f"FCNN_{a}", f"FCNN_{c}") for a, c in FAMILY],
              "FCNN_c100k_vs_10K": [(f"FCNN_{a}", f"FCNN_{c}") for a, c in VS_10K]}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = C100 / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_C100K_ANALYSIS",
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


def slopes_command() -> list:
  """GABA slopes of the 100K arms with this run's families (analyse_clean_gaba_slopes)."""
  official = core.OFFICIAL
  args = ["--out", str(C100 / "gaba_slopes"), "--s2r", str(LCMODEL_PREDICTIONS),
          "--arm", f"FCNN_Simulation_100K:FCNN_c100k:{final.CONTROLS}/fcnn/{{block}}/{final.RUNC}/Q{{repeat}}/attempt*/{official}"]
  for arm in ARMS:
    args += ["--arm", f"FCNN_{arm}_100K:FCNN_c100k:{C100}/fcnn/{{block}}/{arm}/Q{{repeat}}/attempt*/{official}"]
  for a, c in FAMILY:
    args += ["--contrast", f"FCNN_c100k:FCNN_{a}:FCNN_{c}"]
  for a, c in VS_10K:
    args += ["--contrast", f"FCNN_c100k_vs_10K:FCNN_{a}:FCNN_{c}"]
  return py(A + "analyse_clean_gaba_slopes", *args)


def steps():
  """Scheduler steps: 100K FCNN Paste_e and GAN_e cells, the analysis and the GABA slopes."""
  base = "outputs/cycle_gan_run/clean_final_c100k_20261202_v1"
  me = A + "run_clean_final_c100k"
  s = [whole("c100k-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_final_c100k freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for arm in ARMS:
        s.append(whole(f"c100k-fcnn:{b}/{arm}/Q{q}", ("c100k-freeze",),
                       py(me, "fcnn", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{base}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "c100k-freeze"]
  s.append(whole("c100k-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
                 gpu=False))
  s.append(whole("c100k-slopes", ("c100k-analyse",), slopes_command(), ((f"{base}/gaba_slopes/receipt.json", None),),
                 gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "analyse"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm", choices=tuple(ARMS))
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(C100.resolve())
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  else:
    analyse()
