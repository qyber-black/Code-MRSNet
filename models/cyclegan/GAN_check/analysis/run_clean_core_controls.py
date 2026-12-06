#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Mechanism controls and training-data runs b and c on the frozen clean core inputs.

Reuses the clean core run (run_clean_core.py, outputs/cycle_gan_run/clean_core_20261130_v1)
without changing it: its Simulation and Paste_e banks at the matched divisor, block
records and five-seed lists, divisor rule, phantom inputs, labels and splits.

* Mechanism controls, FCNN and CAEQ, 5 seeds x 3 blocks each:
  Synthetic_outer (Gaussian-outer: Paste texture inside the reference windows, an
  RMS-matched centred Gaussian residual outside) and Texture_only (Paste inside,
  Simulation outside), built by run_fcnn_matched_regional_controls.build_banks from the
  core banks with its noise seed. CAEQ letters X (Synthetic_outer) and T (Texture_only).
* Run b: FCNN Table 1 Simulation design (fcnn_default, same fit settings, seeds,
  matched empirical divisor and phantom inputs) trained on a 10,000-row subsample of
  the public 1-10 Hz linewidth set (1.0::0.5::10, sobol, adc 0.03, 100000-1); the
  subsample is fixed across blocks (seed 20261130); the block split and the divisor
  factor permutation follow the core rule.
* Run c: the same on the public 2.0 Hz 100000-1 set; the block 80/20 split uses the
  block split seed on 100000 rows and the divisor factors are drawn with replacement
  from the block's pair0 ratio distribution (seed derived from the split seed, role
  scale-train-100k), because a permutation covers only 10,000 rows.

Every arm of a block starts from the core block's initial weights (same seeds; the
analysis checks the weight hashes against the core ones). Analysis: the core
ten-experiment x three-block bootstrap and exact Wilcoxon/Holm for Synthetic_outer
minus Simulation, Paste_e and GAN_e, Texture_only minus Simulation (both quantifiers),
and runs b and c minus the core Simulation, Paste_e and GAN_e (FCNN).

  freeze | fcnn --block B --arm A --repeat Q | caeq --block B --arm L --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401
from models.cyclegan.matched_inputs import METABOLITES

A = "models.cyclegan.GAN_check.analysis."
CONTROLS = ROOT / "outputs/cycle_gan_run/clean_core_controls_20261130_v1"
SIMS = {"RunB_1to10Hz_10k": ("data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/1.0::0.5::10/"
                             "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/100000-1", 10000),
        "RunC_2Hz_100k": ("data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/2.0/"
                          "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/100000-1", 100000)}
SUBSAMPLE_SEED = 20261130
CONTROL_ARMS = {"Synthetic_outer": "X", "Texture_only": "T"}
FCNN_ARMS = {**CONTROL_ARMS, "RunB_1to10Hz_10k": None, "RunC_2Hz_100k": None}
GAUSSIAN_CONTRASTS = (("Synthetic_outer", "Simulation"), ("Synthetic_outer", "Paste_e"), ("GAN_e", "Synthetic_outer"))
TEXTURE_CONTRASTS = (("Texture_only", "Simulation"),)
RUN_CONTRASTS = {run: tuple((run, arm) for arm in ("Simulation", "Paste_e", "GAN_e")) for run in SIMS}

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every control launch."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_fcnn_matched_regional_controls.py", "run_caeq_matched_regional_controls.py", "run_clean_core.py")),
      ROOT / "models/cyclegan/donor_pool.py"]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def export_simulations(name: str) -> tuple[Path, Path]:
  """Native noisy pairs and raw labels of a public set (subsampled for run b), once."""
  import joblib

  from models.cyclegan import matched_inputs as mi
  folder, rows = SIMS[name]
  out = CONTROLS / "simulations" / name
  native, labels = out / "noisy_native.npy", out / "labels_raw.npy"
  if native.is_file():
    return native, labels
  out.mkdir(parents=True)
  source = ROOT / folder
  info = joblib.load(source / "info.joblib")
  spectra = joblib.load(source / "spectra_noisy.joblib")
  require(len(spectra) == len(info["concentrations"]) == 100000, f"{name}: expected 100000 rows")
  index = (np.sort(np.random.default_rng(SUBSAMPLE_SEED).choice(100000, size=rows, replace=False))
           if rows < 100000 else np.arange(100000))
  array = np.lib.format.open_memmap(out / "noisy_native.tmp.npy", mode="w+", dtype="float32", shape=(rows, 2, 2, 2048))
  for start in range(0, rows, 256):
    part = index[start:start + 256]
    array[start:start + len(part)] = mi.export_rows(spectra, part.astype(np.int64))
  array.flush()
  del array, spectra
  np.save(labels, np.array([[float(info["concentrations"][int(i)].get(m, 0.0)) for m in METABOLITES]
                            for i in index]))
  np.save(out / "source_rows.npy", index)
  core.write(out / "receipt.json", {"source": folder, "rows": rows, "subsample_seed": SUBSAMPLE_SEED if rows < 100000
                                    else None, "source_sha256": {f: sha(source / f) for f in
                                                                 ("spectra_noisy.joblib", "info.joblib")}})
  (out / "noisy_native.tmp.npy").rename(native)
  return native, labels


def freeze_controls(bid: str, record: dict) -> dict:
  """Synthetic_outer and Texture_only banks from the core banks (build_banks), CAEQ folder."""
  from models.cyclegan.GAN_check.analysis import run_fcnn_matched_regional_controls as regional
  core_caeq = core.CORE / bid / "caeq"
  accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
  for name in ("S_input.npy", "P_input.npy"):
    require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
  stage = CONTROLS / "construction"
  (stage / bid).mkdir(parents=True, exist_ok=True)
  paths, audit = regional.build_banks(stage, bid, core_caeq / "banks/S_input.npy", core_caeq / "banks/P_input.npy")
  caeq = CONTROLS / bid / "caeq"
  (caeq / "banks").mkdir(parents=True)
  for arm, letter in CONTROL_ARMS.items():
    paths[arm].rename(caeq / "banks" / f"{letter}_input.npy")
  paths["Outer_only"].unlink()
  (stage / bid).rmdir()
  for name in ("full_target.npy", "labels_sum.npy"):
    (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
  for name in ("membership_labels.npz", "benchmark_native.npz"):
    shutil.copyfile(core_caeq / name, caeq / name)
  artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
  write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_CONTROLS_ACCEPTED", "artifact_sha256": artifacts,
                                                "build_banks_audit": audit, "core_S_P_sha256": {
                                                    n: accepted_core[n] for n in ("S_input.npy", "P_input.npy")}})
  inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
  inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
  inputs[str(core.CORE / bid / "phantom_full.npy")] = sha(core.CORE / bid / "phantom_full.npy")
  write(caeq / "launch.json", {"status": "CLEAN_CORE_CONTROLS_CAEQ_FROZEN", "block": record,
                               "arms": {v: k for k, v in CONTROL_ARMS.items()}, "source_sha256": code_hashes(),
                               "input_sha256": inputs})
  return audit


def freeze_run(name: str, bid: str, record: dict, native: Path, labels: Path) -> dict:
  """Write the run b or c Simulation bank at the matched divisor for one block."""
  from models.cyclegan import matched_inputs as mi
  noisy = np.load(native, mmap_mode="r")
  raw = np.load(labels)
  n = len(noisy)
  mask = mi.protected_mask(2048)
  order = np.arange(n)
  np.random.default_rng(int(record["split_seed"])).shuffle(order)
  train = np.sort(order[:round(0.8 * n)])
  validation = np.sort(order[round(0.8 * n):])
  mi._partition(train, validation, n)
  with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
    ratio = d["pair0_ratio"]
  rng = np.random.default_rng(core.derived_seed(record["split_seed"],
                                                "scale-train-permutation" if n == len(ratio) else "scale-train-100k"))
  factor = rng.permutation(ratio) if n == len(ratio) else rng.choice(ratio, size=n, replace=True)
  out = CONTROLS / bid / name
  out.mkdir(parents=True)
  bank = np.lib.format.open_memmap(out / "S_input.npy", mode="w+", dtype="float32", shape=noisy.shape)
  divisor = np.empty(n)
  for start in range(0, n, 512):
    sl = slice(start, min(start + 512, n))
    z = np.asarray(noisy[sl])
    divisor[sl] = np.hypot(z[:, 0, 0, mask], z[:, 0, 1, mask]).max(axis=1).astype(np.float64) * factor[sl]
    bank[sl] = mi._mrsnet_order((z.astype(np.float64) / divisor[sl, None, None, None]).astype(np.float32))
    require(np.isfinite(bank[sl]).all(), f"{bid}/{name}: nonfinite input")
  bank.flush()
  np.save(out / "labels_sum.npy", (raw / raw.sum(axis=1, keepdims=True)).astype(np.float32))
  np.savez(out / "membership_labels.npz", train=train, validation=validation, labels_raw=raw)
  np.savez(out / "divisors.npz", factor=factor, divisor=divisor)
  return {"rows": n, "train": int(train.size), "validation": int(validation.size)}


def freeze(root: Path) -> None:
  """All control and run b/c inputs; CPU only."""
  require(root == CONTROLS.resolve() and not (root / "launch.json").exists(), "controls already frozen")
  core_launch = read(core.CORE / "launch.json")
  CONTROLS.mkdir(parents=True, exist_ok=True)
  natives = {name: export_simulations(name) for name in SIMS}
  phantom_hashes = set()
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as b:
    phantom_hashes = {hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in b["pairs"]}
  for name, (native, _) in natives.items():
    noisy = np.load(native, mmap_mode="r")
    for start in range(0, len(noisy), 2048):
      rows = np.asarray(noisy[start:start + 2048])
      require(not phantom_hashes & {hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest() for r in rows},
              f"{name}: a phantom acquisition is in the simulation population")
  fcnn_cells, report = {}, {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    report[bid] = {"controls": freeze_controls(bid, record)}
    caeq = CONTROLS / bid / "caeq"
    phantom = core.CORE / bid / "phantom_full.npy"
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    for arm, letter in CONTROL_ARMS.items():
      paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": caeq / "banks/labels_sum.npy",
               "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
               "phantom": phantom}
      fcnn_cells[f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                    "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    for name, (native, labels) in natives.items():
      report[bid][name] = freeze_run(name, bid, record, native, labels)
      out = CONTROLS / bid / name
      paths = {"spectrum": out / "S_input.npy", "labels": out / "labels_sum.npy",
               "membership": out / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
               "phantom": phantom}
      fcnn_cells[f"{bid}/{name}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                     "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (CONTROLS / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    print(f"[controls-freeze] {bid}: {report[bid]}", flush=True)
  write(CONTROLS / "fcnn/launch.json", {"status": "CLEAN_CORE_CONTROLS_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                       "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                       "cells": fcnn_cells})
  write(CONTROLS / "launch.json", {"status": "CLEAN_CORE_CONTROLS_FROZEN", "core_launch_sha256":
                                   sha(core.CORE / "launch.json"), "report": report, "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit; initial weights must match the core block's file when it exists."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = CONTROLS / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  cell = CONTROLS / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(CONTROLS / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on the control folder)."""
  own = CONTROLS / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  # caeq_cell evaluates with ROOT/<block>/phantom_full.npy; the control root has no phantom file of its own.
  phantom = CONTROLS / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  core.caeq_cell(CONTROLS, bid, letter, repeat)


def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of the control and run b/c contrasts against the core arms."""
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
  for arm in ("Simulation", "Paste_e", "GAN_e"):
    by["FCNN_" + arm] = fcnn_errors(core.CORE, arm)
    by["CAEQ_" + arm] = caeq_errors(core.CORE, {"Simulation": "S", "Paste_e": "P", "GAN_e": "G"}[arm])
  for arm in FCNN_ARMS:
    by["FCNN_" + arm] = fcnn_errors(CONTROLS, arm)
  for arm, letter in CONTROL_ARMS.items():
    by["CAEQ_" + arm] = caeq_errors(CONTROLS, letter)
  weights = {}
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for kind, here, there in (("FCNN", CONTROLS / "fcnn" / b, core.CORE / "fcnn" / b),
                                ("CAEQ", CONTROLS / b / "caeq", core.CORE / b / "caeq")):
        mine, theirs = here / f"Q{q}_initial_weights.json", there / f"Q{q}_initial_weights.json"
        require(read(mine)["sha256"] == read(theirs)["sha256"], f"{kind} {b} Q{q}: initial weights differ from core")
        weights[f"{kind}/{b}/Q{q}"] = read(mine)["sha256"]
  families = {f"{q}_{name}": [(f"{q}_{a}", f"{q}_{c}") for a, c in pairs]
              for q in ("FCNN", "CAEQ")
              for name, pairs in (("Gaussian_outer", GAUSSIAN_CONTRASTS), ("Texture_only", TEXTURE_CONTRASTS))}
  families |= {f"FCNN_{run}": [(f"FCNN_{a}", f"FCNN_{c}") for a, c in pairs] for run, pairs in RUN_CONTRASTS.items()}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = CONTROLS / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_CONTROLS_ANALYSIS",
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
  """Scheduler steps: control and run b/c cells, then the analysis."""
  base = "outputs/cycle_gan_run/clean_core_controls_20261130_v1"
  me = A + "run_clean_core_controls"
  s = [whole("controls-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_controls freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for arm in FCNN_ARMS:
        s.append(whole(f"controls-fcnn:{b}/{arm}/Q{q}", ("controls-freeze",),
                       py(me, "fcnn", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{base}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
      for letter in CONTROL_ARMS.values():
        s.append(whole(f"controls-caeq:{b}/{letter}/Q{q}", ("controls-freeze",),
                       py(me, "caeq", "--block", b, "--arm", letter, "--repeat", q),
                       ((f"{base}/{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "controls-freeze"]
  s.append(whole("controls-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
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
    freeze(CONTROLS.resolve())
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  else:
    analyse()
