#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Window-width sweep on the clean core banks: CAEQ and FCNN on Simulation and Paste_e.

Reuses the frozen clean core run (run_clean_core.py) without changing it. For the
released widths W05, W15 and W20 (run_roi_window_width_curve.arm_mask; W10 is the
core ROI arm and FULL the core full-band arm), each input bank is the core bank at the
matched divisor with every bin outside the width set to zero, the CAEQ target is the
core full-band target masked the same way, and the phantom input is the core
full-band phantom input masked the same way (run_roi_window_width_curve
construct_input_bank / construct_benchmark_input order: divide, then mask).
Labels, splits, seeds, block records and initial weights are the core ones; every
arm of a block starts from the core block's initial weights (copied before the first
fit, re-checked in the analysis).

Analysis: the core bootstrap and exact Wilcoxon/Holm, one Holm family per quantifier
and arm across the widths (W05, W15, W20 and the core FULL, each minus the core W10:
Simulation_ROI for CAEQ Simulation, Paste_ROI for CAEQ Paste_e; for FCNN the W10
reference is the FULL arm, because the core has no FCNN window arm).

  freeze | fcnn --block B --arm A --repeat Q | caeq --width W --block B --arm L --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
WIDTH = ROOT / "outputs/cycle_gan_run/clean_core_width_20261201_v1"
WIDTHS = ("W05", "W15", "W20")
ARMS = {"Simulation": "S", "Paste_e": "P"}
read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every width launch."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_width.py", "run_roi_window_width_curve.py", "run_caeq_matched_regional_controls.py")]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def masked_copy(source, destination, mask) -> str:
  """Write source with every bin outside mask set to zero; return its hash."""
  values = np.load(source, mmap_mode="r")
  out = np.lib.format.open_memmap(destination, mode="w+", dtype="float32", shape=values.shape)
  for start in range(0, len(values), 500):
    chunk = np.asarray(values[start:start + 500])
    out[start:start + 500] = np.where(mask, chunk, np.float32(0))
  out.flush()
  return sha(destination)


def freeze() -> None:
  """Masked banks, targets and phantom inputs per width and block; CPU only."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
  require(not (WIDTH / "launch.json").exists(), "width sweep already frozen")
  core_launch = read(core.CORE / "launch.json")
  require(np.array_equal(width.arm_mask("W10"), mi.protected_mask(2048)), "W10 is not the core window")
  fcnn_cells, report = {}, {}
  for w in WIDTHS:
    mask = width.arm_mask(w)
    for bid in core.BLOCKS:
      record = core_launch["blocks"][bid]["block"]
      core_caeq = core.CORE / bid / "caeq"
      accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
      for name in ("S_input.npy", "P_input.npy", "full_target.npy"):
        require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
      root = WIDTH / w
      caeq = root / bid / "caeq"
      (caeq / "banks").mkdir(parents=True)
      for letter in ARMS.values():
        masked_copy(core_caeq / "banks" / f"{letter}_input.npy", caeq / "banks" / f"{letter}_input.npy", mask)
      masked_copy(core_caeq / "banks/full_target.npy", caeq / "banks/full_target.npy", mask)
      (caeq / "banks/labels_sum.npy").hardlink_to(core_caeq / "banks/labels_sum.npy")
      for name in ("membership_labels.npz", "benchmark_native.npz"):
        shutil.copyfile(core_caeq / name, caeq / name)
      phantom = np.load(core.CORE / bid / "phantom_full.npy")
      np.save(root / bid / "phantom_full.npy", np.where(mask, phantom, np.float32(0)))
      # Byte checks: inside the width the banks equal the core banks, outside they are zero.
      for letter in ARMS.values():
        new = np.load(caeq / "banks" / f"{letter}_input.npy", mmap_mode="r")
        old = np.load(core_caeq / "banks" / f"{letter}_input.npy", mmap_mode="r")
        for start in range(0, len(new), 1000):
          a, b = np.asarray(new[start:start + 1000]), np.asarray(old[start:start + 1000])
          require(np.array_equal(a[..., mask], b[..., mask]) and not np.any(a[..., ~mask]), f"{w}/{bid}/{letter}")
      artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
      inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
      inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
      inputs[str(root / bid / "phantom_full.npy")] = sha(root / bid / "phantom_full.npy")
      write(caeq / "launch.json", {"status": "CLEAN_CORE_WIDTH_CAEQ_FROZEN", "width": w, "retained_bins": int(mask.sum()),
                                   "block": record, "source_sha256": code_hashes(), "input_sha256": inputs})
      write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_WIDTH_ACCEPTED", "width": w,
                                                    "artifact_sha256": artifacts})
      seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
      for arm, letter in ARMS.items():
        paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": caeq / "banks/labels_sum.npy",
                 "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
                 "phantom": root / bid / "phantom_full.npy"}
        fcnn_cells[f"{bid}/{arm}_{w}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                          "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
      (WIDTH / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
      report[f"{w}/{bid}"] = {"retained_bins": int(mask.sum())}
    print(f"[width-freeze] {w}: {int(mask.sum())} bins", flush=True)
  write(WIDTH / "fcnn/launch.json", {"status": "CLEAN_CORE_WIDTH_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                    "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                    "cells": fcnn_cells})
  write(WIDTH / "launch.json", {"status": "CLEAN_CORE_WIDTH_FROZEN", "widths": WIDTHS, "report": report,
                                "core_launch_sha256": sha(core.CORE / "launch.json"), "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit from the core block's initial weights."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = WIDTH / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  cell = WIDTH / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(WIDTH / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(w: str, bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on the width root)."""
  own = WIDTH / w / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(WIDTH / w, bid, letter, repeat)


def analyse() -> None:
  """Each width minus W10 (and FULL minus W10), one Holm family per quantifier and arm."""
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

  def fcnn(root, arm):
    cells = [[root / "fcnn" / b / arm / f"Q{q}" for q in core.REPEATS] for b in core.BLOCKS]
    return collect([[c / read(c / "evaluation_completion.json")["attempt"] for c in row] for row in cells])

  def caeq(root, letter):
    return collect([[root / b / "caeq/CAEQ" / f"Q{q}" / letter for q in core.REPEATS] for b in core.BLOCKS])

  by = {}
  for arm, letter in ARMS.items():
    by[f"CAEQ_{arm}_W10"] = caeq(core.CORE, {"S": "B", "P": "E"}[letter])
    by[f"CAEQ_{arm}_FULL"] = caeq(core.CORE, letter)
    by[f"FCNN_{arm}_FULL"] = fcnn(core.CORE, arm)
    for w in WIDTHS:
      by[f"CAEQ_{arm}_{w}"] = caeq(WIDTH / w, letter)
      by[f"FCNN_{arm}_{w}"] = fcnn(WIDTH, f"{arm}_{w}")
  families = {}
  for arm in ARMS:
    families[f"CAEQ_{arm}_width"] = [(f"CAEQ_{arm}_{w}", f"CAEQ_{arm}_W10") for w in (*WIDTHS, "FULL")]
    families[f"FCNN_{arm}_width"] = [(f"FCNN_{arm}_{w}", f"FCNN_{arm}_FULL") for w in WIDTHS]
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = WIDTH / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_WIDTH_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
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
  write(out / "wilcoxon_holm.json", {"families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                                     "tests": tests})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def steps():
  """Scheduler steps: width cells and the analysis."""
  base = "outputs/cycle_gan_run/clean_core_width_20261201_v1"
  me = A + "run_clean_core_width"
  s = [whole("width-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_width freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for w in WIDTHS:
        for arm, letter in ARMS.items():
          s.append(whole(f"width-caeq:{w}/{b}/{letter}/Q{q}", ("width-freeze",),
                         py(me, "caeq", "--width", w, "--block", b, "--arm", letter, "--repeat", q),
                         ((f"{base}/{w}/{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json", None),)))
          s.append(whole(f"width-fcnn:{b}/{arm}_{w}/Q{q}", ("width-freeze",),
                         py(me, "fcnn", "--block", b, "--arm", f"{arm}_{w}", "--repeat", q),
                         ((f"{base}/fcnn/{b}/{arm}_{w}/Q{q}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "width-freeze"]
  s.append(whole("width-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),), gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "caeq", "analyse"))
  parser.add_argument("--width", choices=WIDTHS)
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze()
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.width, args.block, args.arm, args.repeat)
  else:
    analyse()
