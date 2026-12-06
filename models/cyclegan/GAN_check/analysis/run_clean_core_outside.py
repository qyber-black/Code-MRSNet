#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Smooth-baseline outside comparator on the clean core banks (axis B), FCNN and CAEQ.

Same matched design as the Gaussian-outer control (run_clean_core_controls.py,
build_banks of run_fcnn_matched_regional_controls): inside the reference windows the
OFF is the core Paste_e OFF (Paste texture), the ON lane is the core Simulation ON,
and only the outside content differs. Outside the windows the OFF is the core
Simulation OFF plus a random smooth baseline: per row and channel (real, imaginary)
a cubic polynomial in the normalised bin position over the outside bins, centred to
zero mean over those bins, then scaled so that the complex residual has the per-row
RMS of the donor outside residual (core Paste_e OFF minus Simulation OFF outside the
windows), exactly as the Gaussian control is scaled. The coefficients are standard
normal draws from default_rng([20261201, block]). Lineshape jitter is not modelled:
a smooth baseline has no lineshape, and a random zero-order phase is already
covered by the independent real and imaginary polynomials.

Arm Smooth_outer (CAEQ letter M), 5 seeds x 3 blocks per quantifier, labels, splits,
phantom inputs, block records and initial weights of the core (copied before the first
fit, re-checked in the analysis). Analysis: the core bootstrap and exact Wilcoxon/Holm,
one Holm family per quantifier: Smooth_outer minus Simulation, Paste_e and GAN_e, and
Smooth_outer minus Synthetic_outer (the Gaussian control of the controls run).

  freeze | fcnn --block B --repeat Q | caeq --block B --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
OUTSIDE = ROOT / "outputs/cycle_gan_run/clean_core_outside_20261201_v1"
CONTROLS = ROOT / "outputs/cycle_gan_run/clean_core_controls_20261130_v1"
SEED = 20261201
ARM, LETTER = "Smooth_outer", "M"
CONTRASTS = ((ARM, "Simulation"), (ARM, "Paste_e"), ("GAN_e", ARM), (ARM, "Synthetic_outer"))
read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_outside.py", "run_caeq_matched_regional_controls.py", "run_clean_core_controls.py")]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def rms(values: np.ndarray) -> np.ndarray:
  """Complex RMS per row of (rows, 2, bins)."""
  return np.sqrt(np.mean(values[:, 0] ** 2 + values[:, 1] ** 2, axis=1))


def build_block(bid: str, out_bank) -> dict:
  """Smooth_outer bank of one block from the core Simulation and Paste_e banks."""
  from models.cyclegan import matched_inputs as mi
  core_caeq = core.CORE / bid / "caeq"
  accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
  for name in ("S_input.npy", "P_input.npy"):
    require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
  sim = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
  paste = np.load(core_caeq / "banks/P_input.npy", mmap_mode="r")
  roi = mi.protected_mask(2048)
  outside = np.flatnonzero(~roi)
  x = np.linspace(-1.0, 1.0, outside.size)
  basis = np.stack([x ** k for k in range(4)])  # cubic
  rng = np.random.default_rng([SEED, int(bid.removeprefix("block"))])
  max_rms_error, amplitude = 0.0, []
  for start in range(0, len(sim), 256):
    sl = slice(start, start + 256)
    s, p = np.asarray(sim[sl]), np.asarray(paste[sl])
    np.testing.assert_array_equal(s[:, 1], p[:, 1])
    reference = s[:, 0][..., outside].astype(np.float64)
    power = rms(p[:, 0][..., outside].astype(np.float64) - reference)
    coefficients = rng.standard_normal((len(s), 2, 4))
    baseline = coefficients @ basis
    baseline -= baseline.mean(axis=2, keepdims=True)
    baseline *= (power / rms(baseline))[:, None, None]
    row = s.copy()
    row[:, 0][..., roi] = p[:, 0][..., roi]
    row[:, 0][..., outside] = (reference + baseline).astype(np.float32)
    achieved = rms(row[:, 0][..., outside].astype(np.float64) - reference)
    max_rms_error = max(max_rms_error, float(np.max(np.abs(achieved - power))))
    require(np.isfinite(row).all(), f"{bid}: nonfinite smooth input")
    np.testing.assert_array_equal(row[:, 0][..., roi], p[:, 0][..., roi])
    np.testing.assert_array_equal(row[:, 1], s[:, 1])
    out_bank[sl] = row
    amplitude.extend(power.tolist())
  out_bank.flush()
  require(max_rms_error <= 1e-6, f"{bid}: RMS matching error {max_rms_error}")
  return {"maximum_per_row_RMS_error": max_rms_error, "outside_RMS_min": min(amplitude),
          "outside_RMS_max": max(amplitude)}


def freeze() -> None:
  """Smooth_outer banks, CAEQ folders and FCNN cells; CPU only."""
  require(not (OUTSIDE / "launch.json").exists(), "outside comparator already frozen")
  core_launch = read(core.CORE / "launch.json")
  fcnn_cells, report = {}, {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    core_caeq = core.CORE / bid / "caeq"
    caeq = OUTSIDE / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    bank = np.lib.format.open_memmap(caeq / "banks" / f"{LETTER}_input.npy", mode="w+", dtype="float32",
                                     shape=(10000, 2, 2, 2048))
    report[bid] = build_block(bid, bank)
    for name in ("full_target.npy", "labels_sum.npy"):
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    (OUTSIDE / bid / "phantom_full.npy").hardlink_to(core.CORE / bid / "phantom_full.npy")
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
    inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
    inputs[str(OUTSIDE / bid / "phantom_full.npy")] = sha(OUTSIDE / bid / "phantom_full.npy")
    write(caeq / "launch.json", {"status": "CLEAN_CORE_OUTSIDE_CAEQ_FROZEN", "block": record, "arm": ARM,
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_OUTSIDE_ACCEPTED", "artifact_sha256": artifacts,
                                                  "construction": report[bid]})
    paths = {"spectrum": caeq / "banks" / f"{LETTER}_input.npy", "labels": caeq / "banks/labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
             "phantom": OUTSIDE / bid / "phantom_full.npy"}
    fcnn_cells[f"{bid}/{ARM}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                  "sha256": {k: sha(v) for k, v in paths.items()},
                                  "seeds": {"initialisation": record["quantifier_initialisation_seeds"],
                                            "shuffle": record["quantifier_shuffle_seeds"]}}
    (OUTSIDE / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    print(f"[outside-freeze] {bid}: {report[bid]}", flush=True)
  write(OUTSIDE / "fcnn/launch.json", {"status": "CLEAN_CORE_OUTSIDE_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                      "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                      "cells": fcnn_cells})
  write(OUTSIDE / "launch.json", {"status": "CLEAN_CORE_OUTSIDE_FROZEN", "report": report, "seed": SEED,
                                  "core_launch_sha256": sha(core.CORE / "launch.json"), "source_sha256": code_hashes()})


def fcnn_cell(bid: str, repeat: int) -> None:
  """One FCNN fit from the core block's initial weights."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = OUTSIDE / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  cell = OUTSIDE / "fcnn" / bid / ARM / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(OUTSIDE / "fcnn", bid, ARM, repeat, attempt)


def caeq_cell(bid: str, repeat: int) -> None:
  """One CAEQ fit and evaluation from the core block's initial weights."""
  own = OUTSIDE / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(OUTSIDE, bid, LETTER, repeat)


def analyse() -> None:
  """Smooth_outer against the core arms and the Gaussian control, one Holm family per quantifier."""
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
  for arm, letter in (("Simulation", "S"), ("Paste_e", "P"), ("GAN_e", "G")):
    by["FCNN_" + arm], by["CAEQ_" + arm] = fcnn(core.CORE, arm), caeq(core.CORE, letter)
  by["FCNN_Synthetic_outer"], by["CAEQ_Synthetic_outer"] = fcnn(CONTROLS, "Synthetic_outer"), caeq(CONTROLS, "X")
  by["FCNN_" + ARM], by["CAEQ_" + ARM] = fcnn(OUTSIDE, ARM), caeq(OUTSIDE, LETTER)
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for here, there in ((OUTSIDE / "fcnn" / b, core.CORE / "fcnn" / b), (OUTSIDE / b / "caeq", core.CORE / b / "caeq")):
        name = f"Q{q}_initial_weights.json"
        require(read(here / name)["sha256"] == read(there / name)["sha256"], f"{here}/{name}: differs from core")
  families = {f"{q}_Smooth_outer": [(f"{q}_{a}", f"{q}_{c}") for a, c in CONTRASTS] for q in ("FCNN", "CAEQ")}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = OUTSIDE / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_OUTSIDE_ANALYSIS",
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
  """Scheduler steps: the Smooth_outer cells and the analysis."""
  base = "outputs/cycle_gan_run/clean_core_outside_20261201_v1"
  me = A + "run_clean_core_outside"
  s = [whole("outside-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_outside freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      s.append(whole(f"outside-fcnn:{b}/Q{q}", ("outside-freeze",), py(me, "fcnn", "--block", b, "--repeat", q),
                     ((f"{base}/fcnn/{b}/{ARM}/Q{q}/evaluation_completion.json", None),)))
      s.append(whole(f"outside-caeq:{b}/Q{q}", ("outside-freeze",), py(me, "caeq", "--block", b, "--repeat", q),
                     ((f"{base}/{b}/caeq/CAEQ/Q{q}/{LETTER}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "outside-freeze"]
  s.append(whole("outside-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
                 gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "caeq", "analyse"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze()
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.repeat)
  else:
    analyse()
