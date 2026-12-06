#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Paired Paste on the clean core: the donor's measured ON texture goes into ON as well (no generator).

OFF is the core Paste_e OFF, bit for bit: inside the reference windows the noisy simulated
OFF plus 0.5 * HP33(donor OFF), outside the windows the noisy simulated OFF plus the donor
OFF minus the training mean of the simulated OFF (run_clean_core.banks). ON follows the same
rule with the SAME donor row: inside the windows the noisy simulated ON plus
0.5 * HP33(donor ON), outside the noisy simulated ON plus the donor ON minus the training
mean of the simulated ON. The donor ON is the donor's own measured ON, scaled by the
donor's OFF scale (normalise_donor_pair), so ON - OFF carries that donor's measured DIFF
texture on top of the simulated DIFF; Paste_e_simDIFF (core Q) keeps the simulated DIFF
alone at the same OFF. The training mean of the simulated ON is computed exactly as the
preparation computes the OFF mean (float64 accumulation over the training rows), which is
checked by reproducing the recorded OFF mean bit for bit.

Arm Paste_pair (CAEQ letter Y), FCNN and CAEQ, 5 seeds x 3 blocks, with the core's donor
assignment, matched divisor, labels, splits, phantom inputs, block records and initial
weights (copied before the first fit, re-checked in the analysis; TensorFlow, Keras and
NumPy versions checked against the core before each fit).

Holm families, fixed before any result, per quantifier and endpoint:
  pair:     Paste_pair minus Paste_e, minus Simulation, minus GAN_e;
  channels: Paste_pair minus Paste_e_simDIFF, minus Joint_J (the joint OFF/ON generator
            of run_clean_core_channels; included once its fits are complete, otherwise the
            family holds the first contrast and the receipt says so).

  freeze | fcnn --block B --repeat Q | caeq --block B --repeat Q | analyse
Freeze must run with the interpreter that built the core banks (the CUDA torch venv), so
that HP33 on the CPU reproduces the core Paste_e OFF bit for bit.
"""

from __future__ import annotations

import argparse
import csv
import shutil

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
PAIRED = ROOT / "outputs/cycle_gan_run/clean_core_paired_20261201_v1"
CHANNELS = ROOT / "outputs/cycle_gan_run/clean_core_channels_20261201_v1"
ARM, LETTER = "Paste_pair", "Y"
FAMILIES = {"pair": (("Paste_pair", "Paste_e"), ("Paste_pair", "Simulation"), ("Paste_pair", "GAN_e")),
            "channels": (("Paste_pair", "Paste_e_simDIFF"), ("Paste_pair", "Joint_J"))}
read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_paired.py", "run_matched_paired_on_suite.py", "run_caeq_matched_regional_controls.py")]
  extra.append(ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py")
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def build_block(bid: str, out_bank) -> dict:
  """Paste_pair bank of one block from the core inputs; OFF checked bitwise against core Paste_e."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass
  out = core.CORE / bid
  core_caeq = out / "caeq"
  accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
  for name in ("S_input.npy", "P_input.npy", "Q_input.npy"):
    require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
  cfg = paired.binding(out / "gan")
  noisy = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  with np.load(cfg["paths"]["paired_donors"]) as data:
    donor_off, donor_on = data["scaled_off"], data["scaled_on"]
    raw_off, raw_on, scale = data["raw_off"], data["raw_on"], data["input_scale"]
    assigned, dti, dvi = data["assignment"], data["train_indices"], data["validation_indices"]
  # donor ON scaled by the donor's own OFF scale, like OFF
  np.testing.assert_allclose(donor_on, raw_on / scale[:, None, None], rtol=1e-6, atol=0)
  np.testing.assert_allclose(donor_off, raw_off / scale[:, None, None], rtol=1e-6, atol=0)
  # leakage: assignment draws from DONOR_TRAIN only; train and validation groups disjoint
  require(not set(dti.tolist()) & set(dvi.tolist()), f"{bid}: donor train/validation overlap")
  require(np.isin(assigned, dti).all(), f"{bid}: assignment uses a non-train donor")
  with open(cfg["paths"]["paired_donor_manifest"], newline="") as f:
    manifest = list(csv.DictReader(f))
  groups = np.array([r["group"] for r in manifest])
  require(not set(groups[dti]) & set(groups[dvi]), f"{bid}: a donor group is in train and validation")
  require({r["role"] for i, r in enumerate(manifest) if i in set(dti.tolist())} == {"DONOR_TRAIN"},
          f"{bid}: train index with a non-train role")
  # simulated means over the training rows (float64 accumulation, as the preparation)
  with np.load(core_caeq / "membership_labels.npz") as m:
    train = np.sort(m["train"])
  with np.load(core.PREP / "execution_preparation_v1" / bid / "construction.npz") as c:
    mean_off_recorded = np.asarray(c["mean_sim_off"], dtype=np.float32)
  mean_off = noisy[train, 0].mean(axis=0, dtype=np.float64).astype(np.float32)
  np.testing.assert_array_equal(mean_off, mean_off_recorded)
  mean_on = noisy[train, 1].mean(axis=0, dtype=np.float64).astype(np.float32)
  with np.load(out / "draws_and_scales.npz") as d:
    divisor = d["train_divisor"]
  paste = np.load(core_caeq / "banks/P_input.npy", mmap_mode="r")
  simdiff = np.load(core_caeq / "banks/Q_input.npy", mmap_mode="r")
  mask = mi.protected_mask(2048)
  extra_diff_rms, simdiff_rms = [], []
  for start in range(0, len(noisy), 64):
    sl = slice(start, min(start + 64, len(noisy)))
    z = np.asarray(noisy[sl])
    d = divisor[sl]
    rows_off = np.ascontiguousarray(donor_off[assigned[sl]])
    rows_on = np.ascontiguousarray(donor_on[assigned[sl]])
    with torch.no_grad():
      hp_off = _highpass(torch.from_numpy(rows_off), 33).numpy()
      hp_on = _highpass(torch.from_numpy(rows_on), 33).numpy()
    raw = z.copy()
    raw[:, 0] = np.where(mask[None, None], z[:, 0] + np.float32(0.5) * hp_off, z[:, 0] + rows_off - mean_off[None])
    raw[:, 1] = np.where(mask[None, None], z[:, 1] + np.float32(0.5) * hp_on, z[:, 1] + rows_on - mean_on[None])
    row = mi._mrsnet_order((raw.astype(np.float64) / d[:, None, None, None]).astype(np.float32))
    require(np.isfinite(row).all(), f"{bid}: nonfinite paired input")
    np.testing.assert_array_equal(row[:, 0], paste[sl, 0])  # OFF is core Paste_e OFF bit for bit
    np.testing.assert_array_equal(simdiff[sl, 0], paste[sl, 0])
    out_bank[sl] = row
    extra = (row[:, 1] - row[:, 0]).astype(np.float64) - (simdiff[sl, 1] - simdiff[sl, 0])
    extra_diff_rms.extend(np.sqrt(np.mean(extra ** 2, axis=(1, 2))).tolist())
    simdiff_rms.extend(np.sqrt(np.mean((simdiff[sl, 1] - simdiff[sl, 0]).astype(np.float64) ** 2, axis=(1, 2))).tolist())
  out_bank.flush()
  ratio = np.asarray(extra_diff_rms) / np.maximum(np.asarray(simdiff_rms), 1e-12)
  return {"OFF_equals_core_Paste_e_OFF": True, "mean_off_reproduced": True,
          "donor_ON_scaled_by_donor_OFF_scale": True, "assignment_train_only": True,
          "donor_DIFF_texture_rms_over_simulated_DIFF_rms": {
              "median": float(np.median(ratio)), "p05": float(np.quantile(ratio, 0.05)),
              "p95": float(np.quantile(ratio, 0.95))}}


def freeze() -> None:
  """Paste_pair banks, CAEQ folders and FCNN cells; CPU only, nothing trained."""
  require(not PAIRED.exists(), f"{PAIRED} exists; move it aside before freezing again")
  core_launch = read(core.CORE / "launch.json")
  fcnn_cells, report = {}, {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    core_caeq = core.CORE / bid / "caeq"
    caeq = PAIRED / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    bank = np.lib.format.open_memmap(caeq / "banks" / f"{LETTER}_input.npy", mode="w+", dtype="float32",
                                     shape=(10000, 2, 2, 2048))
    report[bid] = build_block(bid, bank)
    for name in ("full_target.npy", "labels_sum.npy"):
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    (PAIRED / bid / "phantom_full.npy").hardlink_to(core.CORE / bid / "phantom_full.npy")
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
    inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
    inputs[str(PAIRED / bid / "phantom_full.npy")] = sha(PAIRED / bid / "phantom_full.npy")
    write(caeq / "launch.json", {"status": "CLEAN_CORE_PAIRED_CAEQ_FROZEN", "block": record, "arm": ARM,
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    paths = {"spectrum": caeq / "banks" / f"{LETTER}_input.npy", "labels": caeq / "banks/labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
             "phantom": PAIRED / bid / "phantom_full.npy"}
    fcnn_cells[f"{bid}/{ARM}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                  "sha256": {k: sha(v) for k, v in paths.items()},
                                  "seeds": {"initialisation": record["quantifier_initialisation_seeds"],
                                            "shuffle": record["quantifier_shuffle_seeds"]}}
    (PAIRED / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    # done marker of the block last
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_PAIRED_ACCEPTED", "artifact_sha256": artifacts,
                                                  "construction": report[bid]})
    print(f"[paired-freeze] {bid}: {report[bid]}", flush=True)
  write(PAIRED / "fcnn/launch.json", {"status": "CLEAN_CORE_PAIRED_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                     "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                     "cells": fcnn_cells})
  write(PAIRED / "launch.json", {"status": "CLEAN_CORE_PAIRED_FROZEN", "report": report,
                                 "holm_families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in FAMILIES.items()},
                                 "core_launch_sha256": sha(core.CORE / "launch.json"), "source_sha256": code_hashes()})


def check_environment(bid: str) -> None:
  """TensorFlow, Keras and NumPy must equal the core run's, or the contrast includes the version change."""
  import tensorflow as tf
  env = read(core.CORE / bid / "caeq/tensorflow_environment.json")
  here = {"tensorflow": tf.__version__, "keras": tf.keras.__version__, "numpy": np.__version__}
  for key, value in here.items():
    require(env[key] == value, f"{key} {value} differs from the core run's {env[key]}")


def fcnn_cell(bid: str, repeat: int) -> None:
  """One FCNN fit from the core block's initial weights."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  check_environment(bid)
  own = PAIRED / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  cell = PAIRED / "fcnn" / bid / ARM / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(PAIRED / "fcnn", bid, ARM, repeat, attempt)


def caeq_cell(bid: str, repeat: int) -> None:
  """One CAEQ fit and evaluation from the core block's initial weights."""
  check_environment(bid)
  own = PAIRED / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(PAIRED, bid, LETTER, repeat)


def analyse() -> None:
  """Paired Paste against the core arms (and Joint_J when complete); Holm within the fixed families."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import analyse_clean_gaba_slopes as slopes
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

  sources = {}
  for q, finder in (("FCNN", slopes.fcnn_folders), ("CAEQ", slopes.caeq_folders)):
    for arm, letter in (("Simulation", "S"), ("Paste_e", "P"), ("GAN_e", "G"), ("Paste_e_simDIFF", "Q")):
      sources[f"{q}_{arm}"] = finder(core.CORE, arm if q == "FCNN" else letter)
    sources[f"{q}_{ARM}"] = finder(PAIRED, ARM if q == "FCNN" else LETTER)
    sources[f"{q}_Joint_J"] = finder(CHANNELS, "Joint_J" if q == "FCNN" else "J")
  require(all(sources[f"{q}_{a}"] is not None for q in ("FCNN", "CAEQ")
              for a in ("Simulation", "Paste_e", "GAN_e", "Paste_e_simDIFF", ARM)), "core or paired fits incomplete")
  by = {k: collect(v) for k, v in sources.items() if v is not None}
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for here, there in ((PAIRED / "fcnn" / b, core.CORE / "fcnn" / b), (PAIRED / b / "caeq", core.CORE / b / "caeq")):
        name = f"Q{q}_initial_weights.json"
        require(read(here / name)["sha256"] == read(there / name)["sha256"], f"{here}/{name}: differs from core")
  families, omitted = {}, []
  for q in ("FCNN", "CAEQ"):
    for fam, pairs in FAMILIES.items():
      kept = [(f"{q}_{a}", f"{q}_{c}") for a, c in pairs if f"{q}_{c}" in by]
      omitted += [f"{q}_{a}_minus_{q}_{c}" for a, c in pairs if f"{q}_{c}" not in by]
      families[f"{q}_{fam}"] = kept
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  # GABA slopes, equal-experiment weighted, the estimator of analyse_clean_gaba_slopes
  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups
  experiment_of = {s: g for g, members in groups.GROUPS.items() for s in members}
  exps = np.array([experiment_of[s] for s in series])
  labels = [str(e) for e in data["experiments"]]
  slope = {}
  for name, rows in sources.items():
    if rows is None:
      continue
    per_fit = [slopes.slope_of(slopes.stats(slopes.predictions(f, truth), truth[:, 1], exps, labels, True).sum(axis=0))
               for row in rows for f in row]
    slope[name] = float(np.mean(per_fit))  # = analyse_clean_gaba_slopes arm_point (mean of per-fit slopes)
  out = PAIRED / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_PAIRED_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "arms_GABA_slope_weighted": slope,
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "omitted_contrasts_fits_incomplete": omitted,
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": error_files})
  tests = {}
  for family, pairs in families.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{c}" for a, c in pairs]
      if not names:
        continue
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      holm, running = np.empty(len(p)), 0.0
      for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        holm[i] = running
      for n, raw_p, adj in zip(names, p, holm, strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                                     "omitted": omitted, "tests": tests})
  for name, value in sorted(slope.items()):
    print(f"GABA slope {name}: {value:.3f}")
  for r in rows:
    if r[1] in ("GABA", "5met"):
      print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def steps():
  """Scheduler steps: the Paste_pair cells and the analysis."""
  base = "outputs/cycle_gan_run/clean_core_paired_20261201_v1"
  me = A + "run_clean_core_paired"
  s = [whole("paired-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_paired freeze (CUDA torch venv)")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      s.append(whole(f"paired-fcnn:{b}/Q{q}", ("paired-freeze",), py(me, "fcnn", "--block", b, "--repeat", q),
                     ((f"{base}/fcnn/{b}/{ARM}/Q{q}/evaluation_completion.json", None),)))
      s.append(whole(f"paired-caeq:{b}/Q{q}", ("paired-freeze",), py(me, "caeq", "--block", b, "--repeat", q),
                     ((f"{base}/{b}/caeq/CAEQ/Q{q}/{LETTER}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "paired-freeze"]
  s.append(whole("paired-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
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
