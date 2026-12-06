#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""GAN_e with the outside-window CycleGAN content of each row moved to another row (row-shuffle control).

Question: does the GAN_e gain need the generated outside-window content of a row to belong to that row
(the generator's output for that simulated spectrum), or does generated content from the same
distribution, attached to an unrelated row, do as well?

Bank (per block of the core run clean_core_20261130_v1, matched divisor d_r per row): the core GAN_e bank
G is (row content) / d_r. For row r the shuffled bank keeps G[r] inside the W10 reference windows of OFF
(simulated OFF plus the row's donor texture) and the whole ON channel (the simulated ON), and takes the
outside-window OFF bins from G[pi(r)] multiplied by d_pi(r) / d_r. The generated content of row pi(r)
therefore enters row r with its native amplitude and row r keeps its own divisor. Not run: the alternative
without that factor (content kept relative to the source row's divisor). pi is a seeded derangement within
the block's training rows and separately within its validation rows (a seeded permutation sigma of the
rows, pi(sigma_i) = sigma_(i+1), so no row keeps its own content and the split is respected); its seed
is core.derived_seed(split seed, "shuffle-outside"). Labels, clean targets (the CAEQ autoencoder target),
splits, seeds, initial weights, phantom inputs and evaluation are those of the core GAN_e arm.

Checks at freeze: inside-window OFF and all of ON equal the core GAN_e rows exactly; outside-window OFF
equals the permuted source rows times the factor (float32 rounding of the product only); every row's
source is another row of the same split. The label-preservation measure (diagnose_label_preservation,
JOINT view, full band, the diagnostic's basis, row fits and analysis rows) is recorded for the shuffled
bank and, as a reproduction check, for the core GAN_e bank (it must reproduce the diagnostic's medians).

Arm GAN_e_shuffled, CAEQ letter Z in this run's own folder; FCNN and CAEQ, 3 blocks x 5 seeds. Analysis:
the core ten-experiment x three-block bootstrap and exact Wilcoxon/Holm, per quantifier one family of
three: GAN_e_shuffled minus GAN_e, minus Simulation, and minus the Gaussian outer-band control
(Synthetic_outer of clean_core_controls_20261130_v1); GABA MAE and GABA slope lead, five-metabolite
MAE is secondary. The slope step runs analyse_clean_gaba_slopes.py with these arms and contrasts.

  freeze | fcnn --block B --arm GAN_e_shuffled --repeat Q | caeq --block B --arm Z --repeat Q | analyse | slopes
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import clean_recorded
from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_controls as controls
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
SHUFFLE = ROOT / "outputs/cycle_gan_run/clean_core_shuffle_20261202_v1"
DIAGNOSTIC = core.CORE / "label_preservation"
ARM, LETTER = "GAN_e_shuffled", "Z"
CONTRASTS = ((ARM, "GAN_e"), (ARM, "Simulation"), (ARM, "Synthetic_outer"))
S2R = ROOT.parent / "inputs/sim2real/lcmodel_fida_basis_phantom_predictions.csv"

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_controls.py", "diagnose_label_preservation.py", "run_matched_five_arm.py",
      "run_roi_second_quantifier.py", "analyse_clean_gaba_slopes.py"))]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def derangement(rows: np.ndarray, rng: np.random.Generator) -> dict:
  """Map every row to another row of the same set: pi(sigma_i) = sigma_(i+1) for a random order sigma."""
  sigma = rng.permutation(rows)
  return dict(zip(sigma.tolist(), np.roll(sigma, -1).tolist(), strict=True))


def shuffled_bank(bid: str, out: Path) -> dict:
  """Write Z_input.npy for one block; return the source map and the check record."""
  from models.cyclegan import matched_inputs as mi
  caeq = core.CORE / bid / "caeq"
  record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
  gan = np.load(caeq / "banks/G_input.npy", mmap_mode="r")
  with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
    divisor = d["train_divisor"].astype(np.float64)
  with np.load(caeq / "membership_labels.npz") as m:
    train, validation = np.asarray(m["train"]), np.asarray(m["validation"])
  n = len(gan)
  require(len(divisor) == n and len(train) + len(validation) == n, f"{bid}: rows, divisors and splits disagree")
  rng = np.random.default_rng(core.derived_seed(record["split_seed"], "shuffle-outside"))
  mapping = derangement(train, rng) | derangement(validation, rng)
  source = np.array([mapping[r] for r in range(n)], dtype=np.int64)
  require(not np.any(source == np.arange(n)), f"{bid}: a row keeps its own content")
  split_of = np.zeros(n, dtype=np.int8)
  split_of[validation] = 1
  require(np.array_equal(split_of[source], split_of), f"{bid}: a source row lies in the other split")
  outside = ~mi.protected_mask(gan.shape[-1])
  factor = divisor[source] / divisor
  bank = np.lib.format.open_memmap(out / f"{LETTER}_input.npy", mode="w+", dtype=np.float32, shape=gan.shape)
  worst = 0.0
  for a in range(0, n, 500):
    sl = slice(a, min(a + 500, n))
    rows = np.asarray(gan[sl])
    src = np.asarray(gan[source[sl]])
    new = rows.copy()
    moved = (src[:, 0][..., outside].astype(np.float64) * factor[sl, None, None]).astype(np.float32)
    new[:, 0][..., outside] = moved
    require(np.isfinite(new).all(), f"{bid}: nonfinite shuffled input")
    np.testing.assert_array_equal(new[:, 0][..., ~outside], rows[:, 0][..., ~outside])
    np.testing.assert_array_equal(new[:, 1], rows[:, 1])
    ref = src[:, 0][..., outside].astype(np.float64) * factor[sl, None, None]
    scale = np.abs(ref).max() + 1e-30
    worst = max(worst, float(np.abs(new[:, 0][..., outside] - ref).max() / scale))
    bank[sl] = new
  bank.flush()
  require(worst <= 4 * np.finfo(np.float32).eps, f"{bid}: outside rows do not equal the permuted source rows")
  np.savez(out.parent / "shuffle_map.npz", source=source, factor=factor)
  return {"rows": n, "train": int(train.size), "validation": int(validation.size),
          "derangement_seed_role": "shuffle-outside", "outside_bins": int(outside.sum()),
          "factor_median": float(np.median(factor)), "factor_p5_p95": [float(np.percentile(factor, 5)),
                                                                        float(np.percentile(factor, 95))],
          "inside_and_ON_equal_core_GAN_e": True, "outside_max_relative_error": worst}


def label_change(bid: str, bank_path: Path) -> np.ndarray:
  """JOINT full-band relative changes x [2000, 5] of a bank against S on the diagnostic's analysis rows."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  banks = core.CORE / bid / "caeq" / "banks"
  receipt = read(DIAGNOSTIC / "receipt.json")
  basis_path = DIAGNOSTIC / f"basis_{bid}.npy"
  require(sha(basis_path) == receipt["input_sha256"][basis_path.name], f"{bid}: diagnostic basis changed")
  targets = np.load(banks / "full_target.npy", mmap_mode="r")
  labels = np.load(banks / "labels_sum.npy").astype(np.float64)
  sim = np.load(banks / "S_input.npy", mmap_mode="r")
  aug = np.load(bank_path, mmap_mode="r")
  grid = [lp.shifted(np.load(basis_path), s) for s in lp.SHIFT_GRID]
  n, n_bins = len(targets), targets.shape[-1]
  comp = {"grid": grid, "labels": labels, "idx": np.zeros(n, dtype=np.int64), "phi": np.zeros(n),
          "gain": np.zeros(n), "scale": np.zeros(n)}
  resid = np.zeros(n)
  for a in range(0, n, lp.CHUNK):
    sl = slice(a, min(a + lp.CHUNK, n))
    z = lp.complexify(targets[sl])
    i, p, g = lp.fit_rows(z, labels[sl], grid)
    comp["idx"][sl], comp["phi"][sl], comp["gain"][sl] = i, p, g
    model = np.stack([np.einsum("k,kcf->cf", labels[r], grid[i[r - a]]) for r in range(sl.start, sl.stop)])
    model *= (g * np.exp(1j * p))[:, None, None]
    resid[sl] = np.sqrt((np.abs(z - model) ** 2).sum((1, 2)) / (np.abs(z) ** 2).sum((1, 2)))
    s = lp.complexify(sim[sl])
    comp["scale"][sl] = np.einsum("rcf,rcf->r", z.conj(), s).real / np.einsum("rcf,rcf->r", z.conj(), z).real
  good = np.flatnonzero(resid <= lp.MAX_FIT_RESIDUAL)
  sub = np.sort(np.random.default_rng(20261201).choice(good, size=min(lp.ANALYSIS_ROWS, len(good)), replace=False))
  full = np.ones(n_bins, dtype=bool)
  poly = lp.legendre(full, n_bins)
  out = []
  for a in range(0, len(sub), lp.CHUNK):
    rows = sub[a:a + lp.CHUNK]
    inc = lp.complexify(aug[rows]) - lp.complexify(sim[rows])
    x, _ = lp.project(lp.view_features(inc, "JOINT"), lp.view_features(lp.row_columns(comp, rows), "JOINT"),
                      full, poly)
    out.append(x)
  return np.concatenate(out)


def freeze(root: Path) -> None:
  """Shuffled banks, CAEQ folders, FCNN cells and the label-preservation record; CPU only."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  require(root == SHUFFLE.resolve() and not (root / "launch.json").exists(), "shuffle run already frozen")
  core_launch = read(core.CORE / "launch.json")
  fcnn_cells, report, x_core, x_shuf = {}, {}, [], []
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    core_caeq = core.CORE / bid / "caeq"
    caeq = SHUFFLE / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    for name in ("G_input.npy", "full_target.npy", "labels_sum.npy"):
      require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
    report[bid] = {"bank": shuffled_bank(bid, caeq / "banks")}
    for name in ("full_target.npy", "labels_sum.npy"):
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    x_core.append(label_change(bid, core_caeq / "banks/G_input.npy"))
    x_shuf.append(label_change(bid, caeq / "banks" / f"{LETTER}_input.npy"))
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_SHUFFLE_ACCEPTED", "artifact_sha256": artifacts,
                                                  "core_G_sha256": accepted_core["G_input.npy"],
                                                  "checks": report[bid]["bank"]})
    inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
    inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
    phantom = core.CORE / bid / "phantom_full.npy"
    inputs[str(phantom)] = sha(phantom)
    write(caeq / "launch.json", {"status": "CLEAN_CORE_SHUFFLE_CAEQ_FROZEN", "block": record, "arms": {LETTER: ARM},
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    paths = {"spectrum": caeq / "banks" / f"{LETTER}_input.npy", "labels": caeq / "banks" / "labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    fcnn_cells[f"{bid}/{ARM}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                  "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (SHUFFLE / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    print(f"[shuffle-freeze] {bid}: {report[bid]}", flush=True)
  xc, xs = np.concatenate(x_core), np.concatenate(x_shuf)
  core_median = {m: float(np.median(xc[:, j])) for j, m in enumerate(lp.METABOLITES)}
  for m, v in clean_recorded.gan_e_joint_full().items():
    require(abs(core_median[m] - v) < 1e-6, f"diagnostic GAN_e {m} median not reproduced: {core_median[m]} vs {v}")
  label = {"view": "JOINT, full band, diagnostic analysis rows (2000 per block)",
           "GAN_e_core_median": core_median,
           "GAN_e_shuffled_median": {m: float(np.median(xs[:, j])) for j, m in enumerate(lp.METABOLITES)},
           "GAN_e_shuffled_p10_p90": {m: [float(np.percentile(xs[:, j], 10)), float(np.percentile(xs[:, j], 90))]
                                      for j, m in enumerate(lp.METABOLITES)}}
  write(SHUFFLE / "fcnn/launch.json", {"status": "CLEAN_CORE_SHUFFLE_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                       "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                       "cells": fcnn_cells})
  write(SHUFFLE / "launch.json", {"status": "CLEAN_CORE_SHUFFLE_FROZEN", "core_launch_sha256": sha(core.CORE / "launch.json"),
                                  "design": __doc__, "not_run": "the same shuffle without the d_pi(r)/d_r factor",
                                  "report": report, "label_preservation": label, "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit; initial weights must match the core block's file."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = SHUFFLE / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = SHUFFLE / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(SHUFFLE / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on this run's folder)."""
  own = SHUFFLE / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  phantom = SHUFFLE / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  core.caeq_cell(SHUFFLE, bid, letter, repeat)


def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of GAN_e_shuffled against GAN_e, Simulation and the Gaussian control."""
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
  for arm, letter in (("Simulation", "S"), ("GAN_e", "G")):
    by["FCNN_" + arm] = fcnn_errors(core.CORE, arm)
    by["CAEQ_" + arm] = caeq_errors(core.CORE, letter)
  by["FCNN_Synthetic_outer"] = fcnn_errors(controls.CONTROLS, "Synthetic_outer")
  by["CAEQ_Synthetic_outer"] = caeq_errors(controls.CONTROLS, "X")
  by["FCNN_" + ARM] = fcnn_errors(SHUFFLE, ARM)
  by["CAEQ_" + ARM] = caeq_errors(SHUFFLE, LETTER)
  weights = {}
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for kind, here, there in (("FCNN", SHUFFLE / "fcnn" / b, core.CORE / "fcnn" / b),
                                ("CAEQ", SHUFFLE / b / "caeq", core.CORE / b / "caeq")):
        mine, theirs = here / f"Q{q}_initial_weights.json", there / f"Q{q}_initial_weights.json"
        require(read(mine)["sha256"] == read(theirs)["sha256"], f"{kind} {b} Q{q}: initial weights differ from core")
        weights[f"{kind}/{b}/Q{q}"] = read(mine)["sha256"]
  families = {f"{q}_shuffle": [(f"{q}_{a}", f"{q}_{c}") for a, c in CONTRASTS] for q in ("FCNN", "CAEQ")}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = SHUFFLE / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_SHUFFLE_ANALYSIS",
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
  # written last: its existence marks the analysis done
  write(out / "wilcoxon_holm.json", {"method": "exact two-sided Wilcoxon on the ten experiment means; Holm within "
                                               "family and endpoint", "tests": tests})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def slopes() -> None:
  """GABA slopes of the shuffled arms and the three contrasts per quantifier (analyse_clean_gaba_slopes.py)."""
  args = [sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(SHUFFLE / "gaba_slopes"),
          "--s2r", str(S2R)]
  args += ["--arm", f"FCNN_{ARM}:FCNN_shuffle:{SHUFFLE}/fcnn/{{block}}/{ARM}/Q{{repeat}}/attempt*/{core.OFFICIAL}",
           "--arm", f"CAEQ_{ARM}:CAEQ_shuffle:{SHUFFLE}/{{block}}/caeq/CAEQ/Q{{repeat}}/{LETTER}/{core.OFFICIAL}"]
  for q in ("FCNN", "CAEQ"):
    for a, c in CONTRASTS:
      args += ["--contrast", f"{q}_shuffle:{q}_{a}:{q}_{c}"]
  subprocess.run(args, check=True, cwd=ROOT)


def steps():
  """Scheduler steps: shuffled cells, then the analysis and the slopes."""
  base = "outputs/cycle_gan_run/clean_core_shuffle_20261202_v1"
  me = A + "run_clean_core_shuffle"
  s = [whole("shuffle-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_shuffle freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      s.append(whole(f"shuffle-fcnn:{b}/{ARM}/Q{q}", ("shuffle-freeze",),
                     py(me, "fcnn", "--block", b, "--arm", ARM, "--repeat", q),
                     ((f"{base}/fcnn/{b}/{ARM}/Q{q}/evaluation_completion.json", None),)))
      s.append(whole(f"shuffle-caeq:{b}/{LETTER}/Q{q}", ("shuffle-freeze",),
                     py(me, "caeq", "--block", b, "--arm", LETTER, "--repeat", q),
                     ((f"{base}/{b}/caeq/CAEQ/Q{q}/{LETTER}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "shuffle-freeze"]
  s.append(whole("shuffle-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/wilcoxon_holm.json", None),),
                 gpu=False))
  s.append(whole("shuffle-slopes", ("shuffle-analyse",), py(me, "slopes"),
                 ((f"{base}/gaba_slopes/gaba_slope_contrasts.csv", None),), gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "caeq", "analyse", "slopes"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(SHUFFLE.resolve())
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  elif args.stage == "analyse":
    analyse()
  else:
    slopes()
