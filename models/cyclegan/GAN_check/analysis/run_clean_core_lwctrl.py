#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Row-matched 1-10 Hz linewidth control on the clean core inputs (Jiayu Xu's design, adapted).

Design (run_fcnn_linewidth_control.py of the matched-protocol framework): every simulated row
keeps its concentrations, its noise residual and its matched divisor; only its linewidth changes.
Each of the 10,000 rows of the core's public 2 Hz set gets one integer linewidth drawn uniformly
from 1..10 Hz (seed 20261201, shared by OFF and ON and by the three blocks). The row is
re-simulated from the FID-A 2D MEGA-PRESS basis at that linewidth with the same concentrations,
the basis gain fixed to the 2 Hz basis (every basis spectrum's scale multiplied by
global_normalise(w) / global_normalise(2 Hz)), and the broadening increment
D = render(w) - render(2 Hz) is added to the core's noisy and clean native rows. So rows drawn at
2 Hz are the core rows exactly, and every other row is the core row with its signal broadened.

Adaptation to the clean rerun: the increment is taken between two re-simulations rather than
between a re-simulation and the stored clean row, because the 2 Hz re-simulation reproduces the
core's clean rows only to about 2e-4 of the row maximum (median), not to float32 rounding; two
rows (3848, 7842) differ by an 8-bin frequency shift and keep their 2 Hz rows (D = 0). The
reconstruction statistics are recorded in launch.json, and the freeze requires them.

This control replaces run b (a separate 10,000-row subsample of the public 1-10 Hz set, with
different rows, concentrations and noise) as the linewidth control of record, because it changes
linewidth alone; run b is reported against it for the record only.

Arms: Simulation_LW, FCNN and CAEQ (letter W), 3 blocks x 5 seeds, the core's splits, labels,
divisors, seeds, initial weights and phantom inputs. CAEQ target: the broadened clean row through
the core's target rule (matched_inputs.training_data, own full-band OFF scale), as for every core arm.
Analysis: the core ten-experiment x three-block bootstrap and exact Wilcoxon/Holm, per quantifier
one family of three: Simulation_LW minus Simulation, GAN_e minus Simulation_LW, Paste_e minus
Simulation_LW; for the record FCNN Simulation_LW minus run b. GABA slopes by
analyse_clean_gaba_slopes (step lwctrl-slopes).

  freeze | fcnn --block B --arm Simulation_LW --repeat Q | caeq --block B --arm W --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_controls as controls
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
LWC = ROOT / "outputs/cycle_gan_run/clean_core_lwctrl_20261202_v1"
BASIS_ROOT = ROOT.parent / "inputs/basis-fida2d"
LCMODEL_PREDICTIONS = ROOT.parent / "inputs/sim2real/lcmodel_fida_basis_phantom_predictions.csv"
WIDTHS = np.arange(1, 11)
SEED = 20261201
ARM, LETTER = "Simulation_LW", "W"
CONTRASTS = ((ARM, "Simulation"), ("GAN_e", ARM), ("Paste_e", ARM))
RUNB = "RunB_1to10Hz_10k"
MAX_MEDIAN_REL = 1e-3   # 2 Hz re-simulation against the core clean rows, median per-row relative max difference
MAX_BAD_ROWS = 10        # rows above BAD_REL keep their 2 Hz rows
BAD_REL = 1e-2

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_controls.py", "run_matched_five_arm.py", "run_roi_second_quantifier.py")),
      *(ROOT / "mrsnet" / f for f in ("basis.py", "spectrum.py", "dataset.py"))]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def basis_files() -> dict:
  """The FID-A 2D MEGA-PRESS basis files used, with hashes."""
  out = {}
  for w in WIDTHS:
    for m in ("Cr", "GABA", "Gln", "Glu", "NAA"):
      for edit in ("EDITOFF", "EDITON"):
        p = BASIS_ROOT / "fid-a-2d/basis_files" / f"FIDA2D_{m}_MEGAPRESS_{edit}_{w:.2f}_2000_4096_123.23.mat"
        require(p.is_file(), f"missing basis file {p}")
        out[str(p)] = sha(p)
  return out


def _load_basis(width: int):
  from models.cyclegan import matched_inputs as mi
  from mrsnet.basis import Basis
  b = Basis(list(mi.METABOLITES), "fid-a-2d", "siemens", 123.23, float(width), "megapress", 2000, 4096)
  b.setup(path_basis=str(BASIS_ROOT))
  return b


def _render(basis, labels, rows):
  from models.cyclegan import matched_inputs as mi
  out = np.empty((len(rows), 2, 2, 2048), dtype=np.float32)
  for start in range(0, len(rows), 256):
    part = rows[start:start + 256]
    spectra = [basis.combine(dict(zip(mi.METABOLITES, labels[i], strict=True)), str(i))[0] for i in part]
    out[start:start + len(part)] = mi.export_rows(spectra, np.arange(len(part)))
  return out


def build_increment(clean: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
  """Linewidths and the broadening increment D [rows, 2, 2, F] (float64 differences stored as float32)."""
  from mrsnet.cfg import Cfg
  Cfg.init(str(ROOT / "mrsnet.py"))
  n = len(clean)
  widths = np.random.default_rng(SEED).choice(WIDTHS, size=n)
  ref = _load_basis(2)
  rows = np.arange(n)
  r2 = _render(ref, labels, rows)
  diff = np.abs(r2.astype(np.float64) - np.asarray(clean, dtype=np.float64)).max(axis=(1, 2, 3))
  rel = diff / np.abs(np.asarray(clean, dtype=np.float64)).max(axis=(1, 2, 3))
  bad = np.flatnonzero(rel > BAD_REL)
  require(float(np.median(rel)) <= MAX_MEDIAN_REL, f"2 Hz re-simulation off the core rows: median {np.median(rel):.2e}")
  require(len(bad) <= MAX_BAD_ROWS, f"{len(bad)} rows not reproduced at 2 Hz")
  increment = np.zeros((n, 2, 2, 2048), dtype=np.float32)
  gain, area = {}, {}
  for w in WIDTHS:
    if w == 2:
      continue
    basis = _load_basis(int(w))
    ratio = basis.global_normalise / ref.global_normalise
    for acquisitions in basis.spectra.values():
      for spectrum in acquisitions.values():
        spectrum.scale *= ratio
    gain[int(w)] = float(ratio)
    sel = np.flatnonzero((widths == w) & ~np.isin(rows, bad))
    rw = _render(basis, labels, sel)
    increment[sel] = (rw.astype(np.float64) - r2[sel].astype(np.float64)).astype(np.float32)
    # signal area of OFF (real lane) over the exported band, against 2 Hz (gain matching check)
    a = rw[:, 0, 0].astype(np.float64).sum(axis=1) / r2[sel, 0, 0].astype(np.float64).sum(axis=1)
    area[int(w)] = [float(np.median(a)), float(np.percentile(a, 5)), float(np.percentile(a, 95)), int(len(sel))]
    print(f"[lwctrl] {w} Hz: {len(sel)} rows, OFF real-lane area ratio median {np.median(a):.4f}", flush=True)
  require(not increment[widths == 2].any() and not increment[bad].any(), "2 Hz or unreproduced rows changed")
  report = {"rows": n, "seed": SEED, "widths_hz": WIDTHS.tolist(),
            "rows_per_width": {int(w): int((widths == w).sum()) for w in WIDTHS},
            "reconstruction_2Hz_rel_max_diff": {"median": float(np.median(rel)), "p99": float(np.percentile(rel, 99)),
                                                "max": float(rel.max())},
            "rows_not_reproduced_kept_at_2Hz": bad.tolist(), "gain_ratio_to_2Hz": gain,
            "OFF_area_ratio_to_2Hz_median_p5_p95_rows": area}
  return widths, increment, report


def freeze(root: Path) -> None:
  """Linewidths, broadened banks and targets, CAEQ folders and FCNN cells for all blocks; CPU only."""
  from models.cyclegan import matched_inputs as mi
  require(root == LWC.resolve() and not (root / "launch.json").exists(), "linewidth control already frozen")
  core_launch = read(core.CORE / "launch.json")
  noisy_path = core.PREP / "execution_preparation_v1/noisy_native.npy"
  noisy = np.load(noisy_path, mmap_mode="r")
  first = core.FIVE / "block01"
  clean = np.load(first / "clean_native.npy", mmap_mode="r")
  with np.load(first / "membership_labels.npz") as m:
    labels = m["labels_raw"]
  for bid in core.BLOCKS[1:]:
    require(sha(core.FIVE / bid / "clean_native.npy") == sha(first / "clean_native.npy"), f"{bid}: clean rows differ")
    with np.load(core.FIVE / bid / "membership_labels.npz") as m:
      require(np.array_equal(m["labels_raw"], labels), f"{bid}: labels differ")
  bases = basis_files()
  root.mkdir(parents=True, exist_ok=True)
  widths, increment, report = build_increment(clean, labels)
  np.save(root / "linewidths.npy", widths)
  np.save(root / "increment.npy", increment)
  mask = mi.protected_mask(2048)
  fcnn_cells = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    core_caeq = core.CORE / bid / "caeq"
    accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    for name in ("S_input.npy", "labels_sum.npy"):
      require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      divisor = d["train_divisor"]
    sim = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
    caeq = LWC / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    bank = np.lib.format.open_memmap(caeq / "banks" / f"{LETTER}_input.npy", mode="w+", dtype="float32",
                                     shape=noisy.shape)
    target = np.lib.format.open_memmap(caeq / "banks/full_target.npy", mode="w+", dtype="float32", shape=noisy.shape)
    unchanged = ~increment.any(axis=(1, 2, 3))
    for start in range(0, len(noisy), 256):
      sl = slice(start, min(start + 256, len(noisy)))
      z = np.asarray(noisy[sl]).astype(np.float64)
      scale = divisor[sl, None, None, None]
      np.testing.assert_array_equal(mi._mrsnet_order((z / scale).astype(np.float32)), sim[sl])
      zw = z + increment[sl].astype(np.float64)
      bank[sl] = mi._mrsnet_order((zw / scale).astype(np.float32))
      np.testing.assert_array_equal(bank[sl][unchanged[sl]], sim[sl][unchanged[sl]])
      require(np.isfinite(bank[sl]).all(), f"{bid}: nonfinite input")
      cw = (np.asarray(clean[sl]).astype(np.float64) + increment[sl].astype(np.float64)).astype(np.float32)
      target[sl] = mi.training_data({"A": zw.astype(np.float32)}, cw, labels[sl], "A")[0][1]
    bank.flush()
    target.flush()
    (caeq / "banks/labels_sum.npy").hardlink_to(core_caeq / "banks/labels_sum.npy")
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_LWCTRL_ACCEPTED", "artifact_sha256": artifacts,
                                                  "core_S_sha256": accepted_core["S_input.npy"]})
    inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
    inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
    phantom = core.CORE / bid / "phantom_full.npy"
    inputs[str(phantom)] = sha(phantom)
    write(caeq / "launch.json", {"status": "CLEAN_CORE_LWCTRL_CAEQ_FROZEN", "block": record, "arms": {LETTER: ARM},
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    paths = {"spectrum": caeq / "banks" / f"{LETTER}_input.npy", "labels": caeq / "banks/labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    fcnn_cells[f"{bid}/{ARM}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                  "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (LWC / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    print(f"[lwctrl-freeze] {bid}: bank and target written", flush=True)
  write(LWC / "fcnn/launch.json", {"status": "CLEAN_CORE_LWCTRL_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                   "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                   "cells": fcnn_cells})
  write(LWC / "launch.json", {"status": "CLEAN_CORE_LWCTRL_FROZEN", "core_launch_sha256": sha(core.CORE / "launch.json"),
                              "design": "row-matched linewidth control (Jiayu Xu's design), increment between re-simulations",
                              "report": report, "noisy_native_sha256": sha(noisy_path),
                              "clean_native_sha256": sha(first / "clean_native.npy"),
                              "increment_sha256": sha(root / "increment.npy"), "linewidths_sha256": sha(root / "linewidths.npy"),
                              "basis_sha256": bases, "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit; initial weights must match the core block's file."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = LWC / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = LWC / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(LWC / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on this run's folder)."""
  own = LWC / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  phantom = LWC / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  core.caeq_cell(LWC, bid, letter, repeat)


def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of the linewidth control against the core arms (and run b, for the record)."""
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
  for arm, letter in (("Simulation", "S"), ("Paste_e", "P"), ("GAN_e", "G")):
    by["FCNN_" + arm] = fcnn_errors(core.CORE, arm)
    by["CAEQ_" + arm] = caeq_errors(core.CORE, letter)
  by["FCNN_" + ARM] = fcnn_errors(LWC, ARM)
  by["CAEQ_" + ARM] = caeq_errors(LWC, LETTER)
  by["FCNN_" + RUNB] = fcnn_errors(controls.CONTROLS, RUNB)
  weights = {}
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for kind, here, there in (("FCNN", LWC / "fcnn" / b, core.CORE / "fcnn" / b),
                                ("CAEQ", LWC / b / "caeq", core.CORE / b / "caeq")):
        mine, theirs = here / f"Q{q}_initial_weights.json", there / f"Q{q}_initial_weights.json"
        require(read(mine)["sha256"] == read(theirs)["sha256"], f"{kind} {b} Q{q}: initial weights differ from core")
        weights[f"{kind}/{b}/Q{q}"] = read(mine)["sha256"]
  families = {f"{q}_lwctrl": [(f"{q}_{a}", f"{q}_{c}") for a, c in CONTRASTS] for q in ("FCNN", "CAEQ")}
  families["FCNN_lwctrl_vs_runb_record"] = [(f"FCNN_{ARM}", f"FCNN_{RUNB}")]
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = LWC / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_LWCTRL_ANALYSIS",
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
  """GABA slopes of the linewidth arms with this run's families (analyse_clean_gaba_slopes)."""
  args = ["--out", str(LWC / "gaba_slopes"), "--s2r", str(LCMODEL_PREDICTIONS),
          "--arm", f"FCNN_{ARM}:FCNN_lwctrl:{LWC}/fcnn/{{block}}/{ARM}/Q{{repeat}}/attempt*/{core.OFFICIAL}",
          "--arm", f"CAEQ_{ARM}:CAEQ_lwctrl:{LWC}/{{block}}/caeq/CAEQ/Q{{repeat}}/{LETTER}/{core.OFFICIAL}"]
  for q in ("FCNN", "CAEQ"):
    for a, c in CONTRASTS:
      args += ["--contrast", f"{q}_lwctrl:{q}_{a}:{q}_{c}"]
  args += ["--contrast", f"FCNN_lwctrl_vs_runb_record:FCNN_{ARM}:FCNN_{RUNB}"]
  return py(A + "analyse_clean_gaba_slopes", *args)


def steps():
  """Scheduler steps: linewidth-control cells, the analysis and the GABA slopes."""
  base = "outputs/cycle_gan_run/clean_core_lwctrl_20261202_v1"
  me = A + "run_clean_core_lwctrl"
  s = [whole("lwctrl-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_lwctrl freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      s.append(whole(f"lwctrl-fcnn:{b}/{ARM}/Q{q}", ("lwctrl-freeze",),
                     py(me, "fcnn", "--block", b, "--arm", ARM, "--repeat", q),
                     ((f"{base}/fcnn/{b}/{ARM}/Q{q}/evaluation_completion.json", None),)))
      s.append(whole(f"lwctrl-caeq:{b}/{LETTER}/Q{q}", ("lwctrl-freeze",),
                     py(me, "caeq", "--block", b, "--arm", LETTER, "--repeat", q),
                     ((f"{base}/{b}/caeq/CAEQ/Q{q}/{LETTER}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "lwctrl-freeze"]
  s.append(whole("lwctrl-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
                 gpu=False))
  s.append(whole("lwctrl-slopes", ("lwctrl-analyse",), slopes_command(), ((f"{base}/gaba_slopes/receipt.json", None),),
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
    freeze(LWC.resolve())
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  else:
    analyse()
