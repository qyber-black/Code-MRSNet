#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Full-band overlay CycleGAN on broadened simulations with macromolecules, clean 10K core design.

A measured spectrum is a superposition: metabolites with their lineshape, plus macromolecules (MM),
baseline, residual water and lipids, and noise. The core augmentation protects the reference windows
(donor texture inside, generator output only outside) because an unconstrained generator changes the
metabolite content. This run instead gives the simulations the parts we can model (broad, mixed
Lorentz/Gauss lines; explicit MM), lets an OFF CycleGAN add whatever is still missing over the FULL
band, and forbids metabolite-shaped additions with a full-band projection penalty
(gan_fullband_projection.py), so the labels stay exact.

Construction per block and core row r (bank units at the core matched divisor, as run_clean_core_mmn):
  clean_r = c_r T_r (clean target scaled to the bank, c_r from the label-preservation row fits);
  MM_r    = run_clean_core_mmn.mm_rows with this run's own draws (the MM arm's parametric model:
            OFF lines at 0.91-3.00 ppm and the co-edited 3.0 ppm line in ON - OFF, none in 25% of rows;
            sizes are that run's stated assumptions);
  b_r     = Voigt(clean_r + MM_r) with extra width U(1, 10) Hz, Lorentzian fraction U(0, 1), Gaussian
            part by the Olivero approximation (run_clean_core_mmn.voigt; 20% of rows keep the training
            width; the extra-width range follows the user's design, not donor measurements);
  SimB_r  = S_r - clean_r + b_r (the row's noise residual kept), then divided by k_r, the matched
            divisor recomputed on SimB_r (k_r = window OFF peak of S_r / that of SimB_r, the N arms' rule:
            broadening lowers the peak while test inputs are divided by their own window peak).
The voigt-on-the-clean-signal approach of the N arms is used (not the lwctrl re-simulation from the
basis files): it broadens the exact core rows, MM included, and keeps the noise residual unchanged.

Generator (per block, core generator seed, released OFF recipe, 50 epochs): trained on the broadened +
MM simulated OFF in native units (SimB before the divisor) against the block's training donors. Recipe
changes, both needed for a full-band generator and nothing else: cyc_roi_noise_inject False (no window
lock: the output is used over the full band) and cyc_exp_discriminator_view 'full' (the discriminator
judges the full band, not only outside the windows); plus the full-band projection penalty. Its weight
comes from a pilot fixed before any result (PILOT_RULE): block01, PILOT_EPOCHS epochs, weights
PILOT_GRID; per weight the GAN_B rows of the block's 2000 label-preservation analysis rows (simulation
rows, no phantom data) are compared with their SimB rows by projecting the change on each row's own
broadened metabolite components plus a cubic baseline (JOINT view, full band); the smallest weight
with |median| < TARGET for all five metabolites is taken; if no weight meets it the run stops there
(the generator arms are not built) and the Simulation_B arms still run. After the 50-epoch generators,
BANK_GATE applies the same rule to every block's GAN_B bank: a failing block runs no generator-arm fits,
and the generator arms are analysed only if all three blocks pass. The measure is also recorded for the
GAN_BMIX bank and, on the same rows, for the core GAN_e bank.

GAN_B row: OFF = generator output (full band) on SimB OFF; ON = that OFF + (SimB ON - SimB OFF), so ON -
OFF is the broadened simulated DIFF plus the co-edited MM; same k_r as SimB (arms stay paired).

Arms (FCNN and CAEQ, 3 blocks x 5 seeds, core splits, labels, clean CAEQ targets, seeds, initial
weights, phantom inputs): Simulation_B (V), GAN_B (X), and 50/50 mixes with the core rows by one seeded
per-row draw shared by both: Simulation_BMIX (Y: core S or SimB row) and GAN_BMIX (Z: core G or GAN_B
row), each row keeping its source's divisor. Simulation arms live in OVL/S, generator arms in OVL/G.
Analysis per quantifier, Holm families of three: {GAN_B - Simulation_B, GAN_B - GAN_e, Simulation_B -
Simulation} and {Simulation_BMIX - Simulation_B, GAN_BMIX - GAN_B, GAN_BMIX - GAN_e}; GABA MAE and slope
lead; descriptive in vivo (median GABA/Cr and GABA/Glu per vendor, Pearson with our LCModel GABA+/Cr).

  freeze | pilot --weight W | pilot-select | gan --block B | banks --block B |
  fcnn --block B --arm A --repeat Q | caeq --block B --arm A --repeat Q | analyse | slopes | invivo
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_mmn as mmn
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
OVL = ROOT / "outputs/cycle_gan_run/clean_core_overlay_20261203_v1"
BASE = "outputs/cycle_gan_run/clean_core_overlay_20261203_v1"
SIM_ARMS = {"Simulation_B": "V", "Simulation_BMIX": "Y"}
GAN_ARMS = {"GAN_B": "X", "GAN_BMIX": "Z"}
ARMS = SIM_ARMS | GAN_ARMS
CORE_LETTER = {"Simulation": "S", "GAN_e": "G"}
FAMILIES = {"B": (("GAN_B", "Simulation_B"), ("GAN_B", "GAN_e"), ("Simulation_B", "Simulation")),
            "MIX": (("Simulation_BMIX", "Simulation_B"), ("GAN_BMIX", "GAN_B"), ("GAN_BMIX", "GAN_e"))}
F = 2048
PARAMS = {"extra_width_hz": [1.0, 10.0], "lorentz_fraction": [0.0, 1.0], "keep_training_width_share": 0.20,
          "mix_share_broadened": 0.5, "mm": {k: mmn.PARAMS[k] for k in (
              "mm_present_share", "mm_lines_ppm", "mm_width_hz", "mm_line_share_of_naa", "mm_line_factor",
              "mm_row_factor", "mm_coedited_gaba_cr", "mm_coedited_factor")},
          "recipe_changes": {"cyc_roi_noise_inject": False, "cyc_exp_discriminator_view": "full"}}
PILOT_GRID = (0.01, 0.1, 1.0, 10.0)
PILOT_BLOCK = "block01"
PILOT_EPOCHS = 10
TARGET = 0.01
METS = ("Cr", "GABA", "Gln", "Glu", "NAA")
PILOT_RULE = (f"{PILOT_BLOCK}, {PILOT_EPOCHS} epochs, core seed, weights {list(PILOT_GRID)}; per weight the GAN_B rows "
              "of the block's 2000 label-preservation analysis rows (simulation rows, no phantom data) minus their "
              "Simulation_B rows, projected on each row's own broadened metabolite components plus a cubic baseline "
              "(JOINT, full band); the smallest weight with |median relative change| < "
              f"{TARGET} for ALL five metabolites (Cr, GABA, Gln, Glu, NAA); if none, stop: no generator arms are "
              "built; per weight and metabolite the median, 10th and 90th percentiles and the share of rows with "
              "|change| > 0.05 are recorded")
BANK_GATE = (f"after the 50-epoch generators: the same measure on every block's GAN_B bank (its 2000 analysis rows); "
             f"a block whose bank has |median| >= {TARGET} for any of the five metabolites does not run its "
             "generator-arm fits (GAN_B, GAN_BMIX); the Simulation_B arms run regardless; the generator arms enter the "
             "analysis only if all three blocks pass")
RULE_CHANGE = ("3 Dec 2026, before any pilot ran: the pilot rule was tightened from NAA and GABA to all five metabolites "
               "(Cr is the penalty's weak spot: only 68% of a broad Cr-shaped addition at +8 Hz lies in the span), "
               "per-metabolite p10/p90 and share > 0.05 are recorded, a per-block gate on the 50-epoch banks was added, "
               "and the measure is recorded for the mix bank and the core GAN_e bank; the earlier launch is kept as "
               "clean_core_overlay_20261203_v1.superseded2")
# the diagnostic's core GAN_e JOINT full-band medians over its 6000 analysis rows (label_preservation.csv)
RECORDED_GAN_E = {"GABA": 0.03101013035360048, "NAA": -0.06257908273341645}
ASSUMPTIONS = ("extra linewidth U(1, 10) Hz with Lorentzian fraction U(0, 1) and 20% of rows at the training width "
               "(design choice, not measured); MM model, sizes and presence of run_clean_core_mmn (assumptions there); "
               "the two recipe changes for a full-band generator; projection span widths and polynomial degree "
               "(gan_fullband_projection); the label measure's per-row components broadened like the row")

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  d = ROOT / "models/cyclegan/GAN_check/analysis"
  extra = [Path(__file__).resolve(), *(d / f for f in (
      "gan_fullband_projection.py", "gan_preservation_losses.py", "run_clean_core_ganvariants.py",
      "run_clean_core_mmn.py", "diagnose_label_preservation.py", "run_matched_five_arm.py",
      "run_roi_second_quantifier.py", "analyse_clean_gaba_slopes.py", "run_matched_paired_on_suite.py"))]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def root_of(arm: str) -> Path:
  return OVL / ("S" if arm in SIM_ARMS else "G")


def awrite(path: Path, obj: dict) -> None:
  """Atomic JSON write (tmp + rename)."""
  tmp = path.with_name(path.name + ".tmp")
  write(tmp, obj)
  tmp.rename(path)


# ---------------------------------------------------------------- per-row draws and components

def draws(record: dict, n: int) -> dict:
  """Per-row MM and broadening parameters, and the mix draw (seeded from the block's split seed)."""
  rng = np.random.default_rng(core.derived_seed(record["split_seed"], "overlay-augmentation"))
  P, M = PARAMS, PARAMS["mm"]
  d = {"mm_present": rng.random(n) < M["mm_present_share"],
       "mm_width": rng.uniform(*M["mm_width_hz"], n),
       "mm_line_factor": rng.uniform(*M["mm_line_factor"], (n, len(M["mm_lines_ppm"]))),
       "mm_row_factor": rng.uniform(*M["mm_row_factor"], n),
       "mm_coedited_factor": rng.uniform(*M["mm_coedited_factor"], n),
       "keep_width": rng.random(n) < P["keep_training_width_share"],
       "extra_width": rng.uniform(*P["extra_width_hz"], n),
       "lorentz_fraction": rng.uniform(*P["lorentz_fraction"], n)}
  dw = np.where(d["keep_width"], 0.0, d["extra_width"])
  wl = d["lorentz_fraction"] * dw
  wg = np.sqrt(np.clip((dw - 0.5346 * wl) ** 2 - 0.2166 * wl ** 2, 0.0, None))
  d["extra_width_applied"], d["wl"], d["wg"] = dw, wl, wg
  d["use_b"] = np.random.default_rng(core.derived_seed(record["split_seed"], "overlay-mix")).random(n) < P["mix_share_broadened"]
  return d


def components(bid: str, fits: dict, const: dict) -> dict:
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  comp = {"grid": [lp.shifted(const["basis"], s) for s in lp.SHIFT_GRID], "idx": fits["idx"], "phi": fits["phi"],
          "gain": fits["gain"], "scale": fits["scale"], "labels": fits["labels"]}
  good = np.flatnonzero(fits["resid"] <= lp.MAX_FIT_RESIDUAL)
  comp["analysis_rows"] = np.sort(np.random.default_rng(20261201).choice(good, size=min(lp.ANALYSIS_ROWS, len(good)),
                                                                         replace=False))
  return comp


def broadened_columns(comp: dict, rows: np.ndarray, d: dict) -> np.ndarray:
  """Each row's metabolite components [R, 5, 2, F] (core bank units), broadened like the row."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  cols = lp.row_columns(comp, rows)
  out = np.empty_like(cols)
  for m in range(cols.shape[1]):
    out[:, m] = mmn.voigt(cols[:, m], d["wl"][rows], d["wg"][rows])
  return out


def measure(comp: dict, rows: np.ndarray, inc: np.ndarray, d: dict) -> np.ndarray:
  """Relative metabolite change x [R, 5] of increments inc [R, 2, F] (core units), JOINT full band, cubic baseline."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  full = np.ones(F, dtype=bool)
  poly = lp.legendre(full, F)
  x = np.zeros((len(rows), 5))
  for a in range(0, len(rows), lp.CHUNK):
    sl = slice(a, a + lp.CHUNK)
    x[sl], _ = lp.project(lp.view_features(inc[sl], "JOINT"),
                          lp.view_features(broadened_columns(comp, rows[sl], d), "JOINT"), full, poly)
  return x


def medians(x: np.ndarray) -> dict:
  from models.cyclegan.matched_inputs import METABOLITES
  return {m: float(np.median(x[:, j])) for j, m in enumerate(METABOLITES)}


def distribution(x: np.ndarray) -> dict:
  """Per metabolite: median, 10th and 90th percentiles, share of rows with |change| > 0.05."""
  from models.cyclegan.matched_inputs import METABOLITES
  require(tuple(METABOLITES) == METS, "metabolite order changed")
  return {m: {"median": float(np.median(x[:, j])), "p10": float(np.percentile(x[:, j], 10)),
              "p90": float(np.percentile(x[:, j], 90)), "share_abs_gt_0.05": float(np.mean(np.abs(x[:, j]) > 0.05))}
          for j, m in enumerate(METABOLITES)}


def passes(dist: dict) -> bool:
  return all(abs(dist[m]["median"]) < TARGET for m in METS)


def fwhm_hz(bank_rows: np.ndarray) -> np.ndarray:
  """NAA magnitude FWHM (Hz) of OFF in bank rows [R, 2, 2, F] (same measure as the linewidth check)."""
  m = np.hypot(bank_rows[:, 0, 0].astype(float), bank_rows[:, 0, 1].astype(float))
  c = int(round(mmn.ppm_bin(2.01)))
  w = int(round(0.15 / 3.5 * (F - 1)))
  out = []
  for row in m:
    k = int(np.argmax(row[c - w:c + w + 1])) + c - w
    h = row[k] / 2
    lo = k
    while lo > 0 and row[lo] > h:
      lo -= 1
    hi = k
    while hi < F - 1 and row[hi] > h:
      hi += 1
    lx = lo + (h - row[lo]) / (row[lo + 1] - row[lo])
    rx = hi - 1 + (row[hi - 1] - h) / (row[hi - 1] - row[hi])
    out.append((rx - lx) * mmn.HZ_PER_BIN)
  return np.array(out)


def load_block(bid: str) -> dict:
  with np.load(OVL / bid / "rows.npz") as z:
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- freeze

def gan_launch(out: Path, bid: str, epochs: int, weight: float) -> None:
  """Generator launch: the core block's launch with this run's simulated input, recipe changes and penalty."""
  src = core.CORE / bid / "gan"
  cfg = read(src / "launch.json")
  require(not (out / "gan_off_completion.json").exists(), f"{out}: generator already trained")
  out.mkdir(parents=True, exist_ok=True)
  shutil.copyfile(src / "membership_labels.npz", out / "membership_labels.npz")
  opts = dict(cfg["GAN_options"]["OFF"])
  opts.update({"n_epochs": int(epochs), "train_result": str(out / "GAN_OFF"), **PARAMS["recipe_changes"]})
  paths = dict(cfg["paths"])
  old = paths["noisy_pair"]
  paths["noisy_pair"] = str(OVL / bid / "gan_input_native.npy")
  inputs = {k: v for k, v in cfg["input_sha256"].items() if k != old}
  inputs[paths["noisy_pair"]] = sha(Path(paths["noisy_pair"]))
  inputs[str(out / "membership_labels.npz")] = sha(out / "membership_labels.npz")
  projector = OVL / "projectors" / f"{bid}.npy"
  inputs[str(projector)] = sha(projector)
  write(out / "launch.json", {"status": "CLEAN_OVERLAY_GENERATOR_FROZEN", "block": cfg["block"], "paths": paths,
                              "GAN_options": {"OFF": opts}, "core_generator_launch_sha256": sha(src / "launch.json"),
                              "variant_loss": {"kind": "fullband_proj", "weight": float(weight), "projector": str(projector)},
                              "source_sha256": code_hashes(), "input_sha256": inputs})


def fcnn_register(root: Path, bid: str, arm: str, letter: str, record: dict) -> None:
  """Add one arm's FCNN cell to the root's launch (locked read-modify-write)."""
  caeq = root / bid / "caeq"
  phantom = root / bid / "phantom_full.npy"
  (root / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
  with (root / "fcnn" / "launch.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    path = root / "fcnn" / "launch.json"
    launch = read(path) if path.is_file() else {"status": "CLEAN_OVERLAY_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                                 "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                                 "cells": {}}
    paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": caeq / "banks" / "labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
    launch["cells"][f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                       "sha256": {k: sha(v) for k, v in paths.items()},
                                       "seeds": {"initialisation": record["quantifier_initialisation_seeds"],
                                                 "shuffle": record["quantifier_shuffle_seeds"]}}
    awrite(path, launch)
    fcntl.flock(lock, fcntl.LOCK_UN)


def caeq_folder(root: Path, bid: str, arms: dict, record: dict, status: str, extra: dict) -> None:
  """CAEQ folder files of a root (targets, splits, native, phantom), its launch and acceptance."""
  core_caeq = core.CORE / bid / "caeq"
  caeq = root / bid / "caeq"
  for name in ("full_target.npy", "labels_sum.npy"):
    if not (caeq / "banks" / name).exists():
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
  for name in ("membership_labels.npz", "benchmark_native.npz"):
    shutil.copyfile(core_caeq / name, caeq / name)
  phantom = root / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir()) if p.suffix == ".npy"}
  inputs = {str(caeq / "banks" / k): h for k, h in artifacts.items()}
  inputs |= {str(caeq / k): sha(caeq / k) for k in ("membership_labels.npz", "benchmark_native.npz")}
  inputs[str(phantom)] = sha(phantom)
  write(caeq / "launch.json", {"status": f"{status}_CAEQ_FROZEN", "block": record,
                               "arms": {letter: arm for arm, letter in arms.items()},
                               "source_sha256": code_hashes(), "input_sha256": inputs})
  for arm, letter in arms.items():
    fcnn_register(root, bid, arm, letter, record)
  # the acceptance file is the receipt of the step, so it is written last
  write(caeq / "suite_export_acceptance.json", {"status": f"{status}_ACCEPTED", "artifact_sha256": artifacts, **extra})


def freeze(root: Path) -> None:
  """Simulation_B banks and mixes, generator inputs, projectors, checks and pilot launches; CPU only."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import gan_fullband_projection as gfp
  require(root == OVL.resolve() and not (root / "launch.json").exists(), "overlay run already frozen")
  core_launch = read(core.CORE / "launch.json")
  mask = mi.protected_mask(F)
  (OVL / "projectors").mkdir(parents=True, exist_ok=True)
  report = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    const = mmn.basis_constants(bid)
    fits = mmn.row_fits(bid, const)
    comp = components(bid, fits, const)
    core_caeq = core.CORE / bid / "caeq"
    accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    for name in ("S_input.npy", "G_input.npy", "full_target.npy", "labels_sum.npy"):
      require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
    S = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
    T = np.load(core_caeq / "banks/full_target.npy", mmap_mode="r")
    gcfg = read(core.CORE / bid / "gan" / "launch.json")
    noisy = np.load(gcfg["paths"]["noisy_pair"], mmap_mode="r")
    with np.load(core.CORE / bid / "draws_and_scales.npz") as z:
      divisor = z["train_divisor"]
    n = len(S)
    chk = np.arange(0, n, 97)
    err = np.abs(mi._mrsnet_order((np.asarray(noisy[chk]).astype(np.float64) / divisor[chk, None, None, None]).astype(np.float32))
                 - np.asarray(S[chk])).max() / np.abs(np.asarray(S[chk])).max()
    require(err < 1e-5, f"{bid}: core S rows are not the noisy rows over the divisor ({err})")
    d = draws(record, n)
    sroot = OVL / "S" / bid / "caeq" / "banks"
    sroot.mkdir(parents=True)
    V = np.lib.format.open_memmap(sroot / "V_input.npy", mode="w+", dtype=np.float32, shape=S.shape)
    Y = np.lib.format.open_memmap(sroot / "Y_input.npy", mode="w+", dtype=np.float32, shape=S.shape)
    (OVL / bid).mkdir(parents=True, exist_ok=True)
    nat = np.lib.format.open_memmap(OVL / bid / "gan_input_native.npy", mode="w+", dtype=np.float32, shape=noisy.shape)
    k_all, area = np.zeros(n), []
    for a0 in range(0, n, 200):
      rows = np.arange(a0, min(a0 + 200, n))
      s = mmn.bank_complex(S[rows])
      clean = mmn.bank_complex(T[rows]) * fits["scale"][rows][:, None, None]
      mm = mmn.mm_rows(rows, fits, const, {k: d[k] for k in ("mm_present", "mm_width", "mm_line_factor",
                                                             "mm_row_factor", "mm_coedited_factor")})
      b = mmn.voigt(clean + mm, d["wl"][rows], d["wg"][rows])
      simb = s - clean + b
      k = np.abs(s[:, 0, mask]).max(axis=1) / np.abs(simb[:, 0, mask]).max(axis=1)
      k_all[rows] = k
      v = mmn.to_bank(simb * k[:, None, None])
      V[rows] = v
      Y[rows] = np.where(d["use_b"][rows, None, None, None], v, np.asarray(S[rows]))
      delta_native = mmn.to_bank(b - clean)[:, :, [1, 0], :].astype(np.float64) * divisor[rows, None, None, None]
      nat[rows] = (np.asarray(noisy[rows]).astype(np.float64) + delta_native).astype(np.float32)
      cb = mmn.voigt(clean, d["wl"][rows], d["wg"][rows])
      ar = lambda x: np.abs((x[:, 0] * np.conj(const["ph"]) * np.exp(-1j * fits["phi"][rows])[:, None]).real[:, mask].sum(axis=1))
      area.append(ar(cb) / np.maximum(ar(clean), 1e-30))
    for arr in (V, Y, nat):
      arr.flush()
    # checks: the generator input over the divisor is SimB (before k); the mix rows equal their sources
    simb_chk = mi._mrsnet_order((np.asarray(nat[chk]).astype(np.float64) / divisor[chk, None, None, None]).astype(np.float32))
    v_chk = np.asarray(V[chk]) / k_all[chk, None, None, None]
    e_nat = np.abs(simb_chk - v_chk).max() / np.abs(v_chk).max()
    require(e_nat < 1e-4, f"{bid}: generator input does not match the Simulation_B rows ({e_nat})")
    yb = np.asarray(Y[chk])
    require(all(np.array_equal(yb[i], V[r] if d["use_b"][r] else S[r]) for i, r in enumerate(chk)), f"{bid}: mix rows")
    lw = fwhm_hz(np.asarray(V[np.arange(0, n, 5)]))
    # label measure validation (broadened components): known +10% NAA and +5% GABA, and a smooth baseline
    rows = comp["analysis_rows"][:400]
    cols = broadened_columns(comp, rows, d)
    truth = np.zeros(5)
    truth[4], truth[1] = 0.10, 0.05
    inc = np.einsum("k,rkcf->rcf", truth, cols)
    xk = medians(measure(comp, rows, inc, d))
    xx = np.linspace(-1, 1, F)
    smooth = (np.abs(cols).max() * 0.05 * (1 + 0.5 * xx - 0.3 * xx ** 2 + 0.2 * xx ** 3))[None, None, :] * np.ones((len(rows), 2, 1))
    xs = medians(measure(comp, rows, smooth.astype(complex), d))
    require(abs(xk["NAA"] - 0.10) < 0.005 and abs(xk["GABA"] - 0.05) < 0.005, f"{bid}: label measure validation {xk}")
    require(abs(xs["NAA"]) < 0.002 and abs(xs["GABA"]) < 0.002, f"{bid}: smooth baseline read as metabolite {xs}")
    mm_inc = mmn.mm_rows(rows, fits, const, {kk: d[kk] for kk in ("mm_present", "mm_width", "mm_line_factor",
                                                                  "mm_row_factor", "mm_coedited_factor")})
    mm_inc = mmn.voigt(mm_inc, d["wl"][rows], d["wg"][rows])
    xmm = medians(measure(comp, rows, mm_inc, d))
    # projector over the block's fitted shift range
    from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
    sh = lp.SHIFT_GRID[fits["idx"][fits["resid"] <= lp.MAX_FIT_RESIDUAL]]
    shifts = np.arange(np.floor(sh.min()), np.ceil(sh.max()) + 1.0)
    projector, info = gfp.build_projector(const["basis"], shifts)
    np.save(OVL / "projectors" / f"{bid}.npy", projector)
    test = gfp.self_test(projector, const["basis"])
    require(test["smooth_baseline_captured_max"] < 1e-4 and test["metabolite_captured_min"] > 0.5,
            f"{bid}: projection self-test failed {test}")
    np.savez(OVL / bid / "rows.npz", k=k_all, **{k: v for k, v in d.items()},
             **{f"fit_{k}": v for k, v in fits.items()}, analysis_rows=comp["analysis_rows"])
    rep = {"rows": n, "core_rows_equal_noisy_over_divisor_relerr": float(err),
           "generator_input_vs_SimB_relerr": float(e_nat),
           "extra_width_hz_p5_p50_p95": np.percentile(d["extra_width_applied"], [5, 50, 95]).round(2).tolist(),
           "SimB_NAA_magnitude_FWHM_hz_p5_p50_p95": np.percentile(lw, [5, 50, 95]).round(2).tolist(),
           "broadening_window_area_ratio_p5_p50": np.percentile(np.concatenate(area), [5, 50]).round(4).tolist(),
           "k_p5_p50_p95": np.percentile(k_all, [5, 50, 95]).round(3).tolist(),
           "rows_broadened_in_mix": int(d["use_b"].sum()), "mm_present": int(d["mm_present"].sum()),
           "label_measure_validation_known_NAA0.10_GABA0.05": xk, "label_measure_smooth_baseline": xs,
           "label_measure_of_MM_content": xmm, "projector": info, "projection_self_test": test}
    report[bid] = rep
    caeq_folder(OVL / "S", bid, SIM_ARMS, record, "CLEAN_OVERLAY_SIM", {"report": rep})
    print(f"[overlay-freeze] {bid}: {rep}", flush=True)
  for w in PILOT_GRID:
    gan_launch(OVL / "pilot" / f"w{w:g}".replace(".", "p") / "gan", PILOT_BLOCK, PILOT_EPOCHS, w)
  write(OVL / "launch.json", {"status": "CLEAN_OVERLAY_FROZEN", "core_launch_sha256": sha(core.CORE / "launch.json"),
                              "design": __doc__, "parameters": PARAMS, "assumptions": ASSUMPTIONS,
                              "pilot_rule": PILOT_RULE, "bank_gate": BANK_GATE, "rule_change": RULE_CHANGE,
                              "core_GAN_e_recorded_medians": RECORDED_GAN_E, "pilot_grid": list(PILOT_GRID),
                              "pilot_epochs": PILOT_EPOCHS, "target": TARGET,
                              "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in FAMILIES.items()},
                              "report": report, "source_sha256": code_hashes()})


# ---------------------------------------------------------------- generators

def pilot_dir(weight: float) -> Path:
  return OVL / "pilot" / f"w{weight:g}".replace(".", "p") / "gan"


def _term(cfg: dict):
  from models.cyclegan.GAN_check.analysis import gan_fullband_projection as gfp
  loss = cfg["variant_loss"]
  require(loss["kind"] == "fullband_proj", f"unexpected loss {loss}")
  return gfp.FullBandProjTerm(np.load(loss["projector"]), loss["weight"])


def train(out: Path) -> None:
  """Train one generator with the run_clean_core_ganvariants trainer and this run's penalty."""
  from models.cyclegan.GAN_check.analysis import run_clean_core_ganvariants as gv
  gv._term = _term
  gv.train(out)


def gan_rows(bid: str, generator, rows: np.ndarray) -> np.ndarray:
  """GAN_B rows in core units (before k): generator OFF over the full band, ON = OFF + SimB DIFF."""
  import torch

  from models.cyclegan import matched_inputs as mi
  mask = mi.protected_mask(F)
  nat = np.load(OVL / bid / "gan_input_native.npy", mmap_mode="r")
  with np.load(core.CORE / bid / "draws_and_scales.npz") as z:
    divisor = z["train_divisor"]
  out = np.empty((len(rows), 2, 2, F), dtype=np.float32)
  for a in range(0, len(rows), 64):
    part = rows[a:a + 64]
    z = np.asarray(nat[part])
    network_input, scale = mi.finalise_pair(z, mask, False)
    with torch.no_grad():
      generated = generator(torch.from_numpy(network_input[:, 0]).to("cuda")).cpu().numpy()
    off = mi.restore_gan_acquisition(generated.astype(np.float32), scale)
    raw = z.astype(np.float64).copy()
    raw[:, 1] = off + (z[:, 1].astype(np.float64) - z[:, 0])
    raw[:, 0] = off
    out[a:a + len(part)] = mi._mrsnet_order((raw / divisor[part, None, None, None]).astype(np.float32))
  require(np.isfinite(out).all(), f"{bid}: nonfinite generator rows")
  return out


def gan_measure(bid: str, generator) -> tuple[dict, dict]:
  """Label change of GAN_B against SimB on the block's analysis rows (distribution), and the generator's activity.

  Also, on the same rows: the GAN_BMIX bank (rows from GAN_B measured as above, rows from the core GAN_e bank
  measured against the core Simulation rows with unbroadened components) and the core GAN_e bank alone.
  """
  from models.cyclegan import matched_inputs as mi
  blk = load_block(bid)
  d = {k: blk[k] for k in ("wl", "wg")}
  fits = {k[4:]: v for k, v in blk.items() if k.startswith("fit_")}
  const = mmn.basis_constants(bid)
  comp = components(bid, fits, const)
  rows = blk["analysis_rows"]
  require(np.array_equal(rows, comp["analysis_rows"]), f"{bid}: analysis rows changed")
  V = np.load(OVL / "S" / bid / "caeq/banks/V_input.npy", mmap_mode="r")
  simb = mmn.bank_complex(V[rows]) / blk["k"][rows][:, None, None]
  gb = mmn.bank_complex(gan_rows(bid, generator, rows))
  inc = gb - simb
  x = measure(comp, rows, inc, d)
  core_banks = core.CORE / bid / "caeq" / "banks"
  s_core = mmn.bank_complex(np.load(core_banks / "S_input.npy", mmap_mode="r")[rows])
  g_core = mmn.bank_complex(np.load(core_banks / "G_input.npy", mmap_mode="r")[rows])
  zero = {"wl": np.zeros(len(blk["wl"])), "wg": np.zeros(len(blk["wg"]))}
  x_core = measure(comp, rows, g_core - s_core, zero)
  x_mix = np.where(blk["use_b"][rows][:, None], x, x_core)
  mask = mi.protected_mask(F)
  rel = np.linalg.norm(inc[:, 0].reshape(len(rows), -1), axis=1) / np.linalg.norm(simb[:, 0].reshape(len(rows), -1), axis=1)
  rel_in = np.linalg.norm(inc[:, 0, mask], axis=1) / np.linalg.norm(simb[:, 0, mask], axis=1)
  return distribution(x), {"OFF_change_rel_norm_p50_p95": np.percentile(rel, [50, 95]).round(4).tolist(),
                           "OFF_change_rel_norm_inside_windows_p50": float(np.median(rel_in)),
                           "GAN_BMIX_bank": distribution(x_mix), "core_GAN_e_bank_same_rows": distribution(x_core),
                           "Simulation_BMIX_bank": "rows are core Simulation or Simulation_B rows: no generator change"}


def pilot_select() -> None:
  """Measure every pilot generator, apply the frozen rule, write the main generator launches or stop."""
  from models.cyclegan.GAN_check.analysis import run_clean_core_ganvariants as gv
  launch = read(OVL / "launch.json")
  require(launch["pilot_rule"] == PILOT_RULE, "pilot rule differs from the frozen one")
  results = {}
  for w in PILOT_GRID:
    dist, act = gan_measure(PILOT_BLOCK, gv.load_generator(pilot_dir(w)))
    results[f"w{w:g}"] = {"weight": w, "JOINT_full": dist, "activity": act, "meets_target": passes(dist)}
    print(f"[overlay-pilot] w={w}: " + " ".join(f"{m} {dist[m]['median']:+.4f}" for m in METS) + f" activity {act}",
          flush=True)
  meeting = [w for w in PILOT_GRID if results[f"w{w:g}"]["meets_target"]]
  if not meeting:
    write(OVL / "pilot_selection.json", {"status": "PILOT_FAILED", "rule": PILOT_RULE, "results": results,
                                         "source_sha256": code_hashes()})
    return
  weight = min(meeting)
  for bid in core.BLOCKS:
    gan_launch(OVL / "G" / bid / "gan", bid, 50, weight)
  write(OVL / "pilot_selection.json", {"status": "PILOT_SELECTED", "rule": PILOT_RULE, "bank_gate": BANK_GATE,
                                       "core_GAN_e_recorded_medians": RECORDED_GAN_E, "results": results,
                                       "chosen_weight": weight, "source_sha256": code_hashes()})


def banks(bid: str) -> None:
  """GAN_B and GAN_BMIX banks of a block, their checks, label measure and launches."""
  from models.cyclegan.GAN_check.analysis import run_clean_core_ganvariants as gv
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  gan = OVL / "G" / bid / "gan"
  paired.binding(gan)
  generator = gv.load_generator(gan)
  blk = load_block(bid)
  k = blk["k"]
  core_caeq = core.CORE / bid / "caeq"
  V = np.load(OVL / "S" / bid / "caeq/banks/V_input.npy", mmap_mode="r")
  G = np.load(core_caeq / "banks/G_input.npy", mmap_mode="r")
  out = OVL / "G" / bid / "caeq" / "banks"
  out.mkdir(parents=True, exist_ok=True)
  X = np.lib.format.open_memmap(out / "X_input.tmp.npy", mode="w+", dtype=np.float32, shape=V.shape)
  Z = np.lib.format.open_memmap(out / "Z_input.tmp.npy", mode="w+", dtype=np.float32, shape=V.shape)
  diff_err = 0.0
  for a in range(0, len(V), 1024):
    rows = np.arange(a, min(a + 1024, len(V)))
    x = (gan_rows(bid, generator, rows).astype(np.float64) * k[rows, None, None, None]).astype(np.float32)
    X[rows] = x
    Z[rows] = np.where(blk["use_b"][rows, None, None, None], x, np.asarray(G[rows]))
    v = np.asarray(V[rows]).astype(np.float64)
    diff_err = max(diff_err, float(np.abs((x[:, 1] - x[:, 0]) - (v[:, 1] - v[:, 0])).max() / np.abs(v).max()))
  X.flush()
  Z.flush()
  del X, Z
  require(diff_err < 1e-4, f"{bid}: GAN_B ON - OFF differs from Simulation_B ({diff_err})")
  (out / "X_input.tmp.npy").rename(out / "X_input.npy")
  (out / "Z_input.tmp.npy").rename(out / "Z_input.npy")
  dist, act = gan_measure(bid, generator)
  ok = passes(dist)
  gate = {"status": "GATE_PASSED" if ok else "GATE_FAILED", "rule": BANK_GATE, "GAN_B_bank": dist, "activity": act,
          "core_GAN_e_recorded_medians": RECORDED_GAN_E, "ON_minus_OFF_equals_SimB_relerr": diff_err,
          "source_sha256": code_hashes()}
  if ok:
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    caeq_folder(OVL / "G", bid, GAN_ARMS, record, "CLEAN_OVERLAY_GAN",
                {"ON_minus_OFF_equals_SimB_relerr": diff_err, "label_measure_JOINT_full": dist, "activity": act,
                 "bank_gate": gate["status"]})
  # the gate record is the step's receipt, so it is written last
  write(OVL / "G" / bid / "gate.json", gate)
  print(f"[overlay-banks] {bid}: {gate['status']}; " + " ".join(f"{m} {dist[m]['median']:+.4f}" for m in METS), flush=True)


def gate_passed(bid: str) -> bool:
  path = OVL / "G" / bid / "gate.json"
  return path.is_file() and read(path).get("status") == "GATE_PASSED"


# ---------------------------------------------------------------- fits and analysis

def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  root = root_of(arm) / "fcnn"
  own = root / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = root / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(root, bid, arm, repeat, attempt)


def caeq_cell(bid: str, arm: str, repeat: int) -> None:
  root = root_of(arm)
  own = root / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(root, bid, ARMS[arm], repeat)


def arm_glob(q: str, arm: str) -> str:
  if arm in CORE_LETTER:
    if q == "FCNN":
      return str(core.CORE / "fcnn/{block}" / arm / "Q{repeat}/attempt*" / core.OFFICIAL)
    return str(core.CORE / "{block}/caeq/CAEQ/Q{repeat}" / CORE_LETTER[arm] / core.OFFICIAL)
  if q == "FCNN":
    return str(root_of(arm) / "fcnn/{block}" / arm / "Q{repeat}/attempt*" / core.OFFICIAL)
  return str(root_of(arm) / "{block}/caeq/CAEQ/Q{repeat}" / ARMS[arm] / core.OFFICIAL)


def fit_folders(q: str, arm: str) -> list:
  out = []
  for b in core.BLOCKS:
    row = []
    for r in core.REPEATS:
      if q == "FCNN":
        cell = (core.CORE if arm in CORE_LETTER else root_of(arm)) / "fcnn" / b / arm / f"Q{r}"
        folder = cell / read(cell / "evaluation_completion.json")["attempt"]
      else:
        folder = (core.CORE / b / "caeq/CAEQ" / f"Q{r}" / CORE_LETTER[arm] if arm in CORE_LETTER
                  else root_of(arm) / b / "caeq/CAEQ" / f"Q{r}" / ARMS[arm])
      require((folder / core.OFFICIAL).is_file(), f"{folder}: no official file")
      row.append(folder)
    out.append(row)
  return out


def available_arms() -> list:
  sel = OVL / "pilot_selection.json"
  gan_ok = sel.is_file() and read(sel)["status"] == "PILOT_SELECTED" and all(gate_passed(b) for b in core.BLOCKS)
  return [*SIM_ARMS, *(GAN_ARMS if gan_ok else ())]


def analyse() -> None:
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  arms = available_arms()
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as dd:
    data = {k: dd[k] for k in ("experiments", "blocks", "draws")}
  error_files, by = {}, {}
  for q in ("FCNN", "CAEQ"):
    for arm in (*CORE_LETTER, *arms):
      folders = fit_folders(q, arm)
      error_files.update({str(f / core.OFFICIAL): sha(f / core.OFFICIAL) for row in folders for f in row})
      by[f"{q}_{arm}"] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])
  for b in core.BLOCKS:
    for r in core.REPEATS:
      for kind, sub in (("FCNN", "fcnn"), ("CAEQ", "caeq")):
        ref = read((core.CORE / "fcnn" / b if kind == "FCNN" else core.CORE / b / "caeq") / f"Q{r}_initial_weights.json")["sha256"]
        for rt in {root_of(a) for a in arms}:
          mine = (rt / "fcnn" / b if kind == "FCNN" else rt / b / "caeq") / f"Q{r}_initial_weights.json"
          require(read(mine)["sha256"] == ref, f"{kind} {b} Q{r}: initial weights differ from core")
  families = {f"{q}_{name}": [(f"{q}_{a}", f"{q}_{c}") for a, c in pairs if a in (*arms, *CORE_LETTER)
                              and c in (*arms, *CORE_LETTER)] for q in ("FCNN", "CAEQ") for name, pairs in FAMILIES.items()}
  families = {k: v for k, v in families.items() if v}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = OVL / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_OVERLAY_ANALYSIS",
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
  write(out / "wilcoxon_holm.json", {"method": "exact two-sided Wilcoxon on the ten experiment means; Holm within "
                                               "family and endpoint", "tests": tests})
  write(out / "analysis_complete.json", {"status": "CLEAN_CORE_OVERLAY_ANALYSIS_COMPLETE", "arms": arms})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def slopes() -> None:
  arms = available_arms()
  args = [sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(OVL / "gaba_slopes"), "--s2r", str(mmn.S2R_LCMODEL)]
  for q in ("FCNN", "CAEQ"):
    for arm in arms:
      args += ["--arm", f"{q}_{arm}:{q}_overlay:{arm_glob(q, arm)}"]
    for name, pairs in FAMILIES.items():
      for a, c in pairs:
        if a in (*arms, *CORE_LETTER) and c in (*arms, *CORE_LETTER):
          args += ["--contrast", f"{q}_overlay_{name}:{q}_{a}:{q}_{c}"]
  subprocess.run(args, check=True)


def invivo() -> None:
  """Descriptive GABA/Cr and GABA/Glu of each block's TE 68 ms validation donors with the new and core models."""
  from models.cyclegan import matched_inputs as mi
  arms = available_arms()
  mask = mi.protected_mask(F)
  subjects = {}
  with (mmn.LCMODEL_INPUTS / "biggaba_subject_results.csv").open(newline="") as f:
    for r in csv.DictReader(f):
      subjects[(r["site"], r["subject"])] = r
  rows = []
  for bi, bid in enumerate(core.BLOCKS):
    gan = core.CORE / bid / "gan"
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    with np.load(gan / "paired_donors.npz") as z:
      raw_off, raw_on, dvi = z["raw_off"], z["raw_on"], np.asarray(z["validation_indices"])
    with (gan / "paired_donor_manifest.csv").open(newline="") as f:
      manifest = list(csv.DictReader(f))
    take = [i for i in dvi if Path(manifest[i]["OFF_path"]).parent.name.endswith("_GABA_68")]
    require(all(manifest[i]["role"] == "DONOR_VALIDATION" for i in take), f"{bid}: non-validation donor")
    pairs = np.stack([raw_off[take], raw_on[take]], axis=1).astype(np.float32)
    with np.load(core.CORE / bid / "draws_and_scales.npz") as dd:
      ratio = dd["pair0_ratio"]
    factor = np.random.default_rng(core.derived_seed(record["challenge_seed"], "invivo")).choice(ratio, size=len(take))
    divisor = np.hypot(pairs[:, 0, 0, mask], pairs[:, 0, 1, mask]).max(axis=1).astype(np.float64) * factor
    full = mi._mrsnet_order((pairs.astype(np.float64) / divisor[:, None, None, None]).astype(np.float32))
    preds = {}
    for q in ("FCNN", "CAEQ"):
      for arm in (*CORE_LETTER, *arms):
        seeds = []
        for folder in fit_folders(q, arm)[bi]:
          if q == "FCNN":
            from mrsnet.fcnn import FoundationalCNN
            seeds.append(FoundationalCNN.load(str(folder)).predict(full))
          else:
            from mrsnet.ae_quantifier import AutoencoderQuantifier
            seeds.append(AutoencoderQuantifier.load(str(folder)).predict(full, verbose=0))
        preds[f"{q}_{arm}"] = np.mean(seeds, axis=0)
    for k, i in enumerate(take):
      name = Path(manifest[i]["OFF_path"]).parent.name
      site, subject = name.split("_")[0] + "_MP", name.split("_")[2]
      lc = subjects.get((site, subject), {})
      row = {"block": bid, "acquisition": name, "vendor": name[0], "LCModel_gaba_cr": lc.get("gaba_cr", ""),
             "LCModel_glu_cr": lc.get("glu_cr", ""), "LCModel_QC": lc.get("qc_pass", "")}
      for model, p in preds.items():
        cr, gaba, _gln, glu, _naa = p[k]
        row[f"{model}_GABA_over_Cr"] = float(gaba / cr) if cr > 0 else float("nan")
        row[f"{model}_GABA_over_Glu"] = float(gaba / glu) if glu > 0 else float("nan")
      rows.append(row)
  out = OVL / "invivo"
  out.mkdir(parents=True, exist_ok=True)
  with (out / "invivo_predictions.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  summary = {}
  for model in [k[: -len("_GABA_over_Cr")] for k in rows[0] if k.endswith("_GABA_over_Cr")]:
    for v in "GPS":
      sel = [r for r in rows if r["vendor"] == v]
      ok = [r for r in sel if r["LCModel_QC"] == "1" and r["LCModel_gaba_cr"] not in ("", "nan")]
      net = np.array([r[f"{model}_GABA_over_Cr"] for r in sel], dtype=float)
      glu = np.array([r[f"{model}_GABA_over_Glu"] for r in sel], dtype=float)
      pn = np.array([r[f"{model}_GABA_over_Cr"] for r in ok], dtype=float)
      pl = np.array([float(r["LCModel_gaba_cr"]) for r in ok])
      summary[f"{model}/{v}"] = {"acquisitions": len(sel), "network_GABA_over_Cr_median": float(np.nanmedian(net)),
                                 "network_GABA_over_Glu_median": float(np.nanmedian(glu)),
                                 "LCModel_QC_pairs": len(ok),
                                 "pearson_with_LCModel_GABA_Cr": float(np.corrcoef(pn, pl)[0, 1]) if len(ok) > 2 else None}
  write(out / "summary.json", {"status": "CLEAN_CORE_OVERLAY_INVIVO_DESCRIPTIVE", "no_ground_truth": True,
                               "donors": "TE 68 ms DONOR_VALIDATION of each block only", "per_model_vendor": summary,
                               "references": {"biochemical_GABA_over_Glu": "0.07-0.14 (Perry 1971; Lefauconnier 1976)",
                                              "LCModel_GABAplus_over_Glu_median_GPS": [0.450, 0.346, 0.278]},
                               "source_sha256": code_hashes()})


def steps():
  """Scheduler steps; pilot, selection, generator and bank steps use the CUDA torch interpreter."""
  me = A + "run_clean_core_overlay"
  torch_python = os.environ.get("MRSNET_TORCH_PYTHON") or sys.executable

  def tpy(*args):
    return [torch_python, "-m", me, *map(str, args)]

  s = [whole("overlay-freeze", (), None, ((f"{BASE}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_overlay freeze")]
  pilots = []
  for w in PILOT_GRID:
    tag = f"w{w:g}".replace(".", "p")
    s.append(whole(f"overlay-pilot:{tag}", ("overlay-freeze",), tpy("pilot", "--weight", w),
                   ((f"{BASE}/pilot/{tag}/gan/gan_off_completion.json", None),)))
    pilots.append(f"overlay-pilot:{tag}")
  s.append(whole("overlay-pilot-select", tuple(pilots), tpy("pilot-select"), ((f"{BASE}/pilot_selection.json", None),)))
  cells = []
  selected = accepted(f"{BASE}/pilot_selection.json") and \
      read(ROOT / BASE / "pilot_selection.json").get("status") == "PILOT_SELECTED"
  all_passed = all(gate_passed(b) for b in core.BLOCKS)
  for b in core.BLOCKS:
    s.append(whole(f"overlay-gan:{b}", ("overlay-pilot-select",), tpy("gan", "--block", b) if selected else None,
                   ((f"{BASE}/G/{b}/gan/gan_off_completion.json", None),), note="OFF G50 full band"))
    s.append(whole(f"overlay-banks:{b}", (f"overlay-gan:{b}",), tpy("banks", "--block", b) if selected else None,
                   ((f"{BASE}/G/{b}/gate.json", None),)))
    passed = gate_passed(b)
    for q in core.REPEATS:
      for arm in ARMS:
        need = ("overlay-freeze",) if arm in SIM_ARMS else (f"overlay-banks:{b}",)
        for quantifier in ("fcnn", "caeq"):
          name = f"overlay-{quantifier}:{b}/{arm}/Q{q}"
          root = "S" if arm in SIM_ARMS else "G"
          done = (f"{BASE}/{root}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json" if quantifier == "fcnn"
                  else f"{BASE}/{root}/{b}/caeq/CAEQ/Q{q}/{ARMS[arm]}/evaluation_completion.json")
          runnable = arm in SIM_ARMS or passed
          s.append(whole(name, need, py(me, quantifier, "--block", b, "--arm", arm, "--repeat", q) if runnable else None,
                         ((done, None),)))
          if arm in SIM_ARMS or (selected and all_passed):
            cells.append(name)
  after = tuple(cells) + ("overlay-pilot-select",) + (tuple(f"overlay-banks:{b}" for b in core.BLOCKS) if selected else ())
  s.append(whole("overlay-analyse", after, py(me, "analyse"), ((f"{BASE}/analysis/analysis_complete.json", None),), gpu=False))
  s.append(whole("overlay-slopes", after, py(me, "slopes"), ((f"{BASE}/gaba_slopes/receipt.json", None),), gpu=False))
  s.append(whole("overlay-invivo", after, py(me, "invivo"), ((f"{BASE}/invivo/summary.json", None),)))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "pilot", "pilot-select", "gan", "banks", "fcnn", "caeq", "analyse",
                                        "slopes", "invivo"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm", choices=tuple(ARMS))
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  parser.add_argument("--weight", type=float)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(OVL.resolve())
  elif args.stage == "pilot":
    train(pilot_dir(args.weight))
  elif args.stage == "pilot-select":
    pilot_select()
  elif args.stage == "gan":
    train(OVL / "G" / args.block / "gan")
  elif args.stage == "banks":
    banks(args.block)
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  elif args.stage == "analyse":
    analyse()
  elif args.stage == "slopes":
    slopes()
  else:
    invivo()
