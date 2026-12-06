#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Three retrained OFF CycleGAN generators on the clean core design: seed, outside keep, projection.

The core GAN_e arm (run_clean_core.py) shifts the labels' metabolite content outside the W10
reference windows (label-preservation diagnostic). Three generator variants, each retrained per
block with the released recipe and settings of the core (paired donors, 50 epochs, batch 8,
paired_on train_gan), then turned into a GAN_e bank exactly as the core does (HP33 donor texture
inside the windows, generator output outside, ON the simulated ON, matched divisor):

* GAN_seed: the released recipe with a new generator seed per block,
  derived_seed(generator_seed, "generator-replicate"); measures generator variance.
* GAN_keepout: the core seed plus the outside-window low-pass keep loss (gan_preservation_losses).
* GAN_proj: the core seed plus the metabolite-span projection penalty (gan_preservation_losses),
  projector from the diagnostic's basis_<block>.npy.

Weights of GAN_keepout and GAN_proj come from a pilot fixed before any benchmark result exists:
block01, PILOT_EPOCHS epochs, core seed, weights PILOT_GRID. For each pilot generator the block01
GAN_e-style bank rows of the diagnostic's analysis rows (2000 well-fitted simulation rows; no
phantom data) are projected as in diagnose_label_preservation (JOINT view, full band, row's own
components plus cubic baseline). Rule (PILOT_RULE, recorded in launch.json at freeze): the smallest
weight with |median| < 0.01 for both NAA and GABA; if none, the weight with the smallest
max(|median NAA|, |median GABA|), recorded as not meeting the target.

Quantifiers: FCNN (run_roi_second_quantifier.run_cell) and CAEQ (run_matched_five_arm.caeq) on
each new bank, five seeds x three blocks, the core's original labels, splits, seeds, initial
weights (copied from the core and asserted) and phantom inputs. FCNN arm names are the variant
names; CAEQ letter G in each variant's own root.

Analysis: the core ten-experiment x three-block bootstrap and exact Wilcoxon on the ten
experiment means with Holm per family and endpoint. Primary family per quantifier: the three
variants minus the core GAN_e (does the retrain change the GAN_e result); secondary family per
quantifier: the three variants minus the core Simulation. GABA MAE leads; the GABA slope comes
from analyse_clean_gaba_slopes.py with --arm for the three variants. Each new bank also gets the
label-preservation measure on the diagnostic's analysis rows of all three blocks.

  freeze | pilot --kind K --weight W | pilot-select | gan --variant V --block B |
  banks --variant V --block B | fcnn --variant V --block B --repeat Q |
  caeq --variant V --block B --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import clean_recorded
from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
VAR = ROOT / "outputs/cycle_gan_run/clean_core_ganvariants_20261201_v1"
BASE = "outputs/cycle_gan_run/clean_core_ganvariants_20261201_v1"
DIAGNOSTIC = core.CORE / "label_preservation"
VARIANTS = {"GAN_seed": "none", "GAN_keepout": "keepout", "GAN_proj": "proj"}
PILOT_KINDS = ("keepout", "proj")
PILOT_GRID = (0.1, 1.0, 10.0, 100.0)
PILOT_BLOCK = "block01"
PILOT_EPOCHS = 10
TARGET = 0.01
PILOT_RULE = (f"block01, {PILOT_EPOCHS} epochs, core seed, weights {list(PILOT_GRID)}; per weight the GAN_e-style "
              "bank rows of the diagnostic's block01 analysis rows (2000 simulation rows, no phantom data) are "
              "projected as in diagnose_label_preservation (JOINT, full band); choose the smallest weight with "
              f"|median relative change| < {TARGET} for both NAA and GABA; if none, the weight minimising "
              "max(|median NAA|, |median GABA|), recorded as not meeting the target")
CONTRASTS_GAN = tuple((v, "GAN_e") for v in VARIANTS)
CONTRASTS_SIM = tuple((v, "Simulation") for v in VARIANTS)

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "gan_preservation_losses.py", "diagnose_label_preservation.py"))]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def tag(kind: str, weight: float) -> str:
  """Pilot folder name, e.g. proj_w10."""
  return f"{kind}_w{weight:g}".replace(".", "p")


# ---------------------------------------------------------------- label-preservation measure

def _grid(bid: str):
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  receipt = read(DIAGNOSTIC / "receipt.json")
  path = DIAGNOSTIC / f"basis_{bid}.npy"
  require(sha(path) == receipt["input_sha256"][path.name], f"{bid}: diagnostic basis changed")
  basis = np.load(path)
  return basis, [lp.shifted(basis, s) for s in lp.SHIFT_GRID]


def row_fits(bid: str) -> dict:
  """Per-row shift, phase, gain, bank scale and fit residual of every row; the diagnostic's analysis rows."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  banks = core.CORE / bid / "caeq" / "banks"
  targets = np.load(banks / "full_target.npy", mmap_mode="r")
  labels = np.load(banks / "labels_sum.npy").astype(np.float64)
  sim = np.load(banks / "S_input.npy", mmap_mode="r")
  _, grid = _grid(bid)
  n = len(targets)
  out = {"idx": np.zeros(n, dtype=np.int64), "phi": np.zeros(n), "gain": np.zeros(n), "scale": np.zeros(n),
         "resid": np.zeros(n)}
  for a in range(0, n, lp.CHUNK):
    sl = slice(a, min(a + lp.CHUNK, n))
    z = lp.complexify(targets[sl])
    i, p, g = lp.fit_rows(z, labels[sl], grid)
    out["idx"][sl], out["phi"][sl], out["gain"][sl] = i, p, g
    model = np.stack([np.einsum("k,kcf->cf", labels[r], grid[i[r - a]]) for r in range(sl.start, sl.stop)])
    model *= (g * np.exp(1j * p))[:, None, None]
    out["resid"][sl] = np.sqrt((np.abs(z - model) ** 2).sum((1, 2)) / (np.abs(z) ** 2).sum((1, 2)))
    s = lp.complexify(sim[sl])
    out["scale"][sl] = np.einsum("rcf,rcf->r", z.conj(), s).real / np.einsum("rcf,rcf->r", z.conj(), z).real
  good = np.flatnonzero(out["resid"] <= lp.MAX_FIT_RESIDUAL)
  out["analysis_rows"] = np.sort(np.random.default_rng(20261201).choice(good, size=min(lp.ANALYSIS_ROWS, len(good)),
                                                                        replace=False))
  return out


def measure(bid: str, bank_rows: np.ndarray, fits: dict) -> np.ndarray:
  """JOINT full-band relative change x [R, 5] of bank rows (analysis rows, order of fits) against S."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  banks = core.CORE / bid / "caeq" / "banks"
  sim = np.load(banks / "S_input.npy", mmap_mode="r")
  labels = np.load(banks / "labels_sum.npy").astype(np.float64)
  _, grid = _grid(bid)
  rows = fits["analysis_rows"]
  require(len(bank_rows) == len(rows), "bank rows do not match the analysis rows")
  comp = {"grid": grid, "labels": labels, "idx": fits["idx"], "phi": fits["phi"], "gain": fits["gain"],
          "scale": fits["scale"]}
  n_bins = sim.shape[-1]
  full = np.ones(n_bins, dtype=bool)
  poly = lp.legendre(full, n_bins)
  x = np.zeros((len(rows), 5))
  for a in range(0, len(rows), lp.CHUNK):
    part = rows[a:a + lp.CHUNK]
    inc = lp.complexify(bank_rows[a:a + lp.CHUNK]) - lp.complexify(sim[part])
    x[a:a + lp.CHUNK], _ = lp.project(lp.view_features(inc, "JOINT"),
                                      lp.view_features(lp.row_columns(comp, part), "JOINT"), full, poly)
  return x


def medians(x: np.ndarray) -> dict:
  from models.cyclegan.matched_inputs import METABOLITES
  return {m: float(np.median(x[:, j])) for j, m in enumerate(METABOLITES)}


def load_fits(bid: str) -> dict:
  with np.load(VAR / "rowfits" / f"{bid}.npz") as d:
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- freeze

def gan_launch(out: Path, bid: str, seed: int, epochs: int, kind: str, weight: float | None) -> None:
  """Generator launch: the core block's launch with seed, epochs, result folder and the variant loss."""
  src = core.CORE / bid / "gan"
  cfg = read(src / "launch.json")
  require(not (out / "gan_off_completion.json").exists(), f"{out}: generator already trained")
  out.mkdir(parents=True, exist_ok=True)
  shutil.copyfile(src / "membership_labels.npz", out / "membership_labels.npz")
  opts = dict(cfg["GAN_options"]["OFF"])
  opts.update({"seed": int(seed), "n_epochs": int(epochs), "train_result": str(out / "GAN_OFF")})
  record = dict(cfg["block"])
  record["generator_seed"] = int(seed)
  inputs = dict(cfg["input_sha256"])
  inputs[str(out / "membership_labels.npz")] = sha(out / "membership_labels.npz")
  projector = None
  if kind == "proj":
    projector = VAR / "projectors" / f"{bid}.npy"
    inputs[str(projector)] = sha(projector)
  write(out / "launch.json", {"status": "CLEAN_GANVARIANT_GENERATOR_FROZEN", "block": record, "paths": cfg["paths"],
                              "GAN_options": {"OFF": opts}, "core_generator_launch_sha256": sha(src / "launch.json"),
                              "variant_loss": {"kind": kind, "weight": weight,
                                               "projector": str(projector) if projector else None},
                              "source_sha256": code_hashes(), "input_sha256": inputs})


def freeze(root: Path) -> None:
  """Row fits, projectors, the reproduction check, GAN_seed and pilot launches; CPU only."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  from models.cyclegan.GAN_check.analysis import gan_preservation_losses as gl
  require(root == VAR.resolve() and not (root / "launch.json").exists(), "GAN variants already frozen")
  core_launch = read(core.CORE / "launch.json")
  (VAR / "rowfits").mkdir(parents=True, exist_ok=True)  # deterministic; a failed freeze is rerun in place
  (VAR / "projectors").mkdir(exist_ok=True)
  report, xs = {}, []
  for bid in core.BLOCKS:
    t0 = time.time()
    fits = row_fits(bid)
    np.savez(VAR / "rowfits" / f"{bid}.npz", **fits)
    g = np.load(core.CORE / bid / "caeq/banks/G_input.npy", mmap_mode="r")
    xs.append(measure(bid, np.asarray(g[fits["analysis_rows"]]), fits))
    basis, _ = _grid(bid)
    d = lp.SHIFT_GRID[fits["idx"][fits["resid"] <= lp.MAX_FIT_RESIDUAL]]
    shifts = np.arange(np.floor(d.min()), np.ceil(d.max()) + 1.0)
    projector, info = gl.build_projector(basis, shifts)
    np.save(VAR / "projectors" / f"{bid}.npy", projector)
    report[bid] = {"core_GAN_e_JOINT_full_median": medians(xs[-1]), "projector": info,
                   "fitted_shift_range_bins": [float(d.min()), float(d.max())], "seconds": round(time.time() - t0)}
    print(f"[ganvariants-freeze] {bid}: {report[bid]}", flush=True)
  reproduced = medians(np.concatenate(xs))
  for m, value in clean_recorded.gan_e_joint_full().items():
    require(abs(reproduced[m] - value) < 1e-6, f"diagnostic GAN_e {m} median not reproduced: {reproduced[m]} vs {value}")
  self_test = gl.self_test(np.load(VAR / "projectors" / f"{PILOT_BLOCK}.npy"))
  require(self_test["orthogonal_relative_to_shaped"] < 1e-3 and self_test["basis_shaped_increment"] > 0
          and self_test["no_increment"] == 0.0, f"projection loss self-test failed: {self_test}")
  seeds = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    seeds[bid] = core.derived_seed(int(record["generator_seed"]), "generator-replicate")
    require(seeds[bid] != int(record["generator_seed"]), f"{bid}: replicate seed equals the core seed")
    gan_launch(VAR / "GAN_seed" / bid / "gan", bid, seeds[bid], 50, "none", None)
  record = core_launch["blocks"][PILOT_BLOCK]["block"]
  for kind in PILOT_KINDS:
    for weight in PILOT_GRID:
      gan_launch(VAR / "pilot" / tag(kind, weight) / "gan", PILOT_BLOCK, int(record["generator_seed"]),
                 PILOT_EPOCHS, kind, weight)
  write(VAR / "launch.json", {"status": "CLEAN_GANVARIANTS_FROZEN", "core_launch_sha256": sha(core.CORE / "launch.json"),
                              "diagnostic_receipt_sha256": sha(DIAGNOSTIC / "receipt.json"),
                              "diagnostic_GAN_e_reproduced": reproduced, "pilot_rule": PILOT_RULE,
                              "pilot_grid": list(PILOT_GRID), "pilot_epochs": PILOT_EPOCHS, "target": TARGET,
                              "replicate_generator_seeds": seeds, "projection_self_test": self_test,
                              "report": report, "source_sha256": code_hashes()})


# ---------------------------------------------------------------- generators

def _term(cfg: dict):
  from models.cyclegan.GAN_check.analysis import gan_preservation_losses as gl
  loss = cfg["variant_loss"]
  projector = np.load(loss["projector"]) if loss["projector"] else None
  return gl.make_term(loss["kind"], loss["weight"], projector)


def train(out: Path) -> None:
  """Train one generator: paired_on train_gan for 50 epochs, the same set-up for a shorter pilot."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import gan_preservation_losses as gl
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  cfg = paired.binding(out)
  epochs = int(cfg["GAN_options"]["OFF"]["n_epochs"])
  term = _term(cfg)
  if epochs == 50:
    with gl.installed(term):
      paired.train_gan(out, "OFF")
    return
  from types import SimpleNamespace
  from unittest.mock import patch

  from mrsnet.gan_torch.cyclegan_1d import CycleGANTorch
  from models.cyclegan.cyclegan_train_torch import train_with_args
  torch.set_num_threads(2)
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  torch.backends.cudnn.benchmark = False
  require(torch.cuda.is_available(), "Torch GPU required")
  noisy = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  with np.load(out / "membership_labels.npz") as membership:
    ti, vi = membership["train"], membership["validation"]
  with np.load(cfg["paths"]["paired_donors"]) as donors:
    dti, dvi = donors["train_indices"], donors["validation_indices"]
    ledger = {"manifest": cfg["paths"]["source_manifest"], "manifest_sha256": sha(cfg["paths"]["source_manifest"]),
              "paired_donor_manifest": cfg["paths"]["paired_donor_manifest"],
              "paired_donor_manifest_sha256": sha(cfg["paths"]["paired_donor_manifest"]),
              "block": cfg["block"]["id"], "lane": "OFF"}
    data = mi.prepare_gan_off(noisy, ti, vi, donors["scaled_off"][dti], donors["scaled_off"][dvi], ledger)
  original = CycleGANTorch.train_step
  steps = [0]

  def audited(model, *args, **kwargs):
    losses = original(model, *args, **kwargs)
    if not all(np.isfinite(float(v)) for v in losses.values()):
      raise RuntimeError("nonfinite pilot GAN minibatch loss")
    steps[0] += 1
    if steps[0] == 1 or steps[0] % 200 == 0:
      write(out / "progress.json", {"epoch": int(model.current_epoch), "minibatches_completed": steps[0],
                                    "losses": {k: float(v) for k, v in losses.items()}, "updated_unix": time.time()})
    return losses

  with gl.installed(term), patch.object(CycleGANTorch, "train_step", audited):
    train_with_args(SimpleNamespace(**cfg["GAN_options"]["OFF"]), matched_off=data)
  require(steps[0] == epochs * 1000, f"unexpected pilot minibatch count {steps[0]}")
  checkpoint = out / "GAN_OFF" / "checkpoints" / f"OFF_epoch{epochs:03d}.pt"
  require(checkpoint.is_file(), f"missing {checkpoint}")
  write(out / "gan_off_completion.json", {"status": f"PILOT_OFF_G{epochs}_COMPLETE", "epochs": epochs,
                                          "minibatches": steps[0], "checkpoint": str(checkpoint),
                                          "checkpoint_sha256": sha(checkpoint),
                                          "selection": f"fixed epoch {epochs}; no benchmark-based selection"})


def load_generator(out: Path):
  """The generator of a completed variant or pilot training, at its fixed epoch."""
  import torch

  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _build_g_sim_to_exp, _load_model_config
  cfg = read(out / "launch.json")
  done = read(out / "gan_off_completion.json")
  checkpoint = Path(done["checkpoint"])
  require(sha(checkpoint) == done["checkpoint_sha256"], f"{checkpoint}: changed")
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  require(int(payload["epoch"]) == int(cfg["GAN_options"]["OFF"]["n_epochs"]), f"{checkpoint}: wrong epoch")
  generator = _build_g_sim_to_exp(_load_model_config(out / "GAN_OFF", "OFF")).to("cuda")
  generator.load_state_dict(payload["model_state"]["G_sim_to_exp"])
  generator.eval()
  return generator


def bank_rows(bid: str, generator, rows: np.ndarray) -> np.ndarray:
  """GAN_e bank rows (core construction) for the given rows, in chunks of 64."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass
  cfg = read(core.CORE / bid / "gan" / "launch.json")
  mask = mi.protected_mask(2048)
  noisy = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  with np.load(cfg["paths"]["paired_donors"]) as data:
    donor, assigned = data["scaled_off"], data["assignment"]
  with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
    divisor = d["train_divisor"]
  out = np.empty((len(rows), 2, 2, 2048), dtype=np.float32)
  for a in range(0, len(rows), 64):
    part = rows[a:a + 64]
    z = np.asarray(noisy[part])
    donor_rows = np.ascontiguousarray(donor[assigned[part]])
    network_input, network_scale = mi.finalise_pair(z, mask, False)
    with torch.no_grad():
      texture = _highpass(torch.from_numpy(donor_rows), 33).numpy()
      generated = generator(torch.from_numpy(network_input[:, 0]).to("cuda")).cpu().numpy()
    raw = z.copy()
    raw[:, 0] = np.where(mask[None, None], z[:, 0] + np.float32(0.5) * texture,
                         mi.restore_gan_acquisition(generated.astype(np.float32), network_scale))
    out[a:a + len(part)] = mi._mrsnet_order((raw.astype(np.float64) / divisor[part, None, None, None]).astype(np.float32))
  require(np.isfinite(out).all(), f"{bid}: nonfinite bank rows")
  return out


def pilot_select() -> None:
  """Measure every pilot generator on block01's analysis rows, apply the rule, write the variant launches."""
  fits = load_fits(PILOT_BLOCK)
  rule = read(VAR / "launch.json")["pilot_rule"]
  require(rule == PILOT_RULE, "pilot rule differs from the frozen one")
  results, chosen = {}, {}
  for kind in PILOT_KINDS:
    for weight in PILOT_GRID:
      out = VAR / "pilot" / tag(kind, weight) / "gan"
      rows = bank_rows(PILOT_BLOCK, load_generator(out), fits["analysis_rows"])
      med = medians(measure(PILOT_BLOCK, rows, fits))
      results[tag(kind, weight)] = {"kind": kind, "weight": weight, "JOINT_full_median": med,
                                    "meets_target": abs(med["NAA"]) < TARGET and abs(med["GABA"]) < TARGET}
      print(f"[pilot] {kind} {weight}: NAA {med['NAA']:+.4f} GABA {med['GABA']:+.4f}", flush=True)
    meeting = [w for w in PILOT_GRID if results[tag(kind, w)]["meets_target"]]
    if meeting:
      chosen[kind] = {"weight": min(meeting), "meets_target": True}
    else:
      worst = {w: max(abs(results[tag(kind, w)]["JOINT_full_median"][m]) for m in ("NAA", "GABA")) for w in PILOT_GRID}
      chosen[kind] = {"weight": min(worst, key=worst.get), "meets_target": False}
  core_launch = read(core.CORE / "launch.json")
  for variant, kind in VARIANTS.items():
    if kind == "none":
      continue
    for bid in core.BLOCKS:
      gan_launch(VAR / variant / bid / "gan", bid, int(core_launch["blocks"][bid]["block"]["generator_seed"]), 50, kind,
                 chosen[kind]["weight"])
  write(VAR / "pilot_selection.json", {"status": "PILOT_SELECTED", "rule": PILOT_RULE, "results": results,
                                       "chosen": chosen, "source_sha256": code_hashes()})


# ---------------------------------------------------------------- banks and fits

def banks(variant: str, bid: str) -> None:
  """The variant's GAN_e bank for one block, its CAEQ and FCNN launches and its label measure."""
  import fcntl

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  gan = VAR / variant / bid / "gan"
  paired.binding(gan)
  generator = load_generator(gan)
  root = VAR / variant
  caeq = root / bid / "caeq"
  (caeq / "banks").mkdir(parents=True, exist_ok=True)
  core_caeq = core.CORE / bid / "caeq"
  accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
  for name in ("S_input.npy", "G_input.npy", "full_target.npy", "labels_sum.npy"):
    require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
  sim = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
  core_g = np.load(core_caeq / "banks/G_input.npy", mmap_mode="r")
  mask = mi.protected_mask(2048)
  bank = np.lib.format.open_memmap(caeq / "banks" / "G_input.tmp.npy", mode="w+", dtype="float32", shape=sim.shape)
  for a in range(0, len(sim), 1024):
    rows = np.arange(a, min(a + 1024, len(sim)))
    bank[rows] = bank_rows(bid, generator, rows)
    np.testing.assert_array_equal(bank[rows, 1], sim[rows, 1])
    np.testing.assert_array_equal(np.where(mask, bank[rows], 0), np.where(mask, core_g[rows], 0))
  bank.flush()
  del bank
  (caeq / "banks" / "G_input.tmp.npy").rename(caeq / "banks" / "G_input.npy")
  for name in ("full_target.npy", "labels_sum.npy"):
    if not (caeq / "banks" / name).exists():
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
  for name in ("membership_labels.npz", "benchmark_native.npz"):
    shutil.copyfile(core_caeq / name, caeq / name)
  phantom = root / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  fits = load_fits(bid)
  g = np.load(caeq / "banks" / "G_input.npy", mmap_mode="r")
  x = measure(bid, np.asarray(g[fits["analysis_rows"]]), fits)
  np.savez(root / bid / "label_measure.npz", x=x, rows=fits["analysis_rows"])
  record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
  artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
  inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
  inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
  inputs[str(phantom)] = sha(phantom)
  write(caeq / "launch.json", {"status": "CLEAN_GANVARIANT_CAEQ_FROZEN", "block": record, "arms": {"G": variant},
                               "source_sha256": code_hashes(), "input_sha256": inputs})
  (root / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
  lock = (root / "fcnn" / "launch.lock").open("a")
  fcntl.flock(lock, fcntl.LOCK_EX)
  launch_path = root / "fcnn" / "launch.json"
  launch = read(launch_path) if launch_path.is_file() else {
      "status": "CLEAN_GANVARIANT_FCNN", "acquisitions": ["edit_off", "edit_on"], "datatypes": ["imaginary", "real"],
      "source_sha256": code_hashes(), "cells": {}}
  paths = {"spectrum": caeq / "banks" / "G_input.npy", "labels": caeq / "banks" / "labels_sum.npy",
           "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
  launch["cells"][f"{bid}/{variant}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                         "sha256": {k: sha(v) for k, v in paths.items()},
                                         "seeds": {"initialisation": record["quantifier_initialisation_seeds"],
                                                   "shuffle": record["quantifier_shuffle_seeds"]}}
  write(launch_path, launch)
  fcntl.flock(lock, fcntl.LOCK_UN)
  lock.close()
  # the acceptance file is the step's receipt, so it is written last
  write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_GANVARIANT_BANKS_ACCEPTED", "artifact_sha256": artifacts,
                                                "masked_equals_core_GAN_e": True, "ON_equals_core_Simulation": True,
                                                "label_measure_JOINT_full_median": medians(x)})
  print(f"[ganvariants-banks] {variant}/{bid}: label change {medians(x)}", flush=True)


def fcnn_cell(variant: str, bid: str, repeat: int) -> None:
  """One FCNN fit; initial weights copied from the core block and asserted by the trainer."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  root = VAR / variant / "fcnn"
  own = root / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = root / bid / variant / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(root, bid, variant, repeat, attempt)


def caeq_cell(variant: str, bid: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on the variant's root)."""
  root = VAR / variant
  own = root / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(root, bid, "G", repeat)


# ---------------------------------------------------------------- analysis

def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of the variants against the core GAN_e and Simulation; label measures."""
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
  weights = {}
  for variant in VARIANTS:
    root = VAR / variant
    by["FCNN_" + variant] = fcnn_errors(root, variant)
    by["CAEQ_" + variant] = caeq_errors(root, "G")
    for b in core.BLOCKS:
      for q in core.REPEATS:
        for kind, here, there in (("FCNN", root / "fcnn" / b, core.CORE / "fcnn" / b),
                                  ("CAEQ", root / b / "caeq", core.CORE / b / "caeq")):
          mine, theirs = here / f"Q{q}_initial_weights.json", there / f"Q{q}_initial_weights.json"
          require(read(mine)["sha256"] == read(theirs)["sha256"], f"{variant} {kind} {b} Q{q}: initial weights differ")
          weights[f"{variant}/{kind}/{b}/Q{q}"] = read(mine)["sha256"]
  families = {}
  for q in ("FCNN", "CAEQ"):
    families[f"{q}_variants_minus_GAN_e"] = [(f"{q}_{a}", f"{q}_{c}") for a, c in CONTRASTS_GAN]
    families[f"{q}_variants_minus_Simulation"] = [(f"{q}_{a}", f"{q}_{c}") for a, c in CONTRASTS_SIM]
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  label = {v: medians(np.concatenate([np.load(VAR / v / b / "label_measure.npz")["x"] for b in core.BLOCKS]))
           for v in VARIANTS}
  label["GAN_e (core, diagnostic)"] = read(VAR / "launch.json")["diagnostic_GAN_e_reproduced"]
  out = VAR / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_GANVARIANTS_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "initial_weights_equal_to_core": weights,
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "label_preservation_JOINT_full_median": label,
                         "pilot_selection_sha256": sha(VAR / "pilot_selection.json"),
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
  write(out / "label_preservation.json", {"JOINT_full_median_relative_change": label})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")
  print(f"label preservation: {label}")


# ---------------------------------------------------------------- scheduler

def steps():
  """Scheduler steps; generator, pilot and bank steps use the CUDA torch interpreter (MRSNET_TORCH_PYTHON)."""
  me = A + "run_clean_core_ganvariants"
  torch_python = os.environ.get("MRSNET_TORCH_PYTHON") or sys.executable

  def tpy(*args):
    return [torch_python, "-m", me, *map(str, args)]

  s = [whole("ganvariants-freeze", (), None, ((f"{BASE}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_ganvariants freeze")]
  pilots = []
  for kind in PILOT_KINDS:
    for weight in PILOT_GRID:
      name = f"ganvariants-pilot:{tag(kind, weight)}"
      s.append(whole(name, ("ganvariants-freeze",), tpy("pilot", "--kind", kind, "--weight", weight),
                     ((f"{BASE}/pilot/{tag(kind, weight)}/gan/gan_off_completion.json", None),)))
      pilots.append(name)
  s.append(whole("ganvariants-pilot-select", tuple(pilots), tpy("pilot-select"),
                 ((f"{BASE}/pilot_selection.json", None),)))
  cells = []
  for variant, kind in VARIANTS.items():
    for b in core.BLOCKS:
      need = ("ganvariants-freeze",) if kind == "none" else ("ganvariants-pilot-select",)
      s.append(whole(f"ganvariants-gan:{variant}/{b}", need, tpy("gan", "--variant", variant, "--block", b),
                     ((f"{BASE}/{variant}/{b}/gan/gan_off_completion.json", None),), note="OFF G50"))
      s.append(whole(f"ganvariants-banks:{variant}/{b}", (f"ganvariants-gan:{variant}/{b}",),
                     tpy("banks", "--variant", variant, "--block", b),
                     ((f"{BASE}/{variant}/{b}/caeq/suite_export_acceptance.json", None),)))
      for q in core.REPEATS:
        for quantifier in ("fcnn", "caeq"):
          name = f"ganvariants-{quantifier}:{variant}/{b}/Q{q}"
          done = (f"{BASE}/{variant}/fcnn/{b}/{variant}/Q{q}/evaluation_completion.json" if quantifier == "fcnn"
                  else f"{BASE}/{variant}/{b}/caeq/CAEQ/Q{q}/G/evaluation_completion.json")
          s.append(whole(name, (f"ganvariants-banks:{variant}/{b}",),
                         py(me, quantifier, "--variant", variant, "--block", b, "--repeat", q), ((done, None),)))
          cells.append(name)
  s.append(whole("ganvariants-analyse", tuple(cells), py(me, "analyse"), ((f"{BASE}/analysis/receipt.json", None),),
                 gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "pilot", "pilot-select", "gan", "banks", "fcnn", "caeq", "analyse"))
  parser.add_argument("--variant", choices=tuple(VARIANTS))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  parser.add_argument("--kind", choices=PILOT_KINDS)
  parser.add_argument("--weight", type=float)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(VAR.resolve())
  elif args.stage == "pilot":
    train(VAR / "pilot" / tag(args.kind, args.weight) / "gan")
  elif args.stage == "pilot-select":
    pilot_select()
  elif args.stage == "gan":
    train(VAR / args.variant / args.block / "gan")
  elif args.stage == "banks":
    banks(args.variant, args.block)
  elif args.stage == "fcnn":
    fcnn_cell(args.variant, args.block, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.variant, args.block, args.repeat)
  else:
    analyse()
