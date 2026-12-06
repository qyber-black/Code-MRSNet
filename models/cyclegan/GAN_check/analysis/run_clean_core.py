#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Table 1 of the MIDL paper on clean data: CycleGAN, Paste and simulation at the matched divisor.

From the inputs written by prepare_clean_matched_protocol.py (public simulations,
our MEGA-PRESS donors, block seeds) this runner goes straight to the Table 1
comparison, with the released construction but none of the released upstream
replay chain (no five-arm/full-band, guided-H, DIFF, RSH or F/D arms):

* per block (3): paired MEGA-PRESS donors of the block's donor TRAIN groups and
  the per-row donor assignment (paired-on freeze rule); the OFF CycleGAN
  generator, 50 epochs with the released model configuration, trained by
  run_matched_paired_on_suite.train_gan; the empirical divisor d = ROI OFF peak x
  factor, the factor a seeded permutation of the block's pair0 full/ROI peak ratios
  (donor-free rule, same seed derivation), and the phantom divisor likewise;
* banks at the matched divisor (run_fcnn_followup.banks): Simulation = z/d,
  Paste_e and GAN_e with the HP33 donor texture inside the windows and the Paste
  fill or the generator output outside; window-masked Simulation_ROI and Paste_ROI
  (masked Paste equals masked CycleGAN, checked, fitted once as in run d);
* fits: FCNN (run_roi_second_quantifier.run_cell) and CAEQ
  (run_matched_five_arm.caeq) on Simulation, Paste_e and GAN_e, CAEQ on the two
  window arms, five seeds x three blocks; the released five-seed lists; one CAEQ
  block folder per block, so every CAEQ arm of a block starts from the same
  initial weights (asserted by the trainer), and likewise for FCNN;
* simulated-DIFF arms Paste_e_simDIFF and GAN_e_simDIFF (CAEQ letters Q, K): OFF is
  the OFF-only arm's OFF byte for byte, ON is that OFF plus the same row's simulated
  DIFF (noisy ON - OFF before scaling, never regenerated), both divided by the row's
  matched divisor; checked per row when the banks are built; fitted after the
  OFF-only arms with the same seeds, splits, labels and phantom inputs;
* analysis: the ten-experiment x three-block paired bootstrap of Table 1 with the
  released data-independent index draws (run_caeq_matched_regional_controls.bootstrap),
  and exact two-sided Wilcoxon tests on the ten experiment means with Holm
  correction within each quantifier family and endpoint.

CAEQ arm folders use single letters: S Simulation, P Paste_e, G GAN_e, Q/K the simDIFF arms, and B/E for
Simulation_ROI/Paste_ROI, because the CAEQ trainer gives arms B and E the
window-masked target.

  freeze | gan --block B | banks --block B | fcnn --block B --arm A --repeat Q |
  caeq --block B --arm A --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
PREP = ROOT / "outputs/analysis/matched_protocol_20261006"
SETTINGS = ROOT / "experiments/2026-10-matched-protocol/settings_draft.json"
FIVE = ROOT / "outputs/cycle_gan_run/matched_five_arm_20261006"
CORE = ROOT / "outputs/cycle_gan_run/clean_core_20261130_v1"
INPUTS = ROOT / "outputs/analysis/released_index_draws"
BLOCKS = ("block01", "block02", "block03")
REPEATS = (1, 2, 3, 4, 5)
FCNN_ARMS = {"Simulation": "S", "Paste_e": "P", "GAN_e": "G"}
CAEQ_ARMS = {"S": "Simulation", "P": "Paste_e", "G": "GAN_e", "B": "Simulation_ROI", "E": "Paste_ROI"}
# Simulated-DIFF ON (user decision 2026-11-30): ON = augmented OFF + the row's simulated DIFF (noisy ON - OFF,
# native units, never regenerated), divided by the same matched divisor. Scheduled after the arms above.
SIMDIFF_FCNN = {"Paste_e_simDIFF": "Q", "GAN_e_simDIFF": "K"}
SIMDIFF_CAEQ = {"Q": "Paste_e_simDIFF", "K": "GAN_e_simDIFF"}
SIMDIFF_CONTRASTS = (("Paste_e_simDIFF", "Paste_e"), ("GAN_e_simDIFF", "GAN_e"),
                     ("Paste_e_simDIFF", "Simulation"), ("GAN_e_simDIFF", "Simulation"))
CONTRASTS = (("Paste_e", "Simulation"), ("GAN_e", "Simulation"), ("GAN_e", "Paste_e"))
ROI_CONTRASTS = (("Paste_ROI", "Simulation_ROI"), ("Simulation_ROI", "Simulation"), ("Paste_ROI", "Paste_e"))
OFFICIAL = "benchmark_all_max_concentration_errors.json"


def read(path) -> dict:
  """Load a JSON file."""
  return json.loads(Path(path).read_text())


def write(path, payload) -> None:
  """Write JSON (overwrites)."""
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")


def sha(path) -> str:
  """SHA-256 hex digest of a file."""
  digest = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def require(condition, message) -> None:
  """Stop unless the condition holds."""
  if not condition:
    raise RuntimeError(message)


def derived_seed(seed: int, role: str) -> int:
  """Seed derivation of build_donor_free_roi_controls (same payload)."""
  payload = f"donor-free-roi-controls-v1:{int(seed)}:{role}".encode()
  return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def code_hashes() -> dict:
  """Hashes of the code every stage depends on."""
  files = ["models/cyclegan/GAN_check/analysis/run_clean_core.py", "models/cyclegan/matched_inputs.py",
           "models/cyclegan/cyclegan_train_torch.py", "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
           "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
           "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
           "models/cyclegan/GAN_check/analysis/run_roi_second_quantifier.py", "mrsnet/ae_quantifier.py",
           "mrsnet/fcnn.py", "mrsnet/analyse.py", "mrsnet/train.py", "mrsnet/gan_torch/cyclegan_1d.py",
           "mrsnet/generative_data.py", "models/cyclegan/donor_convention.py"]
  return {str(ROOT / f): sha(ROOT / f) for f in files}


def gan_options(settings: dict, block: dict, out: Path) -> dict:
  """GAN options of the released recipe (five-arm freeze overrides, paired-on OFF lane)."""
  import sys
  sys.path.insert(0, str(ROOT))
  from GAN_options import GANOptions
  history = read(ROOT / "outputs/analysis/matched_protocol_20261002/training_config_receipt.json")
  opt = GANOptions().parse([])
  for key, value in history["gan_receipts"]["training"]["contents"]["options"].items():
    if hasattr(opt, key):
      setattr(opt, key, value)
  overrides = {"mode": "off", "sim_data": "noise", "target_train_len": 10000, "n_epochs": 50, "batch_size": 8,
               "seed": int(block["generator_seed"]), "ckpt_dir": "", "plot_history_after_train": False,
               "resume": False, "save_epoch_freq": 10, "phantom_benchmark_path": "", "biggaba_root": "",
               "val_every": 1}
  for key, value in overrides.items():
    setattr(opt, key, value)
  opt.sim_path = str(ROOT / settings["simulation"]["directory"])
  opt.train_result = str(out / "GAN_OFF")
  require(opt.cyc_g_sim_to_exp_arch == "resnet" and opt.cyc_d_spectral_norm and opt.cyc_d_no_norm
          and not opt.cyc_g_sim_to_exp_noise_cond, "GAN architecture differs from the released recipe")
  return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(opt).items()}


def freeze(root: Path, seeds_file: Path) -> None:
  """Donors, divisors, Simulation banks, targets, phantom inputs and generator launches; CPU only."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  require(root.is_relative_to((ROOT / "outputs").resolve()) and not root.exists(), "choose a new root under outputs/")
  settings = read(SETTINGS)
  seeds = read(seeds_file)["seeds"]
  mask = mi.protected_mask(2048)
  noisy_path = PREP / "execution_preparation_v1/noisy_native.npy"
  noisy = np.load(noisy_path, mmap_mode="r")
  require(noisy.shape == (10000, 2, 2, 2048), "noisy population")
  root.mkdir(parents=True)
  for path in (INPUTS / "experiment_index_draws.npz", seeds_file):
    require(path.is_file(), f"missing {path}")
  records = {}
  for block in settings["execution_proposal"]["replication"]["blocks"]:
    bid = block["id"]
    record = dict(block)
    record["quantifier_initialisation_seeds"] = list(seeds[bid]["initialisation"])
    record["quantifier_shuffle_seeds"] = list(seeds[bid]["shuffle"])
    require(record["quantifier_initialisation_seeds"][:2] == block["quantifier_initialisation_seeds"]
            and record["quantifier_shuffle_seeds"][:2] == block["quantifier_shuffle_seeds"], f"{bid}: seed lists")
    five = FIVE / bid
    clean = np.load(five / "clean_native.npy", mmap_mode="r")
    with np.load(five / "membership_labels.npz") as m:
      train, validation, labels_raw = m["train"], m["validation"], m["labels_raw"]
    with np.load(five / "benchmark_native.npz") as b:
      phantom_pairs = b["pairs"]
    mi._partition(train, validation, 10000)
    split = PREP / "execution_preparation_v1" / bid / "simulation_split_candidate.csv"
    roles = [r["role"] for r in csv.DictReader(split.open(newline=""))]
    require(np.array_equal(train, np.flatnonzero(np.array(roles) == "TRAIN")), f"{bid}: split differs from prep")
    out = root / bid
    gan = out / "gan"
    gan.mkdir(parents=True)
    # Paired donors: the paired-on freeze rule.
    donor_split = PREP / "primary_source_preparation_v2" / bid / "donor_split.csv"
    donor_rows = list(csv.DictReader(donor_split.open(newline="")))
    donor, inventory = paired._paired_donor_pool(donor_rows)
    dti = np.array([i for i, r in enumerate(inventory) if r["role"] == "DONOR_TRAIN"], dtype=np.int64)
    dvi = np.array([i for i, r in enumerate(inventory) if r["role"] == "DONOR_VALIDATION"], dtype=np.int64)
    groups_t, groups_v = {inventory[i]["group"] for i in dti}, {inventory[i]["group"] for i in dvi}
    require(dti.size and dvi.size and not groups_t & groups_v, f"{bid}: donor group crosses train/validation")
    for lane in ("scaled_off", "scaled_on"):
      require(not paired._content_overlap(donor[lane][dti], donor[lane][dvi]), f"{bid}: donor content crosses")
    assignment = np.random.default_rng(int(block["donor_assignment_seed"])).choice(dti, size=10000)
    require(np.isin(assignment, dti).all(), f"{bid}: validation donor assigned")
    np.savez(gan / "paired_donors.npz", **donor, train_indices=dti, validation_indices=dvi, assignment=assignment)
    with (gan / "paired_donor_manifest.csv").open("w", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=list(inventory[0]))
      writer.writeheader()
      writer.writerows(inventory)
    np.savez(gan / "membership_labels.npz", train=train, validation=validation, labels_raw=labels_raw)
    with np.load(PREP / "execution_preparation_v1" / bid / "construction.npz") as c:
      mean_off = np.asarray(c["mean_sim_off"], dtype=np.float32)
    # pair0 full/ROI ratios and the empirical divisors (donor-free rule).
    roi_peak = np.empty(10000)
    ratio = np.empty(10000)
    for start in range(0, 10000, 256):
      sl = slice(start, min(start + 256, 10000))
      z = np.asarray(noisy[sl])
      paste_off = z[:, 0] + donor["scaled_off"][assignment[sl]] - mean_off[None]
      pair0 = np.where(mask[None, None], z[:, 0], paste_off)
      magnitude = np.hypot(pair0[:, 0], pair0[:, 1])
      roi_peak[sl] = np.hypot(z[:, 0, 0, mask], z[:, 0, 1, mask]).max(axis=1)
      ratio[sl] = magnitude.max(axis=1).astype(np.float64) / magnitude[:, mask].max(axis=1).astype(np.float64)
    require(np.all(ratio >= 1 - 1e-6), f"{bid}: full peak below ROI peak")
    train_factor = np.random.default_rng(derived_seed(block["split_seed"], "scale-train-permutation")).permutation(ratio)
    phantom_factor = np.random.default_rng(derived_seed(block["challenge_seed"], "scale-phantom-sample")).choice(
        ratio, size=len(phantom_pairs), replace=True)
    divisor = roi_peak * train_factor
    phantom_divisor = (np.hypot(phantom_pairs[:, 0, 0, mask], phantom_pairs[:, 0, 1, mask]).max(axis=1)
                       .astype(np.float64) * phantom_factor)
    np.savez(out / "draws_and_scales.npz", pair0_ratio=ratio, train_factor=train_factor, phantom_factor=phantom_factor,
             train_divisor=divisor, phantom_divisor=phantom_divisor)
    # Simulation bank, targets, labels and phantom inputs.
    caeq = out / "caeq"
    banks = caeq / "banks"
    banks.mkdir(parents=True)
    sim = np.lib.format.open_memmap(banks / "S_input.npy", mode="w+", dtype="float32", shape=noisy.shape)
    sim_roi = np.lib.format.open_memmap(banks / "B_input.npy", mode="w+", dtype="float32", shape=noisy.shape)
    full_t = np.lib.format.open_memmap(banks / "full_target.npy", mode="w+", dtype="float32", shape=noisy.shape)
    roi_t = np.lib.format.open_memmap(banks / "restricted_target.npy", mode="w+", dtype="float32", shape=noisy.shape)
    for start in range(0, 10000, 256):
      sl = slice(start, min(start + 256, 10000))
      z = np.asarray(noisy[sl])
      values = (z.astype(np.float64) / divisor[sl, None, None, None]).astype(np.float32)
      sim[sl] = mi._mrsnet_order(values)
      sim_roi[sl] = mi._mrsnet_order(np.where(mask, values, np.float32(0)))
      target = mi.training_data({"A": z}, np.asarray(clean[sl]), labels_raw[sl], "A")[0][1]
      full_t[sl] = target
      roi_t[sl] = np.where(mask, target, np.float32(0))
    for array in (sim, sim_roi, full_t, roi_t):
      array.flush()
    np.save(banks / "labels_sum.npy", (labels_raw / labels_raw.sum(axis=1, keepdims=True)).astype(np.float32))
    phantom = (phantom_pairs.astype(np.float64) / phantom_divisor[:, None, None, None]).astype(np.float32)
    np.save(out / "phantom_full.npy", mi._mrsnet_order(phantom))
    np.save(out / "phantom_roi.npy", mi._mrsnet_order(np.where(mask, phantom, np.float32(0))))
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      (caeq / name).write_bytes((five / name).read_bytes())
    # Donor sign convention: every donor's NAA dispersion must match the simulation bank and the phantoms.
    from models.cyclegan import donor_convention
    convention = donor_convention.check(donor_convention.native_to_bank(donor["raw_off"]),
                                        np.asarray(sim[:2000, 0]), np.load(out / "phantom_full.npy")[:, 0])
    # Donor zero-order phase (applied in the paired pool) and singlet positions against the simulations.
    convention["phase"] = donor_convention.phase_check(donor["raw_off"], np.asarray(noisy[:2000, 0]),
                                                       phantom_pairs[:, 0], donor["raw_on"])
    convention["phase"]["applied_phase_deg"] = [round(float(v), 4) for v in np.degrees(donor["zero_order_phase_rad"])]
    convention["pass"] = bool(convention["pass"] and convention["phase"]["pass"])
    write(gan / "donor_convention.json", convention)
    require(convention["pass"], f"{bid}: donor sign convention differs from simulations/phantoms: {convention}")
    # Leakage: no phantom pair is a simulation row (content hashes); split disjoint.
    if bid == BLOCKS[0]:
      phantom_hashes = {hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in phantom_pairs}
      for start in range(0, 10000, 512):
        rows = np.asarray(noisy[start:start + 512])
        require(not phantom_hashes & {hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest() for r in rows},
                "a phantom acquisition is in the simulation population")
    require(len(np.intersect1d(train, validation)) == 0, f"{bid}: train/validation overlap")
    inputs = {str(p): sha(p) for p in (noisy_path, donor_split, split, gan / "paired_donors.npz",
                                       gan / "paired_donor_manifest.csv", gan / "membership_labels.npz",
                                       five / "clean_native.npy", five / "benchmark_native.npz")}
    write(gan / "launch.json", {
        "status": "CLEAN_CORE_GENERATOR_FROZEN", "block": record,
        "paths": {"noisy_pair": str(noisy_path), "paired_donors": str(gan / "paired_donors.npz"),
                  "paired_donor_manifest": str(gan / "paired_donor_manifest.csv"), "source_manifest": str(split)},
        "GAN_options": {"OFF": gan_options(settings, block, gan)},
        "source_sha256": code_hashes(), "input_sha256": inputs})
    records[bid] = {"block": record, "donor_TRAIN": int(dti.size), "donor_VALIDATION": int(dvi.size),
                    "donor_TRAIN_groups": len(groups_t), "donor_VALIDATION_groups": len(groups_v),
                    "factor_quantiles": np.quantile(ratio, (0, .5, .95, 1)).tolist(), "inputs": inputs}
    print(f"[core-freeze] {bid}: donors {dti.size}/{dvi.size} in {len(groups_t)}/{len(groups_v)} groups, "
          f"factor median {np.median(ratio):.3f}", flush=True)
  write(root / "launch.json", {"status": "CLEAN_CORE_FROZEN", "blocks": records, "seeds_file": str(seeds_file),
                               "seeds_sha256": sha(seeds_file), "source_sha256": code_hashes()})


def banks(root: Path, bid: str) -> None:
  """Paste_e, GAN_e and Paste_ROI at the matched divisor (run_fcnn_followup.banks), then fit launches."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass
  out = root / bid
  gan = out / "gan"
  cfg = paired.binding(gan)
  mask = mi.protected_mask(2048)
  noisy = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  with np.load(cfg["paths"]["paired_donors"]) as data:
    donor, assigned = data["scaled_off"], data["assignment"]
  with np.load(PREP / "execution_preparation_v1" / bid / "construction.npz") as c:
    mean_off = np.asarray(c["mean_sim_off"], dtype=np.float32)
  with np.load(out / "draws_and_scales.npz") as d:
    divisor = d["train_divisor"]
  generator, _ = paired._load_generator(gan, "OFF")
  caeq = out / "caeq"
  sim = np.load(caeq / "banks/S_input.npy", mmap_mode="r")
  results = {arm: np.lib.format.open_memmap(caeq / "banks" / f"{arm}_input.npy", mode="w+", dtype="float32",
                                            shape=noisy.shape) for arm in ("P", "G", "E", "Q", "K")}
  masked_equal = True
  simdiff_gap = 0.0
  for start in range(0, len(noisy), 64):
    sl = slice(start, min(start + 64, len(noisy)))
    z = np.asarray(noisy[sl])
    d = divisor[sl]
    np.testing.assert_array_equal(mi._mrsnet_order((z.astype(np.float64) / d[:, None, None, None]).astype(np.float32)),
                                  sim[sl])
    donor_rows = np.ascontiguousarray(donor[assigned[sl]])
    network_input, network_scale = mi.finalise_pair(z, mask, False)
    with torch.no_grad():
      texture = _highpass(torch.from_numpy(donor_rows), 33).numpy()
      generated = generator(torch.from_numpy(network_input[:, 0]).to("cuda")).cpu().numpy()
    roi = z[:, 0] + np.float32(0.5) * texture
    fills = {"P": z[:, 0] + donor_rows - mean_off[None],
             "G": mi.restore_gan_acquisition(generated.astype(np.float32), network_scale)}
    for arm, fill in fills.items():
      raw = z.copy()
      raw[:, 0] = np.where(mask[None, None], roi, fill)
      results[arm][sl] = mi._mrsnet_order((raw.astype(np.float64) / d[:, None, None, None]).astype(np.float32))
      require(np.isfinite(results[arm][sl]).all(), f"{bid}/{arm}: nonfinite input")
      # Simulated DIFF: ON = augmented OFF + simulated (noisy ON - OFF), same divisor.
      simdiff_arm = {"P": "Q", "G": "K"}[arm]
      raw_sd = raw.copy()
      raw_sd[:, 1] = raw[:, 0] + (z[:, 1] - z[:, 0])
      results[simdiff_arm][sl] = mi._mrsnet_order(
          (raw_sd.astype(np.float64) / d[:, None, None, None]).astype(np.float32))
      require(np.isfinite(results[simdiff_arm][sl]).all(), f"{bid}/{simdiff_arm}: nonfinite input")
      np.testing.assert_array_equal(results[simdiff_arm][sl, 0], results[arm][sl, 0])
      expected = mi._mrsnet_order(((z[:, 1] - z[:, 0]).astype(np.float64)[:, None]
                                   / d[:, None, None, None]).astype(np.float32))[:, 0]
      gap = float(np.max(np.abs((results[simdiff_arm][sl, 1].astype(np.float64)
                                 - results[simdiff_arm][sl, 0]) - expected)))
      scale = float(np.max(np.abs(results[simdiff_arm][sl]))) + 1.0
      require(gap <= 8 * np.finfo(np.float32).eps * scale, f"{bid}/{simdiff_arm}: ON - OFF is not the simulated DIFF")
      simdiff_gap = max(simdiff_gap, gap)
    np.testing.assert_array_equal(results["P"][sl, 1], sim[sl, 1])
    np.testing.assert_array_equal(results["G"][sl, 1], sim[sl, 1])
    paste_roi = np.where(mask, results["P"][sl], np.float32(0))
    masked_equal &= bool(np.array_equal(paste_roi, np.where(mask, results["G"][sl], np.float32(0))))
    results["E"][sl] = paste_roi
  for array in results.values():
    array.flush()
  require(masked_equal, f"{bid}: masked Paste differs from masked CycleGAN; fit both")
  artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
  write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_BANKS_ACCEPTED", "artifact_sha256": artifacts,
                                                "masked_Paste_equals_masked_GAN": True,
                                                "simDIFF_OFF_equals_OFF_only_arm": True,
                                                "simDIFF_ON_minus_OFF_max_gap": simdiff_gap})
  record = read(root / "launch.json")["blocks"][bid]["block"]
  inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
  inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
  inputs |= {str(out / n): sha(out / n) for n in ("phantom_full.npy", "phantom_roi.npy")}
  write(caeq / "launch.json", {"status": "CLEAN_CORE_CAEQ_FROZEN", "block": record,
                               "CAEQ": {"architecture": mi.CAEQ_ARCH, "epochs": 200, "batch_size": 16},
                               "arms": CAEQ_ARMS | SIMDIFF_CAEQ, "source_sha256": code_hashes(), "input_sha256": inputs})
  import fcntl
  fcnn_root = root / "fcnn"
  fcnn_root.mkdir(exist_ok=True)
  launch_path = fcnn_root / "launch.json"
  lock = (fcnn_root / "launch.lock").open("a")
  fcntl.flock(lock, fcntl.LOCK_EX)
  launch = read(launch_path) if launch_path.is_file() else {
      "status": "CLEAN_CORE_FCNN", "acquisitions": ["edit_off", "edit_on"], "datatypes": ["imaginary", "real"],
      "source_sha256": code_hashes(), "cells": {}}
  for arm, letter in (FCNN_ARMS | SIMDIFF_FCNN).items():
    paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": caeq / "banks/labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
             "phantom": out / "phantom_full.npy"}
    launch["cells"][f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                       "sha256": {k: sha(v) for k, v in paths.items()},
                                       "seeds": {"initialisation": record["quantifier_initialisation_seeds"],
                                                 "shuffle": record["quantifier_shuffle_seeds"]}}
  (fcnn_root / bid).mkdir(parents=True, exist_ok=True)
  write(launch_path, launch)
  fcntl.flock(lock, fcntl.LOCK_UN)
  lock.close()
  print(f"[core-banks] {bid}: Paste_e, GAN_e and Paste_ROI written; masked Paste == masked CycleGAN", flush=True)


def fcnn_cell(root: Path, bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit and its official phantom evaluation."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  cell = root / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(root / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(root: Path, bid: str, arm: str, repeat: int) -> None:
  """One CAEQ fit (shared trainer) and its official phantom evaluation at the matched divisor."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
  out = root / bid / "caeq"
  folder = out / "CAEQ" / f"Q{repeat}" / arm
  if not (folder / "completion.json").is_file():
    if folder.exists():
      folder.rename(folder.with_name(f"{arm}-partial-{len(list(folder.parent.glob(arm + '-partial-*')))}"))
    matched.caeq(out, arm, repeat)
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model
  done = read(folder / "completion.json")
  require(sha(folder / "model.keras") == done["model_sha256"], f"{folder}: model changed")
  phantom_path = root / bid / ("phantom_roi.npy" if arm in "BE" else "phantom_full.npy")
  phantom = np.load(phantom_path)
  with np.load(out / "benchmark_native.npz") as native:
    reference, ids = native["reference"], native["ids"].tolist()
  model = AutoencoderQuantifier.load(str(folder))
  raw = model.predict(phantom, verbose=0)
  require(raw.shape == (144, 5) and np.isfinite(raw).all() and np.all(raw.max(axis=1) > 0), "invalid predictions")
  model.predict = lambda inp, verbose=0: raw.copy()
  analyse_model(model, phantom, reference.copy(), str(folder), "benchmark_all_max", id=ids, save_conc=True,
                norm="max", image_dpi=[], create_plots=False)
  official = read(folder / OFFICIAL)
  write(folder / "evaluation_completion.json", {
      "official_JSON_sha256": sha(folder / OFFICIAL), "benchmark_input_sha256": sha(phantom_path),
      "official_5met_MAE": float(official["total"]["abserror"]["mean"]),
      "per_metabolite_MAE": {m: float(official[m]["abserror"]["mean"]) for m in mi.METABOLITES}})
  tf.keras.backend.clear_session()


def errors(folder: Path, ids, truth) -> np.ndarray:
  """144 x 6 absolute errors (5-met mean, five metabolites) of one official output."""
  raw = read(folder / OFFICIAL)
  np.testing.assert_allclose(raw["true"], truth, rtol=0, atol=1e-12)
  error = np.abs(np.asarray(raw["predicted"]) - truth)
  np.testing.assert_allclose(error, np.abs(raw["error"]), rtol=0, atol=1e-12)
  return np.column_stack((error.mean(axis=1), error))


def analyse(root: Path) -> None:
  """Paired experiment-weighted bootstrap and exact Wilcoxon/Holm on the ten experiment means."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  with np.load(root / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = INPUTS / "experiment_index_draws.npz"
  require(sha(draws_path) == read(INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name], "draws")
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  by = {}
  for arm in FCNN_ARMS | SIMDIFF_FCNN:
    cells = [[root / "fcnn" / b / arm / f"Q{q}" for q in REPEATS] for b in BLOCKS]
    by["FCNN_" + arm] = np.stack([np.stack([errors(c / read(c / "evaluation_completion.json")["attempt"], ids, truth)
                                            for c in row]) for row in cells])
  for letter, arm in (CAEQ_ARMS | SIMDIFF_CAEQ).items():
    by["CAEQ_" + arm] = np.stack([np.stack([errors(root / b / "caeq/CAEQ" / f"Q{q}" / letter, ids, truth)
                                            for q in REPEATS]) for b in BLOCKS])
  families = {"FCNN": [("FCNN_" + a, "FCNN_" + b) for a, b in CONTRASTS],
              "CAEQ": [("CAEQ_" + a, "CAEQ_" + b) for a, b in CONTRASTS + ROI_CONTRASTS],
              "FCNN_simDIFF": [("FCNN_" + a, "FCNN_" + b) for a, b in SIMDIFF_CONTRASTS],
              "CAEQ_simDIFF": [("CAEQ_" + a, "CAEQ_" + b) for a, b in SIMDIFF_CONTRASTS]}
  tensors = {f"{a}_minus_{b}": boot.experiment_means(by[a] - by[b], series, data["experiments"])
             for pairs in families.values() for a, b in pairs}
  out = root / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_ANALYSIS",
                        {"arms_block_mean_5met": {k: v.mean(axis=(1, 2))[:, 0].tolist() for k, v in by.items()}})
  tests = {}
  for family, pairs in families.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{b}" for a, b in pairs]
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      order = np.argsort(p)
      holm, running = np.empty(len(p)), 0.0
      for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        holm[i] = running
      for n, raw_p, adj in zip(names, p, holm, strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"method": "exact two-sided Wilcoxon signed-rank on the ten experiment means "
                                               "(block means averaged); Holm within quantifier family and endpoint",
                                     "tests": tests})
  for r in rows:
    if r[1] in ("5met", "GABA"):
      print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def steps():
  """Scheduler steps of the core run (run_clean_rerun_pipeline --steps)."""
  core = "outputs/cycle_gan_run/clean_core_20261130_v1"
  s = [whole("core-freeze", (), None, ((f"{core}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core freeze")]
  me = A + "run_clean_core"
  for b in BLOCKS:
    s.append(whole(f"core-gan:{b}", ("core-freeze",), py(me, "gan", "--block", b),
                   ((f"{core}/{b}/gan/gan_off_completion.json", None),), note="OFF G50"))
    s.append(whole(f"core-banks:{b}", (f"core-gan:{b}",), py(me, "banks", "--block", b),
                   ((f"{core}/{b}/caeq/suite_export_acceptance.json", None),)))
    for q in REPEATS:
      for arm in FCNN_ARMS:
        s.append(whole(f"core-fcnn:{b}/{arm}/Q{q}", (f"core-banks:{b}",), py(me, "fcnn", "--block", b, "--arm", arm,
                                                                              "--repeat", q),
                       ((f"{core}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
      for letter in CAEQ_ARMS:
        s.append(whole(f"core-caeq:{b}/{letter}/Q{q}", (f"core-banks:{b}",),
                       py(me, "caeq", "--block", b, "--arm", letter, "--repeat", q),
                       ((f"{core}/{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json", None),)))
  for b in BLOCKS:  # simulated-DIFF arms last, so the OFF-only Table 1 arms finish first
    for q in REPEATS:
      for arm in SIMDIFF_FCNN:
        s.append(whole(f"core-fcnn:{b}/{arm}/Q{q}", (f"core-banks:{b}",), py(me, "fcnn", "--block", b, "--arm", arm,
                                                                              "--repeat", q),
                       ((f"{core}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
      for letter in SIMDIFF_CAEQ:
        s.append(whole(f"core-caeq:{b}/{letter}/Q{q}", (f"core-banks:{b}",),
                       py(me, "caeq", "--block", b, "--arm", letter, "--repeat", q),
                       ((f"{core}/{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name.startswith(("core-fcnn:", "core-caeq:"))]
  s.append(whole("core-analyse", tuple(cells), py(me, "analyse"), ((f"{core}/analysis/receipt.json", None),),
                 gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "gan", "banks", "fcnn", "caeq", "analyse"))
  parser.add_argument("--root", type=Path, default=CORE)
  parser.add_argument("--seeds", type=Path, default=INPUTS / "core_seeds.json")
  parser.add_argument("--block", choices=BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=REPEATS)
  args = parser.parse_args()
  root = args.root.resolve()
  if args.stage == "freeze":
    freeze(root, args.seeds)
  elif args.stage == "gan":
    from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
    paired.train_gan(root / args.block / "gan", "OFF")
  elif args.stage == "banks":
    banks(root, args.block)
  elif args.stage == "fcnn":
    fcnn_cell(root, args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(root, args.block, args.arm, args.repeat)
  else:
    analyse(root)
