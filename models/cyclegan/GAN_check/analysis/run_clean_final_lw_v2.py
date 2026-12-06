#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Clean final 100K stage on the public 1-10 Hz simulations, version 2: the v3 selected configurations.

Version 1 (run_clean_final_lw, clean_final_lw_20261202_v1) trained the configurations of the first 100K
selection (FCNN GAN_e_simDIFF, CAEQ GAN_e). The v3 selection (clean_final_100k_v1/selection.json) chose FCNN
Guided_H and CAEQ GAN_e_simDIFF and Guided_H, so version 1's comparison with the same arm at 2 Hz has no
counterpart in v3 and its analysis stops. Version 2 repeats the 1-10 Hz stage with the v3 arms in a new folder;
version 1 and its fits stay as recorded (their frozen launches are bound to run_clean_final_lw.py).

Design: as version 1 (its docstring) unless stated.
* simulations, split, divisor factors, donor assignment, Simulation bank, targets, labels, phantoms: as
  version 1, computed again by its rules (the 1-10 Hz export is hard-linked from version 1 after its receipt
  hashes are checked);
* OFF generator: retrained per block on the 1-10 Hz rows (version 1's rule and row subset);
* Guided_H generator: the released OFF-guided DIFF model and training loop (run_matched_off_guided_on_pilot,
  50 epochs, the block's generator seed), trained as in the channel run (run_clean_core_channels): on the
  block's 1-10 Hz GAN_e rows of the OFF generator's 10,000 training rows (8,000 TRAIN, 2,000 VALIDATION),
  each divided by its full-band complex OFF maximum, and the core block's paired donors; the model config is
  the channel run's (checked); the released held-out donor gate is recorded, not enforced;
* banks: Simulation S, GAN_e G and GAN_e_simDIFF K as version 1 (run_clean_final.core_rows), Guided_H H by
  run_clean_final.guided_rows over all 100,000 rows with this block's 1-10 Hz Guided_H generator (latent
  generator seeded as in the channel export), OFF of H equal to OFF of G (checked);
* arms: FCNN Simulation and Guided_H; CAEQ Simulation, GAN_e_simDIFF and Guided_H;
* analysis, GABA MAE and slope first: Holm per quantifier over {each augmented 1-10 Hz arm minus 1-10 Hz
  Simulation, 1-10 Hz Simulation minus 2 Hz Simulation, each augmented 1-10 Hz arm minus the same arm of the
  2 Hz final run} (FCNN three, CAEQ five contrasts); references and GABA slopes as version 1;
* in vivo: as version 1, with these arms; the 2 Hz values must reproduce the final run's in vivo predictions.

  freeze | gan --block B | banks --block B | hgan --block B | hbanks --block B |
  fcnn/caeq --block B --arm A --repeat Q | analyse | invivo
"""

import argparse
import csv
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_final as final
from models.cyclegan.GAN_check.analysis import run_clean_final_lw as lw1
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
BASE = "outputs/cycle_gan_run/clean_final_lw_20261206_v2"
LW = ROOT / BASE
ROWS = lw1.ROWS
GEN_TRAIN, GEN_VALIDATION = lw1.GEN_TRAIN, lw1.GEN_VALIDATION
ARMS = {"FCNN": ("Simulation", "Guided_H"), "CAEQ": ("Simulation", "GAN_e_simDIFF", "Guided_H")}
LETTER = {"Simulation": "S", "GAN_e": "G", "GAN_e_simDIFF": "K", "Guided_H": "H"}
H_LATENT_XOR = 20261110  # run_clean_core_channels._export_guided and run_clean_final.channel_models

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis/run_clean_final_lw.py",
           ROOT / "models/off_guided_on/analysis/run_matched_off_guided_on_pilot.py",
           ROOT / "models/off_guided_on/model.py", Path(__file__).resolve()]
  return final.code_hashes() | {str(p): sha(p) for p in extra}


def augmented(q: str) -> tuple:
  return tuple(a for a in ARMS[q] if a != "Simulation")


def families() -> dict:
  """Holm families (fixed before any result), per quantifier."""
  fam = {}
  for q in ARMS:
    pairs = [(f"{q}_{a}_LW", f"{q}_Simulation_LW") for a in augmented(q)]
    pairs.append((f"{q}_Simulation_LW", f"{q}_Simulation_2Hz"))
    pairs += [(f"{q}_{a}_LW", f"{q}_{a}_2Hz") for a in augmented(q)]
    fam[f"{q}_LW"] = pairs
  return fam


def arm_glob(q: str, arm: str, size: str = "LW") -> str:
  """Official-file glob of an arm of this run (LW) or of the 2 Hz final run (2Hz)."""
  if size == "2Hz":
    return final.arm_glob(final.FINAL, q, arm)
  if q == "FCNN":
    return str(LW / "fcnn" / "{block}" / arm / "Q{repeat}" / "attempt*" / core.OFFICIAL)
  return str(LW / "{block}/caeq/CAEQ/Q{repeat}" / LETTER[arm] / core.OFFICIAL)


# ---------------------------------------------------------------------------- freeze

def link_export(root: Path) -> dict:
  """Hard-link version 1's 1-10 Hz export after checking its recorded hashes (the same rule and source)."""
  src, out = lw1.LW / "simulations", root / "simulations"
  receipt = read(src / "receipt.json")
  require(receipt["source"] == lw1.SIMLW and receipt["rows"] == ROWS, "version 1 export is not the 1-10 Hz set")
  out.mkdir(parents=True, exist_ok=True)
  for name, digest in receipt["outputs_sha256"].items():
    require(sha(src / name) == digest, f"version 1 export {name} changed")
    if not (out / name).exists():
      (out / name).hardlink_to(src / name)
  if not (out / "receipt.json").exists():
    shutil.copyfile(src / "receipt.json", out / "receipt.json")
  return receipt


def generator_launch(bid: str, record: dict, train: np.ndarray, validation: np.ndarray, labels: np.ndarray) -> dict:
  """Version 1's OFF generator launch rule in this run's folder."""
  src = core.CORE / bid / "gan"
  cfg = read(src / "launch.json")
  out = LW / bid / "gan"
  require(not (out / "gan_off_completion.json").exists(), f"{bid}: generator already trained")
  out.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(core.derived_seed(int(record["split_seed"]), "lw-generator-rows"))
  gti = np.sort(rng.choice(train, size=GEN_TRAIN, replace=False))
  gvi = np.sort(rng.choice(validation, size=GEN_VALIDATION, replace=False))
  source_rows = np.concatenate((gti, gvi))
  population = np.load(LW / "simulations" / "noisy_native.npy", mmap_mode="r")
  noisy = out / "noisy_generator.npy"
  np.save(noisy, np.asarray(population[source_rows]))
  np.savez(out / "membership_labels.npz", train=np.arange(GEN_TRAIN), validation=np.arange(GEN_TRAIN, len(source_rows)),
           labels_raw=labels[source_rows], source_rows=source_rows)
  with np.load(lw1.LW / bid / "gan" / "membership_labels.npz") as m:
    require(np.array_equal(m["source_rows"], source_rows), f"{bid}: generator rows differ from version 1's")
  opts = dict(cfg["GAN_options"]["OFF"])
  require(int(opts["n_epochs"]) == 50 and int(opts["seed"]) == int(record["generator_seed"]), f"{bid}: core recipe")
  opts.update({"sim_path": str(ROOT / lw1.SIMLW), "train_result": str(out / "GAN_OFF")})
  paths = dict(cfg["paths"])
  paths["noisy_pair"] = str(noisy)
  inputs = {k: v for k, v in cfg["input_sha256"].items() if k != cfg["paths"]["noisy_pair"]}
  inputs[str(noisy)] = sha(noisy)
  inputs[str(out / "membership_labels.npz")] = sha(out / "membership_labels.npz")
  write(out / "launch.json", {"status": "CLEAN_FINAL_LW_V2_GENERATOR_FROZEN", "block": record, "paths": paths,
                              "GAN_options": {"OFF": opts}, "core_generator_launch_sha256": sha(src / "launch.json"),
                              "rows": {"TRAIN": GEN_TRAIN, "SIM_VALIDATION": GEN_VALIDATION,
                                       "rule": "version 1's (derived seed, split seed, lw-generator-rows); checked equal"},
                              "source_sha256": code_hashes(), "input_sha256": inputs})
  return {"generator_TRAIN": GEN_TRAIN, "generator_VALIDATION": GEN_VALIDATION, "generator_rows_equal_v1": True}


def freeze(root: Path) -> None:
  """Export link, splits, divisors, Simulation bank, targets, labels, phantoms, donor assignment, generator launches."""
  from models.cyclegan import matched_inputs as mi
  require(root == LW.resolve() and not (root / "launch.json").exists(), "1-10 Hz v2 run already frozen")
  sel = read(final.FINAL / "selection.json")["selected"]
  chosen = {q: sorted(n.split("_", 1)[1] for n in sel[q]["selected"]) for q in ("FCNN", "CAEQ")}
  require(all(sorted(augmented(q)) == chosen[q] for q in ARMS), f"arms differ from the v3 selection {chosen}")
  exported = link_export(root)
  sims = root / "simulations"
  noisy = np.load(sims / "noisy_native.npy", mmap_mode="r")
  clean = np.load(sims / "clean_native.npy", mmap_mode="r")
  labels_raw = np.load(sims / "labels_raw.npy")
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as b:
    phantom_hashes = {hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in b["pairs"]}
  for start in range(0, ROWS, 2048):
    rows = np.asarray(noisy[start:start + 2048])
    require(not phantom_hashes & {hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest() for r in rows},
            "a phantom acquisition is in the simulation population")
  core_launch = read(core.CORE / "launch.json")
  mask = mi.protected_mask(2048)
  report = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    order = np.arange(ROWS)
    np.random.default_rng(int(record["split_seed"])).shuffle(order)
    train, validation = np.sort(order[:round(0.8 * ROWS)]), np.sort(order[round(0.8 * ROWS):])
    mi._partition(train, validation, ROWS)
    with np.load(final.CONTROLS / bid / final.RUNC / "membership_labels.npz") as m:
      require(np.array_equal(train, m["train"]) and np.array_equal(validation, m["validation"]),
              f"{bid}: split differs from the final run's")
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      ratio = d["pair0_ratio"]
    factor = np.random.default_rng(core.derived_seed(record["split_seed"], "scale-train-100k")).choice(ratio, size=ROWS,
                                                                                                        replace=True)
    with np.load(final.CONTROLS / bid / final.RUNC / "divisors.npz") as d:
      require(np.array_equal(factor, d["factor"]), f"{bid}: divisor factors differ from the final run's")
    out = root / bid / "caeq"
    (out / "banks").mkdir(parents=True, exist_ok=True)
    sim = np.lib.format.open_memmap(out / "banks/S_input.npy", mode="w+", dtype="float32", shape=(ROWS, 2, 2, 2048))
    target = np.lib.format.open_memmap(out / "banks/full_target.npy", mode="w+", dtype="float32",
                                       shape=(ROWS, 2, 2, 2048))
    divisor = np.empty(ROWS)
    mean_acc = np.zeros((2, 2048))
    in_train = np.zeros(ROWS, dtype=bool)
    in_train[train] = True
    for start in range(0, ROWS, 256):
      sl = slice(start, min(start + 256, ROWS))
      z = np.asarray(noisy[sl])
      divisor[sl] = np.hypot(z[:, 0, 0, mask], z[:, 0, 1, mask]).max(axis=1).astype(np.float64) * factor[sl]
      sim[sl] = mi._mrsnet_order((z.astype(np.float64) / divisor[sl, None, None, None]).astype(np.float32))
      require(np.isfinite(sim[sl]).all(), f"{bid}: nonfinite Simulation input")
      target[sl] = mi.training_data({"A": z}, np.asarray(clean[sl]), labels_raw[sl], "A")[0][1]
      mean_acc += z[in_train[sl], 0].astype(np.float64).sum(axis=0)
    sim.flush()
    target.flush()
    del sim, target
    v1_banks = lw1.LW / bid / "caeq/banks"
    for name in ("S_input.npy", "full_target.npy"):
      require(sha(out / "banks" / name) == sha(v1_banks / name), f"{bid}: {name} differs from version 1's")
    mean_off = (mean_acc / len(train)).astype(np.float32)
    np.save(out / "banks/labels_sum.npy", (labels_raw / labels_raw.sum(axis=1, keepdims=True)).astype(np.float32))
    np.savez(out / "membership_labels.npz", train=train, validation=validation, labels_raw=labels_raw)
    shutil.copyfile(core.CORE / bid / "caeq/benchmark_native.npz", out / "benchmark_native.npz")
    if not (root / bid / "phantom_full.npy").exists():
      (root / bid / "phantom_full.npy").hardlink_to(core.CORE / bid / "phantom_full.npy")
    with np.load(core.CORE / bid / "gan/paired_donors.npz") as dz:
      dti = np.asarray(dz["train_indices"])
    assignment = np.random.default_rng(core.derived_seed(record["donor_assignment_seed"], "donor-assignment-100k")).choice(
        dti, size=ROWS)
    with np.load(final.FINAL / bid / "construction_100k.npz") as c:
      require(np.array_equal(assignment, c["assignment"]), f"{bid}: donor assignment differs from the final run's")
    np.savez(root / bid / "construction_lw.npz", mean_sim_off=mean_off, divisor=divisor, factor=factor,
             assignment=assignment)
    report[bid] = {"rows": ROWS, "train": int(train.size), "validation": int(validation.size),
                   "split_equals_final": True, "factors_equal_final": True, "assignment_equals_final": True,
                   "S_and_target_equal_v1": True, **generator_launch(bid, record, train, validation, labels_raw)}
    print(f"[lw2-freeze] {bid}: {report[bid]}", flush=True)
  write(root / "launch.json", {"status": "CLEAN_FINAL_LW_V2_FROZEN", "simulations": lw1.SIMLW, "export": exported,
                               "arms": {q: list(a) for q, a in ARMS.items()}, "letters": LETTER,
                               "selection_sha256": sha(final.FINAL / "selection.json"),
                               "version_1": {"folder": str(lw1.LW), "launch_sha256": sha(lw1.LW / "launch.json"),
                                             "reason": "its arms are not the v3 selection; kept as recorded"},
                               "holm_families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in families().items()},
                               "linewidth_check": lw1.LINEWIDTH_CHECK, "lcmodel_predictions": str(lw1.LCMODEL_PREDICTIONS),
                               "report": report, "design": __doc__, "source_sha256": code_hashes()})


# ---------------------------------------------------------------------------- generators and banks

def gan(bid: str) -> None:
  """Train the block's OFF generator on the 1-10 Hz rows (released recipe, 50 epochs)."""
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  paired.train_gan(LW / bid / "gan", "OFF")


def banks(bid: str) -> None:
  """GAN_e and GAN_e_simDIFF banks of one block (version 1's construction); banks_gk.json marks them."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  out = LW / bid / "caeq"
  if (out / "banks_gk.json").is_file():
    return
  settings = lw1.numerics()
  with (LW / "generator_inference.jsonl").open("a") as f:
    f.write(json.dumps({"block": bid, "stage": "banks", "unix": time.time(), **settings}) + "\n")
  gan_dir = LW / bid / "gan"
  cfg = paired.binding(gan_dir)
  generator = paired._load_generator(gan_dir, "OFF")[0]
  mask = mi.protected_mask(2048)
  noisy = np.load(LW / "simulations" / "noisy_native.npy", mmap_mode="r")
  require(sha(LW / "simulations" / "noisy_native.npy") == read(LW / "simulations" / "receipt.json")["outputs_sha256"][
      "noisy_native.npy"], "1-10 Hz noisy export changed")
  with np.load(cfg["paths"]["paired_donors"]) as data:
    donor_off = np.asarray(data["scaled_off"])
  with np.load(LW / bid / "construction_lw.npz") as c:
    mean_off, divisor, assigned = c["mean_sim_off"], c["divisor"], c["assignment"]
  sim = np.load(out / "banks/S_input.npy", mmap_mode="r")
  built = {x: np.lib.format.open_memmap(out / "banks" / f"{x}_input.tmp.npy", mode="w+", dtype="float32",
                                        shape=(ROWS, 2, 2, 2048)) for x in ("G", "K")}
  gap = 0.0
  for start in range(0, ROWS, 64):
    sl = slice(start, min(start + 64, ROWS))
    z = np.asarray(noisy[sl])
    d = divisor[sl]
    np.testing.assert_array_equal(mi._mrsnet_order((z.astype(np.float64) / d[:, None, None, None]).astype(np.float32)),
                                  sim[sl])
    made = final.core_rows(z, d, np.ascontiguousarray(donor_off[assigned[sl]]), mean_off, generator, mask, {"G", "K"})
    for x in ("G", "K"):
      require(np.isfinite(made[x]).all(), f"{bid}/{x}: nonfinite input")
      built[x][sl] = made[x]
    np.testing.assert_array_equal(made["G"][:, 1], sim[sl, 1])
    expected = mi._mrsnet_order(((z[:, 1] - z[:, 0]).astype(np.float64)[:, None]
                                 / d[:, None, None, None]).astype(np.float32))[:, 0]
    g = float(np.max(np.abs((made["K"][:, 1].astype(np.float64) - made["K"][:, 0]) - expected)))
    require(g <= 8 * np.finfo(np.float32).eps * (float(np.max(np.abs(made["K"]))) + 1.0),
            f"{bid}/K: ON - OFF is not the simulated DIFF")
    gap = max(gap, g)
  for x, array in built.items():
    array.flush()
    del array
    (out / "banks" / f"{x}_input.tmp.npy").rename(out / "banks" / f"{x}_input.npy")
  write(out / "banks_gk.json", {"status": "CLEAN_FINAL_LW_V2_GK_WRITTEN", "simDIFF_ON_minus_OFF_max_gap": gap,
                                "G_ON_equals_Simulation": True, "masked_Paste_equals_masked_GAN": True,
                                "sha256": {x: sha(out / "banks" / f"{x}_input.npy") for x in ("G", "K")},
                                "numerics": settings})
  print(f"[lw2-banks] {bid}: G and K written; simDIFF gap {gap:.3g}", flush=True)


def hgan(bid: str) -> None:
  """Train the block's Guided_H generator on its normalised 1-10 Hz GAN_e rows; gan_step.json marks it."""
  from models.off_guided_on.analysis import run_matched_off_guided_on_pilot as hp
  from models.off_guided_on.model import OffGuidedOnConfig
  out = LW / bid / "H"
  marker = out / "gan_step.json"
  if marker.is_file():
    return
  gk = read(LW / bid / "caeq" / "banks_gk.json")
  g_path = LW / bid / "caeq/banks/G_input.npy"
  require(sha(g_path) == gk["sha256"]["G"], f"{bid}: G bank changed")
  record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
  model_cfg = read(final.CHANNELS / bid / "H" / "launch.json")["model"]
  require(model_cfg == json.loads(json.dumps(OffGuidedOnConfig().to_dict())), f"{bid}: H config differs from the channel run's")
  done = out / "training_completion.json"
  if not done.is_file():
    if out.exists():
      out.rename(out.with_name(f"H-partial-{time.time_ns()}"))
    out.mkdir(parents=True)
    with np.load(LW / bid / "gan" / "membership_labels.npz") as m:
      source_rows = np.asarray(m["source_rows"])
      require(np.array_equal(m["train"], np.arange(GEN_TRAIN))
              and np.array_equal(m["validation"], np.arange(GEN_TRAIN, GEN_TRAIN + GEN_VALIDATION)), f"{bid}: membership")
    g = np.load(g_path, mmap_mode="r")
    peak, normal, _ = final._normalised(np.asarray(g[source_rows]))
    np.save(out / "O_normalised.npy", normal)
    np.save(out / "row_off_max.npy", peak)
    (out / "membership_labels.npz").hardlink_to(LW / bid / "gan" / "membership_labels.npz")
    (out / "paired_donors.npz").hardlink_to(core.CORE / bid / "gan" / "paired_donors.npz")
    inputs = {str(out / k): sha(out / k) for k in ("O_normalised.npy", "row_off_max.npy", "membership_labels.npz",
                                                   "paired_donors.npz")}
    write(out / "launch.json", {"status": "CLEAN_FINAL_LW_V2_H_FROZEN", "generator": "H", "block": record,
                                "model": model_cfg, "paths": {"source_O_bank": str(out / "O_normalised.npy")},
                                "rows": "the OFF generator's 10,000 rows of the 1-10 Hz GAN_e bank (8,000 TRAIN first), "
                                        "each divided by its full-band complex OFF maximum",
                                "source_sha256": code_hashes(), "input_sha256": inputs})
    try:
      hp.train(out)
    except RuntimeError as error:
      if not (done.is_file() and read(done)["donor_gate_pass"] is False and "gate" in str(error)):
        raise
      print(f"[lw2-hgan] {bid}: released donor gate failed; recorded", flush=True)
  status = "PASS" if read(done)["donor_gate_pass"] else "H_DONOR_GATE_FAIL_RECORDED"
  write(marker, {"status": status, "generator": "H", "training_status": read(done)["status"]})


def hbanks(bid: str) -> None:
  """Guided_H bank of one block, the CAEQ and FCNN launches; acceptance written last."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.off_guided_on.analysis import run_matched_off_guided_on_pilot as hp
  from models.off_guided_on.model import OffGuidedOnGAN
  settings = lw1.numerics()
  with (LW / "generator_inference.jsonl").open("a") as f:
    f.write(json.dumps({"block": bid, "stage": "hbanks", "unix": time.time(), **settings}) + "\n")
  out = LW / bid / "caeq"
  hdir = LW / bid / "H"
  cfg = hp.binding(hdir)
  done = read(hdir / "training_completion.json")
  require(sha(done["checkpoint"]) == done["checkpoint_sha256"], f"{bid}/H: checkpoint changed")
  payload = torch.load(done["checkpoint"], map_location="cpu", weights_only=False)
  require(int(payload["epoch"]) == hp.EPOCHS, f"{bid}/H: export requires fixed epoch 50")
  model = OffGuidedOnGAN.from_checkpoint(payload, torch.device("cuda"))
  model.eval()
  rng = np.random.default_rng(int(cfg["block"]["generator_seed"]) ^ H_LATENT_XOR)
  gk = read(out / "banks_gk.json")
  g = np.load(out / "banks/G_input.npy", mmap_mode="r")
  require(sha(out / "banks/G_input.npy") == gk["sha256"]["G"], f"{bid}: G bank changed")
  tmp = out / "banks/H_input.tmp.npy"
  bank = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=(ROWS, 2, 2, 2048))
  for start in range(0, ROWS, 64):
    sl = slice(start, min(start + 64, ROWS))
    rows = final.guided_rows(np.asarray(g[sl]), model, rng)
    require(np.isfinite(rows).all(), f"{bid}/H: nonfinite input")
    bank[sl] = rows
  bank.flush()
  del bank
  tmp.rename(out / "banks/H_input.npy")
  record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
  artifacts = {p.name: sha(p) for p in sorted((out / "banks").iterdir())}
  inputs = {str(out / "banks" / k): h for k, h in artifacts.items()}
  inputs |= {str(out / k): sha(out / k) for k in ("membership_labels.npz", "benchmark_native.npz")}
  inputs |= {str(LW / bid / k): sha(LW / bid / k) for k in ("phantom_full.npy", "construction_lw.npz")}
  write(out / "launch.json", {"status": "CLEAN_FINAL_LW_V2_CAEQ_FROZEN", "block": record,
                              "CAEQ": {"architecture": mi.CAEQ_ARCH, "epochs": 200, "batch_size": 16},
                              "arms": {LETTER[a]: a for a in ARMS["CAEQ"]},
                              "source_sha256": code_hashes(), "input_sha256": inputs})
  seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
  fcnn_root = LW / "fcnn"
  (fcnn_root / bid).mkdir(parents=True, exist_ok=True)
  lock = (fcnn_root / "launch.lock").open("a")
  fcntl.flock(lock, fcntl.LOCK_EX)
  launch_path = fcnn_root / "launch.json"
  launch = read(launch_path) if launch_path.is_file() else {
      "status": "CLEAN_FINAL_LW_V2_FCNN", "acquisitions": ["edit_off", "edit_on"], "datatypes": ["imaginary", "real"],
      "source_sha256": code_hashes(), "cells": {}}
  for arm in ARMS["FCNN"]:
    paths = {"spectrum": out / "banks" / f"{LETTER[arm]}_input.npy", "labels": out / "banks/labels_sum.npy",
             "membership": out / "membership_labels.npz", "native": out / "benchmark_native.npz",
             "phantom": LW / bid / "phantom_full.npy"}
    launch["cells"][f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                       "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
  write(launch_path, launch)
  fcntl.flock(lock, fcntl.LOCK_UN)
  lock.close()
  write(out / "suite_export_acceptance.json", {"status": "CLEAN_FINAL_LW_V2_BANKS_ACCEPTED", "artifact_sha256": artifacts,
                                               "G_K": gk, "H_OFF_equals_G_OFF": True,
                                               "H_generator": read(hdir / "gan_step.json"),
                                               "H_checkpoint_sha256": done["checkpoint_sha256"], "numerics": settings})
  print(f"[lw2-hbanks] {bid}: H written; launches and acceptance written", flush=True)


# ---------------------------------------------------------------------------- analysis

def analyse() -> None:
  """Bootstrap, Wilcoxon/Holm, references and GABA slopes; completion marker last."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import compare_clean_references as refs
  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = [str(i) for i in native["ids"]], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  require(sha(draws_path) == read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name],
          "index draws changed")
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  globs = {f"{q}_{arm}_{size}": arm_glob(q, arm, size) for q, arms in ARMS.items() for arm in arms
           for size in ("LW", "2Hz")}
  by, files = {}, {}
  for name, pattern in globs.items():
    by[name], f = refs.glob_arm(pattern, ids, truth)
    files |= f
  fam = families()
  tensors = {f"{a}_minus_{b}": boot.experiment_means(by[a] - by[b], series, data["experiments"])
             for pairs in fam.values() for a, b in pairs}
  out = LW / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_FINAL_LW_V2_ANALYSIS",
                        {"arms_mean": {k: {"5met": float(v.mean(axis=(0, 1, 2))[0]), "GABA": float(v.mean(axis=(0, 1, 2))[2])}
                                       for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in fam.items()},
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": files})
  tests = {}
  for family, pairs in fam.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{b}" for a, b in pairs]
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      for name, raw_p, adj in zip(names, p, refs.holm(np.array(p)), strict=True):
        tests[f"{name}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in fam.items()},
                                     "tests": tests})
  require(lw1.LCMODEL_PREDICTIONS.is_file(), f"missing {lw1.LCMODEL_PREDICTIONS}")
  arm_specs = [f"{name.split('_', 1)[0]}:{name.split('_', 1)[1]}:{pattern}" for name, pattern in globs.items()]
  subprocess.run([sys.executable, "-m", A + "compare_clean_references", "--set", "none", "--s2r",
                  str(lw1.LCMODEL_PREDICTIONS), "--out", str(out / "references"),
                  *[x for s in arm_specs for x in ("--arm", s)]], check=True, cwd=ROOT)
  slope_specs = [f"{name}:lw2:{pattern}" for name, pattern in globs.items()]
  contrast_specs = [f"{family}:{a}:{b}" for family, pairs in fam.items() for a, b in pairs]
  subprocess.run([sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--s2r", str(lw1.LCMODEL_PREDICTIONS),
                  "--out", str(out / "gaba_slopes"), *[x for s in slope_specs for x in ("--arm", s)],
                  *[x for s in contrast_specs for x in ("--contrast", s)]], check=True, cwd=ROOT)
  for endpoint in ("GABA", "5met"):
    for r in rows:
      if r[1] == endpoint:
        print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")
  write(out / "analysis_complete.json", {"status": "CLEAN_FINAL_LW_V2_ANALYSIS_COMPLETE",
                                         "parts": ["bootstrap", "wilcoxon_holm", "references", "gaba_slopes"],
                                         "receipt_sha256": sha(out / "receipt.json")})


def invivo() -> None:
  """Descriptive in vivo application: the 1-10 Hz and the 2 Hz final models on the final run's in vivo inputs."""
  from models.cyclegan import matched_inputs as mi
  mask = mi.protected_mask(2048)
  subjects = {}
  with (final.LCMODEL_INPUTS / "biggaba_subject_results.csv").open(newline="") as f:
    for r in csv.DictReader(f):
      subjects[(r["site"], r["subject"])] = r
  previous = {}
  with (final.FINAL / "invivo" / "invivo_predictions.csv").open(newline="") as f:
    for r in csv.DictReader(f):
      previous[(r["block"], r["acquisition"])] = r
  models = {f"{q}_{arm}_{size}": (q, arm_glob(q, arm, size)) for q, arms in ARMS.items() for arm in arms
            for size in ("LW", "2Hz")}
  rows, reproduced = [], 0.0
  for bid in core.BLOCKS:
    gan_dir = core.CORE / bid / "gan"
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    with np.load(gan_dir / "paired_donors.npz") as z:
      raw_off, raw_on, dvi = z["raw_off"], z["raw_on"], np.asarray(z["validation_indices"])
    with (gan_dir / "paired_donor_manifest.csv").open(newline="") as f:
      manifest = list(csv.DictReader(f))
    take = [i for i in dvi if Path(manifest[i]["OFF_path"]).parent.name.endswith("_GABA_68")]
    require(all(manifest[i]["role"] == "DONOR_VALIDATION" for i in take), f"{bid}: non-validation donor")
    pairs = np.stack([raw_off[take], raw_on[take]], axis=1).astype(np.float32)
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      ratio = d["pair0_ratio"]
    factor = np.random.default_rng(core.derived_seed(record["challenge_seed"], "invivo")).choice(ratio, size=len(take))
    divisor = np.hypot(pairs[:, 0, 0, mask], pairs[:, 0, 1, mask]).max(axis=1).astype(np.float64) * factor
    inp = mi._mrsnet_order((pairs.astype(np.float64) / divisor[:, None, None, None]).astype(np.float32))
    preds = {}
    for name, (q, pattern) in models.items():
      seeds = []
      for repeat in core.REPEATS:
        hits = sorted(Path("/").glob(pattern.format(block=bid, repeat=repeat).lstrip("/")))
        require(len(hits) == 1, f"{name}/{bid}/Q{repeat}: {len(hits)} fits")
        if q == "FCNN":
          from mrsnet.fcnn import FoundationalCNN
          seeds.append(FoundationalCNN.load(str(hits[0].parent)).predict(inp))
        else:
          from mrsnet.ae_quantifier import AutoencoderQuantifier
          seeds.append(AutoencoderQuantifier.load(str(hits[0].parent)).predict(inp, verbose=0))
      preds[name] = np.mean(seeds, axis=0)
    for k, i in enumerate(take):
      acq = Path(manifest[i]["OFF_path"]).parent.name
      site, subject = acq.split("_")[0] + "_MP", acq.split("_")[2]
      lc = subjects.get((site, subject), {})
      row = {"block": bid, "acquisition": acq, "vendor": acq[0], "LCModel_gaba_cr": lc.get("gaba_cr", ""),
             "LCModel_QC": lc.get("qc_pass", "")}
      for name, p in preds.items():
        cr, gaba, _gln, glu, _naa = p[k]
        row[f"{name}_GABA_over_Cr"] = float(gaba / cr) if cr > 0 else float("nan")
        row[f"{name}_Glu_over_Cr"] = float(glu / cr) if cr > 0 else float("nan")
        if name.endswith("_2Hz"):
          old = previous[(bid, acq)][f"{name[:-len('_2Hz')]}_100K_GABA_over_Cr"]
          reproduced = max(reproduced, abs(float(old) - row[f"{name}_GABA_over_Cr"]))
      rows.append(row)
  require(reproduced < 1e-3, f"2 Hz in vivo predictions not reproduced (max GABA/Cr difference {reproduced})")
  out = LW / "invivo"
  out.mkdir(parents=True, exist_ok=True)
  with (out / "invivo_predictions.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  summary = {}
  for name in models:
    for v in "GPS":
      sel = [r for r in rows if r["vendor"] == v]
      ok = [r for r in sel if r["LCModel_QC"] == "1" and r["LCModel_gaba_cr"] not in ("", "nan")]
      net = np.array([r[f"{name}_GABA_over_Cr"] for r in sel], dtype=float)
      glu = np.array([r[f"{name}_Glu_over_Cr"] for r in sel], dtype=float)
      pair_net = np.array([r[f"{name}_GABA_over_Cr"] for r in ok], dtype=float)
      pair_lc = np.array([float(r["LCModel_gaba_cr"]) for r in ok])
      summary[f"{name}/{v}"] = {
          "acquisitions": len(sel), "network_GABA_over_Cr_median": float(np.nanmedian(net)),
          "network_GABA_over_Cr_CV": float(np.nanstd(net) / np.nanmean(net)),
          "network_Glu_over_Cr_median": float(np.nanmedian(glu)), "LCModel_QC_pairs": len(ok),
          "LCModel_GABA_over_Cr_median": float(np.median(pair_lc)) if len(ok) else None,
          "pearson_with_LCModel_GABA_Cr": float(np.corrcoef(pair_net, pair_lc)[0, 1]) if len(ok) > 2 else None}
  write(out / "summary.json", {"status": "CLEAN_FINAL_LW_V2_INVIVO_DESCRIPTIVE", "no_ground_truth": True,
                               "donors": "TE 68 ms DONOR_VALIDATION of each block only",
                               "two_Hz_reproduced_max_GABA_Cr_difference": reproduced,
                               "published_reference": read(final.LCMODEL_INPUTS / "biggaba_reference_match.json"),
                               "per_model_vendor": summary, "source_sha256": code_hashes()})
  print(json.dumps(summary, indent=1), flush=True)


# ---------------------------------------------------------------------------- scheduler

def steps():
  """Steps: freeze by hand; generators and banks by the start script on the RTX PRO 6000s; fits, analysis, in vivo."""
  me = A + "run_clean_final_lw_v2"
  s = [whole("lw2-freeze", (), None, ((f"{BASE}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_final_lw_v2 freeze")]
  for b in core.BLOCKS:
    s.append(whole(f"lw2-banks:{b}", ("lw2-freeze",), None,
                   ((f"{BASE}/{b}/caeq/suite_export_acceptance.json", None),),
                   note="the start script trains the generators and builds the banks on an RTX PRO 6000"))
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for arm in ARMS["FCNN"]:
        s.append(whole(f"lw2-fcnn:{b}/{arm}/Q{q}", (f"lw2-banks:{b}",),
                       py(me, "fcnn", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{BASE}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
      for arm in ARMS["CAEQ"]:
        s.append(whole(f"lw2-caeq:{b}/{arm}/Q{q}", (f"lw2-banks:{b}",),
                       py(me, "caeq", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{BASE}/{b}/caeq/CAEQ/Q{q}/{LETTER[arm]}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name.startswith(("lw2-fcnn:", "lw2-caeq:"))]
  s.append(whole("lw2-analyse", tuple(cells), py(me, "analyse"), ((f"{BASE}/analysis/analysis_complete.json", None),),
                 gpu=False))
  s.append(whole("lw2-invivo", tuple(cells), py(me, "invivo"), ((f"{BASE}/invivo/summary.json", None),)))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "gan", "banks", "hgan", "hbanks", "fcnn", "caeq", "analyse", "invivo"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(LW.resolve())
  elif args.stage == "gan":
    gan(args.block)
  elif args.stage == "banks":
    banks(args.block)
  elif args.stage == "hgan":
    hgan(args.block)
  elif args.stage == "hbanks":
    hbanks(args.block)
  elif args.stage == "fcnn":
    require(args.arm in ARMS["FCNN"], f"not an FCNN arm of this run: {args.arm}")
    final.fcnn_cell(LW, args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    require(args.arm in ARMS["CAEQ"], f"not a CAEQ arm of this run: {args.arm}")
    final.caeq_cell(LW, args.block, args.arm, args.repeat)
  elif args.stage == "analyse":
    analyse()
  else:
    invivo()
