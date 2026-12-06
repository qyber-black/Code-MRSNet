#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Channel axis on the clean core inputs: joint OFF/ON, OFF-guided DIFF and DIFF-preserving ON.

Three generator families of the released appendix (Table 13) are trained per block on
the clean core inputs (clean_core_20261130_v1: public simulations, our MEGA-PRESS donors,
block seeds), and their banks are fitted with FCNN and CAEQ against the core arms:

* J, joint OFF/ON (run_matched_joint_paired_suite): one four-channel CycleGAN
  [OFF re, OFF im, ON re, ON im] trained by the released train_joint on the
  core noisy pairs and the block's paired TRAIN donors, the four-channel config being
  the core OFF generator's model config with four in/out channels. The bank is the
  released build_pairs P construction (0.5 x HP33 donor OFF/ON texture inside the
  windows, generated OFF/ON outside), divided by the core matched divisor.
* H, OFF-guided DIFF (run_matched_off_guided_on_pilot): the released conditional
  model and training loop, trained on the core GAN_e bank normalised to unit
  full-band complex OFF maximum per row (the scale of the released accepted OFF-only
  bank and of the released donor branch); exported as ON = OFF + s * DIFF(OFF / s, z)
  with s the row's OFF maximum, so OFF stays bitwise equal to the core GAN_e OFF at
  the matched divisor. The released held-out donor gate is recorded, not enforced.
* L, DIFF-preserving (run_matched_diff_preserving_on_pilot): ON = OFF + DIFF_sim +
  residual(OFF, z), the residual bounded and zero inside the windows, trained by the
  released loop on the same OFF-maximum normalisation of the core GAN_e and Simulation
  banks (shared row scale s, so the S-to-O ON ratio is one; checked); exported as
  ON = OFF + DIFF_sim + alpha * s * residual(OFF / s, z) at the matched divisor. Dose banks
  U and V use 0.1 and 0.2 times the same rows' residual (run_matched_diff_residual_dose);
  dose 0 is the core GAN_e_simDIFF arm (checked against its bank).

FCNN and CAEQ: 5 seeds x 3 blocks per arm, labels, splits, phantom inputs, block records
and initial weights of the core (copied before the first fit, re-checked in the analysis);
every fit first asserts that the TensorFlow, Keras and NumPy versions equal the core's.
Analysis: the core bootstrap with the released index draws and exact Wilcoxon on the ten
experiment means. Holm families, pre-specified in the freeze launch, per quantifier and
endpoint, three contrasts each: (a) J, H, L minus GAN_e; (b) J, H, L minus Simulation;
(c) J, H, L minus GAN_e_simDIFF; (d) the dose family L, U, V minus GAN_e_simDIFF (dose 0).
GABA MAE is the primary endpoint, then the other metabolites, then 5-met MAE.

Gates: the H held-out donor gate and the L structural gate are recorded, not fatal. A
failed L gate skips that block's L/U/V export and cells (recorded in the analysis receipt,
which then drops the L-dependent contrasts); J and H of the block still run.

Two checks are looser than bitwise: H's ON - OFF = DIFF identity is checked in the
normalised units before scaling by s and float32 rounding; L at dose 0 equals the core
GAN_e_simDIFF ON within 1e-5, not bitwise. The freeze is not restartable: a failed or
repeated freeze needs the root moved aside.

Deviations from the released runners: matched divisor instead of the released own-peak
normalisation for the fitted banks (as in the core), with H and L trained on the
released OFF-maximum scale and mapped back by the row scale s; no phantom-result gates;
the H donor gate is recorded only; the joint config comes from the core OFF generator
config (no ON generator exists to cross-check).

  freeze | gan --block B --generator X | export --block B --generator X | assemble --block B |
  fcnn --block B --arm A --repeat Q | caeq --block B --arm L --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import copy
import shutil
import time

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

CH = ROOT / "outputs/cycle_gan_run/clean_core_channels_20261201_v1"
GENERATORS = ("J", "H", "L")
FCNN_ARMS = {"Joint_J": "J", "Guided_H": "H", "Preserving_L": "L", "Preserving_L010": "U", "Preserving_L020": "V"}
CAEQ_ARMS = {v: k for k, v in FCNN_ARMS.items()}
DOSES = {"U": 0.1, "V": 0.2}
MAIN = ("Joint_J", "Guided_H", "Preserving_L")
L_ARMS = ("Preserving_L", "Preserving_L010", "Preserving_L020")
FAMILIES = {"minus_GAN_e": tuple((a, "GAN_e") for a in MAIN),
            "minus_Simulation": tuple((a, "Simulation") for a in MAIN),
            "minus_GAN_e_simDIFF": tuple((a, "GAN_e_simDIFF") for a in MAIN),
            "dose_minus_GAN_e_simDIFF": tuple((a, "GAN_e_simDIFF") for a in L_ARMS)}
GAN_STATUS = ("PASS", "H_DONOR_GATE_FAIL_RECORDED", "L_STRUCTURAL_GATE_FAIL")
CELL_STATUS = ("COMPLETE", "SKIPPED_L_GATE_FAIL")
read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis/run_clean_core_channels.py",
           ROOT / "models/cyclegan/GAN_check/analysis/run_matched_joint_paired_suite.py",
           ROOT / "models/off_guided_on/analysis/run_matched_off_guided_on_pilot.py",
           ROOT / "models/off_guided_on/analysis/run_matched_diff_preserving_on_pilot.py",
           ROOT / "models/off_guided_on/model.py", ROOT / "models/off_guided_on/diff_preserving.py",
           ROOT / "models/cyclegan/GAN_check/analysis/run_caeq_matched_regional_controls.py"]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def _recorded(hashes: dict, path) -> str:
  """Return the recorded digest of a path, matching keys by resolved path."""
  target = str(path.resolve())
  found = [v for k, v in hashes.items() if str(type(path)(k).resolve()) == target]
  require(len(found) == 1, f"no single recorded hash for {path}")
  return found[0]


def _core_banks(bid: str) -> dict:
  """Return the accepted core bank paths of a block, hash-checked."""
  caeq = core.CORE / bid / "caeq"
  accepted_core = read(caeq / "suite_export_acceptance.json")["artifact_sha256"]
  paths = {k: caeq / "banks" / f"{k}_input.npy" for k in ("S", "G", "K")}
  for path in paths.values():
    require(sha(path) == accepted_core[path.name], f"{bid}: core {path.name} changed")
  return paths


def freeze() -> None:
  """Write the generator launches (released contracts, clean inputs); CPU only."""
  from models.off_guided_on.diff_preserving import DiffPreservingConfig
  from models.off_guided_on.model import OffGuidedOnConfig
  require(not (CH / "launch.json").exists(), "channels already frozen")
  core_launch = read(core.CORE / "launch.json")
  report = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    gan = core.CORE / bid / "gan"
    gan_cfg = read(gan / "launch.json")
    require(gan_cfg["status"] == "CLEAN_CORE_GENERATOR_FROZEN", f"{bid}: core generator launch")
    banks = _core_banks(bid)
    donors = gan / "paired_donors.npz"
    membership = gan / "membership_labels.npz"
    require(sha(donors) == _recorded(gan_cfg["input_sha256"], donors), f"{bid}: core donors changed")
    require(sha(membership) == _recorded(gan_cfg["input_sha256"], membership), f"{bid}: core membership changed")
    # Leakage: donor groups and contents disjoint; simulation split disjoint.
    with np.load(donors) as d:
      dti, dvi, assigned = d["train_indices"], d["validation_indices"], d["assignment"]
    require(not np.intersect1d(dti, dvi).size and np.isin(assigned, dti).all(), f"{bid}: donor roles")
    with np.load(membership) as m:
      require(not np.intersect1d(m["train"], m["validation"]).size, f"{bid}: simulation split overlap")
    off_config = read(gan / "GAN_OFF/checkpoints/OFF_model_config.json")
    joint = copy.deepcopy(off_config)
    joint["in_channels"], joint["out_channels"] = 4, 4
    require(joint["g_sim_to_exp_arch"] == "resnet" and joint["exp_discriminator_view"] == "roi_mask"
            and joint["roi_noise_inject"] and float(joint["roi_noise_alpha"]) == 0.5 and int(joint["g_steps"]) == 2,
            f"{bid}: core OFF config is not the accepted paired recipe")
    normalised = _normalised_banks(bid, banks)
    common_inputs = {str(donors): sha(donors), str(membership): sha(membership)}
    contracts = {
        "J": {"joint_config": joint, "paths": {"noisy_pair": gan_cfg["paths"]["noisy_pair"]},
              "inputs": {gan_cfg["paths"]["noisy_pair"]: sha(gan_cfg["paths"]["noisy_pair"]),
                         str(gan / "GAN_OFF/checkpoints/OFF_model_config.json"):
                         sha(gan / "GAN_OFF/checkpoints/OFF_model_config.json")}},
        "H": {"model": OffGuidedOnConfig().to_dict(), "paths": {"source_O_bank": str(normalised["O"])},
              "inputs": {str(normalised["O"]): sha(normalised["O"]), str(normalised["s"]): sha(normalised["s"])}},
        "L": {"model": DiffPreservingConfig().to_dict(),
              "paths": {"source_S_bank": str(normalised["S"]), "source_O_bank": str(normalised["O"])},
              "inputs": {str(normalised["S"]): sha(normalised["S"]), str(normalised["O"]): sha(normalised["O"]),
                         str(normalised["s"]): sha(normalised["s"])}},
    }
    for name, contract in contracts.items():
      out = CH / bid / name
      out.mkdir(parents=True)
      (out / "paired_donors.npz").hardlink_to(donors)
      (out / "membership_labels.npz").hardlink_to(membership)
      payload = {"status": "CLEAN_CHANNELS_GENERATOR_FROZEN", "generator": name, "block": record,
                 "paths": contract["paths"], "source_sha256": code_hashes(),
                 "input_sha256": common_inputs | contract["inputs"] | {
                     str(out / "paired_donors.npz"): sha(donors), str(out / "membership_labels.npz"): sha(membership)}}
      for key in ("joint_config", "model"):
        if key in contract:
          payload[key] = contract[key]
      write(out / "launch.json", payload)
    report[bid] = {"donor_TRAIN": int(dti.size), "donor_VALIDATION": int(dvi.size),
                   "core_bank_sha256": {k: sha(p) for k, p in banks.items()}}
    print(f"[channels-freeze] {bid}: J/H/L launches written", flush=True)
  write(CH / "launch.json", {"status": "CLEAN_CHANNELS_FROZEN", "report": report,
                             "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in FAMILIES.items()},
                             "holm_scope": "per quantifier and endpoint; exact two-sided Wilcoxon, ten experiment means",
                             "core_launch_sha256": sha(core.CORE / "launch.json"), "source_sha256": code_hashes()})


def _normalised_banks(bid: str, banks: dict) -> dict:
  """Write the core Simulation and GAN_e banks divided by the GAN_e row OFF maximum (released training scale)."""
  out = CH / bid
  out.mkdir(parents=True, exist_ok=True)
  sim = np.load(banks["S"], mmap_mode="r")
  gan = np.load(banks["G"], mmap_mode="r")
  scale = np.empty(len(gan), dtype=np.float64)
  paths = {"S": out / "S_normalised.npy", "O": out / "O_normalised.npy", "s": out / "row_off_max.npy"}
  arrays = {k: np.lib.format.open_memmap(paths[k], mode="w+", dtype="float32", shape=gan.shape) for k in ("S", "O")}
  for start in range(0, len(gan), 256):
    sl = slice(start, min(start + 256, len(gan)))
    g, s_rows = np.asarray(gan[sl]), np.asarray(sim[sl])
    np.testing.assert_array_equal(g[:, 1], s_rows[:, 1])
    peak = np.hypot(g[:, 0, 0], g[:, 0, 1]).max(axis=1).astype(np.float64)  # MRSNet order: imag, real
    require(np.all(peak > 0) and np.isfinite(peak).all(), f"{bid}: zero OFF row")
    scale[sl] = peak
    arrays["O"][sl] = (g.astype(np.float64) / peak[:, None, None, None]).astype(np.float32)
    arrays["S"][sl] = (s_rows.astype(np.float64) / peak[:, None, None, None]).astype(np.float32)
  for array in arrays.values():
    array.flush()
  np.save(paths["s"], scale)
  return paths


def _set_aside(path) -> None:
  """Move a partial generator folder aside so a retry starts clean."""
  if path.exists():
    path.rename(path.with_name(f"{path.name}-partial-{time.time_ns()}"))


def gan(bid: str, generator: str) -> None:
  """Train one generator with the released training function (GPU, torch); gan_step.json is the step marker."""
  out = CH / bid / generator
  marker = out / "gan_step.json"
  if marker.is_file():
    return
  if generator == "J":
    from models.cyclegan.GAN_check.analysis import run_matched_joint_paired_suite as jp
    if not (out / "gan_pair_completion.json").is_file():
      _set_aside(out / "GAN_PAIR")
      jp.train_joint(out)
    status, detail = "PASS", read(out / "gan_pair_completion.json")["status"]
  else:
    from models.off_guided_on.analysis import run_matched_diff_preserving_on_pilot as lp
    from models.off_guided_on.analysis import run_matched_off_guided_on_pilot as hp
    module, folder, key, fail = ((hp, "OFF_GUIDED_ON", "donor_gate_pass", "H_DONOR_GATE_FAIL_RECORDED")
                                 if generator == "H" else
                                 (lp, "DIFF_PRESERVING_ON", "structural_gate_pass", "L_STRUCTURAL_GATE_FAIL"))
    done = out / "training_completion.json"
    if not done.is_file():
      _set_aside(out / folder)
      try:
        module.train(out)
      except RuntimeError as error:
        if not (done.is_file() and read(done)[key] is False and "gate" in str(error)):
          raise
        print(f"[channels-gan] {bid}/{generator}: released gate failed; recorded ({fail})", flush=True)
    status, detail = ("PASS" if read(done)[key] else fail), read(done)["status"]
  write(marker, {"status": status, "generator": generator, "training_status": detail})


def _open_bank(bid: str, letter: str):
  banks = CH / bid / "caeq/banks"
  banks.mkdir(parents=True, exist_ok=True)
  require(not (CH / bid / "caeq/launch.json").exists(), f"{bid}: banks already assembled; use a new root")
  return np.lib.format.open_memmap(banks / f"{letter}_input.npy", mode="w+", dtype="float32",
                                   shape=(10000, 2, 2, 2048))


def _export_joint(bid: str) -> dict:
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_matched_joint_paired_suite as jp
  from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import build_pairs
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass
  out = CH / bid / "J"
  cfg = jp.binding(out)
  generator, done = jp.load_joint_generator(out)
  base = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
    divisor = d["train_divisor"]
  sim = np.load(_core_banks(bid)["S"], mmap_mode="r")
  mask = mi.protected_mask(2048)
  bank = _open_bank(bid, "J")
  roi_error = 0.0
  with np.load(out / "paired_donors.npz") as donors:
    donor_off, donor_on = np.asarray(donors["scaled_off"]), np.asarray(donors["scaled_on"])
    assignment = np.asarray(donors["assignment"])
  for start in range(0, len(base), 64):
    sl = slice(start, min(start + 64, len(base)))
    native = np.asarray(base[sl])
    d = divisor[sl]
    np.testing.assert_array_equal(
        mi._mrsnet_order((native.astype(np.float64) / d[:, None, None, None]).astype(np.float32)), sim[sl])
    scaled, scalar = mi.finalise_pair(native, mask, False)
    with torch.no_grad():
      generated = generator(torch.from_numpy(jp.pack_pair(scaled)).to("cuda")).cpu().numpy().astype(np.float32)
    pair = jp.unpack_pair(generated) * scalar[:, None, None, None]
    rows_off = np.ascontiguousarray(donor_off[assignment[sl]])
    rows_on = np.ascontiguousarray(donor_on[assignment[sl]])
    built = build_pairs(native, rows_on, rows_off, pair[:, 1], pair[:, 0])["P"]
    with torch.no_grad():
      hp_off = _highpass(torch.from_numpy(rows_off), 33).numpy()
      hp_on = _highpass(torch.from_numpy(rows_on), 33).numpy()
    expected = native.copy()
    expected[:, 0] += np.float32(0.5) * hp_off
    expected[:, 1] += np.float32(0.5) * hp_on
    roi_error = max(roi_error, float(np.max(np.abs(built[..., mask] - expected[..., mask]))))
    bank[sl] = mi._mrsnet_order((built.astype(np.float64) / d[:, None, None, None]).astype(np.float32))
    require(np.isfinite(bank[sl]).all(), f"{bid}/J: nonfinite input")
  bank.flush()
  require(roi_error == 0.0, f"{bid}/J: ROI construction mismatch {roi_error}")
  return {"ROI_formula_max_difference": roi_error, "checkpoint_sha256": done["checkpoint_sha256"],
          "scaling": "core matched divisor"}


def _export_guided(bid: str) -> dict:
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.off_guided_on.analysis import run_matched_off_guided_on_pilot as hp
  from models.off_guided_on.model import OffGuidedOnGAN
  out = CH / bid / "H"
  cfg = hp.binding(out)
  done = read(out / "training_completion.json")
  checkpoint = done["checkpoint"]
  require(sha(checkpoint) == done["checkpoint_sha256"], f"{bid}/H: checkpoint changed")
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  require(int(payload["epoch"]) == hp.EPOCHS, f"{bid}/H: export requires fixed epoch 50")
  model = OffGuidedOnGAN.from_checkpoint(payload, torch.device("cuda"))
  model.eval()
  normal = np.load(cfg["paths"]["source_O_bank"], mmap_mode="r")
  source = np.load(_core_banks(bid)["G"], mmap_mode="r")
  scale = np.load(CH / bid / "row_off_max.npy")
  bank = _open_bank(bid, "H")
  rng = np.random.default_rng(int(cfg["block"]["generator_seed"]) ^ 20261110)
  off_gap = identity = on_max = 0.0
  with torch.no_grad():
    for start in range(0, len(source), 64):
      idx = np.arange(start, min(start + 64, len(source)))
      canonical = hp._canonical_rows(source, idx)
      off_norm = hp._canonical_rows(normal, idx)[:, 0]
      z = rng.normal(size=(len(idx), model.cfg.latent_dim)).astype(np.float32)
      on, diff = model.generate(torch.from_numpy(off_norm).to("cuda"), torch.from_numpy(z).to("cuda"))
      on_np, diff_np = on.cpu().numpy().astype(np.float32), diff.cpu().numpy().astype(np.float32)
      identity = max(identity, float(np.max(np.abs((on_np - off_norm) - diff_np))))
      on_max = max(on_max, float(np.max(np.abs(on_np))))
      generated = canonical.copy()
      generated[:, 1] = (canonical[:, 0].astype(np.float64)
                         + scale[idx, None, None] * diff_np.astype(np.float64)).astype(np.float32)
      bank[idx] = mi._mrsnet_order(generated)
      off_gap = max(off_gap, float(np.max(np.abs(bank[idx, 0] - source[idx, 0]))))
  bank.flush()
  require(off_gap == 0.0, f"{bid}/H: export changed OFF")
  require(identity <= 4 * np.finfo(np.float32).eps, f"{bid}/H: ON - OFF differs from DIFF")
  require(np.isfinite(np.load(CH / bid / "caeq/banks/H_input.npy", mmap_mode="r")).all() and on_max <= 4.0,
          f"{bid}/H: unsafe ON range {on_max}")
  return {"OFF_max_difference": off_gap, "ON_minus_OFF_vs_DIFF": identity, "normalised_ON_absolute_max": on_max,
          "donor_gate_pass": bool(done["donor_gate_pass"]), "final_validation": done["final_validation"],
          "checkpoint_sha256": done["checkpoint_sha256"], "OFF": "core GAN_e OFF, bitwise"}


def _export_preserving(bid: str) -> dict:
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.off_guided_on.analysis import run_matched_diff_preserving_on_pilot as lp
  from models.off_guided_on.diff_preserving import DiffPreservingOffGuidedOnGAN
  out = CH / bid / "L"
  cfg = lp.binding(out)
  done = read(out / "training_completion.json")
  require(done["structural_gate_pass"], f"{bid}/L: structural gate failed")
  require(sha(done["checkpoint"]) == done["checkpoint_sha256"], f"{bid}/L: checkpoint changed")
  payload = torch.load(done["checkpoint"], map_location="cpu", weights_only=False)
  require(int(payload["epoch"]) == lp.EPOCHS, f"{bid}/L: export requires fixed epoch 50")
  model = DiffPreservingOffGuidedOnGAN.from_checkpoint(payload, torch.device("cuda"))
  model.eval()
  core_banks = _core_banks(bid)
  source = np.load(core_banks["S"], mmap_mode="r")
  reference = np.load(core_banks["G"], mmap_mode="r")
  normal_s = np.load(cfg["paths"]["source_S_bank"], mmap_mode="r")
  normal_o = np.load(cfg["paths"]["source_O_bank"], mmap_mode="r")
  scale = np.load(CH / bid / "row_off_max.npy")
  simdiff = np.load(core_banks["K"], mmap_mode="r")
  banks = {letter: _open_bank(bid, letter) for letter in ("L", "U", "V")}
  rng = np.random.default_rng(int(cfg["block"]["generator_seed"]) ^ 20261110)
  mask = mi.protected_mask(2048)
  stats = {"OFF_max_difference": 0.0, "protected_DIFF_max_difference": 0.0, "residual_absolute_max": 0.0,
           "ratio_max_deviation_from_one": 0.0, "dose0_vs_core_simDIFF_ON_max_difference": 0.0, "ON_absolute_max": 0.0}
  with torch.no_grad():
    for start in range(0, len(reference), 64):
      idx = np.arange(start, min(start + 64, len(reference)))
      canonical = lp._canonical_rows(reference, idx)
      base_diff, ratios, _ = lp._scaled_source_diff_rows(source, reference, idx, chunk_size=64)
      off_norm = lp._canonical_rows(normal_o, idx)[:, 0]
      base_norm, _, _ = lp._scaled_source_diff_rows(normal_s, normal_o, idx, chunk_size=64)
      z = rng.normal(size=(len(idx), model.cfg.latent_dim)).astype(np.float32)
      _, diff, residual = model.generate(torch.from_numpy(off_norm).to("cuda"),
                                          torch.from_numpy(base_norm).to("cuda"), torch.from_numpy(z).to("cuda"))
      residual_np = residual.cpu().numpy().astype(np.float32)
      diff_np = diff.cpu().numpy().astype(np.float32)
      stats["ratio_max_deviation_from_one"] = max(stats["ratio_max_deviation_from_one"],
                                                  float(np.max(np.abs(ratios.astype(np.float64) - 1))))
      stats["protected_DIFF_max_difference"] = max(stats["protected_DIFF_max_difference"],
                                                   float(np.max(np.abs(diff_np[..., mask] - base_norm[..., mask]))))
      stats["residual_absolute_max"] = max(stats["residual_absolute_max"], float(np.max(np.abs(residual_np))))
      dose0 = canonical[:, 0] + base_diff
      core_k = lp._canonical_rows(simdiff, idx)
      np.testing.assert_array_equal(core_k[:, 0], canonical[:, 0])
      stats["dose0_vs_core_simDIFF_ON_max_difference"] = max(
          stats["dose0_vs_core_simDIFF_ON_max_difference"], float(np.max(np.abs(dose0 - core_k[:, 1]))))
      for letter, alpha in (("L", 1.0), ("U", DOSES["U"]), ("V", DOSES["V"])):
        generated = canonical.copy()
        generated[:, 1] = (canonical[:, 0].astype(np.float64) + base_diff
                           + alpha * scale[idx, None, None] * residual_np.astype(np.float64)).astype(np.float32)
        banks[letter][idx] = mi._mrsnet_order(generated)
        stats["ON_absolute_max"] = max(stats["ON_absolute_max"], float(np.max(
            np.abs(generated[:, 1]) / scale[idx, None, None])))
        stats["OFF_max_difference"] = max(stats["OFF_max_difference"],
                                          float(np.max(np.abs(banks[letter][idx, 0] - reference[idx, 0]))))
  for array in banks.values():
    array.flush()
  eps = np.finfo(np.float32).eps
  require(stats["OFF_max_difference"] == 0.0, f"{bid}/L: export changed OFF")
  require(stats["protected_DIFF_max_difference"] <= 4 * eps, f"{bid}/L: protected DIFF changed")
  require(stats["residual_absolute_max"] <= model.cfg.residual_scale + 4 * eps, f"{bid}/L: residual bound")
  require(stats["ratio_max_deviation_from_one"] <= 1e-6, f"{bid}/L: S and GAN_e ON lanes differ in scale")
  require(stats["dose0_vs_core_simDIFF_ON_max_difference"] <= 1e-5, f"{bid}/L: dose 0 differs from core simDIFF")
  require(stats["ON_absolute_max"] <= 4.0, f"{bid}/L: unsafe ON range (relative to the row OFF maximum)")
  return stats | {"doses": {"L": 1.0} | DOSES, "checkpoint_sha256": done["checkpoint_sha256"],
                  "OFF": "core GAN_e OFF, bitwise"}


def export(bid: str, generator: str) -> None:
  """Bank(s) of one generator; the export receipt is written last (step done-marker)."""
  receipt = CH / bid / "caeq/banks" / f"{generator}_export.json"
  if receipt.is_file():
    return
  if read(CH / bid / generator / "gan_step.json")["status"] == "L_STRUCTURAL_GATE_FAIL":
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write(receipt, {"status": "CLEAN_CHANNELS_EXPORT_SKIPPED", "generator": generator, "bank_sha256": {},
                    "report": {"skipped": "L structural gate failed; L/U/V not exported"}})
    return
  report = {"J": _export_joint, "H": _export_guided, "L": _export_preserving}[generator](bid)
  letters = ("L", "U", "V") if generator == "L" else (generator,)
  write(receipt, {"status": "CLEAN_CHANNELS_EXPORT_ACCEPTED", "generator": generator, "report": report,
                  "bank_sha256": {f"{x}_input.npy": sha(CH / bid / "caeq/banks" / f"{x}_input.npy") for x in letters}})
  print(f"[channels-export] {bid}/{generator}: {report}", flush=True)


def assemble(bid: str) -> None:
  """CAEQ launch and FCNN cells of one block; acceptance (done-marker) written last."""
  import fcntl
  caeq = CH / bid / "caeq"
  require(not (caeq / "suite_export_acceptance.json").exists(), f"{bid}: already assembled")
  record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
  core_caeq = core.CORE / bid / "caeq"
  exported = {}
  for generator in GENERATORS:
    exported |= read(caeq / "banks" / f"{generator}_export.json")["bank_sha256"]
  for name, digest in exported.items():
    require(sha(caeq / "banks" / name) == digest, f"{bid}: {name} changed after export")
  for name in ("full_target.npy", "labels_sum.npy"):
    if not (caeq / "banks" / name).exists():
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
  for name in ("membership_labels.npz", "benchmark_native.npz"):
    shutil.copyfile(core_caeq / name, caeq / name)
  if not (CH / bid / "phantom_full.npy").exists():
    (CH / bid / "phantom_full.npy").hardlink_to(core.CORE / bid / "phantom_full.npy")
  artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir()) if p.suffix == ".npy"}
  inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
  inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
  inputs[str(CH / bid / "phantom_full.npy")] = sha(CH / bid / "phantom_full.npy")
  available = {k: v for k, v in CAEQ_ARMS.items() if f"{k}_input.npy" in exported}
  write(caeq / "launch.json", {"status": "CLEAN_CHANNELS_CAEQ_FROZEN", "block": record, "arms": available,
                               "source_sha256": code_hashes(), "input_sha256": inputs})
  fcnn_root = CH / "fcnn"
  fcnn_root.mkdir(exist_ok=True)
  with (fcnn_root / "launch.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    path = fcnn_root / "launch.json"
    launch = read(path) if path.is_file() else {
        "status": "CLEAN_CHANNELS_FCNN", "acquisitions": ["edit_off", "edit_on"], "datatypes": ["imaginary", "real"],
        "source_sha256": code_hashes(), "cells": {}}
    for arm, letter in FCNN_ARMS.items():
      if f"{letter}_input.npy" not in exported:
        continue
      paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": caeq / "banks/labels_sum.npy",
               "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
               "phantom": CH / bid / "phantom_full.npy"}
      launch["cells"][f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                         "sha256": {k: sha(v) for k, v in paths.items()},
                                         "seeds": {"initialisation": record["quantifier_initialisation_seeds"],
                                                   "shuffle": record["quantifier_shuffle_seeds"]}}
    (fcnn_root / bid).mkdir(parents=True, exist_ok=True)
    write(path, launch)
  write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CHANNELS_BANKS_ACCEPTED", "artifact_sha256": artifacts,
                                                "skipped_arms": sorted(set(CAEQ_ARMS) - set(available)),
                                                "exports": {g: read(caeq / "banks" / f"{g}_export.json")["report"]
                                                            for g in GENERATORS}})
  print(f"[channels-assemble] {bid}: {sorted(artifacts)}", flush=True)


def _skipped(bid: str, letter: str) -> bool:
  """Whether an arm of a block was skipped (failed L gate)."""
  return letter in read(CH / bid / "caeq/suite_export_acceptance.json")["skipped_arms"]


def _check_environment(core_env) -> None:
  """Fail unless TensorFlow, Keras and NumPy equal the versions of the core fits."""
  import tensorflow as tf
  env = read(core_env)
  have = {"tensorflow": tf.__version__, "keras": tf.keras.__version__, "numpy": np.__version__}
  want = {k: env[k] for k in have}
  require(have == want, f"TF environment differs from the core ({core_env}): {have} != {want}")


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit from the core block's initial weights; cell_status.json is the step marker."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  cell = CH / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  if _skipped(bid, FCNN_ARMS[arm]):
    write(cell / "cell_status.json", {"status": "SKIPPED_L_GATE_FAIL"})
    return
  _check_environment(core.CORE / "fcnn/tensorflow_environment.json")
  own = CH / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  if not (cell / "evaluation_completion.json").is_file():
    attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
    attempt.mkdir()
    fcnn.run_cell(CH / "fcnn", bid, arm, repeat, attempt)
  require((cell / "evaluation_completion.json").is_file(), f"{cell}: no evaluation")
  write(cell / "cell_status.json", {"status": "COMPLETE"})


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation from the core block's initial weights."""
  require(letter in CAEQ_ARMS, f"unknown channel CAEQ arm {letter}")
  status = CH / bid / "caeq/cell_status" / f"{letter}_Q{repeat}.json"
  if _skipped(bid, letter):
    write(status, {"status": "SKIPPED_L_GATE_FAIL"})
    return
  _check_environment(core.CORE / bid / "caeq/tensorflow_environment.json")
  own = CH / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  folder = CH / bid / "caeq/CAEQ" / f"Q{repeat}" / letter
  if not (folder / "evaluation_completion.json").is_file():
    core.caeq_cell(CH, bid, letter, repeat)
  require((folder / "evaluation_completion.json").is_file(), f"{folder}: no evaluation")
  write(status, {"status": "COMPLETE"})


def core_cells() -> list:
  """Core S, G and K evaluation files (FCNN and CAEQ) the channel contrasts compare against."""
  base = "outputs/cycle_gan_run/clean_core_20261130_v1"
  out = []
  for b in core.BLOCKS:
    for q in core.REPEATS:
      out += [f"{base}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json" for arm in ("Simulation", "GAN_e", "GAN_e_simDIFF")]
      out += [f"{base}/{b}/caeq/CAEQ/Q{q}/{x}/evaluation_completion.json" for x in ("S", "G", "K")]
  return out


def analyse() -> None:
  """Channel arms against GAN_e, Simulation and GAN_e_simDIFF; one Holm family per quantifier."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  require(sha(draws_path) == read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name], "draws")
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

  missing = [str(p) for p in core_cells() if not (ROOT / p).is_file()]
  require(not missing, f"core cells incomplete: {missing[:3]} ... ({len(missing)})")
  skipped = {b: read(CH / b / "caeq/suite_export_acceptance.json")["skipped_arms"] for b in core.BLOCKS}
  dropped = sorted({CAEQ_ARMS[x] for v in skipped.values() for x in v})
  by = {}
  for arm, letter in (("Simulation", "S"), ("GAN_e", "G"), ("GAN_e_simDIFF", "K")):
    by["FCNN_" + arm], by["CAEQ_" + arm] = fcnn(core.CORE, arm), caeq(core.CORE, letter)
  for arm, letter in FCNN_ARMS.items():
    if arm not in dropped:
      by["FCNN_" + arm], by["CAEQ_" + arm] = fcnn(CH, arm), caeq(CH, letter)
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for here, there in ((CH / "fcnn" / b, core.CORE / "fcnn" / b), (CH / b / "caeq", core.CORE / b / "caeq")):
        name = f"Q{q}_initial_weights.json"
        require(read(here / name)["sha256"] == read(there / name)["sha256"], f"{here}/{name}: differs from core")
  families = {f"{q}_{name}": [(f"{q}_{a}", f"{q}_{c}") for a, c in pairs if a not in dropped]
              for q in ("FCNN", "CAEQ") for name, pairs in FAMILIES.items()}
  families = {k: v for k, v in families.items() if v}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  diagnostics = {b: read(CH / b / "caeq/suite_export_acceptance.json")["exports"] for b in core.BLOCKS}
  out = CH / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CHANNELS_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "endpoints": "GABA MAE primary; per-metabolite next; 5-met MAE secondary; GABA slope in the "
                                      "common slope analysis",
                         "generator_diagnostics": diagnostics,
                         "skipped_arms_by_block": skipped, "dropped_arms": dropped,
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
  # GABA MAE is the primary endpoint on these phantoms, then the other metabolites, then 5-met (secondary);
  # the GABA slope is computed for all arms by the common slope analysis from the same prediction files.
  order = ("GABA", "Cr", "Gln", "Glu", "NAA", "5met")
  for endpoint in order:
    for r in rows:
      if r[1] == endpoint:
        print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "gan", "export", "assemble", "fcnn", "caeq", "analyse"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--generator", choices=GENERATORS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze()
  elif args.stage == "gan":
    gan(args.block, args.generator)
  elif args.stage == "export":
    export(args.block, args.generator)
  elif args.stage == "assemble":
    assemble(args.block)
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  else:
    analyse()
