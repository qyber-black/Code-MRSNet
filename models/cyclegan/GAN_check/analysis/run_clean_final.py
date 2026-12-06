#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Final stage of the clean MIDL rerun: selected configurations retrained on 100K simulations.

Every 10K construction that can be selected has a 100K counterpart built by the same
row-level functions (verify-10k checks them against the frozen 10K banks):

  core      Simulation S, Paste_e P, GAN_e G, Paste_e_simDIFF Q, GAN_e_simDIFF K,
            Simulation_ROI B, Paste_ROI E (run_clean_core.banks construction)
  controls  Synthetic_outer X (Gaussian outside), Texture_only T
            (run_fcnn_matched_regional_controls.build_banks, chunks of 128, its noise seed)
  outside   Smooth_outer M (run_clean_core_outside.build_block, chunks of 256, its seed)
  residual  Residual_outer R (run_clean_core_residual: real-part LCModel residual, its donor
            rule on the 100K donor assignment, its library)
  width     Simulation_W05/W15/W20 and Paste_e_W05/W15/W20 (run_clean_core_width: the S or P
            bank, the full target and the phantom input masked to the width; own sub-root)
  channels  Joint_J J, Guided_H H, Preserving_L L and doses Preserving_L010 U,
            Preserving_L020 V (run_clean_core_channels exports). The block's generators
            trained at 10K (core OFF generator, J, H, L) are applied to the 100K rows; no
            generator is retrained. The latent streams use the 10K seeds and continue over
            the 100K rows.

Matched design as at 10K: the run c divisor rule (the core block's pair0 ratios, factors
drawn with replacement, split seed; the Simulation bank equals run c's byte for byte),
the core block's records, seeds and initial weights, the 144 phantom inputs and benchmark
of the core, donor assignment over the 100K rows from the block's DONOR_TRAIN donors, the
mean simulated OFF over the 100K TRAIN rows. Shared parts are checked byte for byte where
the 10K construction defines them; done markers are written last; receipts carry code and
error-file hashes; Holm families have at most three contrasts.

Stages
  select      apply clean_selection_rule_v2.json (sha256 checked): per quantifier the 10K
              arm with the lowest experiment-weighted GABA MAE, and the arm whose GABA slope
              is closest to 1 if different; ties within 0.001 MAE / 0.01 slope prefer the
              simpler arm. Writes selection.json with every arm's GABA MAE, slope, 5-met MAE.
  freeze      splits, divisors, Simulation/ROI banks, targets, phantom inputs, donor
              assignment, mean OFF (CPU)
  banks       the selected arms' 100K banks and the CAEQ/FCNN launches (GPU for generators)
  fcnn, caeq  one fit and official benchmark evaluation; FCNN Simulation is run c
  analyse     GABA first: selected 100K arms against the 100K Simulation baseline, GABA
              slopes, training-free references (the sim2real networks are compared separately)
  invivo      descriptive, no ground truth: each block's final models on that block's Big
              GABA TE 68 ms VALIDATION donors only, input built as the phantom inputs
  verify-10k  rebuild every 10K bank with these functions from the core 10K inputs and
              compare with the frozen 10K banks (no output written)

  --test-rows N   freeze and banks of the first N rows into --root (code test, never the record)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
FINAL = ROOT / "outputs/cycle_gan_run/clean_final_100k_v1"
RUNS = ROOT / "outputs/cycle_gan_run"
CONTROLS = RUNS / "clean_core_controls_20261130_v1"
OUTSIDE = RUNS / "clean_core_outside_20261201_v1"
WIDTH = RUNS / "clean_core_width_20261201_v1"
RESIDUAL = RUNS / "clean_core_residual_20261201_v1"
CHANNELS = RUNS / "clean_core_channels_20261201_v1"
RUNC = "RunC_2Hz_100k"
SIM100K = ("data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/2.0/"
           "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/100000-1")
SELECTION_RULE = RUNS / "clean_selection_rule_v2.json"
SELECTION_RULE_SHA256 = "427c9652e5f30bef1ae74b81c63fcd44a22d6596bcac7bb8109ff1612032a070"
CORE_LETTERS = {"Simulation": "S", "Paste_e": "P", "GAN_e": "G", "Paste_e_simDIFF": "Q", "GAN_e_simDIFF": "K",
                "Simulation_ROI": "B", "Paste_ROI": "E"}
CONTROL_LETTERS = {"Synthetic_outer": "X", "Texture_only": "T", "Smooth_outer": "M", "Residual_outer": "R"}
CHANNEL_LETTERS = {"Joint_J": "J", "Guided_H": "H", "Preserving_L": "L", "Preserving_L010": "U",
                   "Preserving_L020": "V"}
LETTERS = CORE_LETTERS | CONTROL_LETTERS | CHANNEL_LETTERS
WIDTHS = ("W05", "W15", "W20")
DOSES = {"L": 1.0, "U": 0.1, "V": 0.2}
COMPLEXITY = {"Simulation": 0, "Texture_only": 1, "Synthetic_outer": 1, "Smooth_outer": 1, "Residual_outer": 1,
              "Paste": 2, "GAN_e_simDIFF": 5, "GAN_e": 4, "Preserving_L": 6, "Guided_H": 6, "Joint_J": 6}
LCMODEL_INPUTS = ROOT.parent / "inputs/lcmodel_results"
read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_final.py", "run_clean_core_controls.py", "run_clean_core_outside.py", "run_clean_core_residual.py",
      "run_clean_core_width.py", "run_clean_core_channels.py", "run_fcnn_matched_regional_controls.py",
      "analyse_clean_gaba_slopes.py", "compare_clean_references.py")]
  return core.code_hashes() | {str(p): sha(p) for p in extra if p.is_file()}


def split_arm(arm: str) -> tuple[str, str]:
  """Return the width sub-root (or '') and the bank letter of an arm name."""
  for w in WIDTHS:
    if arm.endswith("_" + w):
      base = arm[: -len(w) - 1]
      require(base in ("Simulation", "Paste_e"), f"no width construction for {arm}")
      return w, CORE_LETTERS[base]
  require(arm in LETTERS, f"no 100K construction for {arm}")
  return "", LETTERS[arm]


def complexity(name: str) -> int:
  """Rank of an arm by learned components (simpler first)."""
  base = name.split("_", 1)[1]
  for key in sorted(COMPLEXITY, key=len, reverse=True):
    if base.startswith(key):
      return COMPLEXITY[key]
  return 9


def letters_needed(arms: list[str]) -> set:
  """Bank letters to build for a set of arm names, with their construction dependencies."""
  letters = {"S"}
  for arm in arms:
    letters.add(split_arm(arm)[1])
  if letters & {"Q", "E", "X", "T", "M", "R"}:
    letters.add("P")
  if letters & {"L", "U", "V"}:
    letters |= {"L", "U", "V", "K"}
  if letters & {"K", "H", "L", "U", "V"}:
    letters.add("G")
  return letters


# ---------------------------------------------------------------------------- row constructions

def core_rows(z, d, donor_rows, mean_off, generator, mask, want):
  """Paste_e, GAN_e, simulated-DIFF and Paste_ROI rows (MRSNet order) as run_clean_core.banks."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass
  texture = _highpass(torch.from_numpy(donor_rows), 33).numpy()
  roi = z[:, 0] + np.float32(0.5) * texture
  fills = {"P": z[:, 0] + donor_rows - mean_off[None]}
  if want & {"G", "K", "H", "L", "U", "V"}:
    network_input, network_scale = mi.finalise_pair(z, mask, False)
    with torch.no_grad():
      generated = generator(torch.from_numpy(network_input[:, 0]).to("cuda")).cpu().numpy()
    fills["G"] = mi.restore_gan_acquisition(generated.astype(np.float32), network_scale)
  made = {}
  for letter, fill in fills.items():
    raw = z.copy()
    raw[:, 0] = np.where(mask[None, None], roi, fill)
    made[letter] = mi._mrsnet_order((raw.astype(np.float64) / d[:, None, None, None]).astype(np.float32))
    raw_sd = raw.copy()
    raw_sd[:, 1] = raw[:, 0] + (z[:, 1] - z[:, 0])
    sd = {"P": "Q", "G": "K"}[letter]
    made[sd] = mi._mrsnet_order((raw_sd.astype(np.float64) / d[:, None, None, None]).astype(np.float32))
    np.testing.assert_array_equal(made[sd][:, 0], made[letter][:, 0])
  made["E"] = np.where(mask, made["P"], np.float32(0))
  if "G" in made:
    require(np.array_equal(made["E"], np.where(mask, made["G"], np.float32(0))), "masked Paste differs from CycleGAN")
  return made


def control_rows(s, p, rng, roi):
  """Synthetic_outer and Texture_only rows (build_banks of run_fcnn_matched_regional_controls, chunk of 128)."""
  from models.cyclegan.GAN_check.analysis import run_fcnn_matched_regional_controls as regional
  np.testing.assert_array_equal(s[:, 1], p[:, 1])
  sim_off, paste_off = s[:, 0], p[:, 0]
  reference = sim_off[..., ~roi].astype(np.float64)
  power = regional.rms(paste_off[..., ~roi].astype(np.float64) - reference)
  noise = rng.standard_normal(reference.shape, dtype=np.float64)
  noise -= noise.mean(axis=2, keepdims=True)
  noise *= (power / regional.rms(noise))[:, None, None]
  texture = np.array(s, copy=True)
  texture[:, 0][..., roi] = paste_off[..., roi]
  synthetic = texture.copy()
  synthetic[:, 0][..., ~roi] = (reference + noise).astype(np.float32)
  np.testing.assert_array_equal(texture[:, 0][..., ~roi], sim_off[..., ~roi])
  return synthetic, texture


def smooth_rows(s, p, rng, roi):
  """Smooth_outer rows (run_clean_core_outside.build_block, chunk of 256)."""
  outside = np.flatnonzero(~roi)
  x = np.linspace(-1.0, 1.0, outside.size)
  basis = np.stack([x ** k for k in range(4)])

  def rms(values):
    return np.sqrt(np.mean(values[:, 0] ** 2 + values[:, 1] ** 2, axis=1))

  np.testing.assert_array_equal(s[:, 1], p[:, 1])
  reference = s[:, 0][..., outside].astype(np.float64)
  power = rms(p[:, 0][..., outside].astype(np.float64) - reference)
  coefficients = rng.standard_normal((len(s), 2, 4))
  baseline = coefficients @ basis
  baseline -= baseline.mean(axis=2, keepdims=True)
  baseline *= (power / rms(baseline))[:, None, None]
  row = np.array(s, copy=True)
  row[:, 0][..., roi] = p[:, 0][..., roi]
  row[:, 0][..., outside] = (reference + baseline).astype(np.float32)
  return row


def joint_rows(native, d, rows_on, rows_off, generator, mask):
  """Joint_J rows (run_clean_core_channels._export_joint, chunk of 64)."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_matched_joint_paired_suite as jp
  from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import build_pairs
  scaled, scalar = mi.finalise_pair(native, mask, False)
  with torch.no_grad():
    generated = generator(torch.from_numpy(jp.pack_pair(scaled)).to("cuda")).cpu().numpy().astype(np.float32)
  pair = jp.unpack_pair(generated) * scalar[:, None, None, None]
  built = build_pairs(native, rows_on, rows_off, pair[:, 1], pair[:, 0])["P"]
  return mi._mrsnet_order((built.astype(np.float64) / d[:, None, None, None]).astype(np.float32))


def _normalised(g, s=None):
  """Row OFF maximum of GAN_e rows (MRSNet order) and the rows divided by it (float32), as _normalised_banks."""
  peak = np.hypot(g[:, 0, 0], g[:, 0, 1]).max(axis=1).astype(np.float64)
  require(np.all(peak > 0) and np.isfinite(peak).all(), "zero OFF row")
  o = (g.astype(np.float64) / peak[:, None, None, None]).astype(np.float32)
  sn = None if s is None else (s.astype(np.float64) / peak[:, None, None, None]).astype(np.float32)
  return peak, o, sn


def guided_rows(g, model, rng):
  """Guided_H rows (run_clean_core_channels._export_guided, chunk of 64)."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.off_guided_on.analysis import run_matched_off_guided_on_pilot as hp
  idx = np.arange(len(g))
  peak, normal, _ = _normalised(g)
  canonical = hp._canonical_rows(g, idx)
  off_norm = hp._canonical_rows(normal, idx)[:, 0]
  z = rng.normal(size=(len(idx), model.cfg.latent_dim)).astype(np.float32)
  with torch.no_grad():
    _, diff = model.generate(torch.from_numpy(off_norm).to("cuda"), torch.from_numpy(z).to("cuda"))
  diff_np = diff.cpu().numpy().astype(np.float32)
  generated = canonical.copy()
  generated[:, 1] = (canonical[:, 0].astype(np.float64) + peak[:, None, None] * diff_np.astype(np.float64)).astype(
      np.float32)
  out = mi._mrsnet_order(generated)
  require(np.array_equal(out[:, 0], g[:, 0]), "H changed OFF")
  return out


def preserving_rows(s, g, k, model, rng, mask):
  """Preserving_L and dose rows (run_clean_core_channels._export_preserving, chunk of 64)."""
  import torch

  from models.cyclegan import matched_inputs as mi
  from models.off_guided_on.analysis import run_matched_diff_preserving_on_pilot as lp
  idx = np.arange(len(g))
  peak, normal_o, normal_s = _normalised(g, s)
  canonical = lp._canonical_rows(g, idx)
  base_diff, ratios, _ = lp._scaled_source_diff_rows(s, g, idx, chunk_size=64)
  off_norm = lp._canonical_rows(normal_o, idx)[:, 0]
  base_norm, _, _ = lp._scaled_source_diff_rows(normal_s, normal_o, idx, chunk_size=64)
  z = rng.normal(size=(len(idx), model.cfg.latent_dim)).astype(np.float32)
  with torch.no_grad():
    _, _, residual = model.generate(torch.from_numpy(off_norm).to("cuda"), torch.from_numpy(base_norm).to("cuda"),
                                    torch.from_numpy(z).to("cuda"))
  residual_np = residual.cpu().numpy().astype(np.float32)
  require(float(np.max(np.abs(ratios.astype(np.float64) - 1))) <= 1e-6, "S and GAN_e ON lanes differ in scale")
  core_k = lp._canonical_rows(k, idx)
  require(float(np.max(np.abs(canonical[:, 0] + base_diff - core_k[:, 1]))) <= 1e-5, "dose 0 differs from simDIFF")
  out = {}
  for letter, alpha in DOSES.items():
    generated = canonical.copy()
    generated[:, 1] = (canonical[:, 0].astype(np.float64) + base_diff
                       + alpha * peak[:, None, None] * residual_np.astype(np.float64)).astype(np.float32)
    out[letter] = mi._mrsnet_order(generated)
    require(np.array_equal(out[letter][:, 0], g[:, 0]), "L changed OFF")
  return out


def channel_models(bid: str, letters: set) -> dict:
  """Load the block's 10K channel generators (no retraining) with their latent random generators."""
  import importlib

  import torch
  out = {}
  if "J" in letters:
    from models.cyclegan.GAN_check.analysis import run_matched_joint_paired_suite as jp
    jp.binding(CHANNELS / bid / "J")
    out["J"] = jp.load_joint_generator(CHANNELS / bid / "J")[0]
  for key, module, model_module, cls in (
      ("H", "run_matched_off_guided_on_pilot", "models.off_guided_on.model", "OffGuidedOnGAN"),
      ("L", "run_matched_diff_preserving_on_pilot", "models.off_guided_on.diff_preserving",
       "DiffPreservingOffGuidedOnGAN")):
    if key not in letters:
      continue
    runner = importlib.import_module(f"models.off_guided_on.analysis.{module}")
    cfg = runner.binding(CHANNELS / bid / key)
    done = read(CHANNELS / bid / key / "training_completion.json")
    require(sha(done["checkpoint"]) == done["checkpoint_sha256"], f"{bid}/{key}: checkpoint changed")
    if key == "L":
      require(done["structural_gate_pass"], f"{bid}/L: structural gate failed at 10K; no L construction")
    payload = torch.load(done["checkpoint"], map_location="cpu", weights_only=False)
    model = getattr(importlib.import_module(model_module), cls).from_checkpoint(payload, torch.device("cuda"))
    model.eval()
    out[key] = (model, np.random.default_rng(int(cfg["block"]["generator_seed"]) ^ 20261110),
                done["checkpoint_sha256"])
  return out


# ---------------------------------------------------------------------------- selection

def select() -> None:
  """Apply the selection rule v2 to every complete 10K arm."""
  from models.cyclegan.GAN_check.analysis import analyse_clean_gaba_slopes as slopes
  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups
  require(sha(SELECTION_RULE) == SELECTION_RULE_SHA256, "selection rule changed")
  out = FINAL / "selection.json"
  require(not out.exists(), "selection already made")
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = [str(i) for i in native["ids"]], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  experiment_of = {s: g for g, members in groups.GROUPS.items() for s in members}
  exps = np.array([experiment_of[s] for s in series])
  labels = sorted(set(exps))
  arms = {}
  for name, rows in slopes.registry().items():
    if rows is None:
      continue
    err = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in rows])
    exp_means = np.stack([err[:, :, exps == e].mean(axis=(0, 1, 2)) for e in labels])
    st = np.stack([np.stack([slopes.stats(slopes.predictions(f, truth), truth[:, 1], exps, labels, True)
                             for f in row]) for row in rows])
    arms[name] = {"GABA_MAE": float(exp_means[:, 2].mean()), "five_metabolite_MAE": float(exp_means[:, 0].mean()),
                  "GABA_slope": float(slopes.slope_of(st.sum(axis=2)).mean())}
  chosen = {}
  for q in ("FCNN", "CAEQ"):
    pool = {k: v for k, v in arms.items() if k.startswith(q + "_")}
    best = min(v["GABA_MAE"] for v in pool.values())
    tied = [k for k, v in pool.items() if v["GABA_MAE"] <= best + 0.001]
    by_mae = min(tied, key=lambda k: (complexity(k), pool[k]["GABA_MAE"]))
    closest = min(abs(1 - v["GABA_slope"]) for v in pool.values())
    tied = [k for k, v in pool.items() if abs(1 - v["GABA_slope"]) <= closest + 0.01]
    by_slope = min(tied, key=lambda k: (complexity(k), pool[k]["GABA_MAE"]))
    chosen[q] = {"lowest_GABA_MAE": by_mae, "GABA_slope_closest_to_1": by_slope, "selected": sorted({by_mae, by_slope})}
  FINAL.mkdir(parents=True, exist_ok=True)
  write(out, {"status": "CLEAN_FINAL_SELECTION", "rule_sha256": SELECTION_RULE_SHA256, "selected": chosen,
              "arms": arms, "source_sha256": code_hashes()})
  print(json.dumps(chosen, indent=2), flush=True)


def needed_arms() -> dict:
  """Arms per quantifier: the selection plus the Simulation baselines; every one must be constructible."""
  sel = read(FINAL / "selection.json")["selected"]
  need = {"FCNN": {"Simulation"}, "CAEQ": {"Simulation"}}
  for q in need:
    for name in sel[q]["selected"]:
      arm = name.split("_", 1)[1]
      split_arm(arm)
      need[q].add(arm)
  return {q: sorted(v) for q, v in need.items()}


# ---------------------------------------------------------------------------- freeze and banks

def export_clean(rows: int, root: Path) -> Path:
  """Clean pairs of the public 100K 2 Hz set in run c's row order, once."""
  import joblib

  from models.cyclegan import matched_inputs as mi
  out = root / "simulations" / "clean_native.npy"
  if out.is_file():
    return out
  out.parent.mkdir(parents=True, exist_ok=True)
  receipt = read(CONTROLS / "simulations" / RUNC / "receipt.json")
  require(receipt["source"] == SIM100K, "run c used a different simulation set")
  index = np.load(CONTROLS / "simulations" / RUNC / "source_rows.npy")
  require(np.array_equal(index, np.arange(100000)), "run c rows are not the full set in order")
  spectra = joblib.load(ROOT / SIM100K / "spectra_clean.joblib")
  require(len(spectra) == 100000, "expected 100000 clean rows")
  tmp = out.with_name("clean_native.tmp.npy")
  array = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=(rows, 2, 2, 2048))
  for start in range(0, rows, 256):
    part = index[start:min(start + 256, rows)]
    array[start:start + len(part)] = mi.export_rows(spectra, part.astype(np.int64))
  array.flush()
  del array, spectra
  tmp.rename(out)
  return out


def freeze(root: Path, test_rows: int | None) -> None:
  """Write splits, divisors, Simulation/ROI banks, targets, phantom inputs, donor assignment and mean OFF; CPU."""
  from models.cyclegan import matched_inputs as mi
  require(not (root / "launch.json").exists(), "final stage already frozen")
  if test_rows is None:
    need = needed_arms()
  else:
    available = ["Simulation", "Paste_e", "GAN_e", "Paste_e_simDIFF", "GAN_e_simDIFF", "Simulation_ROI", "Paste_ROI",
                 "Synthetic_outer", "Texture_only", "Smooth_outer", "Residual_outer", "Paste_e_W05", "Simulation_W15"]
    available += [a for a, x in CHANNEL_LETTERS.items()
                  if (CHANNELS / "block01/caeq/banks" / f"{'L' if x in 'UV' else x}_export.json").is_file()]
    need = {"FCNN": available, "CAEQ": available}
  sims = CONTROLS / "simulations" / RUNC
  noisy = np.load(sims / "noisy_native.npy", mmap_mode="r")
  labels_raw = np.load(sims / "labels_raw.npy")
  n = len(noisy) if test_rows is None else int(test_rows)
  clean = np.load(export_clean(n, root), mmap_mode="r")
  core_launch = read(core.CORE / "launch.json")
  mask = mi.protected_mask(2048)
  report = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    runc = np.load(CONTROLS / bid / RUNC / "S_input.npy", mmap_mode="r")
    with np.load(CONTROLS / bid / RUNC / "membership_labels.npz") as m:
      train, validation = m["train"], m["validation"]
    with np.load(CONTROLS / bid / RUNC / "divisors.npz") as d:
      divisor = d["divisor"]
    if test_rows is not None:
      train, validation = train[train < n], validation[validation < n]
    require(len(np.intersect1d(train, validation)) == 0, f"{bid}: train/validation overlap")
    out = root / bid / "caeq"
    (out / "banks").mkdir(parents=True)
    arrays = {name: np.lib.format.open_memmap(out / "banks" / name, mode="w+", dtype="float32", shape=(n, 2, 2, 2048))
              for name in ("S_input.npy", "B_input.npy", "full_target.npy", "restricted_target.npy")}
    mean_acc = np.zeros((2, 2048))
    for start in range(0, n, 256):
      sl = slice(start, min(start + 256, n))
      z = np.asarray(noisy[sl])
      values = (z.astype(np.float64) / divisor[sl, None, None, None]).astype(np.float32)
      arrays["S_input.npy"][sl] = mi._mrsnet_order(values)
      np.testing.assert_array_equal(arrays["S_input.npy"][sl], runc[sl])
      arrays["B_input.npy"][sl] = mi._mrsnet_order(np.where(mask, values, np.float32(0)))
      target = mi.training_data({"A": z}, np.asarray(clean[sl]), labels_raw[sl], "A")[0][1]
      arrays["full_target.npy"][sl] = target
      arrays["restricted_target.npy"][sl] = np.where(mask, target, np.float32(0))
      in_train = np.isin(np.arange(sl.start, sl.stop), train)
      mean_acc += z[in_train, 0].astype(np.float64).sum(axis=0)
    for array in arrays.values():
      array.flush()
    mean_off = (mean_acc / len(train)).astype(np.float32)
    np.save(out / "banks/labels_sum.npy", (labels_raw[:n] / labels_raw[:n].sum(axis=1, keepdims=True)).astype(np.float32))
    np.savez(out / "membership_labels.npz", train=train, validation=validation, labels_raw=labels_raw[:n])
    shutil.copyfile(core.CORE / bid / "caeq/benchmark_native.npz", out / "benchmark_native.npz")
    for name in ("phantom_full.npy", "phantom_roi.npy"):
      (root / bid / name).hardlink_to(core.CORE / bid / name)
    with np.load(core.CORE / bid / "gan/paired_donors.npz") as dz:
      dti = np.asarray(dz["train_indices"])
    assignment = np.random.default_rng(core.derived_seed(record["donor_assignment_seed"], "donor-assignment-100k")).choice(
        dti, size=n)
    require(np.isin(assignment, dti).all(), f"{bid}: validation donor assigned")
    np.savez(root / bid / "construction_100k.npz", mean_sim_off=mean_off, divisor=divisor[:n], assignment=assignment)
    report[bid] = {"rows": n, "train": len(train), "validation": len(validation), "Simulation_equals_run_c": True}
    print(f"[final-freeze] {bid}: {report[bid]}", flush=True)
  write(root / "launch.json", {"status": "CLEAN_FINAL_FROZEN", "arms": need, "report": report, "test_rows": test_rows,
                               "selection_sha256": None if test_rows else sha(FINAL / "selection.json"),
                               "generators": "the block's 10K generators applied to the 100K rows; none retrained",
                               "source_sha256": code_hashes()})


def banks(root: Path, bid: str) -> None:
  """Build the selected arms' 100K banks and the CAEQ/FCNN launches of one block."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_clean_core_outside as outside
  from models.cyclegan.GAN_check.analysis import run_clean_core_residual as residual
  from models.cyclegan.GAN_check.analysis import run_fcnn_matched_regional_controls as regional
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
  launch = read(root / "launch.json")
  need = launch["arms"]
  arms = sorted(set(need["FCNN"]) | set(need["CAEQ"]))
  letters = letters_needed(arms)
  widths = sorted({split_arm(a)[0] for a in arms} - {""})
  out = root / bid / "caeq"
  gan = core.CORE / bid / "gan"
  paired.binding(gan)
  mask = mi.protected_mask(2048)
  noisy = np.load(CONTROLS / "simulations" / RUNC / "noisy_native.npy", mmap_mode="r")
  n = launch["report"][bid]["rows"]
  with np.load(gan / "paired_donors.npz") as data:
    donor_off, donor_on = np.asarray(data["scaled_off"]), np.asarray(data["scaled_on"])
    train = set(np.asarray(data["train_indices"]).tolist())
  with np.load(root / bid / "construction_100k.npz") as c:
    mean_off, divisor, assigned = c["mean_sim_off"], c["divisor"], c["assignment"]
  generator = paired._load_generator(gan, "OFF")[0] if letters & {"G", "K", "H", "L", "U", "V"} else None
  models = channel_models(bid, letters)
  report = {"letters": sorted(letters), "generators": "10K generators applied, none retrained"}

  def open_bank(letter):
    return np.lib.format.open_memmap(out / "banks" / f"{letter}_input.npy", mode="w+", dtype="float32",
                                     shape=(n, 2, 2, 2048))

  core_want = letters & {"P", "G", "Q", "K", "E"}
  if core_want:
    built = {x: open_bank(x) for x in core_want}
    for start in range(0, n, 64):
      sl = slice(start, min(start + 64, n))
      made = core_rows(np.asarray(noisy[sl]), divisor[sl], np.ascontiguousarray(donor_off[assigned[sl]]), mean_off,
                       generator, mask, letters)
      for x in core_want:
        require(np.isfinite(made[x]).all(), f"{bid}/{x}: nonfinite input")
        built[x][sl] = made[x]
    for array in built.values():
      array.flush()
  sim = np.load(out / "banks/S_input.npy", mmap_mode="r")
  paste = np.load(out / "banks/P_input.npy", mmap_mode="r") if "P" in letters else None
  if letters & {"X", "T"}:
    banks_xt = {x: open_bank(x) for x in ("X", "T")}
    rng = np.random.default_rng([regional.NOISE_SEED, int(bid.removeprefix("block"))])
    for start in range(0, n, 128):
      sl = slice(start, min(start + 128, n))
      banks_xt["X"][sl], banks_xt["T"][sl] = control_rows(np.asarray(sim[sl]), np.asarray(paste[sl]), rng, mask)
    for array in banks_xt.values():
      array.flush()
  if "M" in letters:
    bank = open_bank("M")
    rng = np.random.default_rng([outside.SEED, int(bid.removeprefix("block"))])
    for start in range(0, n, 256):
      sl = slice(start, min(start + 256, n))
      bank[sl] = smooth_rows(np.asarray(sim[sl]), np.asarray(paste[sl]), rng, mask)
    bank.flush()
  if "R" in letters:
    lib = RESIDUAL / "library"
    for name, digest in read(lib / "receipt.json")["outputs_sha256"].items():
      require(sha(lib / name) == digest, f"residual library {name} changed")
    with np.load(lib / "residual_library.npz") as z:
      library = {k: np.asarray(z[k]) for k in z.files}
    rows = residual.donor_names(gan / "paired_donor_manifest.csv")
    chosen, how = residual.choose_residual_donors(rows, assigned, train, library["usable"], bid)
    report["residual_donor_choice"] = how
    bank = open_bank("R")
    for start in range(0, n, 256):
      sl = slice(start, min(start + 256, n))
      bank[sl] = residual.residual_rows(np.asarray(sim[sl]), np.asarray(paste[sl]),
                                        library["residual_real"][chosen[sl]], mask)[0]
    bank.flush()
  if "J" in letters:
    bank = open_bank("J")
    for start in range(0, n, 64):
      sl = slice(start, min(start + 64, n))
      bank[sl] = joint_rows(np.asarray(noisy[sl]), divisor[sl], np.ascontiguousarray(donor_on[assigned[sl]]),
                            np.ascontiguousarray(donor_off[assigned[sl]]), models["J"], mask)
    bank.flush()
  gbank = np.load(out / "banks/G_input.npy", mmap_mode="r") if "G" in letters else None
  if "H" in letters:
    model, rng, digest = models["H"]
    bank = open_bank("H")
    for start in range(0, n, 64):
      sl = slice(start, min(start + 64, n))
      bank[sl] = guided_rows(np.asarray(gbank[sl]), model, rng)
    bank.flush()
    report["H_checkpoint_sha256"] = digest
  if letters & {"L", "U", "V"}:
    model, rng, digest = models["L"]
    kbank = np.load(out / "banks/K_input.npy", mmap_mode="r")
    banks_l = {x: open_bank(x) for x in ("L", "U", "V")}
    for start in range(0, n, 64):
      sl = slice(start, min(start + 64, n))
      made = preserving_rows(np.asarray(sim[sl]), np.asarray(gbank[sl]), np.asarray(kbank[sl]), model, rng, mask)
      for x, rows_x in made.items():
        banks_l[x][sl] = rows_x
    for array in banks_l.values():
      array.flush()
    report["L_checkpoint_sha256"] = digest
  # ON lane: every construction except the simulated-DIFF and channel arms keeps the Simulation ON
  for x in sorted(letters - {"S", "B", "Q", "K", "J", "H", "L", "U", "V"}):
    bank = np.load(out / "banks" / f"{x}_input.npy", mmap_mode="r")
    for start in range(0, n, 2048):
      expected = np.asarray(sim[start:start + 2048, 1])
      if x == "E":
        expected = np.where(mask, expected, np.float32(0))
      require(np.array_equal(expected, np.asarray(bank[start:start + 2048, 1])), f"{bid}/{x}: ON differs from Simulation")
  record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
  seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
  for w in widths:  # width sub-roots: masked S/P, masked full target, masked phantom (run_clean_core_width)
    wmask = width.arm_mask(w)
    sub = root / w / bid / "caeq"
    (sub / "banks").mkdir(parents=True)
    sources = [(x, out / "banks" / f"{x}_input.npy") for x in ("S", "P") if x in letters]
    for x, path in [*sources, ("target", out / "banks/full_target.npy")]:
      src = np.load(path, mmap_mode="r")
      name = "full_target.npy" if x == "target" else f"{x}_input.npy"
      dst = np.lib.format.open_memmap(sub / "banks" / name, mode="w+", dtype="float32", shape=src.shape)
      for start in range(0, n, 500):
        dst[start:start + 500] = np.where(wmask, np.asarray(src[start:start + 500]), np.float32(0))
      dst.flush()
    (sub / "banks/labels_sum.npy").hardlink_to(out / "banks/labels_sum.npy")
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(out / name, sub / name)
    np.save(root / w / bid / "phantom_full.npy",
            np.where(wmask, np.load(core.CORE / bid / "phantom_full.npy"), np.float32(0)))
    artifacts = {p.name: sha(p) for p in sorted((sub / "banks").iterdir())}
    inputs = {str(sub / "banks" / k): h for k, h in artifacts.items()}
    inputs |= {str(sub / k): sha(sub / k) for k in ("membership_labels.npz", "benchmark_native.npz")}
    inputs[str(root / w / bid / "phantom_full.npy")] = sha(root / w / bid / "phantom_full.npy")
    write(sub / "launch.json", {"status": "CLEAN_FINAL_WIDTH_CAEQ_FROZEN", "width": w, "block": record,
                                "CAEQ": {"architecture": mi.CAEQ_ARCH, "epochs": 200, "batch_size": 16},
                                "source_sha256": code_hashes(), "input_sha256": inputs})
    write(sub / "suite_export_acceptance.json", {"status": "CLEAN_FINAL_WIDTH_ACCEPTED", "artifact_sha256": artifacts})
  artifacts = {p.name: sha(p) for p in sorted((out / "banks").iterdir())}
  inputs = {str(out / "banks" / k): h for k, h in artifacts.items()}
  inputs |= {str(out / k): sha(out / k) for k in ("membership_labels.npz", "benchmark_native.npz")}
  inputs |= {str(root / bid / k): sha(root / bid / k) for k in ("phantom_full.npy", "phantom_roi.npy",
                                                               "construction_100k.npz")}
  write(out / "launch.json", {"status": "CLEAN_FINAL_CAEQ_FROZEN", "block": record,
                              "CAEQ": {"architecture": mi.CAEQ_ARCH, "epochs": 200, "batch_size": 16},
                              "arms": {LETTERS[a]: a for a in need["CAEQ"] if a in LETTERS},
                              "source_sha256": code_hashes(), "input_sha256": inputs, "construction": report})
  cells = {}
  for arm in need["FCNN"]:
    if arm == "Simulation":
      continue  # run c
    w, x = split_arm(arm)
    base = root / w / bid if w else root / bid
    caeq = base / "caeq"
    phantom = base / ("phantom_roi.npy" if x in "BE" and not w else "phantom_full.npy")
    paths = {"spectrum": caeq / "banks" / f"{x}_input.npy", "labels": caeq / "banks/labels_sum.npy",
             "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
    cells[f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                             "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
  (root / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
  write(root / "fcnn" / f"launch_{bid}.json", {"cells": cells})
  # Written last for the block: marks banks and launches complete.
  write(out / "suite_export_acceptance.json", {"status": "CLEAN_FINAL_BANKS_ACCEPTED", "artifact_sha256": artifacts})
  print(f"[final-banks] {bid}: {sorted(letters)} written; widths {widths}", flush=True)


def fcnn_launch(root: Path) -> None:
  """Merge the per-block FCNN cells into the FCNN launch once every block has its banks."""
  cells = {}
  for bid in core.BLOCKS:
    cells |= read(root / "fcnn" / f"launch_{bid}.json")["cells"]
  write(root / "fcnn/launch.json", {"status": "CLEAN_FINAL_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                    "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(), "cells": cells})


def fcnn_cell(root: Path, bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit from the core block's initial weights."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = root / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  cell = root / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(root / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(root: Path, bid: str, arm: str, repeat: int) -> None:
  """One CAEQ fit and evaluation from the core block's initial weights (width arms in their sub-root)."""
  w, letter = split_arm(arm)
  base = root / w if w else root
  own = base / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(base, bid, letter, repeat)


def arm_glob(root: Path, q: str, arm: str) -> str:
  """Official-file glob of a final arm (FCNN Simulation is run c)."""
  if q == "FCNN":
    base = CONTROLS / "fcnn" if arm == "Simulation" else root / "fcnn"
    name = RUNC if arm == "Simulation" else arm
    return str(base / "{block}" / name / "Q{repeat}" / "attempt*" / core.OFFICIAL)
  w, letter = split_arm(arm)
  base = root / w if w else root
  return str(base / "{block}/caeq/CAEQ/Q{repeat}" / letter / core.OFFICIAL)


# ---------------------------------------------------------------------------- analysis

def analyse(root: Path) -> None:
  """GABA MAE and slope first: selected 100K arms vs the 100K Simulation baseline, slopes, references."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import compare_clean_references as refs
  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  need = read(root / "launch.json")["arms"]
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = [str(i) for i in native["ids"]], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  require(sha(draws_path) == read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name],
          "index draws changed")
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  by, files = {}, {}
  for q, arms in need.items():
    for arm in arms:
      by[f"{q}_{arm}_100K"], f = refs.glob_arm(arm_glob(root, q, arm), ids, truth)
      files |= f
  families = {}
  for q, arms in need.items():
    others = [a for a in arms if a != "Simulation"]
    pairs = [(f"{q}_{a}_100K", f"{q}_Simulation_100K") for a in others[:2]]
    if len(others) == 2:
      pairs.append((f"{q}_{others[0]}_100K", f"{q}_{others[1]}_100K"))
    if pairs:
      families[f"{q}_100K"] = pairs
  tensors = {f"{a}_minus_{b}": boot.experiment_means(by[a] - by[b], series, data["experiments"])
             for pairs in families.values() for a, b in pairs}
  out = root / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_FINAL_100K_ANALYSIS",
                        {"holm_families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in families.items()},
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": files})
  tests = {}
  for family, pairs in families.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{b}" for a, b in pairs]
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      for name, raw_p, adj in zip(names, p, refs.holm(np.array(p)), strict=True):
        tests[f"{name}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in families.items()},
                                     "tests": tests})
  arm_specs = [f"{q}:{arm}_100K:{arm_glob(root, q, arm)}" for q, arms in need.items() for arm in arms]
  subprocess.run([sys.executable, "-m", A + "compare_clean_references", "--set", "none", "--out",
                  str(out / "references"), *[x for s in arm_specs for x in ("--arm", s)]], check=True, cwd=ROOT)
  slope_specs = [f"{q}_{arm}_100K:final:{arm_glob(root, q, arm)}" for q, arms in need.items() for arm in arms]
  contrast_specs = [f"{fam}:{a}:{b}" for fam, pairs in families.items() for a, b in pairs]
  subprocess.run([sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(out / "gaba_slopes"),
                  *[x for s in slope_specs for x in ("--arm", s)], *[x for s in contrast_specs for x in ("--contrast", s)]],
                 check=True, cwd=ROOT)
  for endpoint in ("GABA", "5met"):
    for r in rows:
      if r[1] == endpoint:
        print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def invivo(root: Path) -> None:
  """Descriptive in vivo application to each block's TE 68 ms validation donors; no ground truth."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
  need = read(root / "launch.json")["arms"]
  mask = mi.protected_mask(2048)
  subjects = {}
  with (LCMODEL_INPUTS / "biggaba_subject_results.csv").open(newline="") as f:
    for r in csv.DictReader(f):
      subjects[(r["site"], r["subject"])] = r
  published = read(LCMODEL_INPUTS / "biggaba_reference_match.json")
  rows = []
  for bid in core.BLOCKS:
    gan = core.CORE / bid / "gan"
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    with np.load(gan / "paired_donors.npz") as z:
      raw_off, raw_on, dvi = z["raw_off"], z["raw_on"], np.asarray(z["validation_indices"])
    with (gan / "paired_donor_manifest.csv").open(newline="") as f:
      manifest = list(csv.DictReader(f))
    take = [i for i in dvi if Path(manifest[i]["OFF_path"]).parent.name.endswith("_GABA_68")]
    require(all(manifest[i]["role"] == "DONOR_VALIDATION" for i in take), f"{bid}: non-validation donor")
    pairs = np.stack([raw_off[take], raw_on[take]], axis=1).astype(np.float32)
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      ratio = d["pair0_ratio"]
    factor = np.random.default_rng(core.derived_seed(record["challenge_seed"], "invivo")).choice(ratio, size=len(take))
    divisor = np.hypot(pairs[:, 0, 0, mask], pairs[:, 0, 1, mask]).max(axis=1).astype(np.float64) * factor
    full = mi._mrsnet_order((pairs.astype(np.float64) / divisor[:, None, None, None]).astype(np.float32))
    preds = {}
    for q, arms in need.items():
      for arm in arms:
        w, letter = split_arm(arm)
        if w:
          inp = np.where(width.arm_mask(w), full, np.float32(0))
        elif letter in "BE":
          inp = np.where(mask, full, np.float32(0))
        else:
          inp = full
        seeds = []
        for repeat in core.REPEATS:
          hits = sorted(Path("/").glob(arm_glob(root, q, arm).format(block=bid, repeat=repeat).lstrip("/")))
          require(len(hits) == 1, f"{q}/{arm}/{bid}/Q{repeat}: {len(hits)} fits")
          folder = hits[0].parent
          if q == "FCNN":
            from mrsnet.fcnn import FoundationalCNN
            seeds.append(FoundationalCNN.load(str(folder)).predict(inp))
          else:
            from mrsnet.ae_quantifier import AutoencoderQuantifier
            seeds.append(AutoencoderQuantifier.load(str(folder)).predict(inp, verbose=0))
        preds[f"{q}_{arm}_100K"] = np.mean(seeds, axis=0)
    for k, i in enumerate(take):
      name = Path(manifest[i]["OFF_path"]).parent.name
      site, subject = name.split("_")[0] + "_MP", name.split("_")[2]
      lc = subjects.get((site, subject), {})
      row = {"block": bid, "acquisition": name, "vendor": name[0], "LCModel_gaba_cr": lc.get("gaba_cr", ""),
             "LCModel_QC": lc.get("qc_pass", "")}
      for model, p in preds.items():
        cr, gaba, _gln, glu, _naa = p[k]
        row[f"{model}_GABA_over_Cr"] = float(gaba / cr) if cr > 0 else float("nan")
        row[f"{model}_Glu_over_Cr"] = float(glu / cr) if cr > 0 else float("nan")
      rows.append(row)
  out = root / "invivo"
  out.mkdir(parents=True, exist_ok=False)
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
      pair_net = np.array([r[f"{model}_GABA_over_Cr"] for r in ok], dtype=float)
      pair_lc = np.array([float(r["LCModel_gaba_cr"]) for r in ok])
      summary[f"{model}/{v}"] = {
          "acquisitions": len(sel), "network_GABA_over_Cr_median": float(np.nanmedian(net)) if len(net) else None,
          "network_GABA_over_Cr_CV": float(np.nanstd(net) / np.nanmean(net)) if len(net) else None,
          "LCModel_QC_pairs": len(ok),
          "pearson_with_LCModel_GABA_Cr": float(np.corrcoef(pair_net, pair_lc)[0, 1]) if len(ok) > 2 else None}
  write(out / "summary.json", {"status": "CLEAN_FINAL_INVIVO_DESCRIPTIVE", "no_ground_truth": True,
                               "donors": "TE 68 ms DONOR_VALIDATION of each block only",
                               "published_reference": published, "per_model_vendor": summary,
                               "source_sha256": code_hashes()})
  print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------- verification at 10K

def verify_10k() -> None:
  """Rebuild every frozen 10K bank with this file's row functions from the core 10K inputs; no output written."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_clean_core_outside as outside
  from models.cyclegan.GAN_check.analysis import run_clean_core_residual as residual
  from models.cyclegan.GAN_check.analysis import run_fcnn_matched_regional_controls as regional
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
  mask = mi.protected_mask(2048)
  result = {}

  def compare(tag, built, frozen_path, sl):
    if not frozen_path.is_file():
      result.setdefault(tag, "frozen 10K bank absent")
      return
    frozen = np.asarray(np.load(frozen_path, mmap_mode="r")[sl])
    entry = result.setdefault(tag, {"rows": 0, "bitwise": True, "max_abs_difference": 0.0})
    if isinstance(entry, str):
      return
    entry["rows"] += len(frozen)
    entry["bitwise"] &= bool(np.array_equal(built, frozen))
    entry["max_abs_difference"] = max(entry["max_abs_difference"], float(np.max(np.abs(built - frozen))))

  for bid in core.BLOCKS:
    gan = core.CORE / bid / "gan"
    cfg = paired.binding(gan)
    noisy = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
    with np.load(cfg["paths"]["paired_donors"]) as data:
      donor_off, assigned = data["scaled_off"], data["assignment"]
      train = set(data["train_indices"].tolist())
    with np.load(core.PREP / "execution_preparation_v1" / bid / "construction.npz") as c:
      mean_off = np.asarray(c["mean_sim_off"], dtype=np.float32)
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      divisor = d["train_divisor"]
    generator = paired._load_generator(gan, "OFF")[0]
    banks_dir = core.CORE / bid / "caeq/banks"
    for start in range(0, len(noisy), 64):
      sl = slice(start, min(start + 64, len(noisy)))
      made = core_rows(np.asarray(noisy[sl]), divisor[sl], np.ascontiguousarray(donor_off[assigned[sl]]), mean_off,
                       generator, mask, {"G"})
      for x in ("P", "G", "Q", "K", "E"):
        compare(f"core_{x}", made[x], banks_dir / f"{x}_input.npy", sl)
    sim = np.load(banks_dir / "S_input.npy", mmap_mode="r")
    paste = np.load(banks_dir / "P_input.npy", mmap_mode="r")
    rng = np.random.default_rng([regional.NOISE_SEED, int(bid.removeprefix("block"))])
    for start in range(0, len(sim), 128):
      sl = slice(start, min(start + 128, len(sim)))
      x_rows, t_rows = control_rows(np.asarray(sim[sl]), np.asarray(paste[sl]), rng, mask)
      compare("controls_X", x_rows, CONTROLS / bid / "caeq/banks/X_input.npy", sl)
      compare("controls_T", t_rows, CONTROLS / bid / "caeq/banks/T_input.npy", sl)
    rng = np.random.default_rng([outside.SEED, int(bid.removeprefix("block"))])
    for start in range(0, len(sim), 256):
      sl = slice(start, min(start + 256, len(sim)))
      compare("outside_M", smooth_rows(np.asarray(sim[sl]), np.asarray(paste[sl]), rng, mask),
              OUTSIDE / bid / "caeq/banks/M_input.npy", sl)
    lib = RESIDUAL / "library/residual_library.npz"
    if lib.is_file():
      with np.load(lib) as z:
        library = {k: np.asarray(z[k]) for k in z.files}
      rows = residual.donor_names(gan / "paired_donor_manifest.csv")
      chosen, _ = residual.choose_residual_donors(rows, np.asarray(assigned), train, library["usable"], bid)
      for start in range(0, len(sim), 256):
        sl = slice(start, min(start + 256, len(sim)))
        compare("residual_R", residual.residual_rows(np.asarray(sim[sl]), np.asarray(paste[sl]),
                                                     library["residual_real"][chosen[sl]], mask)[0],
                RESIDUAL / bid / "caeq/banks/R_input.npy", sl)
    for w in WIDTHS:
      wmask = width.arm_mask(w)
      for x, src in (("S", sim), ("P", paste)):
        for start in range(0, len(src), 1000):
          sl = slice(start, min(start + 1000, len(src)))
          compare(f"width_{w}_{x}", np.where(wmask, np.asarray(src[sl]), np.float32(0)),
                  WIDTH / w / bid / "caeq/banks" / f"{x}_input.npy", sl)
    present = {x for x in ("J", "H", "L") if (CHANNELS / bid / "caeq/banks" / f"{x}_export.json").is_file()
               and read(CHANNELS / bid / "caeq/banks" / f"{x}_export.json")["status"] == "CLEAN_CHANNELS_EXPORT_ACCEPTED"}
    if not present:
      result.setdefault("channels", "10K channel exports absent; not verified")
      print(f"[verify-10k] {bid} done", flush=True)
      continue
    models = channel_models(bid, present | ({"U", "V"} if "L" in present else set()))
    gbank = np.load(banks_dir / "G_input.npy", mmap_mode="r")
    kbank = np.load(banks_dir / "K_input.npy", mmap_mode="r")
    if "J" in present:
      with np.load(CHANNELS / bid / "J/paired_donors.npz") as donors:
        j_off, j_on, j_assigned = donors["scaled_off"], donors["scaled_on"], donors["assignment"]
      for start in range(0, len(noisy), 64):
        sl = slice(start, min(start + 64, len(noisy)))
        compare("channels_J", joint_rows(np.asarray(noisy[sl]), divisor[sl], np.ascontiguousarray(j_on[j_assigned[sl]]),
                                         np.ascontiguousarray(j_off[j_assigned[sl]]), models["J"], mask),
                CHANNELS / bid / "caeq/banks/J_input.npy", sl)
    if "H" in present:
      model, rng, _ = models["H"]
      for start in range(0, len(gbank), 64):
        sl = slice(start, min(start + 64, len(gbank)))
        compare("channels_H", guided_rows(np.asarray(gbank[sl]), model, rng), CHANNELS / bid / "caeq/banks/H_input.npy",
                sl)
    if "L" in present:
      model, rng, _ = models["L"]
      for start in range(0, len(gbank), 64):
        sl = slice(start, min(start + 64, len(gbank)))
        made = preserving_rows(np.asarray(sim[sl]), np.asarray(gbank[sl]), np.asarray(kbank[sl]), model, rng, mask)
        for x, rows_x in made.items():
          compare(f"channels_{x}", rows_x, CHANNELS / bid / "caeq/banks" / f"{x}_input.npy", sl)
    print(f"[verify-10k] {bid} done", flush=True)
  print(json.dumps(result, indent=2), flush=True)


def steps():
  """Scheduler steps: banks per block (GPU), fits, analysis and in vivo (select and freeze by hand)."""
  base = "outputs/cycle_gan_run/clean_final_100k_v1"
  me = A + "run_clean_final"
  s = [whole("final-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run by hand: run_clean_final select, then freeze")]
  if not (FINAL / "launch.json").is_file():
    return s
  need = read(FINAL / "launch.json")["arms"]
  for b in core.BLOCKS:
    s.append(whole(f"final-banks:{b}", ("final-freeze",), py(me, "banks", "--block", b),
                   ((f"{base}/{b}/caeq/suite_export_acceptance.json", None),)))
  s.append(whole("final-fcnn-launch", tuple(f"final-banks:{b}" for b in core.BLOCKS), py(me, "fcnn-launch"),
                 ((f"{base}/fcnn/launch.json", None),), gpu=False))
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for arm in need["FCNN"]:
        if arm != "Simulation":
          s.append(whole(f"final-fcnn:{b}/{arm}/Q{q}", ("final-fcnn-launch",),
                         py(me, "fcnn", "--block", b, "--arm", arm, "--repeat", q),
                         ((f"{base}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
      for arm in need["CAEQ"]:
        w, letter = split_arm(arm)
        done = f"{base}/{w + '/' if w else ''}{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json"
        s.append(whole(f"final-caeq:{b}/{arm}/Q{q}", (f"final-banks:{b}",),
                       py(me, "caeq", "--block", b, "--arm", arm, "--repeat", q), ((done, None),)))
  cells = [st.name for st in s if st.name.startswith(("final-fcnn:", "final-caeq:"))]
  s.append(whole("final-analyse", tuple(cells), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
                 gpu=False))
  s.append(whole("final-invivo", tuple(cells), py(me, "invivo"), ((f"{base}/invivo/summary.json", None),)))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("select", "freeze", "banks", "fcnn-launch", "fcnn", "caeq", "analyse", "invivo",
                                        "verify-10k"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  parser.add_argument("--root", type=Path, default=FINAL)
  parser.add_argument("--test-rows", type=int)
  args = parser.parse_args()
  root = args.root.resolve()
  require(args.test_rows is None or root != FINAL.resolve(), "--test-rows needs a separate --root")
  if args.stage == "select":
    select()
  elif args.stage == "freeze":
    freeze(root, args.test_rows)
  elif args.stage == "banks":
    banks(root, args.block)
  elif args.stage == "fcnn-launch":
    fcnn_launch(root)
  elif args.stage == "fcnn":
    fcnn_cell(root, args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(root, args.block, args.arm, args.repeat)
  elif args.stage == "analyse":
    analyse(root)
  elif args.stage == "invivo":
    invivo(root)
  else:
    verify_10k()
