#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Single-block matched pilot for joint CycleGAN training in OFF/DIFF coordinates.

The controlled change relative to the frozen direct OFF/ON joint model is the
four-channel representation [OFF real, OFF imaginary, DIFF real, DIFF imaginary],
where DIFF = ON - OFF.  Cycle and identity weights are doubled so the mean over
four channels has the same total lane weight as the sum of two two-channel losses.
All data membership, paired donors, generator seed, fixed epoch 50, export
construction, Q1 CAEQ seed and official phantom benchmark are inherited from
matched block01.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis import run_matched_joint_paired_suite as direct
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import build_pairs
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DIRECT_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_paired_on_20261106_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_offdiff_pilot_20261109_v1"
ARM = "K"
CONDITION = "Joint OFF/DIFF four-channel CycleGAN transfer"
DIRECT_TRAINING_ARRAYS = direct.training_arrays


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def plain(value):
  return direct.plain(value)


def binding(out: Path) -> dict:
  return direct.binding(out)


def pack_offdiff(pair: np.ndarray) -> np.ndarray:
  """Encode [N, OFF/ON, real/imag, L] as [N, OFF real/imag, DIFF real/imag, L]."""
  mi._pair(pair)
  off = pair[:, 0]
  diff = pair[:, 1] - pair[:, 0]
  return np.ascontiguousarray(np.concatenate((off, diff), axis=1), dtype=np.float32)


def unpack_offdiff(array: np.ndarray) -> np.ndarray:
  """Decode [N, OFF real/imag, DIFF real/imag, L] to paired OFF/ON spectra."""
  if (not isinstance(array, np.ndarray) or array.ndim != 3 or array.shape[1] != 4
          or array.dtype != np.float32 or not np.isfinite(array).all()):
    raise ValueError("invalid OFF/DIFF generator array")
  off = array[:, :2]
  on = off + array[:, 2:]
  pair = np.ascontiguousarray(np.stack((off, on), axis=1), dtype=np.float32)
  mi._pair(pair)
  return pair


def _flat_offon_to_offdiff(array: np.ndarray) -> np.ndarray:
  pair = np.ascontiguousarray(
      array.reshape(len(array), 2, 2, array.shape[-1]), dtype=np.float32
  )
  return pack_offdiff(pair)


def freeze(root: Path, source_root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  out = root / "block01"
  direct.freeze_block(out, source_root.resolve() / "block01")
  launch = read(out / "launch.json")
  config = launch["joint_config"]
  original_weights = {
      key: float(config[key])
      for key in ("lambda_cycle", "lambda_cycle_exp", "lambda_identity")
  }
  for key, value in original_weights.items():
    config[key] = 2.0 * value
  launch.update({
      "status": "MATCHED_JOINT_OFFDIFF_PILOT_BLOCK_FROZEN",
      "protocol_version": "matched-joint-offdiff-pilot-v1-20261109",
      "authorization": "2026-11-09 user: 请你先跑一组实验，我想知道结果",
      "condition": {ARM: CONDITION},
      "scope": "one block, one fixed G50 joint OFF/DIFF model, one Q1 CAEQ repeat",
      "primary_endpoint": (
          "official max-normalised 5-met MAE on the fixed 144-acquisition phantom; "
          "report Cr/GABA/Gln/Glu/NAA"
      ),
      "prespecified_comparisons": ["K-direct-J", "K-independent-P", "K-OFF-only-O"],
      "selection": "fixed epoch50 and fixed Q1; no phantom-based model selection",
      "joint_representation": (
          "four channels [OFF real, OFF imaginary, (ON-OFF) real, (ON-OFF) imaginary]"
      ),
      "changed_variable": (
          "direct OFF/ON coordinates replaced by OFF/DIFF coordinates; cycle and identity "
          "weights doubled to preserve summed two-lane pressure under four-channel mean L1"
      ),
      "loss_weight_change": {
          key: {"direct_joint": value, "pilot": float(config[key])}
          for key, value in original_weights.items()
      },
      "fixed_variables": [
          "block01 10000 simulated paired identities and 8000/2000 membership",
          "same paired real donor split and assignment",
          "same generator seed, architecture, optimiser and fixed 50 epochs",
          "same 0.5*HP33 paired donor ROI texture and protected windows",
          "same full-band complex OFF maximum shared by final OFF/ON input",
          "same Q1 CAEQ architecture, initialisation and shuffle seed",
          "same native 144-acquisition benchmark and official max analysis",
      ],
      "interpretation_boundaries": [
          "screening evidence from one upstream block and one nested CAEQ repeat",
          "representation and loss-weight correction are evaluated together",
          "the fixed OFF-derived mask still retains only 26.859% of NAA ON-basis energy",
          "no capacity matching or explicit quantification-consistency loss is tested",
      ],
  })
  launch["source_sha256"][str(Path(__file__).resolve())] = sha(Path(__file__).resolve())
  write(out / "launch.json", plain(launch))
  binding(out)
  write(root / "queue_status.json", {
      "status": "FROZEN_NOT_STARTED",
      "blocks": 1,
      "caeq_repeats": 1,
      "condition": CONDITION,
      "created_unix": time.time(),
  })
  print(f"[freeze] {out} OFF/DIFF pilot contract PASS", flush=True)


def training_arrays(out: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  arrays = DIRECT_TRAINING_ARRAYS(out)
  converted = tuple(_flat_offon_to_offdiff(array) for array in arrays)
  for array in converted:
    if array.dtype != np.float32 or array.shape[1:] != (4, 2048):
      raise ValueError("invalid formal OFF/DIFF array")
  return converted


def train(out: Path) -> None:
  original = direct.training_arrays
  direct.training_arrays = training_arrays
  try:
    direct.train_joint(out)
  finally:
    direct.training_arrays = original
  entry_path = out / "gan_pair_entry.json"
  entry = read(entry_path)
  entry["representation"] = "OFF/DIFF"
  write(entry_path, entry)
  done_path = out / "gan_pair_completion.json"
  done = read(done_path)
  done["status"] = "FORMAL_JOINT_OFFDIFF_G50_COMPLETE"
  done["representation"] = "OFF/DIFF"
  write(done_path, done)


def export(out: Path) -> None:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass

  cfg = binding(out)
  generator, done = direct.load_joint_generator(out)
  base = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  mask = mi.protected_mask(base.shape[-1])
  output = np.lib.format.open_memmap(
      out / "banks" / f"{ARM}_input.npy", mode="w+", dtype="float32", shape=base.shape
  )
  max_roi_formula_error = 0.0
  with np.load(out / "paired_donors.npz") as donors:
    donor_off = np.asarray(donors["scaled_off"], dtype=np.float32)
    donor_on = np.asarray(donors["scaled_on"], dtype=np.float32)
    assignment = np.asarray(donors["assignment"], dtype=np.int64)
    for start in range(0, len(base), 64):
      stop = min(start + 64, len(base))
      indices = np.arange(start, stop)
      native = np.asarray(base[indices])
      scaled, scalar = mi.finalise_pair(native, mask, False)
      with torch.no_grad():
        generated = generator(
            torch.from_numpy(pack_offdiff(scaled)).to("cuda")
        ).cpu().numpy().astype(np.float32)
      generated_pair = unpack_offdiff(generated) * scalar[:, None, None, None]
      assigned_off = np.ascontiguousarray(donor_off[assignment[indices]])
      assigned_on = np.ascontiguousarray(donor_on[assignment[indices]])
      built = build_pairs(
          native, assigned_on, assigned_off, generated_pair[:, 1], generated_pair[:, 0]
      )["P"]
      with torch.no_grad():
        hp_off = _highpass(torch.from_numpy(assigned_off), 33).numpy()
        hp_on = _highpass(torch.from_numpy(assigned_on), 33).numpy()
      expected_roi = native.copy()
      expected_roi[:, 0] += np.float32(0.5) * hp_off
      expected_roi[:, 1] += np.float32(0.5) * hp_on
      max_roi_formula_error = max(
          max_roi_formula_error,
          float(np.max(np.abs(built[..., mask] - expected_roi[..., mask]))),
      )
      final, _ = mi.finalise_mrsnet_pair(built, mask, False)
      output[indices] = mi._mrsnet_order(final)
      if start % 2048 == 0:
        print(f"[offdiff-export] {stop}/10000", flush=True)
  output.flush()
  if max_roi_formula_error != 0.0:
    raise AssertionError(f"OFF/DIFF ROI construction mismatch: {max_roi_formula_error}")
  final_bank = np.load(out / "banks" / f"{ARM}_input.npy", mmap_mode="r")
  canonical = np.asarray(final_bank[:, :, [1, 0], :])
  off_peak = np.hypot(canonical[:, 0, 0], canonical[:, 0, 1]).max(axis=1)
  if not np.allclose(off_peak, 1.0, rtol=2e-6, atol=2e-6):
    raise AssertionError("OFF/DIFF final OFF maximum is not one")
  artifacts = {path.name: sha(path) for path in (out / "banks").iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "MATCHED_JOINT_OFFDIFF_PILOT_EXPORT_ACCEPTED",
      "condition": CONDITION,
      "rows": len(base),
      "joint_channel_order": ["OFF real", "OFF imaginary", "DIFF real", "DIFF imaginary"],
      "DIFF_definition": "ON-OFF",
      "same_paired_donor_assignment": True,
      "ROI_texture": "0.5*HP33 of assigned paired donor OFF/ON",
      "ROI_formula_max_difference": max_roi_formula_error,
      "generated_region": "Non-ROI only",
      "final_normalisation": "full-band complex OFF maximum shared by OFF and ON",
      "checkpoint_sha256": done["checkpoint_sha256"],
      "artifact_sha256": artifacts,
  })


def diagnostic(out: Path) -> None:
  cfg = binding(out)
  accepted = read(out / "suite_export_acceptance.json")
  for name, digest in accepted["artifact_sha256"].items():
    if sha(out / "banks" / name) != digest:
      raise RuntimeError(f"changed pilot bank artifact: {name}")
  with np.load(out / "membership_labels.npz") as split:
    validation = np.asarray(split["validation"], dtype=np.int64)
  source = Path(cfg["source_paired_block"])
  pair_banks = {
      "O": direct._canonical_bank(source / "banks/O_input.npy", validation),
      "P": direct._canonical_bank(source / "banks/P_input.npy", validation),
      ARM: direct._canonical_bank(out / "banks" / f"{ARM}_input.npy", validation),
  }
  with np.load(out / "paired_donors.npz") as donors:
    donor_validation = np.asarray(donors["validation_indices"], dtype=np.int64)
    donor_off = np.asarray(donors["scaled_off"][donor_validation])
    donor_on = np.asarray(donors["scaled_on"][donor_validation])
  donor_scale = np.hypot(donor_off[:, 0], donor_off[:, 1]).max(axis=1)
  real_pair = np.stack((donor_off, donor_on), axis=1) / donor_scale[:, None, None, None]
  masks = {
      "full": np.ones(2048, dtype=bool),
      "roi": mi.protected_mask(2048),
      "nonroi": ~mi.protected_mask(2048),
  }
  result = {}
  for name, pair in {**pair_banks, "real_validation_donors": real_pair}.items():
    result[name] = {
        region: {
            metric: direct._summary(values)
            for metric, values in direct._paired_metrics(pair, mask).items()
        }
        for region, mask in masks.items()
    }
  write(out / "pair_diagnostic.json", {
      "status": "MATCHED_JOINT_OFFDIFF_PILOT_DIAGNOSTIC_COMPLETE",
      "selection_role": "reported only; not used to select checkpoint or stop CAEQ",
      "simulation_validation_rows": int(len(validation)),
      "real_validation_donors": int(len(donor_validation)),
      "metrics": result,
  })


def train_caeq(out: Path) -> None:
  cfg = binding(out)
  if not (out / "pair_diagnostic.json").is_file():
    raise RuntimeError("paired diagnostic must precede CAEQ")
  matched.caeq(out, ARM, 1)
  actual = read(out / "Q1_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"]["Q1"]
  if actual != expected:
    raise RuntimeError("pilot Q1 CAEQ initial weights differ from matched controls")


def evaluate(out: Path, direct_root: Path) -> None:
  cfg = binding(out)
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  with np.load(out / "benchmark_native.npz") as data:
    pairs = data["pairs"]
    reference = data["reference"]
    ids = data["ids"].tolist()
  benchmark_input, _ = mi.evaluation_input(pairs, "A")
  folder = out / "CAEQ/Q1" / ARM
  done = read(folder / "completion.json")
  if sha(folder / "model.keras") != done["model_sha256"]:
    raise RuntimeError("changed pilot CAEQ model")
  model = AutoencoderQuantifier.load(str(folder))
  raw = model.predict(benchmark_input, verbose=0)
  if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
    raise RuntimeError("invalid pilot benchmark prediction")
  model.predict = lambda inp, verbose=0, values=raw: values.copy()
  analyse_model(
      model, benchmark_input, reference.copy(), str(folder), "benchmark_all_max",
      id=ids, norm="max", save_conc=True, verbose=0, image_dpi=[], create_plots=False,
  )
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  result = {
      "condition": CONDITION,
      "official_5met_MAE": official["total"]["abserror"]["mean"],
      "per_metabolite_MAE": {
          metabolite: official[metabolite]["abserror"]["mean"]
          for metabolite in mi.METABOLITES
      },
      "official_JSON_sha256": sha(official_path),
  }
  tf.keras.backend.clear_session()
  write(out / "benchmark_completion.json", {
      "status": "MATCHED_JOINT_OFFDIFF_PILOT_BENCHMARK_COMPLETE",
      "results": {f"Q1/{ARM}": result},
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with one nested CAEQ repeat",
  })

  source_results = read(Path(cfg["source_paired_block"]) / "benchmark_completion.json")["results"]
  direct_results = read(direct_root.resolve() / "block01/benchmark_completion.json")["results"]
  controls = {
      "direct_joint_J": direct_results["Q1/J"],
      "independent_pair_P": source_results["Q1/P"],
      "OFF_only_O": source_results["Q1/O"],
  }
  pilot_value = float(result["official_5met_MAE"])
  comparisons = {
      name: {
          "control_5met_MAE": float(value["official_5met_MAE"]),
          "pilot_minus_control": pilot_value - float(value["official_5met_MAE"]),
      }
      for name, value in controls.items()
  }
  write(out.parent / "pilot_summary.json", {
      "status": "MATCHED_JOINT_OFFDIFF_SINGLE_BLOCK_SCREEN_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "pilot": result,
      "controls": controls,
      "comparisons": comparisons,
      "interpretation_boundary": (
          "one block and one Q repeat; a screening result, not a replicated method conclusion"
      ),
  })


def run_worker(out: Path, stage: str) -> None:
  interpreter = (
      [str(ROOT / "run-tfgpu.sh")]
      if stage in ("environment", "caeq", "evaluate")
      else [sys.executable]
  )
  command = interpreter + [
      str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)
  ]
  log_path = out / f"{stage}.log"
  if log_path.exists():
    log_path = out / f"{stage}-retry-{int(time.time())}.log"
  with log_path.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING", "stage": stage, "pipeline_pid": os.getpid(),
        "worker_pid": child.pid, "updated_unix": time.time(),
        "command": command, "log": str(log_path),
    })
    code = child.wait()
  if code:
    raise RuntimeError(f"{stage} exited {code}; inspect {log_path}")


def run_block(out: Path, direct_root: Path) -> None:
  binding(out)
  write(out / "pipeline_launch.json", {
      "pid": os.getpid(), "started_unix": time.time(),
      "launch_sha256": sha(out / "launch.json"),
  })
  stages = (
      ("gan", out / "gan_pair_completion.json"),
      ("export", out / "suite_export_acceptance.json"),
      ("diagnostic", out / "pair_diagnostic.json"),
      ("environment", out / "tensorflow_environment.json"),
      ("caeq", out / "CAEQ/Q1" / ARM / "completion.json"),
      ("evaluate", out / "benchmark_completion.json"),
  )
  for stage, completion in stages:
    if not completion.is_file():
      run_worker(out, stage)
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE", "pipeline_pid": os.getpid(),
      "completed_unix": time.time(),
  })
  write(out.parent / "queue_status.json", {
      "status": "COMPLETE", "summary_sha256": sha(out.parent / "pilot_summary.json"),
      "completed_unix": time.time(),
  })


def queue(root: Path, direct_root: Path) -> None:
  write(root / "queue_status.json", {
      "status": "RUNNING", "pid": os.getpid(), "started_unix": time.time(),
  })
  try:
    run_block(root / "block01", direct_root)
  except Exception as error:
    write(root / "failure.json", {
        "status": "FAILED", "error": repr(error),
        "traceback": traceback.format_exc(), "failed_unix": time.time(),
    })
    write(root / "queue_status.json", {
        "status": "FAILED", "error": repr(error), "failed_unix": time.time(),
    })
    raise


def self_test() -> None:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass
  from mrsnet.gan_torch.cyclegan_1d import CycleGANConfig, CycleGANTorch

  rng = np.random.default_rng(20261109)
  pair = rng.normal(scale=0.2, size=(7, 2, 2, 64)).astype(np.float32)
  encoded = pack_offdiff(pair)
  decoded = unpack_offdiff(encoded)
  np.testing.assert_allclose(decoded, pair, rtol=2e-6, atol=2e-7)

  donor = rng.normal(scale=0.1, size=(7, 2, 2, 64)).astype(np.float32)
  with torch.no_grad():
    hp_off = _highpass(torch.from_numpy(donor[:, 0]), 5).numpy()
    hp_on = _highpass(torch.from_numpy(donor[:, 1]), 5).numpy()
    hp_encoded = _highpass(torch.from_numpy(pack_offdiff(donor)), 5).numpy()
  injected = unpack_offdiff(encoded + np.float32(0.5) * hp_encoded)
  expected = pair.copy()
  expected[:, 0] += np.float32(0.5) * hp_off
  expected[:, 1] += np.float32(0.5) * hp_on
  np.testing.assert_allclose(injected, expected, rtol=2e-6, atol=3e-7)

  cfg = CycleGANConfig(
      in_channels=4, out_channels=4, g_base=4, d_base=4, g_blocks=1,
      d_spectral_norm=True, d_no_norm=True, exp_discriminator_view="roi_mask",
      roi_noise_inject=True, roi_noise_alpha=0.5, roi_noise_kernel=5,
      keep_roi_ppm_ranges=mi.ROI_RANGES, fcae_length=64,
  )
  model = CycleGANTorch(cfg)
  output = model._g_sim_to_exp(torch.from_numpy(encoded))
  if tuple(output.shape) != (7, 4, 64) or not torch.isfinite(output).all():
    raise AssertionError("OFF/DIFF generator self-test failed")
  print("joint OFF/DIFF pilot self-test PASS")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--stage", required=True,
      choices=(
          "self-test", "freeze", "gan", "export", "diagnostic", "environment",
          "caeq", "evaluate", "block", "queue",
      ),
  )
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--direct-root", type=Path, default=DIRECT_ROOT)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if args.stage == "self-test":
    self_test()
  elif args.stage == "freeze":
    freeze(args.root, args.source_root)
  elif args.stage == "queue":
    queue(args.root.resolve(), args.direct_root.resolve())
  else:
    if args.output is None:
      parser.error(f"--output is required for stage {args.stage}")
    out = args.output.resolve()
    if args.stage == "gan":
      train(out)
    elif args.stage == "export":
      export(out)
    elif args.stage == "diagnostic":
      diagnostic(out)
    elif args.stage == "environment":
      matched.tf_environment(out)
    elif args.stage == "caeq":
      train_caeq(out)
    elif args.stage == "evaluate":
      evaluate(out, args.direct_root)
    elif args.stage == "block":
      run_block(out, args.direct_root)


if __name__ == "__main__":
  main()
