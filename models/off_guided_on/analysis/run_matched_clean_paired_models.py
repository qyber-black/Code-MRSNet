#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched clean-input F, D+R, and F+pair-critic experiment.

The experiment reuses the independently audited clean-lane O/P/J suite and the
audited clean same-row-DIFF bank.  It adds exactly three generator arms:

* F: generate the complete DIFF from clean-O OFF;
* DR: preserve the same-row clean DIFF and add a bounded learned residual;
* PC: the F arm with one additional critic on concatenated [OFF, ON].

All arms retain the existing three upstream blocks and two nested Q repeats.
No 8--10-seed quantifier expansion is performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


CLEAN_ROOT = ROOT / "outputs/cycle_gan_run/matched_clean_lane_on_20261107_v1"
CLEAN_D_ROOT = ROOT / "outputs/off_guided_on/matched_clean_diff_20261114_v3"
F_METHOD_LAUNCH = (
    ROOT / "outputs/off_guided_on/matched_off_guided_on_three_block_20261110_v1"
    / "block02/launch.json"
)
DR_METHOD_LAUNCH = (
    ROOT / "outputs/off_guided_on/matched_diff_preserving_on_three_block_20261111_v1"
    / "workers/block02/block01/launch.json"
)
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/matched_clean_paired_models_20261114_v1"
ARMS = ("F", "DR", "PC")
INTERNAL_ARM = {"F": "H", "DR": "L", "PC": "H"}
CONDITIONS = {
    "F": "clean-input OFF-guided full-DIFF generation",
    "DR": "clean same-row DIFF plus bounded learned residual",
    "PC": "clean full-DIFF generation plus explicit joint OFF/ON pair critic",
}


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def plain(value):
  if isinstance(value, dict):
    return {str(key): plain(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [plain(item) for item in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  return value


def hardlink_or_copy(source: Path, destination: Path) -> str:
  destination.parent.mkdir(parents=True, exist_ok=True)
  try:
    os.link(source, destination)
    return "hardlink"
  except OSError:
    shutil.copyfile(source, destination)
    return "copy"


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      if sha(path) != digest:
        raise RuntimeError(f"frozen {group} changed: {path}")
  return cfg


def _source_checks() -> tuple[dict, dict]:
  clean_audit = read(CLEAN_ROOT / "independent_summary_audit.json")
  clean_d_audit = read(CLEAN_D_ROOT / "independent_audit.json")
  if clean_audit["status"] != "INDEPENDENT_AUDIT_PASS":
    raise RuntimeError("clean-lane source audit is not passing")
  if clean_d_audit["status"] != "MATCHED_CLEAN_DIFF_INDEPENDENT_AUDIT_PASS":
    raise RuntimeError("clean-D source audit is not passing")
  return read(F_METHOD_LAUNCH), read(DR_METHOD_LAUNCH)


def freeze(root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW output root under outputs/")
  f_method, dr_method = _source_checks()
  code_paths = [
      Path(__file__).resolve(),
      ROOT / "models/off_guided_on/pair_critic.py",
      ROOT / "models/off_guided_on/model.py",
      ROOT / "models/off_guided_on/diff_preserving.py",
      ROOT / "models/off_guided_on/analysis/run_matched_off_guided_on_pilot.py",
      ROOT / "models/off_guided_on/analysis/run_matched_diff_preserving_on_pilot.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "run-tfgpu.sh",
      F_METHOD_LAUNCH,
      DR_METHOD_LAUNCH,
  ]
  for path in code_paths:
    if not path.is_file():
      raise FileNotFoundError(path)

  root.mkdir(parents=True)
  for index in range(1, 4):
    block_id = f"block{index:02d}"
    source = CLEAN_ROOT / block_id
    clean_d = CLEAN_D_ROOT / block_id
    if read(source / "status.json")["status"] != "BLOCK_COMPLETE":
      raise RuntimeError(f"{block_id}: clean source incomplete")
    if read(clean_d / "status.json")["status"] != "BLOCK_COMPLETE":
      raise RuntimeError(f"{block_id}: clean-D source incomplete")
    source_acceptance = read(source / "suite_export_acceptance.json")
    clean_d_acceptance = read(clean_d / "suite_export_acceptance.json")
    if source_acceptance["status"] != "MATCHED_CLEAN_LANE_SUITE_EXPORT_ACCEPTED":
      raise RuntimeError(f"{block_id}: clean source export not accepted")
    if clean_d_acceptance["status"] != "MATCHED_CLEAN_DIFF_EXPORT_ACCEPTED":
      raise RuntimeError(f"{block_id}: clean-D export not accepted")
    source_launch = read(source / "launch.json")
    if source_launch["block"]["id"] != block_id:
      raise RuntimeError(f"{block_id}: source identity mismatch")

    common_inputs = {
        "source_launch": source / "launch.json",
        "source_acceptance": source / "suite_export_acceptance.json",
        "source_benchmark": source / "benchmark_completion.json",
        "clean_D_launch": clean_d / "launch.json",
        "clean_D_acceptance": clean_d / "suite_export_acceptance.json",
        "clean_O_bank": source / "banks/O_input.npy",
        "clean_D_bank": clean_d / "banks/D_input.npy",
        "full_target": source / "banks/full_target.npy",
        "labels": source / "banks/labels_sum.npy",
        "membership": source / "membership_labels.npz",
        "paired_donors": source / "paired_donors.npz",
        "benchmark_native": source / "benchmark_native.npz",
        "Q1_weights": source / "Q1_initial_weights.json",
        "Q2_weights": source / "Q2_initial_weights.json",
    }
    for path in common_inputs.values():
      if not path.is_file():
        raise FileNotFoundError(path)
    if sha(common_inputs["clean_O_bank"]) != source_acceptance["artifact_sha256"]["O_input.npy"]:
      raise RuntimeError(f"{block_id}: clean-O bank changed")
    if sha(common_inputs["clean_D_bank"]) != clean_d_acceptance["artifact_sha256"]["D_input.npy"]:
      raise RuntimeError(f"{block_id}: clean-D bank changed")

    for arm in ARMS:
      out = root / block_id / arm
      banks = out / "banks"
      banks.mkdir(parents=True)
      links = {
          "membership_labels.npz": hardlink_or_copy(common_inputs["membership"], out / "membership_labels.npz"),
          "paired_donors.npz": hardlink_or_copy(common_inputs["paired_donors"], out / "paired_donors.npz"),
          "benchmark_native.npz": hardlink_or_copy(common_inputs["benchmark_native"], out / "benchmark_native.npz"),
          "full_target.npy": hardlink_or_copy(common_inputs["full_target"], banks / "full_target.npy"),
          "labels_sum.npy": hardlink_or_copy(common_inputs["labels"], banks / "labels_sum.npy"),
      }
      if arm == "DR":
        model_cfg = dict(dr_method["model"])
        paths = {
            "source_S_bank": str(common_inputs["clean_D_bank"]),
            "source_O_bank": str(common_inputs["clean_D_bank"]),
            "source_benchmark": str(common_inputs["source_benchmark"]),
            "clean_O_bank": str(common_inputs["clean_O_bank"]),
            "clean_D_bank": str(common_inputs["clean_D_bank"]),
        }
      else:
        model_cfg = dict(f_method["model"])
        if arm == "PC":
          model_cfg["lambda_adv_pair"] = 1.0
        paths = {
                    # The clean-D pair has the exact clean-O OFF lane and the
                    # desired same-row clean ON target for the content losses.
            "source_O_bank": str(common_inputs["clean_D_bank"]),
            "source_benchmark": str(common_inputs["source_benchmark"]),
            "clean_O_bank": str(common_inputs["clean_O_bank"]),
            "clean_D_bank": str(common_inputs["clean_D_bank"]),
        }
      launch = {
          "status": "MATCHED_CLEAN_PAIRED_MODEL_ARM_FROZEN",
          "protocol_version": "matched-clean-F-DR-paircritic-v1-20261114",
          "authorization": "2026-11-14 user: launch three groups; no 8-10 seed expansion",
          "block": source_launch["block"],
          "arm": arm,
          "internal_arm": INTERNAL_ARM[arm],
          "condition": CONDITIONS[arm],
          "model": model_cfg,
          "scope": "three upstream blocks; fixed G50; Q1/Q2 only; official 144 benchmark",
          "selection": "fixed generator epoch50; restored CAEQ validation weights; no phantom selection",
          "construction": {
              "generator_input": "accepted clean-input O OFF; bitwise identical to clean-D OFF",
              "simulation_content_target": "same-row clean simulated DIFF from accepted clean-D bank",
              "DR_base": "same-row clean DIFF; bounded residual exactly zero in protected ROI",
              "PC_only_change_vs_F": "additional four-channel critic on concatenated [OFF, ON] with lambda=1",
          },
          "fixed_variables": [
              "10000 identities; exact 8000/2000 membership",
              "paired MEGA-PRESS donor split",
              "block-specific generator seed",
              "G50 and batch/minibatch schedule",
              "Q1/Q2 initialisation and shuffle seeds only",
              "same CAEQ architecture and loss",
              "same native 144-acquisition benchmark; official max normalisation",
          ],
          "paths": paths,
          "baseline_initial_weight_sha256": {
              f"Q{repeat}": read(source / f"Q{repeat}_initial_weights.json")["sha256"]
              for repeat in (1, 2)
          },
          "baseline_benchmark_sha256": sha(common_inputs["source_benchmark"]),
          "link_modes": links,
          "source_sha256": {str(path): sha(path) for path in code_paths},
          "input_sha256": {str(path): sha(path) for path in common_inputs.values()},
          "created_unix": time.time(),
      }
      write(out / "launch.json", plain(launch))
      binding(out)
      write(out / "status.json", {
          "status": "FROZEN_NOT_STARTED",
          "block": block_id,
          "arm": arm,
          "new_GAN_fits": 1,
          "new_CAEQ_fits": 2,
          "created_unix": time.time(),
      })
  write(root / "queue_status.json", {
      "status": "THREE_BLOCK_THREE_ARM_FROZEN_NOT_STARTED",
      "arms": list(ARMS),
      "new_GAN_fits": 9,
      "new_CAEQ_fits": 18,
      "quantifier_repeats_per_block": 2,
      "seed_expansion": False,
      "created_unix": time.time(),
  })
  print(f"[freeze] {root} three-arm clean contract PASS", flush=True)


def _torch_modules():
  from models.off_guided_on.analysis import run_matched_off_guided_on_pilot as fmod
  from models.off_guided_on.analysis import run_matched_diff_preserving_on_pilot as drmod

  return fmod, drmod


def _pair_critic_patch(fmod) -> None:
  from models.off_guided_on.pair_critic import (
      OffGuidedOnPairCriticConfig,
      OffGuidedOnPairCriticGAN,
  )

  fmod.OffGuidedOnConfig = OffGuidedOnPairCriticConfig
  fmod.OffGuidedOnGAN = OffGuidedOnPairCriticGAN


def train_arm(out: Path) -> None:
  cfg = binding(out)
  arm = cfg["arm"]
  fmod, drmod = _torch_modules()
  if arm == "DR":
    drmod.train(out)
  else:
    if arm == "PC":
      _pair_critic_patch(fmod)
    fmod.train(out)


def export_arm(out: Path) -> None:
  cfg = binding(out)
  arm = cfg["arm"]
  fmod, drmod = _torch_modules()
  if arm == "DR":
    drmod.export(out)
  else:
    if arm == "PC":
      _pair_critic_patch(fmod)
    fmod.export(out)
  internal = INTERNAL_ARM[arm]
  bank = np.load(out / "banks" / f"{internal}_input.npy", mmap_mode="r")
  clean_o = np.load(cfg["paths"]["clean_O_bank"], mmap_mode="r")
  if bank.shape != clean_o.shape or bank.dtype != np.float32:
    raise RuntimeError("unexpected exported clean arm bank")
  off_delta = float(np.max(np.abs(bank[:, 0] - clean_o[:, 0])))
  if off_delta != 0.0:
    raise RuntimeError(f"{arm}: exported OFF differs from accepted clean-O: {off_delta}")
  receipt = read(out / "suite_export_acceptance.json")
  receipt.update({
      "external_arm": arm,
      "external_condition": CONDITIONS[arm],
      "accepted_clean_O_OFF_max_difference": off_delta,
      "clean_input": True,
  })
  write(out / "suite_export_acceptance.json", receipt)


def environment(out: Path) -> None:
  binding(out)
  matched.tf_environment(out)


def caeq(out: Path, repeat: int) -> None:
  cfg = binding(out)
  internal = INTERNAL_ARM[cfg["arm"]]
  matched.caeq(out, internal, repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"][f"Q{repeat}"]
  if actual != expected:
    raise RuntimeError(f"{cfg['arm']} Q{repeat}: initial weights are not matched")


def evaluate(out: Path) -> None:
  cfg = binding(out)
  internal = INTERNAL_ARM[cfg["arm"]]
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  with np.load(out / "benchmark_native.npz") as data:
    pairs = data["pairs"]
    reference = data["reference"]
    ids = data["ids"].tolist()
  benchmark_input, _ = mi.evaluation_input(pairs, "A")
  results = {}
  for repeat in (1, 2):
    folder = out / "CAEQ" / f"Q{repeat}" / internal
    done = read(folder / "completion.json")
    if sha(folder / "model.keras") != done["model_sha256"]:
      raise RuntimeError("saved CAEQ model changed")
    model = AutoencoderQuantifier.load(str(folder))
    raw = model.predict(benchmark_input, verbose=0)
    if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
      raise RuntimeError("invalid benchmark predictions")
    model.predict = lambda inp, verbose=0, values=raw: values.copy()
    analyse_model(
        model, benchmark_input, reference.copy(), str(folder),
        "benchmark_all_max", id=ids, norm="max", save_conc=True,
        verbose=0, image_dpi=[], create_plots=False,
    )
    official_path = folder / "benchmark_all_max_concentration_errors.json"
    official = read(official_path)
    if official["norm"] != "max" or len(official["predicted"]) != 144:
      raise RuntimeError("wrong official benchmark output")
    results[f"Q{repeat}"] = {
        "official_5met_MAE": official["total"]["abserror"]["mean"],
        "per_metabolite_MAE": {
            met: official[met]["abserror"]["mean"] for met in mi.METABOLITES
        },
        "official_JSON_sha256": sha(official_path),
    }
    tf.keras.backend.clear_session()
  source_benchmark = Path(cfg["paths"]["source_benchmark"])
  if sha(source_benchmark) != cfg["baseline_benchmark_sha256"]:
    raise RuntimeError("clean source benchmark changed")
  write(out / "benchmark_completion.json", {
      "status": "MATCHED_CLEAN_PAIRED_MODEL_ARM_BENCHMARK_COMPLETE",
      "arm": cfg["arm"],
      "condition": CONDITIONS[cfg["arm"]],
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block; Q1/Q2 are nested repeats",
  })


def _run_worker(out: Path, stage: str, repeat: int | None = None) -> None:
  interpreter = [str(ROOT / "run-tfgpu.sh")] if stage in ("environment", "caeq", "evaluate") else [sys.executable]
  command = interpreter + [str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-Q{repeat}" if repeat is not None else "")
  log = out / f"{label}.log"
  with log.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING", "stage": stage, "repeat": repeat,
        "pipeline_pid": os.getpid(), "worker_pid": child.pid,
        "command": command, "log": str(log), "updated_unix": time.time(),
    })
    code = child.wait()
  if code:
    raise RuntimeError(f"{out.name} {label} exited {code}; inspect {log}")


def run_arm(out: Path) -> None:
  cfg = binding(out)
  if not (out / "training_completion.json").is_file():
    _run_worker(out, "train")
  if not (out / "suite_export_acceptance.json").is_file():
    _run_worker(out, "export")
  if not (out / "tensorflow_environment.json").is_file():
    _run_worker(out, "environment")
  internal = INTERNAL_ARM[cfg["arm"]]
  for repeat in (1, 2):
    if not (out / "CAEQ" / f"Q{repeat}" / internal / "completion.json").is_file():
      _run_worker(out, "caeq", repeat)
  if not (out / "benchmark_completion.json").is_file():
    _run_worker(out, "evaluate")
  write(out / "status.json", {
      "status": "BLOCK_ARM_COMPLETE", "arm": cfg["arm"],
      "completed_unix": time.time(),
  })


def mean_sd(values: list[float]) -> dict:
  array = np.asarray(values, dtype=np.float64)
  return {
      "block_values": array.tolist(),
      "mean": float(array.mean()),
      "sample_SD": float(array.std(ddof=1)),
  }


def summarise(root: Path) -> None:
  rows = {}
  for arm in ARMS:
    block_values = []
    met_values = {met: [] for met in mi.METABOLITES}
    q_values = {}
    for index in range(1, 4):
      block_id = f"block{index:02d}"
      result = read(root / block_id / arm / "benchmark_completion.json")["results"]
      values = [float(result[f"Q{repeat}"]["official_5met_MAE"]) for repeat in (1, 2)]
      block_values.append(float(np.mean(values)))
      q_values[block_id] = values
      for met in mi.METABOLITES:
        met_values[met].append(float(np.mean([
            result[f"Q{repeat}"]["per_metabolite_MAE"][met]
            for repeat in (1, 2)
        ])))
    rows[arm] = {
        "condition": CONDITIONS[arm],
        "Q_values": q_values,
        "official_5met_MAE": mean_sd(block_values),
        "per_metabolite": {met: mean_sd(values) for met, values in met_values.items()},
    }
  comparisons = {}
  for left, right in (("PC", "F"), ("DR", "F")):
    left_values = rows[left]["official_5met_MAE"]["block_values"]
    right_values = rows[right]["official_5met_MAE"]["block_values"]
    comparisons[f"{left}-{right}"] = mean_sd([
        a - b for a, b in zip(left_values, right_values)
    ])
  write(root / "three_block_summary.json", {
      "status": "MATCHED_CLEAN_PAIRED_MODELS_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE",
      "replication_unit": "upstream block mean after nested Q1/Q2",
      "seed_expansion": False,
      "rows": rows,
      "matched_comparisons": comparisons,
  })


def queue(root: Path) -> None:
  write(root / "queue_status.json", {
      "status": "RUNNING", "pid": os.getpid(), "started_unix": time.time(),
      "arms": list(ARMS), "seed_expansion": False,
  })
  try:
    for index in range(1, 4):
      block_id = f"block{index:02d}"
      for arm in ARMS:
        write(root / "queue_status.json", {
            "status": "RUNNING", "pid": os.getpid(), "block": block_id,
            "arm": arm, "seed_expansion": False, "updated_unix": time.time(),
        })
        run_arm(root / block_id / arm)
    summarise(root)
    write(root / "queue_status.json", {
        "status": "COMPLETE", "pid": os.getpid(),
        "summary_sha256": sha(root / "three_block_summary.json"),
        "completed_unix": time.time(), "seed_expansion": False,
    })
  except Exception as exc:
    write(root / "failure.json", {
        "status": "FAILED", "error": repr(exc), "traceback": traceback.format_exc(),
        "failed_unix": time.time(),
    })
    write(root / "queue_status.json", {
        "status": "FAILED", "pid": os.getpid(), "error": repr(exc),
        "failed_unix": time.time(), "seed_expansion": False,
    })
    raise


def self_test() -> None:
  import torch
  from models.off_guided_on.model import OffGuidedOnConfig, OffGuidedOnGAN
  from models.off_guided_on.pair_critic import (
      OffGuidedOnPairCriticConfig, OffGuidedOnPairCriticGAN,
  )

  seed = 321
  mask = torch.zeros(128, dtype=torch.bool)
  mask[32:80] = True
  base_kwargs = dict(
      channels=2, spectral_length=128, latent_dim=4, g_base=4, d_base=4,
      g_blocks=1, lowpass_kernel=5, d_spectral_norm=False, d_no_norm=True,
  )
  torch.manual_seed(seed)
  base = OffGuidedOnGAN(OffGuidedOnConfig(**base_kwargs), mask)
  base_g = {key: value.detach().clone() for key, value in base.G_diff.state_dict().items()}
  base_rng = torch.get_rng_state().clone()
  torch.manual_seed(seed)
  pair = OffGuidedOnPairCriticGAN(
      OffGuidedOnPairCriticConfig(**base_kwargs, lambda_adv_pair=1.0), mask
  )
  for key, value in pair.G_diff.state_dict().items():
    if not torch.equal(value, base_g[key]):
      raise AssertionError("pair-critic generator initialisation differs from F")
  if not torch.equal(torch.get_rng_state(), base_rng):
    raise AssertionError("pair-critic construction changed subsequent latent RNG")
  tensors = [torch.randn(2, 2, 128) for _ in range(4)]
  z1 = torch.randn(2, 4)
  z2 = torch.randn(2, 4)
  losses = pair.train_step(*tensors, z1, z2)
  if not all(np.isfinite(value) for value in losses.values()) or "D_pair" not in losses:
    raise AssertionError("pair-critic train step failed")
  print("self-test PASS", flush=True)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--stage", required=True, choices=(
      "self-test", "freeze", "queue", "train", "export", "environment", "caeq", "evaluate",
  ))
  parser.add_argument("--output", default=str(DEFAULT_ROOT))
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  out = Path(args.output).resolve()
  if args.stage == "self-test":
    self_test()
  elif args.stage == "freeze":
    freeze(out)
  elif args.stage == "queue":
    queue(out)
  elif args.stage == "train":
    train_arm(out)
  elif args.stage == "export":
    export_arm(out)
  elif args.stage == "environment":
    environment(out)
  elif args.stage == "caeq":
    if args.repeat is None:
      raise ValueError("--repeat required for caeq")
    caeq(out, args.repeat)
  elif args.stage == "evaluate":
    evaluate(out)


if __name__ == "__main__":
  main()
