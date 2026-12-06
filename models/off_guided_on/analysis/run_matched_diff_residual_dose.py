#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched residual-dose ablation for the accepted DIFF-preserving ON bank.

This export-only experiment does not retrain the GAN.  It decomposes the
accepted L bank into the same-row, label-preserving base DIFF and the learned
residual, then exports three prespecified doses::

    DIFF_alpha = base_DIFF + alpha * residual, alpha in {0, 0.1, 0.2}

Each bank receives its own matched Q1/Q2 CAEQ fit and official 144-acquisition
benchmark evaluation.  The accepted alpha=1 L result and O/P controls are
reused only for comparison.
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


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import (
    hardlink_or_copy,
)
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write
SOURCE_ROOT = (
    ROOT / "outputs/off_guided_on/matched_diff_preserving_on_pilot_20261110_v1"
)
DEFAULT_ROOT = (
    ROOT / "outputs/off_guided_on/matched_diff_residual_dose_20261110_v2"
)
ARM_ALPHA = {"L0": 0.0, "L10": 0.1, "L20": 0.2}
CONDITIONS = {
    "L0": "same-row base DIFF only (alpha=0; no learned residual)",
    "L10": "same-row base DIFF plus 0.1x learned residual",
    "L20": "same-row base DIFF plus 0.2x learned residual",
    "L100": "same-row base DIFF plus 1.0x learned residual (accepted L)",
    "O": "CycleGAN OFF transfer only",
    "P": "independent CycleGAN OFF+ON transfer",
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


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      if sha(path) != digest:
        raise RuntimeError(f"frozen {group} changed: {path}")
  return cfg


def _canonical_rows(bank: np.ndarray, indices: np.ndarray) -> np.ndarray:
  rows = np.asarray(bank[indices], dtype=np.float32)
  pair = np.ascontiguousarray(rows[:, :, [1, 0], :])
  if pair.ndim != 4 or pair.shape[1:3] != (2, 2) or not np.isfinite(pair).all():
    raise ValueError("invalid canonical OFF/ON rows")
  return pair


def _scaled_source_diff_rows(
    source_bank: np.ndarray,
    reference_bank: np.ndarray,
    indices: np.ndarray,
    *,
    chunk_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
  indices = np.asarray(indices, dtype=np.int64)
  output = np.empty((len(indices), 2, source_bank.shape[-1]), dtype=np.float32)
  ratios = np.empty(len(indices), dtype=np.float32)
  maximum_error = 0.0
  for start in range(0, len(indices), chunk_size):
    stop = min(start + chunk_size, len(indices))
    rows = indices[start:stop]
    source = _canonical_rows(source_bank, rows)
    reference = _canonical_rows(reference_bank, rows)
    source_on = source[:, 1].astype(np.float64)
    reference_on = reference[:, 1].astype(np.float64)
    denominator = np.sum(source_on * source_on, axis=(1, 2))
    if np.any(denominator <= np.finfo(np.float64).tiny):
      raise ValueError("source ON contains a zero-energy row")
    ratio64 = np.sum(source_on * reference_on, axis=(1, 2)) / denominator
    aligned = ratio64[:, None, None] * source_on
    error = float(np.max(np.abs(aligned - reference_on)))
    if error > 2e-6 or not np.isfinite(ratio64).all() or np.any(ratio64 <= 0):
      raise ValueError("source/reference ON lanes are not positive row-scaled pairs")
    source_diff = source[:, 1].astype(np.float64) - source[:, 0].astype(np.float64)
    output[start:stop] = (ratio64[:, None, None] * source_diff).astype(np.float32)
    ratios[start:stop] = ratio64.astype(np.float32)
    maximum_error = max(maximum_error, error)
  return output, ratios, maximum_error


def freeze(root: Path, source_root: Path) -> None:
  root = root.resolve()
  source_root = source_root.resolve()
  source = source_root / "block01"
  out = root / "block01"
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")

  source_launch = read(source / "launch.json")
  source_acceptance = read(source / "suite_export_acceptance.json")
  source_benchmark = read(source / "benchmark_completion.json")
  source_audit = read(source_root / "independent_audit.json")
  if source_acceptance["status"] != "MATCHED_DIFF_PRESERVING_ON_PILOT_EXPORT_ACCEPTED":
    raise RuntimeError("source L bank is not accepted")
  if source_benchmark["status"] != "MATCHED_DIFF_PRESERVING_ON_PILOT_BENCHMARK_COMPLETE":
    raise RuntimeError("source L benchmark is incomplete")
  if source_audit["status"] != "MATCHED_DIFF_PRESERVING_ON_PILOT_INDEPENDENT_AUDIT_PASS":
    raise RuntimeError("source L experiment lacks a passing independent audit")

  source_paths = {
      "launch": source / "launch.json",
      "acceptance": source / "suite_export_acceptance.json",
      "benchmark": source / "benchmark_completion.json",
      "audit": source_root / "independent_audit.json",
      "membership": source / "membership_labels.npz",
      "benchmark_native": source / "benchmark_native.npz",
      "S_input": source / "banks/S_input.npy",
      "O_input": source / "banks/O_input.npy",
      "L100_input": source / "banks/L_input.npy",
      "full_target": source / "banks/full_target.npy",
      "labels": source / "banks/labels_sum.npy",
      "scale_ratio": source / "source_to_reference_scale_ratio.npy",
      "Q1_weights": source / "Q1_initial_weights.json",
      "Q2_weights": source / "Q2_initial_weights.json",
  }
  for path in source_paths.values():
    if not path.is_file():
      raise FileNotFoundError(path)
  for name in ("S_input.npy", "O_input.npy", "L_input.npy", "full_target.npy", "labels_sum.npy"):
    expected = source_acceptance["artifact_sha256"][name]
    if sha(source / "banks" / name) != expected:
      raise RuntimeError(f"changed accepted source artifact: {name}")

  out.mkdir(parents=True)
  banks = out / "banks"
  banks.mkdir()
  link_modes = {
      "membership_labels.npz": hardlink_or_copy(
          source_paths["membership"], out / "membership_labels.npz"
      ),
      "benchmark_native.npz": hardlink_or_copy(
          source_paths["benchmark_native"], out / "benchmark_native.npz"
      ),
      "source_to_reference_scale_ratio.npy": hardlink_or_copy(
          source_paths["scale_ratio"], out / "source_to_reference_scale_ratio.npy"
      ),
  }
  for source_name, destination_name in (
      ("S_input", "S_input.npy"),
      ("O_input", "O_input.npy"),
      ("L100_input", "L100_input.npy"),
      ("full_target", "full_target.npy"),
      ("labels", "labels_sum.npy"),
  ):
    link_modes[destination_name] = hardlink_or_copy(
        source_paths[source_name], banks / destination_name
    )

  code = [
      Path(__file__).resolve(),
      ROOT / "models/off_guided_on/analysis/audit_matched_diff_residual_dose.py",
      ROOT / "models/off_guided_on/diff_preserving.py",
      ROOT / "models/off_guided_on/analysis/run_matched_diff_preserving_on_pilot.py",
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "run-tfgpu.sh",
  ]
  input_paths = list(source_paths.values()) + [
      out / "membership_labels.npz",
      out / "benchmark_native.npz",
      out / "source_to_reference_scale_ratio.npy",
      banks / "S_input.npy",
      banks / "O_input.npy",
      banks / "L100_input.npy",
      banks / "full_target.npy",
      banks / "labels_sum.npy",
  ]
  launch = {
      "status": "MATCHED_DIFF_RESIDUAL_DOSE_BLOCK_FROZEN",
      "protocol_version": "matched-diff-residual-dose-v1-20261110",
      "authorization": "2026-11-10 user: 好的开始",
      "block": source_launch["block"],
      "arms": list(ARM_ALPHA),
      "alpha": ARM_ALPHA,
      "condition": {arm: CONDITIONS[arm] for arm in ARM_ALPHA},
      "scope": "block01 export-only residual dose; three doses x Q1/Q2; official 144 benchmark",
      "primary_endpoint": (
          "official max-normalised 5-met MAE on the fixed 144-acquisition phantom; "
          "report Cr/GABA/Gln/Glu/NAA"
      ),
      "selection": "all alpha values prespecified and exported before CAEQ; no phantom-based selection",
      "prespecified_comparisons": [
          "each dose versus O",
          "each dose versus P",
          "each dose versus accepted alpha=1 L",
      ],
      "construction": (
          "accepted L residual r=(L_ON-L_OFF)-base_DIFF; "
          "DIFF_alpha=base_DIFF+alpha*r; ON_alpha=O_OFF+DIFF_alpha"
      ),
      "fixed_variables": [
          "same 10000 S/O/L identities and exact 8000/2000 membership",
          "same full target and sum labels",
          "same CAEQ architecture, loss, Q initialisation and shuffle seeds",
          "same native 144-acquisition benchmark and official max normalisation",
      ],
      "baseline_initial_weight_sha256": {
          "Q1": read(source_paths["Q1_weights"])["sha256"],
          "Q2": read(source_paths["Q2_weights"])["sha256"],
      },
      "paths": {
          "source_root": str(source_root),
          "source_block": str(source),
          "source_benchmark": str(source_paths["benchmark"]),
          "source_control_benchmark": source_launch["paths"]["source_benchmark"],
      },
      "link_modes": link_modes,
      "source_sha256": {str(path): sha(path) for path in code},
      "input_sha256": {str(path): sha(path) for path in input_paths},
      "created_unix": time.time(),
  }
  write(out / "launch.json", plain(launch))
  binding(out)
  write(root / "queue_status.json", {
      "status": "FROZEN_NOT_STARTED",
      "blocks": 1,
      "new_CAEQ_fits": 6,
      "arms": list(ARM_ALPHA),
      "created_unix": time.time(),
  })
  print(f"[freeze] {out} residual-dose contract PASS", flush=True)


def export(out: Path) -> None:
  cfg = binding(out)
  banks = out / "banks"
  source = np.load(banks / "S_input.npy", mmap_mode="r")
  reference = np.load(banks / "O_input.npy", mmap_mode="r")
  accepted_l = np.load(banks / "L100_input.npy", mmap_mode="r")
  saved_ratio = np.load(out / "source_to_reference_scale_ratio.npy", mmap_mode="r")
  expected_shape = (10000, 2, 2, 2048)
  if source.shape != reference.shape or source.shape != accepted_l.shape or source.shape != expected_shape:
    raise ValueError("unexpected S/O/L bank shape")

  outputs = {
      arm: np.lib.format.open_memmap(
          banks / f"{arm}_input.npy", mode="w+", dtype="float32", shape=expected_shape
      )
      for arm in ARM_ALPHA
  }
  maximum = {
      "source_ON_alignment_error": 0.0,
      "scale_ratio_difference": 0.0,
      "accepted_residual_absolute": 0.0,
      **{f"{arm}_OFF_difference": 0.0 for arm in ARM_ALPHA},
      **{f"{arm}_dose_equation_error": 0.0 for arm in ARM_ALPHA},
  }
  roi = mi.protected_mask(2048)
  roi_residual_max = 0.0
  for start in range(0, len(source), 64):
    stop = min(start + 64, len(source))
    indices = np.arange(start, stop)
    s = _canonical_rows(source, indices)
    o = _canonical_rows(reference, indices)
    l = _canonical_rows(accepted_l, indices)
    base_diff, ratio, alignment_error = _scaled_source_diff_rows(
        source, reference, indices, chunk_size=64
    )
    residual = (l[:, 1] - l[:, 0]) - base_diff
    maximum["source_ON_alignment_error"] = max(
        maximum["source_ON_alignment_error"], alignment_error
    )
    maximum["scale_ratio_difference"] = max(
        maximum["scale_ratio_difference"],
        float(np.max(np.abs(ratio - saved_ratio[indices]))),
    )
    maximum["accepted_residual_absolute"] = max(
        maximum["accepted_residual_absolute"], float(np.max(np.abs(residual)))
    )
    roi_residual_max = max(
        roi_residual_max, float(np.max(np.abs(residual[..., roi])))
    )
    for arm, alpha in ARM_ALPHA.items():
      pair = o.copy()
      intended_diff = base_diff + np.float32(alpha) * residual
      pair[:, 1] = pair[:, 0] + intended_diff
      exported = mi._mrsnet_order(pair)
      outputs[arm][indices] = exported
      maximum[f"{arm}_OFF_difference"] = max(
          maximum[f"{arm}_OFF_difference"],
          float(np.max(np.abs(exported[:, 0] - reference[indices, 0]))),
      )
      recovered = pair[:, 1] - pair[:, 0]
      maximum[f"{arm}_dose_equation_error"] = max(
          maximum[f"{arm}_dose_equation_error"],
          float(np.max(np.abs(recovered - intended_diff))),
      )
    if start % 2048 == 0:
      print(f"[dose-export] {stop}/10000", flush=True)
  for output in outputs.values():
    output.flush()

  eps = np.finfo(np.float32).eps
  if maximum["source_ON_alignment_error"] > 2e-6:
    raise RuntimeError("S/O ON proportionality changed")
  if maximum["scale_ratio_difference"] > 4 * eps:
    raise RuntimeError("saved source-to-reference ratio changed")
  if maximum["accepted_residual_absolute"] > 0.05 + 8 * eps:
    raise RuntimeError("accepted L residual exceeds its frozen bound")
  if roi_residual_max > 8 * eps:
    raise RuntimeError("accepted L residual changed protected ROI")
  for arm in ARM_ALPHA:
    if maximum[f"{arm}_OFF_difference"] != 0.0:
      raise RuntimeError(f"{arm} changed O OFF")
    if maximum[f"{arm}_dose_equation_error"] > 8 * eps:
      raise RuntimeError(f"{arm} dose equation failed")

  for arm in ARM_ALPHA:
    bank = np.load(banks / f"{arm}_input.npy", mmap_mode="r")
    if not np.isfinite(bank).all():
      raise RuntimeError(f"{arm} contains non-finite values")
  artifacts = {path.name: sha(path) for path in banks.iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "MATCHED_DIFF_RESIDUAL_DOSE_EXPORT_ACCEPTED",
      "rows": 10000,
      "alpha": ARM_ALPHA,
      "source_residual_bound": 0.05,
      "maximum": maximum,
      "protected_source_residual_max": roi_residual_max,
      "normalisation": "inherited full-band complex O-OFF maximum; no ON rescaling",
      "artifact_sha256": artifacts,
  })


def diagnostic(out: Path) -> None:
  binding(out)
  accepted = read(out / "suite_export_acceptance.json")
  banks = out / "banks"
  for name, digest in accepted["artifact_sha256"].items():
    if sha(banks / name) != digest:
      raise RuntimeError(f"changed dose artifact: {name}")
  source = np.load(banks / "S_input.npy", mmap_mode="r")
  reference = np.load(banks / "O_input.npy", mmap_mode="r")
  accepted_l = np.load(banks / "L100_input.npy", mmap_mode="r")
  dose_banks = {
      arm: np.load(banks / f"{arm}_input.npy", mmap_mode="r") for arm in ARM_ALPHA
  }
  max_error = {arm: 0.0 for arm in ARM_ALPHA}
  max_off = {arm: 0.0 for arm in ARM_ALPHA}
  dose_residual_max = {arm: 0.0 for arm in ARM_ALPHA}
  for start in range(0, len(source), 128):
    stop = min(start + 128, len(source))
    indices = np.arange(start, stop)
    base_diff, _, _ = _scaled_source_diff_rows(source, reference, indices)
    o = _canonical_rows(reference, indices)
    l = _canonical_rows(accepted_l, indices)
    source_residual = (l[:, 1] - l[:, 0]) - base_diff
    for arm, alpha in ARM_ALPHA.items():
      dose = _canonical_rows(dose_banks[arm], indices)
      expected = base_diff + np.float32(alpha) * source_residual
      observed = dose[:, 1] - dose[:, 0]
      max_error[arm] = max(
          max_error[arm], float(np.max(np.abs(observed - expected)))
      )
      max_off[arm] = max(
          max_off[arm], float(np.max(np.abs(dose[:, 0] - o[:, 0])))
      )
      dose_residual_max[arm] = max(
          dose_residual_max[arm],
          float(np.max(np.abs(observed - base_diff))),
      )
  eps = np.finfo(np.float32).eps
  for arm, alpha in ARM_ALPHA.items():
    if max_off[arm] != 0.0 or max_error[arm] > 8 * eps:
      raise RuntimeError(f"independent dose reconstruction failed: {arm}")
    if dose_residual_max[arm] > alpha * 0.05 + 12 * eps:
      raise RuntimeError(f"dose residual bound failed: {arm}")
  write(out / "dose_diagnostic.json", {
      "status": "MATCHED_DIFF_RESIDUAL_DOSE_DIAGNOSTIC_PASS",
      "selection_role": "structural checks only; no phantom data read",
      "dose_equation_max_error": max_error,
      "OFF_vs_O_max_difference": max_off,
      "dose_residual_absolute_max": dose_residual_max,
  })


def train_caeq(out: Path, arm: str, repeat: int) -> None:
  cfg = binding(out)
  if arm not in ARM_ALPHA:
    raise ValueError(f"unknown dose arm: {arm}")
  if read(out / "dose_diagnostic.json")["status"] != "MATCHED_DIFF_RESIDUAL_DOSE_DIAGNOSTIC_PASS":
    raise RuntimeError("dose diagnostic must pass before CAEQ")
  matched.caeq(out, arm, repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"][f"Q{repeat}"]
  if actual != expected:
    raise RuntimeError(f"Q{repeat}/{arm}: initial weights differ from matched controls")


def evaluate(out: Path) -> None:
  cfg = binding(out)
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
    for arm in ARM_ALPHA:
      folder = out / "CAEQ" / f"Q{repeat}" / arm
      done = read(folder / "completion.json")
      if sha(folder / "model.keras") != done["model_sha256"]:
        raise RuntimeError(f"changed CAEQ model: Q{repeat}/{arm}")
      model = AutoencoderQuantifier.load(str(folder))
      raw = model.predict(benchmark_input, verbose=0)
      if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
        raise RuntimeError(f"invalid benchmark predictions: Q{repeat}/{arm}")
      model.predict = lambda inp, verbose=0, values=raw: values.copy()
      analyse_model(
          model,
          benchmark_input,
          reference.copy(),
          str(folder),
          "benchmark_all_max",
          id=ids,
          norm="max",
          save_conc=True,
          verbose=0,
          image_dpi=[],
          create_plots=False,
      )
      official_path = folder / "benchmark_all_max_concentration_errors.json"
      official = read(official_path)
      if official["norm"] != "max" or len(official["predicted"]) != 144:
        raise RuntimeError("wrong official benchmark output")
      results[f"Q{repeat}/{arm}"] = {
          "condition": CONDITIONS[arm],
          "alpha": ARM_ALPHA[arm],
          "official_5met_MAE": official["total"]["abserror"]["mean"],
          "per_metabolite_MAE": {
              metabolite: official[metabolite]["abserror"]["mean"]
              for metabolite in mi.METABOLITES
          },
          "official_JSON_sha256": sha(official_path),
      }
      tf.keras.backend.clear_session()

  source_benchmark_path = Path(cfg["paths"]["source_benchmark"])
  source_benchmark = read(source_benchmark_path)["results"]
  for repeat in (1, 2):
    results[f"Q{repeat}/L100"] = {
        **source_benchmark[f"Q{repeat}/L"],
        "condition": CONDITIONS["L100"],
        "alpha": 1.0,
    }
    for arm in ("O", "P"):
      results[f"Q{repeat}/{arm}"] = source_benchmark[f"Q{repeat}/{arm}"]

  write(out / "benchmark_completion.json", {
      "status": "MATCHED_DIFF_RESIDUAL_DOSE_BENCHMARK_COMPLETE",
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block; Q1/Q2 are nested CAEQ repeats",
  })
  rows = {}
  for arm in (*ARM_ALPHA, "L100", "O", "P"):
    qrows = [results[f"Q{repeat}/{arm}"] for repeat in (1, 2)]
    rows[arm] = {
        "condition": CONDITIONS[arm],
        "alpha": ARM_ALPHA.get(arm, 1.0 if arm == "L100" else None),
        "Q_values": [float(row["official_5met_MAE"]) for row in qrows],
        "mean_5met_MAE": float(np.mean([
            row["official_5met_MAE"] for row in qrows
        ])),
        "per_metabolite": {
            metabolite: {
                "Q_values": [
                    float(row["per_metabolite_MAE"][metabolite]) for row in qrows
                ],
                "mean_MAE": float(np.mean([
                    row["per_metabolite_MAE"][metabolite] for row in qrows
                ])),
            }
            for metabolite in mi.METABOLITES
        },
    }
  comparisons = {}
  for arm in ARM_ALPHA:
    for control in ("O", "P", "L100"):
      comparisons[f"{arm}-{control}"] = (
          rows[arm]["mean_5met_MAE"] - rows[control]["mean_5met_MAE"]
      )
  write(out / "dose_summary.json", {
      "status": "MATCHED_DIFF_RESIDUAL_DOSE_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "rows": rows,
      "comparisons": comparisons,
      "interpretation_boundary": (
          "single upstream block; Q1/Q2 are nested CAEQ repeats, not independent GAN blocks"
      ),
  })


def run_worker(out: Path, stage: str, *, arm: str | None = None, repeat: int | None = None) -> None:
  interpreter = (
      [str(ROOT / "run-tfgpu.sh")]
      if stage in ("environment", "caeq", "evaluate")
      else [sys.executable]
  )
  command = interpreter + [
      str(Path(__file__).resolve()), "--stage", stage, "--output", str(out.parent)
  ]
  if arm is not None:
    command += ["--arm", arm]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  suffix = "" if arm is None else f"-{arm}"
  suffix += "" if repeat is None else f"-Q{repeat}"
  label = stage + suffix
  log_path = out / f"{label}.log"
  with log_path.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING",
        "stage": stage,
        "arm": arm,
        "repeat": repeat,
        "pipeline_pid": os.getpid(),
        "worker_pid": child.pid,
        "updated_unix": time.time(),
        "command": command,
        "log": str(log_path),
    })
    code = child.wait()
  if code:
    raise RuntimeError(f"{label} exited {code}; inspect {log_path}")


def run(root: Path) -> None:
  out = root / "block01"
  binding(out)
  write(out / "pipeline_launch.json", {
      "pid": os.getpid(),
      "started_unix": time.time(),
      "launch_sha256": sha(out / "launch.json"),
  })
  run_worker(out, "environment")
  run_worker(out, "export")
  run_worker(out, "diagnostic")
  for repeat in (1, 2):
    for arm in ARM_ALPHA:
      run_worker(out, "caeq", arm=arm, repeat=repeat)
  run_worker(out, "evaluate")
  write(root / "queue_status.json", {
      "status": "COMPLETE_PENDING_INDEPENDENT_AUDIT",
      "summary_sha256": sha(out / "dose_summary.json"),
      "completed_unix": time.time(),
  })


def self_test() -> None:
  rng = np.random.default_rng(20261110)
  off = rng.normal(size=(5, 2, 64)).astype(np.float32)
  base = rng.normal(size=off.shape).astype(np.float32)
  residual = rng.uniform(-0.05, 0.05, size=off.shape).astype(np.float32)
  for alpha in ARM_ALPHA.values():
    intended = base + np.float32(alpha) * residual
    on = off + intended
    recovered = on - off
    np.testing.assert_allclose(
        recovered, intended, rtol=0, atol=4 * np.finfo(np.float32).eps
    )
  print("[self-test] residual-dose algebra PASS", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=(
      "self-test", "freeze", "environment", "export", "diagnostic",
      "caeq", "evaluate", "run",
  ))
  parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--arm", choices=tuple(ARM_ALPHA))
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  root = args.output.resolve()
  out = root / "block01"
  try:
    if args.stage == "self-test":
      self_test()
    elif args.stage == "freeze":
      freeze(root, args.source_root.resolve())
    elif args.stage == "environment":
      matched.tf_environment(out)
    elif args.stage == "export":
      export(out)
    elif args.stage == "diagnostic":
      diagnostic(out)
    elif args.stage == "caeq":
      if args.arm is None or args.repeat is None:
        raise ValueError("--arm and --repeat are required")
      train_caeq(out, args.arm, args.repeat)
    elif args.stage == "evaluate":
      evaluate(out)
    elif args.stage == "run":
      run(root)
  except Exception:
    target = out if out.exists() and out.is_dir() else root
    if target.exists():
      write(target / f"failure_{args.stage}_{int(time.time())}.json", {
          "stage": args.stage,
          "pid": os.getpid(),
          "traceback": traceback.format_exc(),
          "failed_unix": time.time(),
      })
    raise
