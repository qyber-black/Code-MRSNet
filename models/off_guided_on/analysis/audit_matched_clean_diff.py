#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent structural and numerical audit for the clean-D experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/matched_clean_diff_20261114_v1"
DEFAULT_SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/matched_clean_lane_on_20261107_v1"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def write(path: Path, value: dict) -> None:
  path.write_text(json.dumps(value, indent=2) + "\n")


def sha(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def close(left: float, right: float, message: str) -> None:
  require(np.isclose(left, right, rtol=0, atol=1e-15), message)


def mean_sd(values: list[float]) -> tuple[float, float]:
  array = np.asarray(values, dtype=np.float64)
  require(array.shape == (3,) and np.isfinite(array).all(), "invalid block values")
  return float(array.mean()), float(array.std(ddof=1))


def main(root: Path, source_root: Path) -> None:
  root = root.resolve()
  source_root = source_root.resolve()
  summary_path = root / "three_block_summary.json"
  summary = read(summary_path)
  require(
      summary["status"] == "MATCHED_CLEAN_DIFF_THREE_BLOCK_SUMMARY_COMPLETE",
      "clean-D summary is incomplete",
  )
  source_audit_path = source_root / "independent_summary_audit.json"
  source_audit = read(source_audit_path)
  require(source_audit["status"] == "INDEPENDENT_AUDIT_PASS", "source audit is not passing")
  source_summary_path = source_root / "three_block_summary.json"
  source_summary = read(source_summary_path)

  recomputed_d = {"block_means": [], "per_metabolite": {met: [] for met in METABOLITES}}
  comparability = {}
  official_files = 0
  for index in range(1, 4):
    block_id = f"block{index:02d}"
    block = root / block_id
    source = source_root / block_id
    launch = read(block / "launch.json")
    acceptance = read(block / "suite_export_acceptance.json")
    benchmark = read(block / "benchmark_completion.json")
    require(launch["block"]["id"] == block_id, f"{block_id}: block mismatch")
    require(
        acceptance["status"] == "MATCHED_CLEAN_DIFF_EXPORT_ACCEPTED",
        f"{block_id}: export is not accepted",
    )
    require(
        benchmark["status"] == "MATCHED_CLEAN_DIFF_BENCHMARK_COMPLETE",
        f"{block_id}: benchmark is incomplete",
    )
    for group in ("source_sha256", "input_sha256"):
      for path, digest in launch[group].items():
        require(sha(path) == digest, f"{block_id}: changed frozen {group} {path}")
    for name, digest in acceptance["artifact_sha256"].items():
      require(sha(block / "banks" / name) == digest, f"{block_id}: changed artifact {name}")
    bank = np.load(block / "banks/D_input.npy", mmap_mode="r")
    require(bank.shape == (10000, 2, 2, 2048), f"{block_id}: wrong D bank shape")
    require(bank.dtype == np.float32 and np.isfinite(bank).all(), f"{block_id}: invalid D bank")
    checks = acceptance["construction_checks"]
    require(checks["source_O_replay_max_difference"] <= 8 * np.finfo(np.float32).eps,
            f"{block_id}: clean-O replay mismatch")
    require(checks["D_vs_O_final_OFF_max_difference"] <= 8 * np.finfo(np.float32).eps,
            f"{block_id}: clean-D OFF mismatch")
    require(checks["same_row_clean_DIFF_max_error"] <= 16 * np.finfo(np.float32).eps,
            f"{block_id}: clean DIFF mismatch")

    block_q = []
    block_met = {met: [] for met in METABOLITES}
    for repeat in (1, 2):
      new_completion = read(block / f"CAEQ/Q{repeat}/D/completion.json")
      source_completion = read(source / f"CAEQ/Q{repeat}/P/completion.json")
      require(new_completion["seed"] == source_completion["seed"],
              f"{block_id}/Q{repeat}: initialisation seed mismatch")
      require(new_completion["shuffle_seed"] == source_completion["shuffle_seed"],
              f"{block_id}/Q{repeat}: shuffle seed mismatch")
      require(new_completion["initial_sha256"] == source_completion["initial_sha256"],
              f"{block_id}/Q{repeat}: initial weights mismatch")
      official_path = block / f"CAEQ/Q{repeat}/D/benchmark_all_max_concentration_errors.json"
      official = read(official_path)
      require(official["norm"] == "max" and len(official["predicted"]) == 144,
              f"{block_id}/Q{repeat}: wrong official output")
      per_met = [float(official[met]["abserror"]["mean"]) for met in METABOLITES]
      total = float(official["total"]["abserror"]["mean"])
      close(total, float(np.mean(per_met)), f"{block_id}/Q{repeat}: total is not five-met mean")
      recorded = benchmark["results"][f"Q{repeat}/D"]
      close(total, float(recorded["official_5met_MAE"]),
            f"{block_id}/Q{repeat}: benchmark record mismatch")
      require(sha(official_path) == recorded["official_JSON_sha256"],
              f"{block_id}/Q{repeat}: official JSON hash mismatch")
      block_q.append(total)
      for met, value in zip(METABOLITES, per_met, strict=True):
        close(value, float(recorded["per_metabolite_MAE"][met]),
              f"{block_id}/Q{repeat}/{met}: metabolite record mismatch")
        block_met[met].append(value)
      official_files += 1
    recomputed_d["block_means"].append(float(np.mean(block_q)))
    for met in METABOLITES:
      recomputed_d["per_metabolite"][met].append(float(np.mean(block_met[met])))
    comparability[block_id] = {
        "verdict": "fair matched clean-input O/P/D comparison within block",
        "simulation_rows": 10000,
        "train_validation_membership": "8000/2000; source hash-bound",
        "target_length": 2048,
        "same_clean_OFF_checkpoint_and_donor_assignment_as_O_P": True,
        "same_Q1_Q2_initialisation_and_shuffle_seeds": True,
        "same_CAEQ_architecture_and_loss": True,
        "same_official_benchmark_rows": 144,
        "same_normalisation": "official max",
    }

  d_summary = summary["aggregate"]["D"]
  for observed, expected in zip(recomputed_d["block_means"], d_summary["five_metabolite_MAE"]["block_means"], strict=True):
    close(observed, expected, "D block mean mismatch")
  d_mean, d_sd = mean_sd(recomputed_d["block_means"])
  close(d_mean, d_summary["five_metabolite_MAE"]["mean"], "D aggregate mean mismatch")
  close(d_sd, d_summary["five_metabolite_MAE"]["sample_SD_across_blocks"], "D aggregate SD mismatch")
  for met in METABOLITES:
    met_summary = d_summary["per_metabolite"][met]
    met_mean, met_sd = mean_sd(recomputed_d["per_metabolite"][met])
    close(met_mean, met_summary["mean"], f"D/{met} mean mismatch")
    close(met_sd, met_summary["sample_SD_across_blocks"], f"D/{met} SD mismatch")

  for arm in ("S", "O", "P"):
    source_arm = source_summary["summary"][arm]
    current = summary["aggregate"][arm]
    close(source_arm["mean_5met_MAE"], current["five_metabolite_MAE"]["mean"],
          f"{arm}: reused source mean mismatch")
    close(source_arm["sample_SD_across_blocks"], current["five_metabolite_MAE"]["sample_SD_across_blocks"],
          f"{arm}: reused source SD mismatch")
    for met in METABOLITES:
      close(source_arm["per_metabolite"][met]["mean"], current["per_metabolite"][met]["mean"],
            f"{arm}/{met}: reused source mean mismatch")

  write(root / "independent_audit.json", {
      "status": "MATCHED_CLEAN_DIFF_INDEPENDENT_AUDIT_PASS",
      "official_JSON_files": official_files,
      "official_rows_per_file": 144,
      "metabolites": list(METABOLITES),
      "normalisation": "official max",
      "comparability": comparability,
      "recomputed_D": {
          "block_means": recomputed_d["block_means"],
          "mean_5met_MAE": d_mean,
          "sample_SD_across_blocks": d_sd,
          "per_metabolite": {
              met: {
                  "block_means": recomputed_d["per_metabolite"][met],
                  "mean": mean_sd(recomputed_d["per_metabolite"][met])[0],
                  "sample_SD_across_blocks": mean_sd(recomputed_d["per_metabolite"][met])[1],
              }
              for met in METABOLITES
          },
      },
      "summary_sha256": sha(summary_path),
      "source_summary_sha256": sha(source_summary_path),
      "source_audit_sha256": sha(source_audit_path),
  })
  print("independent audit PASS", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
  args = parser.parse_args()
  main(args.root, args.source_root)
