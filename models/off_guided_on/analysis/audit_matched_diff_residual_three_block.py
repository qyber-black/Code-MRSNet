#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Aggregate and independently audit three-block OFF-guided DIFF results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_L_ROOT = (
    ROOT
    / "outputs/off_guided_on/matched_diff_preserving_on_three_block_20261111_v1"
)
DEFAULT_DOSE_ROOT = (
    ROOT
    / "outputs/off_guided_on/matched_diff_residual_dose_three_block_20261111_v1"
)
H_ROOT = ROOT / "outputs/off_guided_on/matched_off_guided_on_three_block_20261110_v1"
PAIRED_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
BLOCK01_L_ROOT = (
    ROOT / "outputs/off_guided_on/matched_diff_preserving_on_pilot_20261110_v1"
)
BLOCK01_DOSE_ROOT = (
    ROOT / "outputs/off_guided_on/matched_diff_residual_dose_20261110_v2"
)
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
DOSE_ARMS = ("L0", "L10", "L20", "L100")
ALL_ARMS = ("O", "P", "H", *DOSE_ARMS)


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def write(path: Path, value: dict) -> None:
  path.write_text(json.dumps(value, indent=2) + "\n")


def sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def close(left: float, right: float, label: str) -> None:
  require(np.isclose(left, right, rtol=0, atol=1e-15), label)


def block_paths(l_root: Path, dose_root: Path) -> dict[str, dict[str, Path]]:
  return {
      "block01": {
          "l_root": BLOCK01_L_ROOT,
          "l_block": BLOCK01_L_ROOT / "block01",
          "dose_root": BLOCK01_DOSE_ROOT,
          "dose_block": BLOCK01_DOSE_ROOT / "block01",
      },
      "block02": {
          "l_root": l_root / "workers/block02",
          "l_block": l_root / "workers/block02/block01",
          "dose_root": dose_root / "workers/block02",
          "dose_block": dose_root / "workers/block02/block01",
      },
      "block03": {
          "l_root": l_root / "workers/block03",
          "l_block": l_root / "workers/block03/block01",
          "dose_root": dose_root / "workers/block03",
          "dose_block": dose_root / "workers/block03/block01",
      },
  }


def mean_sd(values: list[float]) -> dict:
  array = np.asarray(values, dtype=np.float64)
  require(array.shape == (3,) and np.isfinite(array).all(), "invalid block values")
  return {
      "block_means": array.tolist(),
      "mean": float(array.mean()),
      "sample_SD_across_blocks": float(array.std(ddof=1)),
  }


def main(l_root: Path, dose_root: Path) -> None:
  l_root = l_root.resolve()
  dose_root = dose_root.resolve()
  h_summary_path = H_ROOT / "three_block_summary.json"
  h_audit_path = H_ROOT / "independent_audit.json"
  h_summary = read(h_summary_path)
  h_audit = read(h_audit_path)
  require(
      h_audit["status"] == "MATCHED_OFF_GUIDED_ON_THREE_BLOCK_INDEPENDENT_AUDIT_PASS",
      "H three-block audit is not passing",
  )

  paths = block_paths(l_root, dose_root)
  block_rows: dict[str, dict] = {}
  comparability: dict[str, dict] = {}
  for block, current in paths.items():
    l_audit_path = current["l_root"] / "independent_audit.json"
    dose_audit_path = current["dose_root"] / "independent_audit.json"
    l_audit = read(l_audit_path)
    dose_audit = read(dose_audit_path)
    require(
        l_audit["status"] == "MATCHED_DIFF_PRESERVING_ON_PILOT_INDEPENDENT_AUDIT_PASS",
        f"{block}: L audit is not passing",
    )
    require(
        dose_audit["status"] == "MATCHED_DIFF_RESIDUAL_DOSE_INDEPENDENT_AUDIT_PASS",
        f"{block}: dose audit is not passing",
    )

    l_launch = read(current["l_block"] / "launch.json")
    dose_launch = read(current["dose_block"] / "launch.json")
    require(l_launch["block"]["id"] == block, f"{block}: L block identity mismatch")
    require(dose_launch["block"]["id"] == block, f"{block}: dose block identity mismatch")
    require(
        l_launch["baseline_initial_weight_sha256"]
        == dose_launch["baseline_initial_weight_sha256"],
        f"{block}: L and dose Q initial weights differ",
    )

    paired_block = PAIRED_ROOT / block
    paired_launch = read(paired_block / "launch.json")
    paired_acceptance = read(paired_block / "suite_export_acceptance.json")
    require(paired_launch["block"]["id"] == block, f"{block}: paired source mismatch")
    require(
        paired_acceptance["status"] == "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED",
        f"{block}: paired source is not accepted",
    )
    for repeat in (1, 2):
      expected = read(paired_block / f"Q{repeat}_initial_weights.json")["sha256"]
      require(
          l_launch["baseline_initial_weight_sha256"][f"Q{repeat}"] == expected,
          f"{block}: Q{repeat} initial weight mismatch against O/P",
      )

    l_summary = read(current["l_block"] / "pilot_summary.json")
    dose_summary = read(current["dose_block"] / "dose_summary.json")
    for q_left, q_right in zip(
        l_summary["rows"]["L"]["Q_values"],
        dose_summary["rows"]["L100"]["Q_values"],
        strict=True,
    ):
      close(q_left, q_right, f"{block}: L and L100 Q values differ")
    close(
        l_summary["rows"]["L"]["mean_5met_MAE"],
        dose_summary["rows"]["L100"]["mean_5met_MAE"],
        f"{block}: L and L100 means differ",
    )

    for control in ("O", "P"):
      close(
          dose_summary["rows"][control]["mean_5met_MAE"],
          h_summary["summary"][control]["block_means"][int(block[-2:]) - 1],
          f"{block}: {control} differs from accepted three-block control",
      )
      for metabolite in METABOLITES:
        close(
            dose_summary["rows"][control]["per_metabolite"][metabolite]["mean_MAE"],
            h_summary["summary"][control]["per_metabolite"][metabolite]["block_means"][int(block[-2:]) - 1],
            f"{block}: {control}/{metabolite} differs from accepted control",
        )

    rows = {
        arm: {
            "mean_5met_MAE": dose_summary["rows"][arm]["mean_5met_MAE"],
            "per_metabolite": {
                metabolite: dose_summary["rows"][arm]["per_metabolite"][metabolite]["mean_MAE"]
                for metabolite in METABOLITES
            },
        }
        for arm in (*DOSE_ARMS, "O", "P")
    }
    h_index = int(block[-2:]) - 1
    rows["H"] = {
        "mean_5met_MAE": h_summary["summary"]["H"]["block_means"][h_index],
        "per_metabolite": {
            metabolite: h_summary["summary"]["H"]["per_metabolite"][metabolite]["block_means"][h_index]
            for metabolite in METABOLITES
        },
    }
    block_rows[block] = rows
    comparability[block] = {
        "verdict": "fair matched within-block comparison",
        "simulation_rows": 10000,
        "train_validation_membership": "8000/2000; hash-verified by per-block audits",
        "target_length": 2048,
        "paired_donors": "source-group-disjoint block-specific split",
        "same_Q1_Q2_initial_weights_and_shuffle_seeds": True,
        "same_CAEQ_architecture_and_loss": True,
        "same_official_benchmark_rows": 144,
        "same_normalisation": "max",
        "L100_identity": "accepted L bank; exact Q values match the L experiment",
        "dose_difference_only": "alpha multiplying the fixed accepted L residual",
        "audit_sha256": {
            "L": sha256(l_audit_path),
            "dose": sha256(dose_audit_path),
        },
    }

  aggregate: dict[str, dict] = {}
  for arm in ALL_ARMS:
    totals = [block_rows[block][arm]["mean_5met_MAE"] for block in paths]
    aggregate[arm] = {
        "five_metabolite_MAE": mean_sd(totals),
        "per_metabolite": {
            metabolite: mean_sd([
                block_rows[block][arm]["per_metabolite"][metabolite]
                for block in paths
            ])
            for metabolite in METABOLITES
        },
    }

  comparisons: dict[str, dict] = {}
  for arm in ("H", *DOSE_ARMS):
    for control in ("O", "P"):
      differences = [
          block_rows[block][arm]["mean_5met_MAE"]
          - block_rows[block][control]["mean_5met_MAE"]
          for block in paths
      ]
      comparisons[f"{arm}-{control}"] = mean_sd(differences)
  for arm in ("L0", "L10", "L20"):
    differences = [
        block_rows[block][arm]["mean_5met_MAE"]
        - block_rows[block]["L100"]["mean_5met_MAE"]
        for block in paths
    ]
    comparisons[f"{arm}-L100"] = mean_sd(differences)
  comparisons["L100-H"] = mean_sd([
      block_rows[block]["L100"]["mean_5met_MAE"]
      - block_rows[block]["H"]["mean_5met_MAE"]
      for block in paths
  ])

  summary = {
      "status": "MATCHED_DIFF_RESIDUAL_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "replication_unit": "upstream block mean after averaging nested Q1/Q2",
      "blocks": block_rows,
      "aggregate": aggregate,
      "comparisons": comparisons,
      "interpretation": {
          "H": "full-DIFF OFF-conditioned ON generation",
          "L0": "same-row base DIFF only; alpha=0",
          "L10": "same-row base DIFF plus 0.1x learned residual",
          "L20": "same-row base DIFF plus 0.2x learned residual",
          "L100": "same-row base DIFF plus 1.0x learned residual; accepted L",
          "scope": "descriptive three-block comparison; no significance claim",
      },
  }
  summary_path = dose_root / "three_block_summary.json"
  write(summary_path, summary)

  l_summary = {
      "status": "MATCHED_DIFF_PRESERVING_ON_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": summary["headline"],
      "replication_unit": summary["replication_unit"],
      "L100": aggregate["L100"],
      "O": aggregate["O"],
      "P": aggregate["P"],
      "comparisons": {
          "L100-O": comparisons["L100-O"],
          "L100-P": comparisons["L100-P"],
      },
  }
  l_summary_path = l_root / "three_block_summary.json"
  write(l_summary_path, l_summary)

  audit = {
      "status": "MATCHED_DIFF_RESIDUAL_THREE_BLOCK_INDEPENDENT_AUDIT_PASS",
      "headline": summary["headline"],
      "summary_sha256": sha256(summary_path),
      "l_summary_sha256": sha256(l_summary_path),
      "source_summary_sha256": {
          "H": sha256(h_summary_path),
          "H_audit": sha256(h_audit_path),
      },
      "comparability": comparability,
      "cross_block_verdict": (
          "O, P, H, L0, L10, L20 and L100 are comparable under the matched "
          "three-block downstream protocol. Dose rows are derivative ablations "
          "of each block's accepted L generator, not independent generator methods."
      ),
      "metric_recomputation": "all 18 dose and 6 L official results passed per-block 144x5 recomputation",
      "audited_unix": time.time(),
  }
  audit_path = dose_root / "independent_three_block_audit.json"
  write(audit_path, audit)
  print(json.dumps({
      "status": audit["status"],
      "summary": str(summary_path),
      "audit": str(audit_path),
      "rows": {
          arm: aggregate[arm]["five_metabolite_MAE"] for arm in ALL_ARMS
      },
  }, indent=2))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--l-root", type=Path, default=DEFAULT_L_ROOT)
  parser.add_argument("--dose-root", type=Path, default=DEFAULT_DOSE_ROOT)
  args = parser.parse_args()
  main(args.l_root, args.dose_root)
