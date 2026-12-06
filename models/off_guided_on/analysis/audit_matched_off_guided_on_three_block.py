#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent audit of the three-block OFF-guided ON (H) summary.

audit_matched_diff_residual_three_block.py requires H_ROOT/independent_audit.json
with status MATCHED_OFF_GUIDED_ON_THREE_BLOCK_INDEPENDENT_AUDIT_PASS; the released
chain does not contain its auditor. This one checks, per block (block01 from the
audited pilot, blocks 02-03 from the three-block run):

* the block launch carries the right block id, the donor gate passed, the export
  was accepted with unchanged banks, and both CAEQ repeats start from the paired-on
  initial weights of that block;
* both H official JSON files hash to the completion record and their error arrays
  reproduce the recorded MAEs (audit_matched_off_guided_on_pilot.official_result);
* the O, P (paired-on) and J (joint paired) values in the summary are the values
  of their completion records;

and then recomputes every block mean, mean, sample SD and H-control difference of
three_block_summary.json. Any failed check stops the audit without a PASS file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from models.off_guided_on.analysis.audit_matched_off_guided_on_pilot import (
  METABOLITES,
  official_result,
  read,
  require,
  sha256,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/matched_off_guided_on_three_block_20261110_v1"
PILOT_ROOT = ROOT / "outputs/off_guided_on/matched_off_guided_on_pilot_20261110_v1"
PAIRED_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DIRECT_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_paired_on_20261106_v1"
AUDIT_ACCEPTED = "MATCHED_OFF_GUIDED_ON_THREE_BLOCK_INDEPENDENT_AUDIT_PASS"


def close(left: float, right: float, label: str) -> None:
  """Require equality to 1e-15."""
  require(abs(float(left) - float(right)) <= 1e-15, label)


def check_block(name: str, block: Path) -> dict:
  """Identity, gates, initial weights and recomputed H results of one block."""
  launch = read(block / "launch.json")
  require(launch["block"]["id"] == name, f"{name}: launch carries block {launch['block']['id']}")
  training = read(block / "training_completion.json")
  require(training["donor_gate_pass"] and sha256(Path(training["checkpoint"])) == training["checkpoint_sha256"],
          f"{name}: generator gate or checkpoint")
  accepted = read(block / "suite_export_acceptance.json")
  require(accepted["status"].endswith("EXPORT_ACCEPTED"), f"{name}: export not accepted")
  for bank, digest in accepted["artifact_sha256"].items():
    require(sha256(block / "banks" / bank) == digest, f"{name}: bank changed: {bank}")
  paired = PAIRED_ROOT / name
  benchmark = read(block / "benchmark_completion.json")
  results = {}
  for q in (1, 2):
    folder = block / "CAEQ" / f"Q{q}" / "H"
    done = read(folder / "completion.json")
    require(sha256(folder / "model.keras") == done["model_sha256"], f"{name}/Q{q}: model changed")
    expected = read(paired / f"Q{q}_initial_weights.json")["sha256"]
    weights = block / f"Q{q}_initial_weights.json"
    actual = read(weights)["sha256"] if weights.is_file() else done.get("initial_sha256")
    require(actual == expected, f"{name}/Q{q}: initial weights differ from paired-on")
    results[f"Q{q}"] = official_result(folder, benchmark["results"][f"Q{q}/H"])
  return results


def stats(values) -> dict:
  """Block means, mean and sample SD across blocks."""
  array = np.asarray(values, dtype=np.float64)
  return {"block_means": array.tolist(), "mean": float(array.mean()), "sd": float(array.std(ddof=1))}


def main(root: Path) -> None:
  """Audit root/three_block_summary.json and write independent_audit.json on success."""
  root = root.resolve()
  pilot_audit = read(PILOT_ROOT / "independent_audit.json")
  require(pilot_audit["status"] == "MATCHED_OFF_GUIDED_ON_PILOT_INDEPENDENT_AUDIT_PASS", "pilot audit did not pass")
  summary = read(root / "three_block_summary.json")
  require(summary["status"] == "MATCHED_OFF_GUIDED_ON_THREE_BLOCK_SUMMARY_COMPLETE", "summary incomplete")
  blocks = {"block01": PILOT_ROOT / "block01", "block02": root / "block02", "block03": root / "block03"}
  values = {arm: {} for arm in ("H", "O", "P", "J")}
  checks = {}
  for name, block in blocks.items():
    h = check_block(name, block)
    source = read(PAIRED_ROOT / name / "benchmark_completion.json")["results"]
    direct = read(DIRECT_ROOT / name / "benchmark_completion.json")["results"]
    rows = {"H": h, "O": {f"Q{q}": source[f"Q{q}/O"] for q in (1, 2)},
            "P": {f"Q{q}": source[f"Q{q}/P"] for q in (1, 2)}, "J": {f"Q{q}": direct[f"Q{q}/J"] for q in (1, 2)}}
    for arm, repeats in rows.items():
      for q in (1, 2):
        cited = summary["raw_results"][name][arm][f"Q{q}"]
        close(cited["official_5met_MAE"], repeats[f"Q{q}"]["official_5met_MAE"], f"{name}/{arm}/Q{q}: cited MAE")
      values[arm][name] = repeats
    checks[name] = {"H_recomputed": {q: r["official_5met_MAE"] for q, r in h.items()}}
  for arm, per_block in values.items():
    means = [np.mean([per_block[b][f"Q{q}"]["official_5met_MAE"] for q in (1, 2)]) for b in blocks]
    s = stats(means)
    recorded = summary["summary"][arm]
    for left, right in zip(s["block_means"], recorded["block_means"], strict=True):
      close(left, right, f"{arm}: block mean")
    close(s["mean"], recorded["mean_5met_MAE"], f"{arm}: mean")
    close(s["sd"], recorded["sample_SD_across_blocks"], f"{arm}: SD")
    for m in METABOLITES:
      met = stats([np.mean([per_block[b][f"Q{q}"]["per_metabolite_MAE"][m] for q in (1, 2)]) for b in blocks])
      for left, right in zip(met["block_means"], recorded["per_metabolite"][m]["block_means"], strict=True):
        close(left, right, f"{arm}/{m}: block mean")
  for control in ("O", "P", "J"):
    difference = np.asarray(summary["summary"]["H"]["block_means"]) - np.asarray(summary["summary"][control]["block_means"])
    close(float(difference.mean()), summary["comparisons"][f"H-{control}"]["mean_difference"], f"H-{control}: mean")
  (root / "independent_audit.json").write_text(json.dumps({
      "status": AUDIT_ACCEPTED, "auditor": str(Path(__file__).resolve()),
      "auditor_sha256": sha256(Path(__file__).resolve()), "summary_sha256": sha256(root / "three_block_summary.json"),
      "scope": "blocks 01-03; H recomputed from official error arrays; O/P/J checked against their completion records",
      "checks": checks}, indent=2, allow_nan=False) + "\n")
  print("[guided-H-audit] PASS", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  main(parser.parse_args().root)
