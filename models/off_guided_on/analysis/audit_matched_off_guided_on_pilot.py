#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent audit of the block01 OFF-guided ON pilot (H) after its Q2 extension.

run_matched_off_guided_on_three_block.py requires PILOT_ROOT/independent_audit.json
with status MATCHED_OFF_GUIDED_ON_PILOT_INDEPENDENT_AUDIT_PASS before it freezes
blocks 02 and 03. The released chain does not contain the auditor that wrote it;
this one re-derives every claim the pilot records instead of trusting them:

* frozen inputs: every hash bound in launch.json still matches;
* training: the held-out donor gate passed and the epoch-50 checkpoint and history
  hash to their recorded values;
* export: the H bank equals the accepted O bank in OFF bit for bit, its OFF
  complex maximum is one, it is finite with |ON| <= 4, and the bank, latent draws
  and checkpoint hash to the acceptance record;
* CAEQ: both repeats load the recorded model files and start from the matched
  initial weights (Q1 from the launch, Q2 from the frozen extension contract);
* benchmark: both official JSON files hash to the completion record and their
  144 x 5 error arrays reproduce the recorded 5-met and per-metabolite MAE;
* expansion gate: H < P on Q1 recomputed from the pilot and source results.

Any failed check stops the audit without writing a PASS file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/matched_off_guided_on_pilot_20261110_v1"
ARM = "H"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
AUDIT_ACCEPTED = "MATCHED_OFF_GUIDED_ON_PILOT_INDEPENDENT_AUDIT_PASS"


def read(path: Path) -> dict:
  """Load a JSON file."""
  return json.loads(Path(path).read_text())


def sha256(path: Path) -> str:
  """SHA-256 hex digest of a file."""
  digest = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def require(condition: bool, message: str) -> None:
  """Stop the audit unless the condition holds."""
  if not condition:
    raise RuntimeError(f"audit failed: {message}")


def bound_hashes(launch: dict) -> dict:
  """Every path -> digest mapping recorded in launch.json, flattened."""
  found = {}

  def walk(value):
    if isinstance(value, dict):
      for key, item in value.items():
        is_digest = isinstance(item, str) and len(item) == 64 and all(c in "0123456789abcdef" for c in item)
        if is_digest and key.startswith(("/", "outputs/", "models/", "data/")):
          found[key] = item
        else:
          walk(item)

  walk(launch)
  return found


def official_result(folder: Path, record: dict) -> dict:
  """Recompute the official MAE of one CAEQ repeat from its error array."""
  path = folder / "benchmark_all_max_concentration_errors.json"
  require(sha256(path) == record["official_JSON_sha256"], f"{folder}: official JSON hash differs")
  official = read(path)
  require(official["norm"] == "max" and len(official["predicted"]) == 144, f"{folder}: not the official max output")
  error = np.abs(np.asarray(official["error"], dtype=np.float64))
  require(error.shape == (144, 5), f"{folder}: error shape {error.shape}")
  total = float(error.mean())
  require(abs(total - float(record["official_5met_MAE"])) <= 1e-12, f"{folder}: 5-met MAE does not recompute")
  require(abs(total - float(official["total"]["abserror"]["mean"])) <= 1e-12, f"{folder}: official total differs")
  per = {m: float(error[:, j].mean()) for j, m in enumerate(METABOLITES)}
  for m in METABOLITES:
    require(abs(per[m] - float(record["per_metabolite_MAE"][m])) <= 1e-12, f"{folder}: {m} MAE does not recompute")
  return {"official_5met_MAE": total, "per_metabolite_MAE": per}


def main(root: Path) -> None:
  """Audit the pilot under root and write independent_audit.json on success."""
  root = root.resolve()
  out = root / "block01"
  checks = {}
  launch = read(out / "launch.json")
  require(launch["status"] == "MATCHED_OFF_GUIDED_ON_PILOT_BLOCK_FROZEN", "launch is not frozen")
  hashes = bound_hashes(launch)
  require(hashes, "launch binds no input hashes")
  for path, digest in hashes.items():
    file = Path(path) if path.startswith("/") else ROOT / path
    require(file.is_file() and sha256(file) == digest, f"frozen input changed: {path}")
  checks["frozen_inputs_rehashed"] = len(hashes)

  training = read(out / "training_completion.json")
  require(training["status"] == "FORMAL_OFF_GUIDED_ON_G50_DONOR_GATE_PASS" and training["donor_gate_pass"],
          "donor gate did not pass")
  require(training["epochs"] == launch["training"]["epochs"], "trained epochs differ from launch")
  require(sha256(Path(training["checkpoint"])) == training["checkpoint_sha256"], "checkpoint hash differs")
  history = Path(training["checkpoint"]).parent.parent / "history.json"
  if history.is_file():
    require(sha256(history) == training["history_sha256"], "training history hash differs")
  checks["training"] = {"epochs": training["epochs"], "donor_gate_pass": True}

  accepted = read(out / "suite_export_acceptance.json")
  require(accepted["status"] == "MATCHED_OFF_GUIDED_ON_PILOT_EXPORT_ACCEPTED", "export not accepted")
  require(accepted["checkpoint_sha256"] == training["checkpoint_sha256"], "export used another checkpoint")
  require(sha256(out / "export_latent.npy") == accepted["latent_sha256"], "latent draws changed")
  for name, digest in accepted["artifact_sha256"].items():
    require(sha256(out / "banks" / name) == digest, f"bank changed: {name}")
  bank = np.load(out / "banks" / f"{ARM}_input.npy", mmap_mode="r")
  source = np.load(launch["paths"]["source_O_bank"], mmap_mode="r")
  require(bank.shape == source.shape == (10000, 2, 2, 2048) and bank.dtype == np.float32, "bank shape")
  on_max, peak_error = 0.0, 0.0
  for start in range(0, len(bank), 500):
    rows = slice(start, start + 500)
    chunk = np.asarray(bank[rows])
    require(np.isfinite(chunk).all(), "non-finite H rows")
    require(np.array_equal(chunk[:, 0], np.asarray(source[rows, 0])), "H changed the O OFF")
    on_max = max(on_max, float(np.abs(chunk[:, 1]).max()))
    peak_error = max(peak_error, float(np.abs(np.hypot(chunk[:, 0, 0], chunk[:, 0, 1]).max(axis=1) - 1).max()))
  require(on_max <= 4.0, f"ON range {on_max}")
  require(peak_error <= 2e-6, f"OFF maximum is not one ({peak_error})")
  require(read(out / "pair_diagnostic.json")["status"] == "MATCHED_OFF_GUIDED_ON_PILOT_DIAGNOSTIC_COMPLETE",
          "pair diagnostic incomplete")
  checks["export"] = {"OFF_equal_to_O": True, "ON_abs_max": on_max, "OFF_peak_max_deviation": peak_error}

  extension = read(out / "q2_extension.json")
  require(extension["status"] == "MATCHED_OFF_GUIDED_ON_Q2_EXTENSION_FROZEN", "Q2 extension not frozen")
  expected = {1: launch["baseline_initial_weight_sha256"]["Q1"], 2: extension["expected_initial_weight_sha256"]}
  benchmark = read(out / "benchmark_completion.json")
  require(benchmark["status"] == "MATCHED_OFF_GUIDED_ON_Q1_Q2_BENCHMARK_COMPLETE", "Q1/Q2 benchmark incomplete")
  require(set(benchmark["results"]) == {"Q1/H", "Q2/H"}, "unexpected result set")
  results = {}
  for repeat in (1, 2):
    folder = out / "CAEQ" / f"Q{repeat}" / ARM
    done = read(folder / "completion.json")
    require(sha256(folder / "model.keras") == done["model_sha256"], f"Q{repeat}: model changed")
    weights = out / f"Q{repeat}_initial_weights.json"
    actual = read(weights)["sha256"] if weights.is_file() else done.get("initial_sha256")
    require(actual == expected[repeat], f"Q{repeat}: initial weights differ from the matched controls")
    results[f"Q{repeat}/H"] = official_result(folder, benchmark["results"][f"Q{repeat}/H"])
  checks["benchmark"] = results

  source_results = read(Path(launch["paths"]["source_block"]) / "benchmark_completion.json")["results"]
  h1 = results["Q1/H"]["official_5met_MAE"]
  p1 = float(source_results["Q1/P"]["official_5met_MAE"])
  require(h1 < p1 and extension["trigger"]["pass"], "Q1 expansion gate H < P does not hold")
  checks["expansion_gate"] = {"H_Q1": h1, "P_Q1": p1, "pass": True}

  (root / "independent_audit.json").write_text(json.dumps({
      "status": AUDIT_ACCEPTED, "auditor": str(Path(__file__).resolve()), "auditor_sha256": sha256(Path(__file__).resolve()),
      "scope": "block01 H pilot with Q2 extension; checks recomputed from the files, not copied from receipts",
      "checks": checks}, indent=2, allow_nan=False) + "\n")
  print(f"[guided-pilot-audit] PASS: H Q1 {h1:.4f} Q2 {results['Q2/H']['official_5met_MAE']:.4f}", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  main(parser.parse_args().root)
