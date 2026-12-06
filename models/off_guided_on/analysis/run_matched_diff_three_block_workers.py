#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run the block01 DIFF-preserving (L) and residual-dose runners on blocks 02 and 03.

run_matched_diff_preserving_on_pilot.py and run_matched_diff_residual_dose.py
hard-code block01: they read SOURCE_ROOT/block01 and write OUTPUT/block01. The
released three-block results (audit_matched_diff_residual_three_block.py) sit in
L_ROOT/workers/blockNN/block01 and DOSE_ROOT/workers/blockNN/block01. This wrapper
reproduces that layout without changing the runners, so block01 itself runs
exactly as before:

* a source view L_ROOT/source_views/blockNN holds one entry, block01, a symlink to
  the paired-on blockNN; the runners resolve it, so every path and the block
  record (seeds, id) they bind are those of blockNN;
* the L runner then freezes and runs with --source-root on that view and
  --output L_ROOT/workers/blockNN, and its auditor checks it;
* the dose runner reads the audited L worker of the same block as its source.

  --stage freeze-l | run-l | audit-l | freeze-dose | run-dose | audit-dose  --block block02
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAIRED_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
L_ROOT = ROOT / "outputs/off_guided_on/matched_diff_preserving_on_three_block_20261111_v1"
DOSE_ROOT = ROOT / "outputs/off_guided_on/matched_diff_residual_dose_three_block_20261111_v1"
G = "models.off_guided_on.analysis."
BLOCKS = ("block02", "block03")


def source_view(block: str) -> Path:
  """Root whose block01 entry is the paired-on block, created once."""
  view = L_ROOT / "source_views" / block
  link = view / "block01"
  target = (PAIRED_ROOT / block).resolve()
  if not (target / "suite_export_acceptance.json").is_file():
    raise RuntimeError(f"paired-on {block} is not exported")
  if link.is_symlink():
    if link.resolve() != target:
      raise RuntimeError(f"source view {link} points elsewhere")
  else:
    view.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
  launch = json.loads((link / "launch.json").read_text())
  if launch["block"]["id"] != block:
    raise RuntimeError(f"source view {block} carries block {launch['block']['id']}")
  return view


def call(module: str, *args) -> None:
  """Run a runner with this interpreter from the repository root."""
  subprocess.run([sys.executable, "-m", G + module, *map(str, args)], cwd=ROOT, check=True)


def main(stage: str, block: str) -> None:
  """Run one stage of the L or dose runner on one block."""
  l_worker = L_ROOT / "workers" / block
  dose_worker = DOSE_ROOT / "workers" / block
  if stage == "freeze-l":
    l_worker.parent.mkdir(parents=True, exist_ok=True)
    call("run_matched_diff_preserving_on_pilot", "--stage", "freeze", "--output", l_worker,
         "--source-root", source_view(block))
  elif stage == "run-l":
    call("run_matched_diff_preserving_on_pilot", "--stage", "run", "--output", l_worker,
         "--source-root", source_view(block))
  elif stage == "audit-l":
    call("audit_matched_diff_preserving_on_pilot", "--output", l_worker / "block01")
  elif stage == "freeze-dose":
    dose_worker.parent.mkdir(parents=True, exist_ok=True)
    call("run_matched_diff_residual_dose", "--stage", "freeze", "--output", dose_worker, "--source-root", l_worker)
  elif stage == "run-dose":
    call("run_matched_diff_residual_dose", "--stage", "run", "--output", dose_worker, "--source-root", l_worker)
  elif stage == "audit-dose":
    call("audit_matched_diff_residual_dose", "--root", dose_worker)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--stage", required=True,
                      choices=("freeze-l", "run-l", "audit-l", "freeze-dose", "run-dose", "audit-dose"))
  parser.add_argument("--block", required=True, choices=BLOCKS)
  args = parser.parse_args()
  main(args.stage, args.block)
