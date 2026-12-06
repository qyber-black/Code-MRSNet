# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Values recorded by the core label-preservation diagnostic, read at freeze time.

The label-fix, generator-variant and row-shuffle freezes check that they reproduce the diagnostic's
GAN_e medians. The values come from the diagnostic's own output (label_preservation.csv of the core
run), so a rerun of the core and its diagnostic needs no edited constants.
"""

from __future__ import annotations

import csv

from models.cyclegan.GAN_check.analysis import run_clean_core as core


def median(arm: str, view: str, region: str, metabolite: str) -> float:
  """Median recorded for one arm, view, region and metabolite."""
  path = core.CORE / "label_preservation" / "label_preservation.csv"
  core.require(path.is_file(), f"{path}: run the core label-preservation diagnostic first")
  with path.open(newline="") as f:
    for r in csv.DictReader(f):
      if (r["arm"], r["view"], r["region"], r["metabolite"]) == (arm, view, region, metabolite):
        return float(r["median"])
  raise RuntimeError(f"{path}: no row for {arm}/{view}/{region}/{metabolite}")


def gan_e_joint_full() -> dict:
  """GAN_e JOINT full-band median relative change of GABA and NAA."""
  return {m: median("GAN_e", "JOINT", "full", m) for m in ("GABA", "NAA")}


def gan_e_label_gaba() -> float:
  """GAN_e median GABA label change (LABEL view, joint-full)."""
  return median("GAN_e", "LABEL", "joint-full", "GABA")
