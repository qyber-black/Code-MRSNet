#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CycleGAN entrypoint with an explicit pre-rendered peak-shape SIM source."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
  parser = argparse.ArgumentParser(add_help=False)
  parser.add_argument("--peakshape_sim_joblib", required=True)
  known, remaining = parser.parse_known_args()
  source = Path(known.peakshape_sim_joblib).expanduser().resolve()
  if not source.is_file():
    raise FileNotFoundError(f"peak-shape SIM source not found: {source}")
  os.environ["CYC_PEAKSHAPE_SIM_JOBLIB"] = str(source)
  sys.argv = [sys.argv[0], *remaining]

  from models.cyclegan.gan_main import main as gan_main

  gan_main()


if __name__ == "__main__":
  main()
