#!/usr/bin/env python3
#
# clean_final_steps.py - MRSNet - scheduler steps of the clean final 100K stage with per-step interpreters
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Steps of run_clean_final for run_clean_rerun_pipeline, with the right interpreter per step.

run_clean_final.steps() builds every command with sys.executable. The scheduler runs under the
TensorFlow interpreter (MRSNET_PYTHON), so fits, analysis and in vivo use it; the bank steps run generator
inference and use the CUDA torch interpreter (MRSNET_TORCH_PYTHON) through clean_final_det with the
numerics of record (default) on GPU 0, an RTX PRO 6000. Adds analyse_clean_final_extra (100K versus 10K
and versus the sim2real 100K networks) after the main analysis.

  python -m models.cyclegan.GAN_check.analysis.clean_final_steps check-tf   (TF/Keras/NumPy versions
                                                                              against the core run)
"""

import os
import sys

from models.cyclegan.GAN_check.analysis import run_clean_final as final
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
BASE = "outputs/cycle_gan_run/clean_final_100k_v1"


def steps():
  """run_clean_final's steps with torch bank commands and the extra analysis."""
  s = final.steps()
  torch_python = os.environ.get("MRSNET_TORCH_PYTHON") or sys.executable
  for st in s:
    if st.name.startswith("final-banks:"):
      block = st.name.split(":", 1)[1]
      st.command = ["env", "CUDA_VISIBLE_DEVICES=0", "MRSNET_FINAL_NUMERICS=default", torch_python, "-m",
                    A + "clean_final_det", "banks", "--block", block]
  if any(st.name == "final-analyse" for st in s):
    s.append(whole("final-analyse-extra", ("final-analyse",), py(A + "analyse_clean_final_extra", "analyse"),
                   ((f"{BASE}/analysis_extra/analysis_complete.json", None),), gpu=False))
  return s


def check_tf():
  """Stop unless this interpreter's TF/Keras/NumPy equal the core run's recorded environment."""
  import numpy as np
  import tensorflow as tf
  from models.cyclegan.GAN_check.analysis import run_clean_core as core
  for path in (core.CORE / "fcnn/tensorflow_environment.json", core.CORE / "block01/caeq/tensorflow_environment.json"):
    env = core.read(path)
    got = {"tensorflow": tf.__version__, "keras": tf.keras.__version__, "numpy": np.__version__}
    want = {k: env[k] for k in got}
    if got != want:
      raise SystemExit(f"STOP: environment {got} differs from {path}: {want}")
  print(f"TF environment equals the core run's: {got}", flush=True)


if __name__ == "__main__":
  if sys.argv[1:] == ["check-tf"]:
    check_tf()
  else:
    raise SystemExit("usage: clean_final_steps check-tf")
