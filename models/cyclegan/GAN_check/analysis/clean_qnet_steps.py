# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of QNet-basis as a third quantifier (run_clean_core_qnet), queued after the row-shuffle control."""

from models.cyclegan.GAN_check.analysis import run_clean_core_qnet as qnet
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Calibration, the QNet-basis fits and their analysis."""
  return qnet.steps()
