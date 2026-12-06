# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the CAEQ convergence and data-size checks (run_clean_caeq_checks), after the GAN variants."""

from models.cyclegan.GAN_check.analysis import run_clean_caeq_checks as checks
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """The 16 CAEQ check fits and their analysis."""
  return checks.steps()
