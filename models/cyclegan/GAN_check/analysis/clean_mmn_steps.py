# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the macromolecule and nuisance augmentation run (run_clean_core_mmn)."""

from models.cyclegan.GAN_check.analysis import run_clean_core_mmn as mmn
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """MM and nuisance fits, analysis, slopes and in vivo."""
  return mmn.steps()
