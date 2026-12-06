# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the mixed original/nuisance arms (run_clean_core_mmn_mix), queued after the MM/nuisance run."""

from models.cyclegan.GAN_check.analysis import run_clean_core_mmn_mix as mix
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Mixed fits, analysis, slopes and in vivo."""
  return mix.steps()
