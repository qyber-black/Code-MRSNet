# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the runs that depend only on the core banks: macromolecule/nuisance (run_clean_core_mmn),
its 50/50 mixes (run_clean_core_mmn_mix) and the extra metabolites (run_clean_core_extra), in one schedule so
their fits share the GPU slots of one machine. Each run's freeze is done by hand before scheduling.
"""

from models.cyclegan.GAN_check.analysis import run_clean_core_extra as extra
from models.cyclegan.GAN_check.analysis import run_clean_core_mmn as mmn
from models.cyclegan.GAN_check.analysis import run_clean_core_mmn_mix as mix
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """All fits, analyses, slopes and in vivo steps of the three runs."""
  return mmn.steps() + mix.steps() + extra.steps()
