# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the extra-metabolite run (run_clean_core_extra), queued after the rerun chain."""

from models.cyclegan.GAN_check.analysis import run_clean_core_extra as extra
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Fits of the four component arms, then analysis, slopes and in vivo."""
  return extra.steps()
