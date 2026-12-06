# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the axis runs queued after the controls: window width and smooth baseline."""

from models.cyclegan.GAN_check.analysis import run_clean_core_outside as outside
from models.cyclegan.GAN_check.analysis import run_clean_core_width as width
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Width sweep steps, then the smooth-baseline steps."""
  return width.steps() + outside.steps()
