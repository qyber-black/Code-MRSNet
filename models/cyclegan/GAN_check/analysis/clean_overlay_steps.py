# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the full-band overlay CycleGAN run (run_clean_core_overlay) and its extension."""

from models.cyclegan.GAN_check.analysis import run_clean_core_overlay as overlay
from models.cyclegan.GAN_check.analysis import run_clean_core_overlay_ext as ext
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Pilot, selection, generators, banks, fits, analysis, slopes and in vivo; then the extension's steps."""
  return overlay.steps() + ext.steps()
