# mrsnet/constants.py - MRSNet shared constants for source names and similar
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein <frank@langbein.org>, Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared constants for basis sources and related identifiers.

Use these in CLI choices, source checks, and path logic so renames and new sources
are consistent and typo-safe.
"""

# Basis source identifiers (used in mrsnet.py choices, basis.py, simulators)
SOURCE_LCMODEL = "lcmodel"
SOURCE_FIDA = "fid-a"
SOURCE_FIDA_2D = "fid-a-2d"
SOURCE_PYGAMMA = "pygamma"
SOURCE_SU_PREFIX = "su-"  # SU-3T and similar bases start with this

# Default source for compare and similar single-source commands
SOURCE_DEFAULT = SOURCE_FIDA_2D
