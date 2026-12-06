<!-- SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Superseded analysis scripts

These scripts read the donor pool `donor_pool_engineering.npz`, built with the
old Big GABA reader: its donors are the complex conjugate of the simulations and
the phantom benchmark, and about a fifth of them are not zero-order phased. They
are kept for the record only and must not be run. Current runs build their donors
through `run_matched_paired_on_suite._paired_donor_pool`, which reads the donors
in the simulation convention, phases them, and is checked by
`models/cyclegan/donor_convention.py` at every core freeze.
