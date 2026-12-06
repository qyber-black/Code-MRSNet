#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Build the decoupled pre-baseline template.

Variant A ("protect Cr"): take the full fixed template m and zero it in the
3.95-4.50 ppm band (axis PPM < -3.95), which carried 59.6% of the pre-baseline
intervention's non-ROI footprint and sits directly on Cr's 3.93 ppm downfield
resonance. All other non-ROI bands (which border Glu/Gln at 3.75 and 2.35) are
kept. Hypothesis: G's input over the Cr band reverts to clean sim -> Cr carve-out
preserved, while the mid-field Glu bands still get the residual-learning treatment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
L = 2048
PPM = np.linspace(-4.5, -1.0, L)
CR_BAND_HI = -3.95          # zero m where PPM < -3.95 (the 3.95-4.50 ppm band)

M_IN = ROOT / "models/cyclegan/GAN_check/phase2_prebaseline/m_template_off.npy"
M_OUT = ROOT / "models/cyclegan/GAN_check/phase2_prebaseline/m_template_decoupleA_off.npy"


def main() -> None:
  m = np.load(M_IN).astype(np.float32)        # (2, L)
  zero = PPM < CR_BAND_HI
  m_dec = m.copy()
  m_dec[:, zero] = 0.0
  kept_rms = float(np.sqrt((m_dec ** 2).mean()))
  full_rms = float(np.sqrt((m ** 2).mean()))
  removed_e = float((m[:, zero] ** 2).sum()) / float((m ** 2).sum() + 1e-12)
  print(f"[decoupleA] zeroed {int(zero.sum())} bins (PPM < {CR_BAND_HI}; 3.95-4.50 ppm)")
  print(f"[decoupleA] removed {removed_e*100:.1f}% of template energy "
        f"(RMS {full_rms:.5f} -> {kept_rms:.5f})")
  np.save(M_OUT, m_dec)
  print(f"[decoupleA] saved -> {M_OUT}")


if __name__ == "__main__":
  main()
