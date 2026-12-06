#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase-2 pre-baseline test: extract the fixed non-ROI template m.

m is defined as edit_off - sim, where edit_off is the stored direct-construction
export (models/cyclegan/GAN_check/phase1_wave3/template_only_off.joblib) built with
--no_generator --nonroi_baseline real_mean --roi_noise_alpha 0, i.e.
edit_off = sim + (mean(real BigGABA) - mean(sim)) * (1 - roi_mask).

So m is the sample-independent 98%-fixed template, zero inside the ROI (the label
windows). We verify (a) it is constant across samples and (b) it is ~0 in the ROI,
then save it as (2, L) float32 for --cyc_sim_prebaseline_npy / --sim_prebaseline_npy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from mrsnet import dataset  # noqa: E402

SIM_PATH = ("data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
            "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
TEMPLATE_JOBLIB = "models/cyclegan/GAN_check/phase1_wave3/template_only_off.joblib"
OUT_NPY = "models/cyclegan/GAN_check/phase2_prebaseline/m_template_off.npy"
L = 2048


def main() -> None:
  tpl = joblib.load(ROOT / TEMPLATE_JOBLIB)
  edit_off = np.asarray(tpl["edit_off"], dtype=np.float32)   # (N, 1, 2, L)
  edit_off = edit_off[:, 0]                                  # (N, 2, L)
  print(f"[extract] template joblib edit_off: {edit_off.shape}")

  ds = dataset.Dataset.load(str(ROOT / SIM_PATH), force_clean=True)
  sim_arr, _ = ds.export(
      high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L,
      acquisitions=["edit_off"], datatype=["real", "imaginary"],
      normalise=True, export_concentrations=False, verbose=0,
  )
  sim_full = sim_arr[:, 0].astype(np.float32)               # (N, 2, L)
  n = min(sim_full.shape[0], edit_off.shape[0])
  sim_full, edit_off = sim_full[:n], edit_off[:n]
  print(f"[extract] sim: {sim_full.shape}  (using {n} aligned samples)")

  delta = edit_off - sim_full                               # (N, 2, L)
  m = delta.mean(axis=0)                                    # (2, L)

  # (a) constant across samples?
  per_sample_std = delta.std(axis=0)                        # (2, L)
  sig_rms = float(np.sqrt((edit_off ** 2).mean()))
  print(f"[verify] per-sample std of delta: max={per_sample_std.max():.3e} "
        f"mean={per_sample_std.mean():.3e}  (signal RMS={sig_rms:.4f})")
  print(f"[verify] delta is {'CONSTANT' if per_sample_std.max() < 1e-4 else 'NOT constant'} "
        "across samples")

  # (b) zero inside the ROI? m should be nonzero only in the non-ROI region.
  m_rms = float(np.sqrt((m ** 2).mean()))
  active = np.abs(m).sum(axis=0) > 1e-6                     # (L,) bins m touches
  frac_active = float(active.mean())
  print(f"[verify] m RMS={m_rms:.5f}  active bins={frac_active * 100:.1f}% of spectrum "
        f"(ROI region should be inactive)")

  out = ROOT / OUT_NPY
  out.parent.mkdir(parents=True, exist_ok=True)
  np.save(out, m.astype(np.float32))
  print(f"[extract] saved template m -> {out}  shape={m.shape}")


if __name__ == "__main__":
  main()
