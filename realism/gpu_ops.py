#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""GPU primitives for the realism tools — and a record of which ones are NOT worth it.

Measured 2026-08-05 on 500 spectra x 2 channels x 2048 bins, RTX 3090:

    operation                       numpy/scipy      GPU       verdict
    ---------------------------     -----------     ------     -------------------------
    per-sample Gaussian smooth          0.06 s      0.50 s     GPU 8x SLOWER — not used
    basis column broadening            0.001 s     0.001 s     tie — not used
    boxcar low-pass                     0.01 s      0.14 s     GPU 14x SLOWER — not used
    pairwise squared distances          0.30 s      0.05 s     **GPU 6x faster — kept**

The convolutions are far too small to amortise kernel launch and host-device transfer; moving them
to the GPU makes them slower, and the per-sample variant additionally has to share one kernel width
across the batch, which introduced a 1.7e-3 discrepancy against `models/flow/data.py::_smooth_channel`.
They were written, measured, and removed.

**The real lesson from this area is not about the device.** The 4000x win in `lcm_probe.fit_batch`
came from deleting redundant work — the design matrix depends only on (sigma, phase) and was being
rebuilt per spectrum — not from CUDA. Profile before porting.

Only `sqdist` survives, and it is the one the panel actually leans on: MMD, spread ratio and the
k-NN manifold metrics are all pairwise-distance bound.
"""
from __future__ import annotations

import numpy as np
import torch


def device_of(name: str = "cuda") -> torch.device:
  return torch.device(name if (name == "cpu" or torch.cuda.is_available()) else "cpu")


def sqdist(a: np.ndarray, b: np.ndarray | None = None, device: str = "cuda") -> np.ndarray:
  """Squared euclidean distances on device; falls back to CPU tensors without CUDA.

  Verified against `scipy.spatial.distance.cdist(..., "sqeuclidean")`: max abs difference
  1.8e-12 on (400, 4096), and the MMD profile reproduces recorded values to 1e-4.

  float64 is kept deliberately. It costs ~0.04 s at these sizes and removes any doubt about
  cross-run comparability, which matters because every candidate is ranked against numbers
  recorded on earlier days.
  """
  dev = device_of(device)
  A = torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev)
  B = A if b is None else torch.as_tensor(np.asarray(b, dtype=np.float64), device=dev)
  return torch.cdist(A, B).pow_(2).cpu().numpy()
