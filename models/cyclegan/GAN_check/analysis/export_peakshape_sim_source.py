#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Render the selected single-Voigt SIM source for CycleGAN training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan.peakshape_sim import (  # noqa: E402
    load_fida_basis_time_domain,
    render_megapress_batch,
    sample_peakshape_parameters,
)
from models.cyclegan.peakshape_source_io import sha256  # noqa: E402
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    DONOR_PARAMS,
    SIM_DIR,
    load_truth,
    sample_empirical_params,
)


METABOLITES = ["Cr", "GABA", "Gln", "Glu", "NAA"]
COMPONENT_SCALES = np.asarray([1.75, 1.0, 1.0, 1.0, 1.25], dtype=np.float64)


def sliced(parameters: dict[str, np.ndarray], start: int, stop: int) -> dict:
  return {key: value[start:stop] for key, value in parameters.items()}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim_dir", default=SIM_DIR)
  parser.add_argument("--donor_params", default=DONOR_PARAMS)
  parser.add_argument("--assignment_seed", type=int, default=1)
  parser.add_argument("--peakshape_seed", type=int, default=3101)
  parser.add_argument("--component_log_sd", type=float, default=0.08)
  parser.add_argument("--gaussian_share_lo", type=float, default=0.55)
  parser.add_argument("--gaussian_share_hi", type=float, default=0.75)
  parser.add_argument("--target_len", type=int, default=2048)
  parser.add_argument("--batch_size", type=int, default=128)
  parser.add_argument(
      "--n_samples", type=int, default=0, help="0 exports the full dataset"
  )
  parser.add_argument(
      "--output_joblib",
      default="outputs/roi_design/peakshape_sim_a1_seed3101.joblib",
  )
  args = parser.parse_args()
  if args.batch_size <= 0 or args.target_len <= 1:
    raise ValueError("batch_size and target_len must be positive")

  sim_dir = ROOT / args.sim_dir
  donor_path = ROOT / args.donor_params
  truth_all = load_truth(sim_dir, METABOLITES)
  nuisance, sigma_ref, sampler_diagnostics = sample_empirical_params(
      donor_path,
      truth_all,
      METABOLITES,
      "stratified",
      args.assignment_seed,
      32,
      150,
      0.357473843547298,
  )
  n_samples = len(truth_all) if args.n_samples <= 0 else min(
      args.n_samples, len(truth_all)
  )
  truth = truth_all[:n_samples]
  nuisance = nuisance[:n_samples]
  bin_hz = (4.5 - 1.0) * 123.23 / args.target_len
  parameters = sample_peakshape_parameters(
      nuisance[:, 0],
      COMPONENT_SCALES,
      seed=args.peakshape_seed,
      bin_hz=bin_hz,
      component_log_sd=args.component_log_sd,
      gaussian_share_range=(
          args.gaussian_share_lo,
          args.gaussian_share_hi,
      ),
      double_voigt=False,
  )
  basis = load_fida_basis_time_domain(METABOLITES)
  arrays = {
      acquisition: np.empty(
          (n_samples, 1, 2, args.target_len), dtype=np.float32
      )
      for acquisition in ("edit_on", "edit_off")
  }
  for start in range(0, n_samples, args.batch_size):
    stop = min(start + args.batch_size, n_samples)
    rendered = render_megapress_batch(
        truth[start:stop],
        basis,
        sliced(parameters, start, stop),
        n_freqs=args.target_len,
        normalise=True,
    )
    for acquisition in arrays:
      arrays[acquisition][start:stop, 0] = rendered[acquisition]
    print(f"[peakshape-source] rendered {stop}/{n_samples}")

  output = ROOT / args.output_joblib
  output.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(arrays, output, compress=0)
  try:
    output_label = str(output.relative_to(ROOT))
  except ValueError:
    output_label = str(output)
  magnitude = np.sqrt(
      np.square(arrays["edit_off"][:, 0, 0])
      + np.square(arrays["edit_off"][:, 0, 1])
  )
  summary = {
      "status": "cycleGAN_source_sim_single_voigt",
      "args": vars(args),
      "metabolites": METABOLITES,
      "component_scales": COMPONENT_SCALES.tolist(),
      "n_samples": n_samples,
      "shapes": {key: list(value.shape) for key, value in arrays.items()},
      "dtype": "float32",
      "normalisation": "shared max complex magnitude of edit_off",
      "off_max_abs_error": float(
          np.max(np.abs(magnitude.max(axis=1) - 1.0))
      ),
      "sigma_ref": float(sigma_ref),
      "sampler_diagnostics": sampler_diagnostics,
      "parameter_percentiles": {
          "target_fwhm_hz": np.percentile(
              parameters["target_fwhm_hz"], [5, 25, 50, 75, 95], axis=0
          ).tolist(),
          "gaussian_share": np.percentile(
              parameters["gaussian_share"], [5, 25, 50, 75, 95], axis=0
          ).tolist(),
      },
      "input_sha256": {
          "info_joblib": sha256(sim_dir / "info.joblib"),
          "donor_params": sha256(donor_path),
      },
      "implementation_sha256": {
          "renderer": sha256(ROOT / "models/cyclegan/peakshape_sim.py"),
          "exporter": sha256(Path(__file__)),
      },
      "output_joblib": output_label,
      "output_sha256": sha256(output),
  }
  summary_path = output.with_suffix(".summary.json")
  summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  print(f"[peakshape-source] wrote {output}")
  print(f"[peakshape-source] wrote {summary_path}")


if __name__ == "__main__":
  main()
