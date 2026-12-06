#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Leak-free construction gate for a projected smooth ROI mean component.

The template is learned only from the exact seed-143 BigGABA training split.
Half A constructs a template evaluated on half B and vice versa.  Dose selection
uses those cross-fitted mean gaps plus matched-basis recovery on labelled SIM.
No held-out BigGABA, phantom, or downstream result is accepted by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import (  # noqa: E402
    split_biggaba,
)
from models.cyclegan.GAN_check.analysis.probe_roi_mean_structure import (  # noqa: E402
    METABOLITES,
    build_subspaces,
    cosine,
    file_sha256,
    load_candidate,
    orthonormal_basis,
    roi_flat,
)
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    SIM_DIR,
    concentration_gate,
    load_truth,
)
from realism.two_sample_panel import roi_mask  # noqa: E402


DEFAULT_REAL_CACHE = "outputs/cache/two_sample_panel/biggaba_processed_big_gaba_off_2048.npy"
DEFAULT_BASE = "outputs/roi_design/s2b_mixclr_a000_line_seed1_off.joblib"
DEFAULT_JSON = "outputs/roi_design/roi_smooth_template_train_seed143_gate.json"
DEFAULT_TEMPLATE = "outputs/roi_design/roi_smooth_template_train_seed143.npz"
DEFAULT_EXPORT = "outputs/roi_design/s2b_roi_smooth_template_train_seed143_off.joblib"


def projected_smooth_basis(subspaces: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
  metabolite = np.column_stack(
      [
          subspaces["amplitude_phase"],
          subspaces["shift"],
          subspaces["curvature"],
      ]
  )
  q_metabolite = orthonormal_basis(metabolite)
  smooth = subspaces["smooth"]
  smooth_residual = smooth - q_metabolite @ (q_metabolite.T @ smooth)
  return q_metabolite, orthonormal_basis(smooth_residual)


def make_template(gap: np.ndarray, smooth_basis: np.ndarray) -> np.ndarray:
  return smooth_basis @ (smooth_basis.T @ gap)


def rms_ratio(gap: np.ndarray, template: np.ndarray, dose: float) -> float:
  numerator = np.sqrt(np.mean(np.square(gap - dose * template)))
  denominator = np.sqrt(np.mean(np.square(gap)))
  return float(numerator / max(denominator, 1e-30))


def full_template(template_roi: np.ndarray, mask: np.ndarray) -> np.ndarray:
  output = np.zeros((2, len(mask)), dtype=np.float32)
  output[:, mask] = template_roi.reshape(2, int(mask.sum())).astype(np.float32)
  return output


def dose_label(dose: float) -> str:
  return f"dose_{dose:.2f}".replace(".", "p")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--real_cache", default=DEFAULT_REAL_CACHE)
  parser.add_argument("--base_candidate", default=DEFAULT_BASE)
  parser.add_argument("--sim_dir", default=SIM_DIR)
  parser.add_argument("--joblib_key", default="edit_off")
  parser.add_argument("--split_seed", type=int, default=143)
  parser.add_argument("--half_seed", type=int, default=20260926)
  parser.add_argument("--smooth_degree", type=int, default=3)
  parser.add_argument("--edge_taper_bins", type=int, default=16)
  parser.add_argument("--doses", default="0,0.25,0.5,0.75,1.0")
  parser.add_argument("--n_lcm", type=int, default=150)
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument("--out_json", default=DEFAULT_JSON)
  parser.add_argument("--template_npz", default=DEFAULT_TEMPLATE)
  parser.add_argument("--export_joblib", default=DEFAULT_EXPORT)
  args = parser.parse_args()

  doses = sorted({float(item) for item in args.doses.split(",") if item.strip()})
  if not doses or doses[0] != 0.0 or any(dose < 0.0 for dose in doses):
    raise ValueError("doses must contain zero and only non-negative values")

  real_path = ROOT / args.real_cache
  base_path = ROOT / args.base_candidate
  sim_dir = ROOT / args.sim_dir
  raw_real = np.asarray(np.load(real_path), dtype=np.float32)
  real_train = split_biggaba(raw_real, "train", seed=args.split_seed).astype(np.float32)
  base = load_candidate(base_path, args.joblib_key)
  if base.shape[1:] != real_train.shape[1:]:
    raise ValueError(f"shape mismatch real={real_train.shape}, base={base.shape}")

  length = base.shape[-1]
  mask = roi_mask(length)
  real_roi = roi_flat(real_train, mask)
  base_roi = roi_flat(base, mask)
  base_mean = base_roi.mean(axis=0, dtype=np.float64)
  order = np.random.default_rng(args.half_seed).permutation(len(real_roi))
  midpoint = len(order) // 2
  half_a, half_b = order[:midpoint], order[midpoint:]
  real_means = {
      "all": real_roi.mean(axis=0, dtype=np.float64),
      "half_a": real_roi[half_a].mean(axis=0, dtype=np.float64),
      "half_b": real_roi[half_b].mean(axis=0, dtype=np.float64),
  }
  gaps = {name: mean - base_mean for name, mean in real_means.items()}

  subspaces = build_subspaces(
      length,
      mask,
      args.smooth_degree,
      edge_taper_bins=args.edge_taper_bins,
  )
  q_metabolite, q_smooth = projected_smooth_basis(subspaces)
  templates = {name: make_template(gap, q_smooth) for name, gap in gaps.items()}
  template_cosine = cosine(templates["half_a"], templates["half_b"])
  template_all = full_template(templates["all"], mask)
  orthogonality = float(np.max(np.abs(q_metabolite.T @ templates["all"])))
  relative_orthogonality = float(
      orthogonality / max(np.linalg.norm(templates["all"]), 1e-30)
  )

  truth = load_truth(sim_dir, METABOLITES)
  n_lcm = min(args.n_lcm, len(base), len(truth))
  arms = {
      dose_label(dose): (
          base[:n_lcm] + np.float32(dose) * template_all[None, :, :]
      ).astype(np.float32)
      for dose in doses
  }
  concentration = concentration_gate(
      arms,
      truth,
      METABOLITES,
      n_lcm,
      args.device,
  )
  baseline = concentration[dose_label(0.0)]

  dose_rows = {}
  passing = []
  for dose in doses:
    label = dose_label(dose)
    result = concentration[label]
    crossfit = {
        "template_a_to_real_b_rms_ratio": rms_ratio(
            gaps["half_b"], templates["half_a"], dose
        ),
        "template_b_to_real_a_rms_ratio": rms_ratio(
            gaps["half_a"], templates["half_b"], dose
        ),
    }
    worst_ratio = max(crossfit.values())
    mean4_drop = (
        baseline["fraction_mean4_r"] - result["fraction_mean4_r"]
    )
    gaba_drop = (
        baseline["fractions"]["GABA"]["r"]
        - result["fractions"]["GABA"]["r"]
    )
    gates = {
        "template_half_cosine_ge_0p90": template_cosine >= 0.90,
        "both_crossfit_rms_ratios_le_0p90": worst_ratio <= 0.90,
        "fraction_mean4_drop_le_0p02": mean4_drop <= 0.02,
        "gaba_fraction_r_drop_le_0p03": gaba_drop <= 0.03,
    }
    passed = dose > 0.0 and all(gates.values())
    dose_rows[label] = {
        "dose": dose,
        "crossfit": crossfit,
        "worst_crossfit_rms_ratio": worst_ratio,
        "fraction_mean4_drop": float(mean4_drop),
        "gaba_fraction_r_drop": float(gaba_drop),
        "gates": gates,
        "passed": passed,
        "concentration": result,
    }
    if passed:
      passing.append((worst_ratio, dose))

  selected_dose = min(passing)[1] if passing else None
  selection = None
  selected_candidate = None
  if selected_dose is not None:
    selected_label = dose_label(selected_dose)
    selected_candidate = (
        base + np.float32(selected_dose) * template_all[None, :, :]
    ).astype(np.float32)
    nonroi_max_abs = float(
        np.max(np.abs((selected_candidate - base)[:, :, ~mask]))
    )
    selection = {
        "selected_label": selected_label,
        "selected_dose": selected_dose,
        "rule": "minimum worst cross-fit RMS ratio among passing doses; tie -> lower dose",
        "full_train_rms_ratio": rms_ratio(
            gaps["all"], templates["all"], selected_dose
        ),
        "nonroi_max_abs": nonroi_max_abs,
    }

  payload = {
      "status": "selected_upstream_candidate" if selection else "no_passing_candidate",
      "uses_heldout": False,
      "uses_downstream": False,
      "args": vars(args),
      "inputs": {
          "real_cache_sha256": file_sha256(real_path),
          "base_candidate_sha256": file_sha256(base_path),
          "real_train_array_sha1": hashlib.sha1(real_train.tobytes()).hexdigest(),
      },
      "n_real_train": int(len(real_train)),
      "real_half_sizes": {"half_a": int(len(half_a)), "half_b": int(len(half_b))},
      "n_lcm": n_lcm,
      "template": {
          "construction": (
              "degree-3 per-window/channel smooth span with edge taper, projected "
              "orthogonal to fixed metabolite amplitude/phase/shift/curvature span"
          ),
          "rank": int(q_smooth.shape[1]),
          "metabolite_rank": int(q_metabolite.shape[1]),
          "half_cosine": template_cosine,
          "max_metabolite_projection": orthogonality,
          "relative_max_metabolite_projection": relative_orthogonality,
          "roi_rms": float(np.sqrt(np.mean(np.square(templates["all"])))),
      },
      "predeclared_gates": {
          "template_half_cosine": ">= 0.90",
          "each_crossfit_rms_ratio": "<= 0.90",
          "fraction_mean4_drop": "<= 0.02",
          "gaba_fraction_r_drop": "<= 0.03",
      },
      "doses": dose_rows,
      "selection": selection,
  }

  json_path = ROOT / args.out_json
  template_path = ROOT / args.template_npz
  export_path = ROOT / args.export_joblib if args.export_joblib else None
  paths = [json_path, template_path]
  if export_path is not None:
    paths.append(export_path)
  for path in paths:
    if ROOT / "outputs" not in path.parents:
      raise ValueError("generated artifacts must be written under outputs/")
    path.parent.mkdir(parents=True, exist_ok=True)
  json_path.write_text(json.dumps(payload, indent=2))
  np.savez(
      template_path,
      template_roi=templates["all"].astype(np.float32),
      template_full=template_all,
      roi_mask=mask,
      selected_dose=np.asarray(selected_dose if selected_dose is not None else np.nan),
      real_train_array_sha1=np.asarray(payload["inputs"]["real_train_array_sha1"]),
      base_candidate_sha256=np.asarray(payload["inputs"]["base_candidate_sha256"]),
  )
  if selected_candidate is not None and export_path is not None:
    joblib.dump({args.joblib_key: selected_candidate[:, None]}, export_path)

  print(
      f"template rank={q_smooth.shape[1]} half_cos={template_cosine:.5f} "
      f"relative_met_projection={relative_orthogonality:.3e}"
  )
  for label, row in dose_rows.items():
    print(
        f"{label}: worst_crossfit={row['worst_crossfit_rms_ratio']:.4f} "
        f"mean4_drop={row['fraction_mean4_drop']:.4f} "
        f"GABA_drop={row['gaba_fraction_r_drop']:.4f} pass={row['passed']}"
    )
  print(f"selection={selection}")
  print(f"wrote {json_path}")


if __name__ == "__main__":
  main()
