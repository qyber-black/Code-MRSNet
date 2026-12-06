#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One-shot held-out ROI gate for the frozen smooth-template candidate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan.GAN_check.analysis.probe_roi_mean_structure import (  # noqa: E402
    file_sha256,
    load_candidate,
)
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    fwhm_gate,
    roi_realism_gate,
)


DEFAULT_SELECTION = "outputs/roi_design/roi_smooth_template_train_seed143_gate.json"
DEFAULT_TEMPLATE = "outputs/roi_design/roi_smooth_template_train_seed143.npz"
DEFAULT_BASE = "outputs/roi_design/s2b_mixclr_a000_line_seed1_off.joblib"
DEFAULT_CANDIDATE = "outputs/roi_design/s2b_roi_smooth_template_train_seed143_off.joblib"
DEFAULT_HELDOUT = "outputs/roi_design/biggaba_off_heldout_seed143.npy"
DEFAULT_OUT = "outputs/roi_design/roi_smooth_template_heldout_seed143_gate.json"


def fwhm_gap(row: dict, real: dict, metabolite: str) -> float:
  return abs(row[metabolite]["median_ppm"] - real[metabolite]["median_ppm"])


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--selection_json", default=DEFAULT_SELECTION)
  parser.add_argument("--template_npz", default=DEFAULT_TEMPLATE)
  parser.add_argument("--base_candidate", default=DEFAULT_BASE)
  parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
  parser.add_argument("--heldout", default=DEFAULT_HELDOUT)
  parser.add_argument("--joblib_key", default="edit_off")
  parser.add_argument("--realism_seed", type=int, default=0)
  parser.add_argument("--n_fwhm", type=int, default=600)
  parser.add_argument("--out_json", default=DEFAULT_OUT)
  args = parser.parse_args()

  selection_path = ROOT / args.selection_json
  template_path = ROOT / args.template_npz
  base_path = ROOT / args.base_candidate
  candidate_path = ROOT / args.candidate
  heldout_path = ROOT / args.heldout
  selection = json.loads(selection_path.read_text())
  if selection.get("uses_heldout") is not False or selection.get("selection") is None:
    raise ValueError("selection artifact must be a completed heldout-free selection")
  selected_dose = float(selection["selection"]["selected_dose"])

  template_payload = np.load(template_path)
  template_dose = float(template_payload["selected_dose"])
  template_full = np.asarray(template_payload["template_full"], dtype=np.float32)
  if selected_dose != template_dose:
    raise ValueError(
        f"selection/template dose mismatch: {selected_dose} vs {template_dose}"
    )
  if str(template_payload["base_candidate_sha256"]) != file_sha256(base_path):
    raise ValueError("template is not bound to the current base candidate")

  base = load_candidate(base_path, args.joblib_key)
  candidate = load_candidate(candidate_path, args.joblib_key)
  if base.shape != candidate.shape or template_full.shape != base.shape[1:]:
    raise ValueError(
        f"shape mismatch base={base.shape} candidate={candidate.shape} "
        f"template={template_full.shape}"
    )
  reconstruction_max_abs = 0.0
  for start in range(0, len(base), 256):
    stop = min(start + 256, len(base))
    expected = base[start:stop] + np.float32(selected_dose) * template_full[None]
    reconstruction_max_abs = max(
        reconstruction_max_abs,
        float(np.max(np.abs(candidate[start:stop] - expected))),
    )
  if reconstruction_max_abs > 1e-7:
    raise ValueError(
        f"candidate does not reproduce frozen template: max abs {reconstruction_max_abs}"
    )

  heldout = np.asarray(np.load(heldout_path), dtype=np.float32)
  arms = {"alpha0_base": base, "smooth_dose0p75": candidate}
  realism = roi_realism_gate(heldout, arms, args.realism_seed)
  fwhm = fwhm_gate({"BigGABA_heldout": heldout, **arms}, args.n_fwhm)

  base_realism = realism["rows"]["alpha0_base"]
  candidate_realism = realism["rows"]["smooth_dose0p75"]
  mmd_delta = (
      np.asarray(candidate_realism["mmd2"]) - np.asarray(base_realism["mmd2"])
  )
  real_fwhm = fwhm["BigGABA_heldout"]
  base_fwhm = fwhm["alpha0_base"]
  candidate_fwhm = fwhm["smooth_dose0p75"]
  fwhm_gap_increase = {
      metabolite: fwhm_gap(candidate_fwhm, real_fwhm, metabolite)
      - fwhm_gap(base_fwhm, real_fwhm, metabolite)
      for metabolite in ("Cr", "NAA")
  }
  gates = {
      "fd_decreased": candidate_realism["fd_pca"] < base_realism["fd_pca"],
      "at_least_four_mmd_scales_decreased": int(np.sum(mmd_delta < 0.0)) >= 4,
      "no_mmd_scale_worsened_over_0p01": float(np.max(mmd_delta)) <= 0.01,
      "cr_fwhm_gap_increase_le_0p005": fwhm_gap_increase["Cr"] <= 0.005,
      "naa_fwhm_gap_increase_le_0p005": fwhm_gap_increase["NAA"] <= 0.005,
  }
  payload = {
      "status": "heldout_pass" if all(gates.values()) else "heldout_fail",
      "uses_heldout": True,
      "uses_downstream": False,
      "args": vars(args),
      "inputs": {
          "selection_json_sha256": file_sha256(selection_path),
          "template_npz_sha256": file_sha256(template_path),
          "base_candidate_sha256": file_sha256(base_path),
          "candidate_sha256": file_sha256(candidate_path),
          "heldout_sha256": file_sha256(heldout_path),
      },
      "selected_dose": selected_dose,
      "candidate_reconstruction_max_abs": reconstruction_max_abs,
      "predeclared_gates": {
          "fd": "candidate < alpha0 base",
          "mmd": ">=4/5 scales lower and no scale increase >0.01",
          "fwhm": "Cr and NAA absolute-gap increase each <=0.005 ppm",
      },
      "gates": gates,
      "mmd_delta_candidate_minus_base": mmd_delta.tolist(),
      "fwhm_gap_increase_ppm": fwhm_gap_increase,
      "roi_realism_gate": realism,
      "fwhm_gate": fwhm,
  }
  output = ROOT / args.out_json
  if ROOT / "outputs" not in output.parents:
    raise ValueError("generated diagnostics must be written under outputs/")
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(payload, indent=2))
  print(f"status={payload['status']} gates={gates}")
  print(f"mmd_delta={mmd_delta.tolist()}")
  print(
      f"fd={base_realism['fd_pca']:.4f}->{candidate_realism['fd_pca']:.4f} "
      f"fwhm_gap_increase={fwhm_gap_increase}"
  )
  print(f"wrote {output}")


if __name__ == "__main__":
  main()
