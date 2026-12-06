#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CAEQ with reference-window input for the Paste and CycleGAN banks at the empirical divisor.

Input and reconstruction target are masked to the reference windows (W10, the
best simulation-only CAEQ setting of roi_window_width_curve_20261117_v1). The
training banks are the matched-divisor Paste_e and GAN_e banks of
fcnn_midl_followup_20261124_v1, the target and phantom inputs are the W10
masks of the released full-band target and phantom inputs, and labels, splits,
seeds and initial weights are those of the released CAEQ arms.

In the matched construction the Paste and CycleGAN banks share the Paste
texture inside the windows and the simulated ON lane; they differ only outside
the windows. After masking both arms are therefore the same array. Freeze
verifies this byte for byte and then fits the masked bank once (Paste_ROI);
CycleGAN_ROI is recorded as identical to it rather than fitted a second time.

Stages: freeze, queue, analyse, validate (as run_caeq_matched_regional_controls).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import audit_roi_window_width_curve as audit
from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as caeq
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write

ROOT = caeq.ROOT
DEFAULT_ROOT = caeq.RUNS / "caeq_roi_augmentation_20261130_v1"
BLOCKS, REPEATS, METRICS, FILES = caeq.BLOCKS, caeq.REPEATS, caeq.METRICS, caeq.FILES
SOURCES = {"Paste_ROI": "Paste_e_input.npy", "CycleGAN_ROI": "GAN_e_input.npy"}
CONTRASTS = (("Paste_ROI", "Simulation_ROI"), ("Paste_ROI", "Simulation"), ("Paste_ROI", "Paste"),
             ("Paste_ROI", "CycleGAN"))
W10_TENSOR = "CAEQ_ROI_minus_FULL"


def masked(source, destination, mask):
  values = np.load(source, mmap_mode="r")
  caeq.require(values.dtype == np.float32 and values.shape[1:] == (2, 2, 2048), f"bank shape: {source}")
  result = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32, shape=values.shape)
  for start in range(0, len(values), 500):
    rows = slice(start, start + 500)
    chunk = values[rows]
    caeq.require(np.isfinite(chunk).all(), f"nonfinite rows: {source}")
    result[rows] = np.where(mask, chunk, np.float32(0))
  result.flush()
  del result
  return sha(destination)


def freeze(root, blocks):
  caeq.require(root.is_relative_to((ROOT / "outputs").resolve()) and not root.exists(),
               "choose a new run directory under outputs/")
  mask = width.arm_mask("W10")
  caeq.require(np.array_equal(mask, mi.protected_mask(2048)), "W10 is not the reference mask")
  fits, inputs = caeq.caeq_fits()
  regional = matched.read(caeq.REGIONAL / "launch.json")
  fullband = matched.read(caeq.FULLBAND / "launch.json")
  caeq.bind(inputs, caeq.REGIONAL / "launch.json")
  caeq.bind(inputs, caeq.FULLBAND / "launch.json")
  caeq.bind(inputs, caeq.DONOR_FREE / "launch.json")
  sources = caeq.code_hashes(caeq) | {caeq.rel(Path(__file__).resolve()): sha(Path(__file__).resolve())}
  root.mkdir(parents=True)
  n_fits = len(blocks) * len(REPEATS)
  write(root / "launch.json", {
      "protocol": "CAEQ reference-window input and target for matched-divisor Paste and CycleGAN banks",
      "primary_endpoint": "Official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "arms": ["Paste_ROI"], "identical_arms": {"CycleGAN_ROI": "Paste_ROI"}, "controls": caeq.CONTROLS,
      "blocks": blocks, "repeats": REPEATS, "contrasts": CONTRASTS, "new_fits": n_fits,
      "mask": {"name": "W10", "ranges_ppm": width.width_ranges(1.0), "retained_bins": int(mask.sum())},
      "Simulation_ROI": f"released W10 CAEQ fits as the experiment tensor {W10_TENSOR} of the ten-experiment bootstrap",
      "source_sha256": sources, "upstream_sha256": inputs,
  })
  checks = {}
  for block in blocks:
    record = caeq.block_seeds(block)
    expected = caeq.expected_initial_weights(fits, block)
    full = caeq.WIDTH / block / "FULL"
    block_inputs = dict(inputs)
    cell = fullband["cells"][f"{block}/FullEmpirical"]
    caeq.bind(block_inputs, full / FILES["spectrum"], cell["sha256"]["spectrum"])
    caeq.bind(block_inputs, full / FILES["phantom"], cell["sha256"]["phantom"])
    caeq.bind(block_inputs, full / FILES["target"])
    for name in SOURCES.values():
      path = caeq.FCNN / block / name
      caeq.bind(block_inputs, path, regional["upstream_sha256"].get(caeq.rel(path)))
    divisors = caeq.FCNN / block / "training_divisors.npz"
    caeq.bind(block_inputs, divisors, regional["upstream_sha256"][caeq.rel(divisors)])
    stage = root / "construction" / block
    stage.mkdir(parents=True)
    released_w10 = {key: fullband["upstream_sha256"][caeq.rel(caeq.WIDTH / block / "W10" / FILES[key])]
                    for key in ("spectrum", "phantom")}
    digests = {arm: masked(caeq.FCNN / block / name, stage / f"{arm}.npy", mask) for arm, name in SOURCES.items()}
    caeq.require(digests["Paste_ROI"] == digests["CycleGAN_ROI"],
                 f"{block}: masked Paste and CycleGAN banks differ; fit both arms instead")
    simulation = masked(full / FILES["spectrum"], stage / "Simulation_ROI.npy", mask)
    phantom = masked(full / FILES["phantom"], stage / "benchmark_input.npy", mask)
    target = masked(full / FILES["target"], stage / "full_target.npy", mask)
    caeq.require(simulation == released_w10["spectrum"], f"{block}: masked Simulation differs from released W10")
    caeq.require(phantom == released_w10["phantom"], f"{block}: masked phantom differs from released W10")
    with np.load(divisors) as data:
      shared, factor = data["shared"], data["factor"]
    sim = np.load(full / FILES["spectrum"], mmap_mode="r")
    peak_gap = 0.0
    for start in range(0, 10000, 500):
      rows = slice(start, start + 500)
      off = sim[rows, 0]
      peak = np.hypot(off[:, 0][:, mask], off[:, 1][:, mask]).max(axis=1).astype(np.float64)
      peak_gap = max(peak_gap, float(np.abs(peak * factor[rows] - 1).max()))
    caeq.require(peak_gap < 1e-6, f"{block}: Simulation is not at the empirical divisor ({peak_gap})")
    checks[block] = {"masked_Paste_equals_masked_CycleGAN": True, "masked_bank_sha256": digests["Paste_ROI"],
                     "masked_Simulation_equals_released_W10_input": True,
                     "masked_phantom_equals_released_W10_phantom": True,
                     "Simulation_ROI_peak_times_factor_max_deviation_from_1": peak_gap,
                     "masked_target_sha256": target, "shared_divisor_rows": len(shared)}
    (stage / "CycleGAN_ROI.npy").unlink()
    (stage / "Simulation_ROI.npy").unlink()
    print(f"{block}: masked Paste == masked CycleGAN; masked Simulation and phantom equal released W10", flush=True)
    out = root / block / "Paste_ROI"
    (out / "banks").mkdir(parents=True)
    for key, name in (("spectrum", "Paste_ROI.npy"), ("target", "full_target.npy"),
                      ("phantom", "benchmark_input.npy")):
      os.replace(stage / name, out / FILES[key])
    stage.rmdir()
    for key in ("labels", "membership", "native"):
      caeq.place(full / FILES[key], out / FILES[key])
    bank_hashes = {p.name: sha(p) for p in sorted((out / "banks").iterdir())}
    acceptance = out / "suite_export_acceptance.json"
    write(acceptance, {"status": "CAEQ_ROI_AUGMENTATION_BANKS_ACCEPTED", "block": block, "arm": "Paste_ROI",
                       "rows": 10000, "benchmark_rows": 144, "retained_bins": int(mask.sum()),
                       "artifact_sha256": bank_hashes, "checks": checks[block]})
    for q in REPEATS:
      write(out / f"Q{q}_initial_weights.json", {
          "sha256": expected[f"Q{q}"], "seed": record["quantifier_initialisation_seeds"][q - 1],
          "shuffle_seed": record["quantifier_shuffle_seeds"][q - 1]})
    bound = dict(block_inputs)
    for path in [*(out / name for name in FILES.values()), acceptance, root / "launch.json",
                 *(out / f"Q{q}_initial_weights.json" for q in REPEATS)]:
      bound[caeq.rel(path)] = sha(path)
    write(out / "launch.json", {
        "status": "CAEQ_ROI_AUGMENTATION_ARM_FROZEN", "block": record, "arm": "Paste_ROI",
        "expected_initial_weight_sha256": expected, "retained_bins": int(mask.sum()),
        "CAEQ": {"architecture": mi.CAEQ_ARCH, "epochs": 200, "batch_size": 16, "overrides": mi.CAEQ_OVERRIDES},
        "source_sha256": sources, "input_sha256": bound,
    })
    matched.binding(out)
    check_arm(out, mask)
  (root / "construction").rmdir()
  write(root / "bank_audit.json", {"status": "FROZEN_BANKS_VERIFIED", "checks": checks})
  write(root / "queue_status.json", {"status": "FROZEN", "completed": 0, "planned": n_fits})
  print(f"Frozen {n_fits} CAEQ fits in {root}", flush=True)


def check_arm(out, mask):
  values = np.load(out / FILES["spectrum"], mmap_mode="r")
  target = np.load(out / FILES["target"], mmap_mode="r")
  phantom = np.load(out / FILES["phantom"], mmap_mode="r")
  caeq.require(values.shape == target.shape == (10000, 2, 2, 2048) and phantom.shape == (144, 2, 2, 2048),
               "bank shapes")
  for array in (values, target, phantom):
    for start in range(0, len(array), 1000):
      chunk = array[start:start + 1000]
      caeq.require(np.isfinite(chunk).all() and not np.any(chunk[..., ~mask]), f"{out}: values outside windows")
  with np.load(out / FILES["membership"]) as membership:
    mi._partition(membership["train"], membership["validation"], 10000)


def queue(root):
  caeq.queue(root, analyse)


def analyse(root, substitute=None):
  launch = matched.read(root / "launch.json")
  caeq.verify(launch["source_sha256"] | launch["upstream_sha256"])
  caeq.require(tuple(launch["blocks"]) == BLOCKS, "the bootstrap needs all three blocks")
  hashes = {}
  fits, _ = caeq.caeq_fits()
  ids, series, truth = caeq.acquisitions(BLOCKS)
  by_arm = caeq.control_errors(BLOCKS, ids, truth, fits, hashes)
  data = caeq.frozen_draws(hashes)
  caeq.replay_released(by_arm, series, data, {"CAEQ_Paste_minus_Simulation": ("Paste", "Simulation")})
  records = {}
  if substitute:
    by_arm["Paste_ROI"] = by_arm[substitute]
  else:
    matrices = []
    for block in BLOCKS:
      rows = []
      for q in REPEATS:
        result = audit.audit_cell(width, root, block, "Paste_ROI", q)
        rows.append(caeq.errors(caeq.cell_dir(root / block / "Paste_ROI", q), result["official_JSON_sha256"],
                                ids, truth))
        records[f"{block}/Paste_ROI/Q{q}"] = result
      matrices.append(np.stack(rows))
    by_arm["Paste_ROI"] = np.stack(matrices)
  labels = data["experiments"]
  tensors = {}
  for left, right in CONTRASTS:
    if right == "Simulation_ROI":
      # (Paste_ROI - Simulation) - (Simulation_ROI - Simulation), both on the frozen experiment draws.
      tensors[f"{left}_minus_{right}"] = (caeq.experiment_means(by_arm[left] - by_arm["Simulation"], series, labels)
                                          - data[W10_TENSOR])
    else:
      tensors[f"{left}_minus_{right}"] = caeq.experiment_means(by_arm[left] - by_arm[right], series, labels)
  out = root / ("validation" if substitute else "analysis")
  caeq.bootstrap(tensors, series, data, out, hashes,
                 "VALIDATION_ONLY_NO_NEW_FITS" if substitute else "CAEQ_ROI_AUGMENTATION_AUDIT_PASS",
                 {"fits": records, "identical_arms": launch["identical_arms"], "substitute": substitute,
                  "Simulation_ROI_source": f"{caeq.rel(caeq.EXPERIMENTS)}/experiment_block_errors.npz:{W10_TENSOR}",
                  "launch_sha256": sha(root / "launch.json")})
  if not substitute:
    write(root / "queue_status.json", {"status": "COMPLETE", "completed": launch["new_fits"],
                                       "planned": launch["new_fits"], "summary_sha256": sha(out / "summary.json")})


def validate(root):
  """Substitute Simulation for Paste_ROI: Paste_ROI - Simulation_ROI must equal FULL - W10 of the release."""
  analyse(root, substitute="Simulation")
  with np.load(root / "validation/experiment_block_errors.npz") as checked:
    np.testing.assert_allclose(checked["Paste_ROI_minus_Simulation_ROI"], -caeq.frozen_draws({})[W10_TENSOR],
                               atol=1e-14, rtol=0)
  print("validation: composed Simulation_ROI contrast reproduces the released W10 - FULL tensor", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("freeze", "queue", "analyse", "validate"))
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--blocks", nargs="+", choices=BLOCKS, default=list(BLOCKS))
  args = parser.parse_args()
  root = args.root.resolve()
  if args.stage == "freeze":
    freeze(root, tuple(args.blocks))
  else:
    {"queue": queue, "analyse": analyse, "validate": validate}[args.stage](root)
