# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reanalyse frozen matched predictions with 10 phantom experiment units."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import bootstrap_fcnn_followup as fcnn
from models.cyclegan.GAN_check.analysis import run_caeq_matched_scaling as caeq
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


ROOT = fcnn.followup.ROOT
FCNN = fcnn.followup.DEFAULT_ROOT / "analysis/final"
CAEQ = caeq.DEFAULT_ROOT / "analysis"
HIST = ROOT / "outputs/analysis/matched_fullband_followup_20261015/v1"
DEFAULT_OUT = ROOT / "outputs/analysis/midl_phantom_experiment_bootstrap_20261127/v1"
SEED = 20261127
N_DRAWS = 10000
GROUPS = {
    "E1": ("E1",), "E2": ("E2",), "E3": ("E3",),
    "E4": ("E4a", "E4b", "E4c", "E4d"), "E6": ("E6",), "E7": ("E7",),
    "E8": ("E8",), "E9": ("E9a", "E9b"), "E11": ("E11",), "E14": ("E14",),
}
MAIN = (
    "FCNN_Paste_e_minus_SIM_e", "FCNN_GAN_e_minus_SIM_e", "FCNN_GAN_e_minus_Paste_e",
    "CAEQ_Paste_minus_Simulation", "CAEQ_CycleGAN_minus_Simulation", "CAEQ_CycleGAN_minus_Paste",
)


def read(path):
  return json.loads(path.read_text())


def require(condition, message):
  if not condition:
    raise ValueError(message)


def bind(path, expected, hashes):
  digest = sha(path)
  require(digest == expected, f"Frozen artifact changed: {path}")
  hashes[str(path)] = digest


def archive(folder, hashes, caeq_archive=False):
  receipt_path = folder / "receipt.json"
  receipt = read(receipt_path)
  require(receipt["status"] == "COMPLETE", f"Source is incomplete: {folder}")
  hashes[str(receipt_path)] = sha(receipt_path)
  names = ("summary.json", "paired_contrasts.csv", "series_block_errors.npz")
  if caeq_archive:
    digests = receipt["output_sha256"]
  else:
    digests = dict(zip(names, (receipt["summary_sha256"], receipt["csv_sha256"],
                               receipt["draws_and_tensors_sha256"]), strict=True))
  for name in names:
    bind(folder / name, digests[name], hashes)
  summary = read(folder / names[0])
  with np.load(folder / names[2]) as source:
    series = source["series"]
    block_draws, series_draws = source["block_indices"], source["series_indices"]
    require(tuple(source["endpoints"]) == fcnn.METRICS, "Endpoint order changed")
    tensors = {name: source[name] for name in summary["contrasts"]}
  for name, estimate in summary["contrasts"].items():
    point = estimate["equal_series" if caeq_archive else "series_weighted"]
    bounds = estimate["CI95" if caeq_archive else "series_CI95"]
    tensor = tensors[name]
    require(tensor.shape == (3, 14, 6) and np.isfinite(tensor).all(), f"Bad tensor: {name}")
    draws = tensor[block_draws[:, :, None], series_draws[:, None, :]].mean(axis=(1, 2))
    np.testing.assert_allclose(tensor.mean(axis=(0, 1)), list(point.values()), rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.quantile(draws, (0.025, 0.975), axis=0).T,
                               list(bounds.values()), rtol=0, atol=1e-14)
  return series, block_draws, series_draws, tensors


def historical(series, membership, block_draws, series_draws, hashes):
  """Recover both own-peak CAEQ window contrasts from archived acquired errors."""
  plan = fcnn.S7 / "plan.json"
  receipt = read(fcnn.S7 / "receipt.json")
  bind(plan, receipt["output_sha256"]["plan.json"], hashes)
  path = HIST / "benchmark_error_arrays.npz"
  bind(path, read(plan)["source_sha256"][str(path.relative_to(ROOT))], hashes)
  draws_path = fcnn.S7 / "bootstrap_draws.npz"
  bind(draws_path, receipt["output_sha256"][draws_path.name], hashes)
  with np.load(path) as source, np.load(draws_path) as previous:
    errors = source["per_model_absolute_error"]
    require(errors.shape == (3, 2, 5, 144, 5), "Historical corpus changed")
    np.testing.assert_array_equal(series, previous["series"])
    np.testing.assert_array_equal(block_draws, previous["block_indices"])
    np.testing.assert_array_equal(series_draws, previous["series_indices"])
    arms = list(previous["arms"])
    output = {}
    for group, left, right in (("Simulation", "B", "A"), ("Paste", "E", "C")):
      difference = (errors[:, :, arms.index(left)] - errors[:, :, arms.index(right)]).mean(axis=1)
      difference = np.concatenate((difference.mean(axis=2, keepdims=True), difference), axis=2)
      tensor = np.stack([difference[:, membership == s].mean(axis=1) for s in series], axis=1)
      old = tensor[block_draws[:, :, None], series_draws[:, None, :]].mean(axis=(1, 2))
      # B-A was archived directly. E-C is recovered from the archived C-E draws.
      expected = previous["contrast_B_A"] if group == "Simulation" else -previous["contrast_C_E"]
      np.testing.assert_allclose(old, expected, atol=1e-14, rtol=0)
      output[f"CAEQ_{group}_own_peak_ROI_minus_FULL_two_seeds"] = tensor
  return output


HISTORICAL = ("CAEQ_Simulation_own_peak_ROI_minus_FULL_two_seeds", "CAEQ_Paste_own_peak_ROI_minus_FULL_two_seeds")


def calculate(out, without_historical=False):
  out = out.resolve()
  require(out.is_relative_to((ROOT / "outputs").resolve()) and not out.exists(),
          "Choose a new output directory under outputs/")
  hashes = {}
  series, block_draws, series_draws, tensors = archive(FCNN, hashes)
  caeq_series, caeq_blocks, caeq_draws, caeq_tensors = archive(CAEQ, hashes, caeq_archive=True)
  np.testing.assert_array_equal(series, caeq_series)
  np.testing.assert_array_equal(block_draws, caeq_blocks)
  np.testing.assert_array_equal(series_draws, caeq_draws)
  tensors.update({f"CAEQ_{name}": value for name, value in caeq_tensors.items()})
  # Both contrasts use the same three blocks, acquisitions and five seeds.
  tensors["FCNN_GAN_e_minus_SIM_e"] = (
      tensors["FCNN_Paste_e_minus_SIM_e"] + tensors["FCNN_GAN_e_minus_Paste_e"]
  )
  launch_path = FCNN.parents[1] / "launch.json"
  launch = read(launch_path)
  require(sha(launch_path) == read(FCNN / "summary.json")["launch_sha256"], "FCNN launch changed")
  ids, membership, _ = fcnn.acquisition_inputs(launch)
  for block in fcnn.fcnn.BLOCKS:
    cell = launch["cells"][f"{block}/Paste_e"]
    bind(Path(cell["paths"]["native"]), cell["sha256"]["native"], hashes)
  if without_historical:
    omitted = {"tensors": list(HISTORICAL),
               "reason": "the 636-donor own-peak archive (matched_fullband_followup, S7) is not part of this run"}
  else:
    omitted = None
    tensors.update(historical(series, membership, block_draws, series_draws, hashes))

  require(set(series) == {s for group in GROUPS.values() for s in group}, "Series map changed")
  counts = Counter(membership.tolist())
  index = {name: i for i, name in enumerate(series)}
  weights = np.zeros((len(GROUPS), len(series)))
  experiment_of = {}
  for i, (group, members) in enumerate(GROUPS.items()):
    total = sum(counts[s] for s in members)
    for s in members:
      weights[i, index[s]] = counts[s] / total
      experiment_of[s] = group
  np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-15)

  # Aggregate all acquisitions within an experiment, then give experiments equal weight.
  require(block_draws.shape == (N_DRAWS, 3), "Historical block draw count changed")
  rng = np.random.default_rng(SEED)
  experiment_draws = rng.integers(0, len(GROUPS), size=(N_DRAWS, len(GROUPS)))
  block_weights = (block_draws[..., None] == np.arange(3)).mean(axis=1)
  experiment_weights = (experiment_draws[..., None] == np.arange(len(GROUPS))).mean(axis=1)
  group_tensors, rows = {}, []
  for name, by_series in tensors.items():
    by_experiment = np.einsum("bsm,es->bem", by_series, weights)
    group_tensors[name] = by_experiment
    draws = by_experiment[block_draws[:, :, None], experiment_draws[:, None, :]].mean(axis=(1, 2))
    independent = np.einsum("db,de,bem->dm", block_weights, experiment_weights, by_experiment)
    np.testing.assert_allclose(draws, independent, atol=1e-14, rtol=0)
    bounds = np.quantile(draws, (0.025, 0.975), axis=0)
    previous_draws = by_series[block_draws[:, :, None], series_draws[:, None, :]].mean(axis=(1, 2))
    previous_bounds = np.quantile(previous_draws, (0.025, 0.975), axis=0)
    leave_experiment = np.stack([np.delete(by_experiment, i, axis=1).mean(axis=(0, 1))
                                 for i in range(len(GROUPS))])
    leave_series = np.stack([np.delete(by_series, i, axis=1).mean(axis=(0, 1))
                             for i in range(len(series))])
    series_mean = by_series.mean(axis=0)
    experiment_mean = by_experiment.mean(axis=0)
    for k, endpoint in enumerate(fcnn.METRICS):
      rows.append({
          "contrast": name, "endpoint": endpoint,
          "acquisition_weighted": float(np.average(series_mean[:, k], weights=[counts[s] for s in series])),
          "equal_experiment": float(experiment_mean[:, k].mean()),
          "CI95_lower": float(bounds[0, k]), "CI95_upper": float(bounds[1, k]),
          "improved_experiments": int((experiment_mean[:, k] < 0).sum()),
          "leave_one_experiment_min": float(leave_experiment[:, k].min()),
          "leave_one_experiment_max": float(leave_experiment[:, k].max()),
          "equal_series": float(series_mean[:, k].mean()),
          "series_CI95_lower": float(previous_bounds[0, k]),
          "series_CI95_upper": float(previous_bounds[1, k]),
          "improved_series": int((series_mean[:, k] < 0).sum()),
          "leave_one_series_min": float(leave_series[:, k].min()),
          "leave_one_series_max": float(leave_series[:, k].max()),
      })
  np.testing.assert_allclose(group_tensors[MAIN[1]], group_tensors[MAIN[0]] + group_tensors[MAIN[2]],
                             atol=1e-14, rtol=0)
  np.testing.assert_allclose(group_tensors[MAIN[4]], group_tensors[MAIN[3]] + group_tensors[MAIN[5]],
                             atol=1e-14, rtol=0)

  out.mkdir(parents=True)
  csv_path = out / "paired_contrasts.csv"
  with csv_path.open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  map_path = out / "acquisition_experiments.csv"
  with map_path.open("x", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("acquisition_id", "series", "experiment"))
    writer.writerows((i, s, experiment_of[s]) for i, s in zip(ids, membership, strict=True))
  npz_path = out / "experiment_block_errors.npz"
  np.savez_compressed(npz_path, blocks=block_draws, draws=experiment_draws,
                      experiments=np.array(list(GROUPS)), endpoints=np.array(fcnn.METRICS), **group_tensors)
  write(out / "receipt.json", {
      "status": "COMPLETE", "new_training": 0, "new_predictions": 0,
      "acquisitions": len(ids), "experiments": GROUPS,
      "acquisitions_per_experiment": {g: sum(counts[s] for s in members) for g, members in GROUPS.items()},
      "resamples": N_DRAWS, "seed_experiment_draws": SEED, "distinct_block_count_patterns": len(np.unique(block_weights, axis=0)),
      "method": "Seeds averaged within each block. Acquisitions equally weighted within experiments; experiments and blocks equally weighted. Paired resampling reuses frozen S7 block draws and samples ten experiment units independently with replacement. Pointwise percentile intervals are unadjusted.",
      "verification": "Original 14-series points and intervals replayed; merged draws checked by independent count weighting.",
      "input_sha256": hashes, "analysis_source_sha256": sha(Path(__file__)),
      **({"omitted": omitted} if omitted else {}),
      "output_sha256": {p.name: sha(p) for p in (csv_path, map_path, npz_path)},
  })
  for row in rows:
    if row["contrast"] in MAIN and row["endpoint"] in ("5met", "GABA"):
      print(f"{row['contrast']} {row['endpoint']}: {row['equal_experiment']:+.6f} "
            f"[{row['CI95_lower']:+.6f}, {row['CI95_upper']:+.6f}]")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
  parser.add_argument("--without-historical", action="store_true",
                      help="omit the two CAEQ own-peak contrasts of the 636-donor archive; the receipt lists them")
  args = parser.parse_args()
  calculate(args.output, args.without_historical)
