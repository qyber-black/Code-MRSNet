# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare saved common-divisor FCNN fits using the frozen phantom bootstrap."""

import argparse
import csv
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_fcnn_matched_regional_controls as regional


def compare(output: Path) -> None:
  full, fcnn, stats = regional.full, regional.fcnn, regional.statistics
  output = output.resolve()
  full.require(output.is_relative_to((regional.ROOT / "outputs").resolve()) and not output.exists(),
               "Choose a new directory under outputs/")

  run_arms = ((regional.PREVIOUS, "GAN_e"), (regional.DEFAULT_ROOT, "Synthetic_outer"))
  launches = [full.read(root / "launch.json") for root, _ in run_arms]
  for key in ("fit_settings", "primary_endpoint", "acquisitions", "datatypes"):
    full.require(launches[0][key] == launches[1][key], f"Mismatched launch setting: {key}")
  ids, series, truth = stats.fcnn.acquisition_inputs(launches[0])
  full.require(len(ids) == len(set(ids)) == 144, "Unexpected phantom acquisition count")

  fcnn_archive = stats.FCNN / "summary.json"
  fcnn_receipt = full.read(stats.FCNN / "receipt.json")
  regional_archive = regional.DEFAULT_ROOT / "analysis/summary.json"
  regional_receipt = full.read(regional.DEFAULT_ROOT / "queue_status.json")
  draw_path = stats.DEFAULT_OUT / "experiment_block_errors.npz"
  draw_receipt = full.read(stats.DEFAULT_OUT / "receipt.json")
  regional_tensor_path = regional_archive.with_name("experiment_block_errors.npz")
  hashes = {}
  regional.followup.remember(hashes, fcnn_archive, fcnn_receipt["summary_sha256"])
  regional.followup.remember(hashes, regional_archive, regional_receipt["summary_sha256"])
  regional.followup.remember(hashes, draw_path, draw_receipt["output_sha256"][draw_path.name])
  regional.followup.remember(hashes, regional_tensor_path, full.read(regional_archive)["experiment_tensors_sha256"])
  for (root, _), archive in zip(run_arms, (fcnn_archive, regional_archive)):
    regional.followup.remember(hashes, root / "launch.json", full.read(archive)["launch_sha256"])

  mask = regional.mi.protected_mask(2048)
  fits = []
  block_differences = []
  for block in fcnn.BLOCKS:
    cells = [launch["cells"][f"{block}/{arm}"] for launch, (_, arm) in zip(launches, run_arms)]
    full.require(cells[0]["seeds"] == cells[1]["seeds"], f"Different seeds: {block}")
    for key in ("labels", "membership", "native", "phantom"):
      full.require(cells[0]["sha256"][key] == cells[1]["sha256"][key], f"Different {key}: {block}")
      for cell in cells:
        regional.followup.remember(hashes, Path(cell["paths"][key]), cell["sha256"][key])
    scales = regional.PREVIOUS / block / "training_divisors.npz"
    # The older receipt stores the resolved path through the outputs symlink.
    scale_hash = launches[0]["upstream_sha256"][str(scales.resolve())]
    full.require(scale_hash == launches[1]["upstream_sha256"][str(scales)], f"Different training divisors: {block}")
    regional.followup.remember(hashes, scales, scale_hash)
    for cell in cells:
      regional.followup.remember(hashes, Path(cell["paths"]["spectrum"]), cell["sha256"]["spectrum"])
    gan, gaussian = [np.load(cell["paths"]["spectrum"], mmap_mode="r") for cell in cells]
    full.require(gan.shape == gaussian.shape == (10000, 2, 2, 2048), f"Different bank shapes: {block}")
    for start in range(0, len(gan), 128):
      rows = slice(start, start + 128)
      np.testing.assert_array_equal(gan[rows, 1], gaussian[rows, 1])
      np.testing.assert_array_equal(gan[rows, 0][..., mask], gaussian[rows, 0][..., mask])

    block_errors = []
    for repeat in fcnn.REPEATS:
      receipts = [full.receipt_metrics(root, block, arm, repeat, cell)
                  for (root, arm), cell in zip(run_arms, cells)]
      for key in ("seed", "shuffle_seed", "initial_sha256", "benchmark_input_sha256"):
        full.require(receipts[0][key] == receipts[1][key], f"Different {key}: {block}/Q{repeat}")
      errors = []
      for (root, arm), receipt in zip(run_arms, receipts):
        folder = fcnn.cell_dir(root, block, arm, repeat) / receipt["attempt"]
        regional.followup.remember(hashes, folder / regional.OFFICIAL, receipt["official_JSON_sha256"])
        regional.followup.remember(hashes, folder / regional.PREDICTIONS)
        errors.append(regional.checked_error(folder, receipt, ids, truth))
      fits.append({"block": block, "repeat": repeat, "seed": receipts[0]["seed"],
                   "shuffle_seed": receipts[0]["shuffle_seed"], "phantom_sha256": receipts[0]["benchmark_input_sha256"]})
      block_errors.append(errors[0] - errors[1])
    block_differences.append(block_errors)

  difference = np.asarray(block_differences)
  endpoint_names = list(stats.fcnn.METRICS)
  full.require(difference.shape == (3, 5, 144, len(endpoint_names)), "Unexpected paired error shape")
  group_for = {name: group for group, names in stats.GROUPS.items() for name in names}
  acquisition_groups = np.array([group_for[name] for name in series])
  with np.load(draw_path) as frozen, np.load(regional_tensor_path) as controls:
    labels, block_draws, experiment_draws = (frozen[key] for key in ("experiments", "blocks", "draws"))
    np.testing.assert_array_equal(labels, controls["experiments"])
    np.testing.assert_array_equal(endpoint_names, controls["endpoints"])
    means = np.stack([difference[:, :, acquisition_groups == group].mean(axis=(1, 2)) for group in labels], axis=1)
    expected = frozen["FCNN_GAN_e_minus_Paste_e"] + controls["Paste_minus_Synthetic_outer"]
    np.testing.assert_allclose(means, expected, atol=1e-14, rtol=0)
  full.require(block_draws.shape == (10000, 3) and experiment_draws.shape == (10000, 10), "Unexpected bootstrap shape")
  draws = means[block_draws[:, :, None], experiment_draws[:, None, :]].mean(axis=(1, 2))
  lower, upper = np.quantile(draws, (0.025, 0.975), axis=0)
  by_experiment = means.mean(axis=0)
  loo = np.stack([np.delete(by_experiment, i, axis=0).mean(axis=0) for i in range(len(labels))])

  output.mkdir(parents=True)
  results = output / "paired_contrast.csv"
  with results.open("x", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("contrast", "endpoint", "acquisition_weighted", "equal_experiment", "CI95_lower",
                     "CI95_upper", "experiments_with_negative_difference", "leave_one_min", "leave_one_max"))
    for i, endpoint in enumerate(endpoint_names):
      writer.writerow(("CycleGAN_minus_Synthetic_outer", endpoint, difference[..., i].mean(),
                       by_experiment[:, i].mean(), lower[i], upper[i],
                       int((by_experiment[:, i] < 0).sum()), loo[:, i].min(), loo[:, i].max()))
  tensors = output / "experiment_block_errors.npz"
  np.savez_compressed(tensors, experiments=labels, endpoints=endpoint_names, difference=means)
  full.write(output / "receipt.json", {"status": "COMPLETE_AUDIT_PASS", "paired_fits": fits,
             "source_sha256": hashes | {str(Path(__file__).resolve()): full.sha(Path(__file__))},
             "output_sha256": {path.name: full.sha(path) for path in (results, tensors)}})
  print(results.read_text(), end="")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", required=True, type=Path)
  compare(parser.parse_args().output)
