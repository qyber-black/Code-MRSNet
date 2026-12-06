# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Apply the frozen S7 paired series/block draws to the MIDL contrasts."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_fcnn_followup as followup
from models.cyclegan.GAN_check.analysis import run_phantom_factor_one_replay as factor_one


full = followup.full
fcnn = followup.fcnn
OFFICIAL = "benchmark_all_max_concentration_errors.json"
QUANTIFIED = "benchmark_all_max_quantify.csv"
METRICS = ("5met", *fcnn.mi.METABOLITES)
S7 = followup.ROOT / "outputs/analysis/matched_fullband_t5_bootstrap_20261016/v2"
EXISTING = {
    "CAEQ_ROI_minus_FULL": ("CAEQ_ROI_original", "CAEQ_FULL_original", 5),
    "FCNN_ROI_minus_FULL": ("FCNN_ROI_original", "SIM_e", 5),
    "CAEQ_empirical_minus_ROI_peak_same_phantoms": ("CAEQ_ROI_factor_one", "CAEQ_R0", 10),
    "FCNN_empirical_minus_peak_same_phantoms": ("FCNN_FULL_factor_one", "FCNN_NATIVE_factor_one", 5),
    "FCNN_Paste_peak_minus_SIM_peak": ("Paste_peak", "SIM_peak", 5),
    "FCNN_GAN_peak_minus_Paste_peak": ("GAN_peak", "Paste_peak", 5),
}
NEW = {
    "FCNN_Paste_e_minus_SIM_e": ("Paste_e", "SIM_e", 5),
    "FCNN_GAN_e_minus_Paste_e": ("GAN_e", "Paste_e", 5),
    "FCNN_Paste_e_minus_Paste_peak": ("Paste_e", "Paste_peak", 5),
    "FCNN_GAN_e_minus_GAN_peak": ("GAN_e", "GAN_peak", 5),
}
COMPANIONS = {
    "FCNN_Paste_ROI_minus_Paste_FULL": ("FCNN_Paste_ROI", "Paste_peak", 5),
    "FCNN_D_minus_F": ("D", "F", 5),
    "FCNN_D_minus_O": ("D", "GAN_peak", 5),
    "FCNN_F_minus_O": ("F", "GAN_peak", 5),
    "FCNN_SIM_training_scale_at_empirical_inference": ("SIM_e", "SIM_peak_replay", 5),
    "FCNN_Paste_training_scale_at_empirical_inference": ("Paste_e", "Paste_peak_replay", 5),
    "FCNN_GAN_training_scale_at_empirical_inference": ("GAN_e", "GAN_peak_replay", 5),
    "FCNN_SIM_inference_scale_with_peak_training": ("SIM_peak_replay", "SIM_peak", 5),
    "FCNN_Paste_inference_scale_with_peak_training": ("Paste_peak_replay", "Paste_peak", 5),
    "FCNN_GAN_inference_scale_with_peak_training": ("GAN_peak_replay", "GAN_peak", 5),
}


def score_source(path, digest, seed, shuffle):
  return path, digest, (seed, shuffle)


def frozen_sources(root):
  prior, _, origins = followup.historical_cells()
  origins["FCNN_Paste_ROI"] = (full.PREVIOUS, "FO", prior)
  replay_dir = factor_one.RUNS / "phantom_factor_one_replay_20261119_v2"
  replay_file = replay_dir / "summary.json"
  replay_audit = full.read(replay_dir / "independent_audit.json")
  assert replay_audit["status"] == "PASS"
  fcnn.verify_hashes({str(replay_file): replay_audit["summary_sha256"]})
  replay = full.read(replay_file)
  launch = full.read(root / "launch.json")
  sources = {}
  for group in (
      "CAEQ_ROI_original", "CAEQ_FULL_original", "FCNN_ROI_original",
      "CAEQ_ROI_factor_one", "FCNN_FULL_factor_one", "FCNN_NATIVE_factor_one",
  ):
    source_group, protocol = group.rsplit("_", 1) if group.endswith("_original") else (group.removesuffix("_factor_one"), "factor_one")
    for key, cell in replay["cells"].items():
      source, block, repeat = key.split("/")
      if source != source_group:
        continue
      if protocol == "original":
        (path, digest), = [(Path(p), h) for p, h in cell["sources"].items() if p.endswith(OFFICIAL)]
      else:
        path = replay_dir / key / OFFICIAL
        digest = cell["result_sha256"]
      sources[group, block, int(repeat[1:])] = score_source(path, digest, cell["seed"], cell["shuffle"])
  for block in fcnn.BLOCKS:
    for repeat in range(1, 11):
      if repeat <= 2:
        r0 = factor_one.ORIGINAL / block
        folder = r0 / "CAEQ" / f"Q{repeat}" / "B"
        receipt = full.read(r0 / "benchmark_completion.json")["results"][f"Q{repeat}/B"]
      else:
        folder = factor_one.SEEDS / block / "R0" / "CAEQ" / f"Q{repeat}" / "A"
        receipt = full.read(folder / "evaluation_completion.json")
      fit = full.read(folder / "completion.json")
      sources["CAEQ_R0", block, repeat] = score_source(
          folder / OFFICIAL, receipt["official_JSON_sha256"], fit["seed"], fit["shuffle_seed"]
      )
    for group, (directory, arm, config) in origins.items():
      for repeat in fcnn.REPEATS:
        if group == "FCNN_Paste_ROI":
          folder = fcnn.cell_dir(directory, block, arm, repeat)
          cell = config["cells"][f"{block}/{arm}"]
          receipt = full.receipt_metrics(directory, block, arm, repeat, cell)
          path = folder / receipt["attempt"]
        else:
          old = launch["old_cells"][f"{block}/{group}/Q{repeat}"]
          receipt = old["receipt"]
          path = Path(old["directory"])
        sources[group, block, repeat] = score_source(
            path / OFFICIAL, receipt["official_JSON_sha256"], receipt["seed"], receipt["shuffle_seed"]
        )
  return sources, launch


def attach_new(sources, launch, root):
  queue = full.read(root / "queue_status.json")
  replay = full.read(root / "replay_status.json")
  assert queue["completed"] == queue["expected"] == followup.EXPECTED
  assert replay["status"] == "COMPLETE" and replay["completed"] == followup.EXPECTED_REPLAYS
  source_hashes = launch["source_sha256"] | launch["upstream_sha256"]
  runner = Path(followup.__file__).resolve()
  legacy_runner = str(runner.with_name("run_midl_fcnn_followup.py"))
  if legacy_runner in source_hashes:
    # The archived launch binds the runner before its rename.
    fcnn.verify_hashes({str(runner): source_hashes.pop(legacy_runner)})
  fcnn.verify_hashes(source_hashes)
  for block in fcnn.BLOCKS:
    for group in followup.ARMS:
      cell = launch["cells"][f"{block}/{group}"]
      fcnn.verify_hashes({path: cell["sha256"][key] for key, path in cell["paths"].items()})
      for repeat in fcnn.REPEATS:
        folder = fcnn.cell_dir(root, block, group, repeat)
        receipt = full.receipt_metrics(root, block, group, repeat, cell)
        sources[group, block, repeat] = score_source(
            folder / receipt["attempt"] / OFFICIAL, receipt["official_JSON_sha256"],
            receipt["seed"], receipt["shuffle_seed"],
        )
    for arm in followup.PEAK_ARMS:
      for repeat in fcnn.REPEATS:
        old = launch["old_cells"][f"{block}/{arm}/Q{repeat}"]["receipt"]
        path = root / "replay" / block / arm / f"Q{repeat}"
        receipt = full.read(path / "completion.json")
        assert receipt["status"] == "REPLAY_VERIFIED"
        assert receipt["model_sha256"] == old["model_sha256"]
        assert receipt["phantom_sha256"] == launch["cells"][f"{block}/Paste_e"]["sha256"]["phantom"]
        sources[f"{arm}_replay", block, repeat] = score_source(
            path / OFFICIAL, receipt["score_sha256"], old["seed"], old["shuffle_seed"],
        )


def acquisition_inputs(launch):
  ordered = []
  for block in fcnn.BLOCKS:
    with np.load(launch["cells"][f"{block}/Paste_e"]["paths"]["native"]) as data:
      ordered.append(tuple(data[key] for key in ("ids", "series", "reference")))
  for pair in ordered[1:]:
    for left, right in zip(ordered[0], pair, strict=True):
      np.testing.assert_array_equal(left, right)
  ids, membership, reference = ordered[0]
  assert len(set(ids)) == 144 and len(set(membership)) == 14
  return ids, membership, reference / reference.max(axis=1, keepdims=True)


def analyse(root, stage, index_draws=None):
  sources, launch = frozen_sources(root)
  primary = EXISTING | (NEW if stage == "final" else {})
  contrasts = primary | {"FCNN_Paste_ROI_minus_Paste_FULL": COMPANIONS["FCNN_Paste_ROI_minus_Paste_FULL"]}
  if stage == "final":
    attach_new(sources, launch, root)
    contrasts |= COMPANIONS
  ids, membership, reference = acquisition_inputs(launch)
  if index_draws is None:
    declared_draws = S7 / "bootstrap_draws.npz"
    s7_digest = full.read(S7 / "receipt.json")["output_sha256"][declared_draws.name]
    draws_source = {"S7": str(S7)}
  else:
    # Only the data-independent index draws of S7, from a verified copy; no S7 contrast is used.
    declared_draws = Path(index_draws)
    s7_digest = full.read(declared_draws.parent / "receipt.json")["output_sha256"][declared_draws.name]
    draws_source = {"index_draws_copy": str(declared_draws),
                    "S7_contrasts_used": False}
  fcnn.verify_hashes({str(declared_draws): s7_digest})
  with np.load(declared_draws) as archive:
    series = archive["series"]
    block_draws, series_draws = archive["block_indices"], archive["series_indices"]
  assert block_draws.shape == (10000, 3) and series_draws.shape == (10000, 14)
  assert set(series) == set(membership) and set(block_draws.flat) == set(range(3))
  assert set(series_draws.flat) == set(range(14))
  source_digests = {}

  @lru_cache
  def errors(group, block, repeat):
    path, digest, _ = sources[group, block, repeat]
    fcnn.verify_hashes({str(path): digest})
    source_digests[str(path)] = digest
    csv_path = path.with_name(QUANTIFIED)
    with csv_path.open() as stream:
      rows = csv.reader(stream)
      next(rows)
      assert next(rows)[1:] == list(fcnn.mi.METABOLITES)
      csv_ids = [row[0].removeprefix("Spectrum: ") for row in rows
                 if row and row[0].startswith("Spectrum: ")]
    np.testing.assert_array_equal(csv_ids, ids)
    source_digests[str(csv_path)] = full.sha(csv_path)
    official = full.read(path)
    fcnn.official_metrics(path)
    np.testing.assert_allclose(official["true"], reference, atol=1e-12, rtol=0)
    error = np.abs(np.asarray(official["error"], dtype=np.float64))
    np.testing.assert_allclose(error, np.abs(np.asarray(official["predicted"]) - reference),
                               atol=1e-12, rtol=0)
    return np.column_stack((error.mean(axis=1), error))

  def arm_values(group, repeats):
    return np.stack([np.stack([errors(group, b, q) for q in range(1, repeats + 1)])
                     for b in fcnn.BLOCKS])

  results, tensors = {}, {}
  for name, (left, right, repeats) in contrasts.items():
    for block in fcnn.BLOCKS:
      for repeat in range(1, repeats + 1):
        assert sources[left, block, repeat][2] == sources[right, block, repeat][2], name
    left_data, right_data = arm_values(left, repeats), arm_values(right, repeats)
    differences = left_data - right_data
    cells = differences.mean(axis=2)
    by_block_series = np.stack([differences[:, :, membership == s].mean(axis=(1, 2)) for s in series], axis=1)
    tensors[name] = by_block_series
    draws = by_block_series[block_draws[:, :, None], series_draws[:, None, :]].mean(axis=(1, 2))
    for index in (0, 9, 42, 2026, 9999):
      verification = np.asarray([
          by_block_series[b, s] for b in block_draws[index] for s in series_draws[index]
      ]).mean(axis=0)
      np.testing.assert_allclose(draws[index], verification, rtol=0, atol=1e-14)
    bounds = np.quantile(draws, (0.025, 0.975), axis=0)
    loo_series = np.asarray([np.delete(by_block_series, i, axis=1).mean(axis=(0, 1))
                             for i in range(len(series))])
    loo_blocks = np.asarray([np.delete(by_block_series, i, axis=0).mean(axis=(0, 1))
                             for i in range(len(fcnn.BLOCKS))])
    results[name] = {
        "scope": "mail_requested" if name in primary else "companion",
        "conditions": [left, right], "matched_seeds_per_block": repeats,
        "acquisition_weighted": dict(zip(METRICS, cells.mean(axis=(0, 1)).tolist(), strict=True)),
        "acquisition_weighted_block_SD": dict(zip(METRICS, cells.mean(axis=1).std(axis=0, ddof=1).tolist(), strict=True)),
        "series_weighted": dict(zip(METRICS, by_block_series.mean(axis=(0, 1)).tolist(), strict=True)),
        "series_CI95": dict(zip(METRICS, bounds.T.tolist(), strict=True)),
        "leave_one_series": dict(zip(series.tolist(), loo_series.tolist(), strict=True)),
        "leave_one_block": dict(zip(fcnn.BLOCKS, loo_blocks.tolist(), strict=True)),
    }
    print(f"{name}: {results[name]['series_weighted']['5met']:+.6f} {bounds[:, 0].tolist()}", flush=True)

  rows = {}
  if stage == "final":
    for arm in (*followup.ARMS, *followup.PEAK_ARMS, "SIM_e"):
      data = arm_values(arm, 5).mean(axis=2)
      rows[arm] = {metric: fcnn.aggregate({
          block: data[index, :, j].tolist() for index, block in enumerate(fcnn.BLOCKS)
      }) for j, metric in enumerate(METRICS)}
    for arm in ("Paste", "GAN"):
      total = tensors[f"FCNN_{arm}_e_minus_{arm}_peak"]
      parts = tensors[f"FCNN_{arm}_training_scale_at_empirical_inference"] + tensors[
          f"FCNN_{arm}_inference_scale_with_peak_training"
      ]
      np.testing.assert_allclose(total, parts, rtol=0, atol=1e-14)

  out = root / "analysis" / stage
  out.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out / "series_block_errors.npz", block_indices=block_draws,
                      series_indices=series_draws, series=series, endpoints=np.asarray(METRICS), **tensors)
  with (out / "paired_contrasts.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("contrast", "scope", "endpoint", "seeds_per_block", "acquisition_weighted",
                     "acquisition_weighted_block_SD", "equal_series", "CI95_lower", "CI95_upper"))
    for name, result in results.items():
      for metric in METRICS:
        writer.writerow((name, result["scope"], metric, result["matched_seeds_per_block"],
                         result["acquisition_weighted"][metric], result["acquisition_weighted_block_SD"][metric],
                         result["series_weighted"][metric], *result["series_CI95"][metric]))
  summary = out / "summary.json"
  full.write(summary, {
      "status": "MIDL_PAIRED_SERIES_BLOCK_AUDIT_PASS", "stage": stage,
      "bootstrap": "fixed S7 10000 shared draws of 14 series and 3 training blocks; pointwise percentile intervals",
      "source_error_csv_and_json_sha256": source_digests, "S7_draws_sha256": s7_digest, "draws_source": draws_source,
      "launch_sha256": full.sha(root / "launch.json"), "analysis_script_sha256": full.sha(Path(__file__)),
      "endpoints": METRICS, "conditions": rows, "contrasts": results,
  })
  full.write(out / "receipt.json", {
      "status": "COMPLETE", "primary_contrasts": len(primary), "all_contrasts": len(results),
      "attached_fits": followup.EXPECTED if stage == "final" else 0,
      "attached_replays": followup.EXPECTED_REPLAYS if stage == "final" else 0,
      "summary_sha256": full.sha(summary), "csv_sha256": full.sha(out / "paired_contrasts.csv"),
      "draws_and_tensors_sha256": full.sha(out / "series_block_errors.npz"),
  })


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=followup.DEFAULT_ROOT)
  parser.add_argument("--stage", choices=("existing", "final"), required=True)
  parser.add_argument("--index-draws", type=Path,
                      help="verified copy of the S7 bootstrap_draws.npz (receipt.json beside it); no S7 contrast is used")
  arguments = parser.parse_args()
  analyse(arguments.root.resolve(), arguments.stage, arguments.index_draws)
