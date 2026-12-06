#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Replay accepted CAEQ/FCNN checkpoints with deterministic phantom scaling."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis.run_matched_five_arm import read, sha, tf_environment, write


ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / "outputs/cycle_gan_run"
WIDTH = RUNS / "roi_window_width_curve_20261117_v1"
SEEDS = RUNS / "roi_control_quantifier_seed_spread_20261116_v1"
DRAWS = RUNS / "donor_free_roi_controls_20261116_v1"
FCNN = RUNS / "roi_second_quantifier_20261118_v1"
FCNN_FULL = RUNS / "fcnn_fullband_controls_20261118_v1"
ORIGINAL = RUNS / "matched_five_arm_20261006"
BLOCKS = ("block01", "block02", "block03")
METRICS = ("5met", *mi.METABOLITES)
GROUPS = (
    ("CAEQ_ROI", "CAEQ", SEEDS, "DFScale", "roi", 10),
    ("CAEQ_FULL", "CAEQ", WIDTH, "FULL", "full", 5),
    ("FCNN_ROI", "FCNN", FCNN, "DFScale", "roi", 5),
    ("FCNN_FULL", "FCNN", FCNN_FULL, "FullEmpirical", "full", 5),
    ("FCNN_NATIVE", "FCNN", FCNN, "S", "full", 5),
)


def score(path):
  official = read(path)
  error = np.asarray(official["error"], dtype=np.float64)
  if official["norm"] != "max" or error.shape != (144, 5) or not np.isfinite(error).all():
    raise ValueError(f"invalid official phantom result: {path}")
  observed = np.abs(error).mean(axis=0)
  expected = [official[metabolite]["abserror"]["mean"] for metabolite in mi.METABOLITES]
  np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-15)
  np.testing.assert_allclose(observed.mean(), official["total"]["abserror"]["mean"], rtol=0, atol=1e-15)
  return np.r_[observed.mean(), observed]


def phantom_data(block):
  native_file = WIDTH / block / "W10/benchmark_native.npz"
  draws_file = DRAWS / block / "draws_and_scales.npz"
  with np.load(native_file) as archive:
    pairs, reference, ids, series = (archive[name] for name in ("pairs", "reference", "ids", "series"))
  if pairs.shape != (144, 2, 2, 2048) or reference.shape != (144, 5) or len(set(ids)) != 144 or len(set(series)) != 14:
    raise ValueError("changed phantom benchmark")
  with np.load(draws_file) as archive:
    original_factors = archive["phantom_factor"]
    original_divisor = archive["phantom_DFScale_divisor"]
  mask = mi.protected_mask(pairs.shape[-1])
  divisor = np.hypot(pairs[:, 0, 0, mask], pairs[:, 0, 1, mask]).max(axis=-1).astype(np.float64)
  np.testing.assert_array_equal(divisor * original_factors, original_divisor)
  full_original = mi._mrsnet_order((pairs / original_divisor[:, None, None, None]).astype(np.float32))
  full_one = mi._mrsnet_order((pairs / divisor[:, None, None, None]).astype(np.float32))
  roi_original, roi_one = full_original.copy(), full_one.copy()
  roi_original[..., ~mask] = roi_one[..., ~mask] = 0
  frozen_full = WIDTH / block / "FULL/banks/benchmark_input.npy"
  frozen_roi = WIDTH / block / "W10/banks/benchmark_input.npy"
  frozen_r0 = SEEDS / block / "R0/banks/benchmark_input.npy"
  np.testing.assert_array_equal(full_original, np.load(frozen_full))
  np.testing.assert_array_equal(roi_original, np.load(frozen_roi))
  np.testing.assert_array_equal(roi_one, np.load(frozen_r0))
  paths = (native_file, draws_file, frozen_full, frozen_roi, frozen_r0)
  return reference, ids, {"roi": roi_one, "full": full_one}, {str(path): sha(path) for path in paths}


def model_cell(root, block, arm, repeat, architecture):
  if architecture == "CAEQ":
    arm_root = root / block / arm
    folder = arm_root / "CAEQ" / f"Q{repeat}" / "A"
    checkpoint_receipt = read(folder / "completion.json")
    evaluation_receipt = read(folder / "evaluation_completion.json")
    original_input = arm_root / "banks/benchmark_input.npy"
  else:
    parent = root / block / arm / f"Q{repeat}"
    evaluation_receipt = read(parent / "evaluation_completion.json")
    checkpoint_receipt = evaluation_receipt
    folder = parent / evaluation_receipt["attempt"]
    original_input = Path(read(root / "launch.json")["cells"][f"{block}/{arm}"]["paths"]["phantom"])
  source_score = folder / "benchmark_all_max_concentration_errors.json"
  paths = {
      folder / "model.keras": checkpoint_receipt["model_sha256"],
      source_score: evaluation_receipt["official_JSON_sha256"],
      original_input: evaluation_receipt["benchmark_input_sha256"],
  }
  for path, digest in paths.items():
    if sha(path) != digest:
      raise ValueError(f"changed checkpoint or evaluation source: {path}")
  return folder, original_input, source_score, paths, checkpoint_receipt["seed"], checkpoint_receipt["shuffle_seed"]


def predict(model, values):
  raw = model.predict(values, verbose=0)
  if raw.shape != (144, 5) or not np.isfinite(raw).all() or not np.all(raw.max(axis=1) > 0):
    raise ValueError("unusable phantom predictions")
  return raw


def aggregate(values):
  blocks = values.mean(axis=1)
  return {
      metric: {
          "mean": float(blocks[:, index].mean()),
          "block_SD": float(blocks[:, index].std(ddof=1)),
          "pooled_within_block_seed_SD": float(np.sqrt(values[:, :, index].var(axis=1, ddof=1).mean())),
          "block_means": blocks[:, index].tolist(),
          "lower_cells": int(np.count_nonzero(values[:, :, index] < 0)),
      }
      for index, metric in enumerate(METRICS)
  }


def run(output):
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model
  from mrsnet.fcnn import FoundationalCNN

  if not output.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a new run directory under outputs/")
  output.mkdir(parents=True)
  tf, _ = tf_environment(output)
  loaders = {"CAEQ": AutoencoderQuantifier.load, "FCNN": FoundationalCNN.load}
  frozen = [phantom_data(block) for block in BLOCKS]
  for reference, ids, inputs, _ in frozen[1:]:
    np.testing.assert_array_equal(reference, frozen[0][0])
    np.testing.assert_array_equal(ids, frozen[0][1])
    for band, values in inputs.items():
      np.testing.assert_array_equal(values, frozen[0][2][band])
  for band, values in frozen[0][2].items():
    np.save(output / f"phantom_factor_one_{band}.npy", values)
  r0_source = SEEDS / "seed_spread_summary.json"
  r0_blocks = read(r0_source)["rows"]["R0"]["blocks"]
  r0 = np.stack([
      np.column_stack([r0_blocks[block]["five_metabolite_MAE"]["values"], *(
          r0_blocks[block]["per_metabolite"][metric]["values"] for metric in mi.METABOLITES
      )])
      for block in BLOCKS
  ])
  old, new, seeds = {}, {}, {}
  receipts, replay = {}, {}
  for name, architecture, root, arm, band, repeat_count in GROUPS:
    old[name] = np.empty((3, repeat_count, len(METRICS)))
    new[name] = np.empty_like(old[name])
    seeds[name] = np.empty((3, repeat_count, 2), dtype=np.uint64)
    for block_index, block in enumerate(BLOCKS):
      reference, ids, inputs, _ = frozen[block_index]
      for repeat in range(1, repeat_count + 1):
        folder, original, original_score, paths, seed, shuffle = model_cell(root, block, arm, repeat, architecture)
        key = f"{name}/{block}/Q{repeat}"
        model = loaders[architecture](str(folder))
        original_predictions = predict(model, np.load(original))
        normalised = original_predictions / original_predictions.max(axis=1, keepdims=True)
        saved = np.asarray(read(original_score)["predicted"])
        np.testing.assert_allclose(normalised, saved, rtol=0, atol=1e-3)
        delta = np.abs(normalised - saved)
        if delta.mean() > 1e-4:
          raise ValueError(f"prediction replay discrepancy: {key}")
        replay[key] = {"max_difference": float(delta.max()), "mean_difference": float(delta.mean())}
        raw = predict(model, inputs[band])
        destination = output / key
        model.predict = lambda inp, verbose=0: raw.copy()
        analyse_model(model, inputs[band], reference.copy(), str(destination), "benchmark_all_max",
                      id=ids.tolist(), norm="max", save_conc=True, image_dpi=[], create_plots=False)
        result = destination / "benchmark_all_max_concentration_errors.json"
        old[name][block_index, repeat - 1] = score(original_score)
        new[name][block_index, repeat - 1] = score(result)
        seeds[name][block_index, repeat - 1] = (seed, shuffle)
        receipts[key] = {"sources": {str(path): digest for path, digest in paths.items()},
                         "result_sha256": sha(result), "seed": seed, "shuffle": shuffle}
        del model
        tf.keras.backend.clear_session()
      print(f"{name} {block}: {repeat_count} saved models scored", flush=True)
  for block_index, block in enumerate(BLOCKS):
    for repeat in range(1, 11):
      if repeat <= 2:
        folder = ORIGINAL / block / "CAEQ" / f"Q{repeat}" / "B"
      else:
        folder = SEEDS / block / "R0" / "CAEQ" / f"Q{repeat}" / "A"
      baseline = read(folder / "completion.json")
      np.testing.assert_array_equal(seeds["CAEQ_ROI"][block_index, repeat - 1],
                                    [baseline["seed"], baseline["shuffle_seed"]])
  np.testing.assert_array_equal(seeds["CAEQ_ROI"][:, :5], seeds["CAEQ_FULL"])
  np.testing.assert_array_equal(seeds["FCNN_ROI"], seeds["FCNN_FULL"])
  np.testing.assert_array_equal(seeds["FCNN_FULL"], seeds["FCNN_NATIVE"])
  contrasts = {
      "CAEQ_ROI_minus_FULL_original": old["CAEQ_ROI"][:, :5] - old["CAEQ_FULL"],
      "CAEQ_ROI_minus_FULL_factor_one": new["CAEQ_ROI"][:, :5] - new["CAEQ_FULL"],
      "FCNN_ROI_minus_FULL_original": old["FCNN_ROI"] - old["FCNN_FULL"],
      "FCNN_ROI_minus_FULL_factor_one": new["FCNN_ROI"] - new["FCNN_FULL"],
      "CAEQ_empirical_ROI_minus_R0_factor_one": new["CAEQ_ROI"] - r0,
      "FCNN_empirical_FULL_minus_native_FULL_factor_one": new["FCNN_FULL"] - new["FCNN_NATIVE"],
  }
  write(output / "summary.json", {
      "endpoint": "official max-normalised concentration MAE; 144 phantom acquisitions, 14 series",
      "training_fits": 0,
      "new_official_evaluations": len(receipts),
      "old_input_prediction_replay": replay,
      "phantom_sources": {block: frozen[i][3] for i, block in enumerate(BLOCKS)},
      "r0_source": {str(r0_source): sha(r0_source)},
      "input_sha256": {band: sha(output / f"phantom_factor_one_{band}.npy") for band in ("roi", "full")},
      "rows": {name: {"original": aggregate(old[name]), "factor_one": aggregate(new[name]),
                      "factor_one_minus_original": aggregate(new[name] - old[name])}
               for name in old},
      "CAEQ_R0_factor_one": aggregate(r0),
      "contrasts": {name: aggregate(values) for name, values in contrasts.items()},
      "cells": receipts,
  })


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", required=True, type=Path)
  run(parser.parse_args().output.resolve())
