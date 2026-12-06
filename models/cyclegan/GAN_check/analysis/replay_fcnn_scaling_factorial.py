# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Complete the FCNN training-by-inference scaling factorial with saved models."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import bootstrap_fcnn_followup as archived
from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as bootstrap
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


followup = archived.followup
fcnn, full = followup.fcnn, followup.full
ROOT = followup.ROOT
RUN = followup.DEFAULT_ROOT
DEFAULT_OUT = ROOT / "outputs/analysis/midl_fcnn_scaling_factorial_20261127/v3"
CONSTRUCTIONS = {"Simulation": ("SIM_peak", "SIM_e"),
                 "Paste": ("Paste_peak", "Paste_e"), "CycleGAN": ("GAN_peak", "GAN_e")}


def checked_score(path, digests, true):
  bootstrap.bind(path, digests[Path(path).resolve()], {})
  record = full.read(path)
  error = np.asarray(record["error"], dtype=np.float64)
  np.testing.assert_allclose(record["true"], true, rtol=0, atol=1e-12)
  np.testing.assert_allclose(error, np.asarray(record["predicted"]) - true, rtol=0, atol=1e-12)
  require = full.require
  require(record["norm"] == "max" and error.shape == (144, 5) and np.isfinite(error).all(),
          f"Unexpected archived score: {path}")
  return record


def normalise_prediction(raw):
  require = full.require
  require(raw.shape == (144, 5) and np.isfinite(raw).all() and (raw.max(axis=1) > 0).all(),
          "Invalid FCNN predictions")
  return raw.astype(np.float64) / raw.astype(np.float64).max(axis=1, keepdims=True)


def err(pred, truth):
  error = np.abs(pred - truth)
  return np.column_stack((error.mean(axis=1), error))


def run(out):
  from mrsnet.fcnn import FoundationalCNN
  from mrsnet.analyse import analyse_model

  out = out.resolve()
  full.require(out.is_relative_to((ROOT / "outputs").resolve()) and not out.exists(),
               "Choose a new output directory under outputs/")
  launch = full.read(RUN / "launch.json")
  receipt = full.read(RUN / "analysis/final/receipt.json")
  summary_path = RUN / "analysis/final/summary.json"
  full.require(sha(summary_path) == receipt["summary_sha256"], "Source summary changed")
  digests = {Path(p).resolve(): digest for p, digest in
             full.read(summary_path)["source_error_csv_and_json_sha256"].items()}
  ids, series, truth = archived.acquisition_inputs(launch)
  tf, cfg = fcnn.matched.tf_environment(RUN)
  cfg.val.update(fcnn.FIT_SETTINGS)
  out.mkdir(parents=True)
  cells, hashes, diag = {}, {}, []
  hold = {name: [] for name in CONSTRUCTIONS}
  for block in fcnn.BLOCKS:
    empirical_cell = launch["cells"][f"{block}/Paste_e"]
    with np.load(empirical_cell["paths"]["native"]) as native:
      reference = native["reference"]
    labels = np.load(empirical_cell["paths"]["labels"])
    with np.load(empirical_cell["paths"]["membership"]) as split:
      training_mean = labels[split["train"]].astype(np.float64).mean(axis=0)
    constant = np.broadcast_to(training_mean / training_mean.max(), truth.shape)
    diag.append({"arm": "Constant (training fraction mean)", "block": block, "repeat": None,
                 "5met": float(err(constant, truth)[:, 0].mean()),
                 "GABA_MAE": float(err(constant, truth)[:, 2].mean()),
                 "GABA_slope": 0.0, "GABA_Pearson_r": None})
    for name, (peak, empirical) in CONSTRUCTIONS.items():
      held = []
      for repeat in fcnn.REPEATS:
        old = launch["old_cells"][f"{block}/{peak}/Q{repeat}"]
        pdf = Path(old["directory"])
        if empirical == "SIM_e":
          empirical_entry = launch["old_cells"][f"{block}/SIM_e/Q{repeat}"]
          model_dir = Path(empirical_entry["directory"])
          model_receipt = empirical_entry["receipt"]
          empirical_inputs = Path(empirical_entry["phantom"])
        else:
          folder = fcnn.cell_dir(RUN, block, empirical, repeat)
          cell = launch["cells"][f"{block}/{empirical}"]
          model_receipt = full.receipt_metrics(RUN, block, empirical, repeat, cell)
          model_dir = folder / model_receipt["attempt"]
          empirical_inputs = Path(cell["paths"]["phantom"])
        paths = {
            model_dir / "model.keras": model_receipt["model_sha256"],
            empirical_inputs: model_receipt["benchmark_input_sha256"],
            Path(old["phantom"]): old["receipt"]["benchmark_input_sha256"],
        }
        for p, h in paths.items():
          bootstrap.bind(p, h, hashes)
        peak_own_file = pdf / archived.OFFICIAL
        peak_emp_file = (RUN / "replay" / block / peak / f"Q{repeat}" / archived.OFFICIAL).resolve()
        emp_emp_file = model_dir / archived.OFFICIAL
        peak_peak = checked_score(peak_own_file, digests, truth)
        peak_emp = checked_score(peak_emp_file, digests, truth)
        emp_emp = checked_score(emp_emp_file, digests, truth)
        hashes.update({str(p): digests[p.resolve()] for p in (peak_own_file, peak_emp_file, emp_emp_file)})
        model = FoundationalCNN.load(str(model_dir))
        model.fcnn_arch.jit_compile = False
        own_inputs = np.load(old["phantom"])
        both = model.predict(np.concatenate((np.load(empirical_inputs), own_inputs)))
        first, raw = np.split(both, 2)
        before = normalise_prediction(first)
        replay_gap = float(np.max(np.abs(before - np.asarray(emp_emp["predicted"]))))
        full.require(replay_gap <= 1e-3, f"Empirical baseline replay changed: {model_dir}")
        as_max = normalise_prediction(raw)
        key = f"{block}/{name}/Q{repeat}"
        dest = out / key
        dest.mkdir(parents=True)
        model.predict = lambda _input, verbose=0: raw.copy()
        analyse_model(model, own_inputs, reference.copy(), str(dest),
                      "benchmark_all_max", id=ids.tolist(), norm="max", save_conc=True,
                      image_dpi=[], create_plots=False)
        result = dest / archived.OFFICIAL
        result_record = full.read(result)
        np.testing.assert_allclose(result_record["predicted"], as_max, atol=2e-7, rtol=0)
        np.testing.assert_allclose(result_record["true"], truth, atol=1e-12, rtol=0)
        conditions = np.stack([err(np.asarray(p["predicted"]), truth)
                               for p in (peak_peak, peak_emp, result_record, emp_emp)])
        held.append(conditions)
        gaba = np.asarray(emp_emp["predicted"])[:, 1]
        diag.append({"arm": name, "block": block, "repeat": repeat,
                     "5met": float(conditions[3, :, 0].mean()),
                     "GABA_MAE": float(conditions[3, :, 2].mean()),
                     "GABA_slope": float(np.polyfit(truth[:, 1], gaba, 1)[0]),
                     "GABA_Pearson_r": float(np.corrcoef(truth[:, 1], gaba)[0, 1])})
        cells[key] = {"model": str(model_dir), "empirical_replay_max_difference": replay_gap,
                      "new_score_sha256": sha(result)}
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        print(f"{len(cells)}/45 {key}", flush=True)
      hold[name].append(np.stack(held))
  labels = ("own_peak/own_peak", "own_peak/empirical", "empirical/own_peak", "empirical/empirical")
  with (out / "scaling_cells.csv").open("x", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("construction", "training/inference scaling", "5met_MAE", "block_SD", *archived.METRICS[1:]))
    for arm, results in hold.items():
      block = np.asarray(results).mean(axis=(1, 3))
      for j, label in enumerate(labels):
        writer.writerow((arm, label, block[:, j, 0].mean(), block[:, j, 0].std(ddof=1),
                         *block[:, j, 1:].mean(axis=0)))
  with (out / "gaba_recovery_by_seed.csv").open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(diag[0]))
    writer.writeheader()
    writer.writerows(diag)
  np.savez_compressed(out / "scaling_cells_errors.npz", ids=ids, series=series, conditions=labels,
                      **{k: np.stack(v) for k, v in hold.items()})
  write(out / "receipt.json", {"status": "COMPLETE", "replays": len(cells), "new_training": 0,
                               "cells": cells, "sources": hashes,
                               "source_sha256": sha(Path(__file__))})


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--output", type=Path, default=DEFAULT_OUT)
  run(p.parse_args().output)
