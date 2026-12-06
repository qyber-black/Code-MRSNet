# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Freeze and run MIDL's common-divisor and paired-channel FCNN comparisons."""

from __future__ import annotations

import argparse
import fcntl
import gc
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from models.cyclegan.GAN_check.analysis import run_fcnn_fullband_controls as full
from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired


fcnn = full.fcnn
mi = fcnn.mi
ROOT = fcnn.ROOT
RUNS = ROOT / "outputs/cycle_gan_run"
OFF_GUIDED = ROOT / "outputs/off_guided_on"
DEFAULT_ROOT = RUNS / "fcnn_midl_followup_20261124_v1"
FACTORS = RUNS / "donor_free_roi_controls_20261116_v1"
PRIMARY = RUNS / "matched_paired_on_20261103_v1"
ARMS = ("Paste_e", "GAN_e", "F", "D")
PEAK_ARMS = ("SIM_peak", "Paste_peak", "GAN_peak")
EXPECTED = len(ARMS) * len(fcnn.BLOCKS) * len(fcnn.REPEATS)
EXPECTED_REPLAYS = len(PEAK_ARMS) * len(fcnn.BLOCKS) * len(fcnn.REPEATS)
EXPORT_TOLERANCE = 2e-6


def historical_cells():
  prior = full.read(full.PREVIOUS / "launch.json")
  extension = full.read(full.DEFAULT_ROOT / "launch.json")
  origins = {
      "SIM_peak": (full.PREVIOUS, "S", prior),
      "Paste_peak": (full.DEFAULT_ROOT, "FullPaste", extension),
      "GAN_peak": (full.PREVIOUS, "O", prior),
      "SIM_e": (full.DEFAULT_ROOT, "FullEmpirical", extension),
  }
  return prior, extension, origins


def remember(bindings, path, expected=None):
  path = Path(path)
  digest = full.sha(path)
  if expected is not None:
    full.require(digest == expected, f"changed frozen source: {path}")
  bindings[str(path)] = digest


def banks(root, block, paste_cell, gan_cell, sim_cell, bindings):
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass

  paired_root = PRIMARY / block
  paired_cfg = paired.binding(paired_root)
  paste_cfg = full.read(full.PASTE_ROOT / block / "launch.json")
  for key in ("noisy_pair", "paired_donors"):
    path = Path(paired_cfg["paths"][key])
    full.require(path.samefile(paste_cfg["paths"][key]), f"different Paste/GAN {key}")
    remember(bindings, path)
  remember(bindings, paired_root / "launch.json")
  remember(bindings, full.PASTE_ROOT / block / "launch.json")
  construction = Path(paste_cfg["paths"]["construction"])
  remember(bindings, construction)
  with np.load(construction) as data:
    mean_off = np.asarray(data["mean_sim_off"], dtype=np.float32)
  with np.load(paired_cfg["paths"]["paired_donors"]) as data:
    donor = data["scaled_off"]
    assigned = data["assignment"]
  draws = FACTORS / block / "draws_and_scales.npz"
  remember(bindings, draws)
  with np.load(draws) as data:
    divisor = data["train_DFScale_divisor"]
    factor = data["train_factor"]

  z = np.load(paired_cfg["paths"]["noisy_pair"], mmap_mode="r")
  old_paste = np.load(paste_cell["paths"]["spectrum"], mmap_mode="r")
  old_gan = np.load(gan_cell["paths"]["spectrum"], mmap_mode="r")
  old_sim = np.load(sim_cell["paths"]["spectrum"], mmap_mode="r")
  full.require(z.shape == old_paste.shape == old_gan.shape == old_sim.shape
               == (10000, 2, 2, 2048), f"unexpected spectra bank shape at {block}")
  full.require(divisor.shape == factor.shape == (10000,) and np.isfinite(divisor).all()
               and np.all(divisor > 0), f"unusable shared divisor at {block}")
  generator, checkpoint = paired._load_generator(paired_root, "OFF")
  remember(bindings, paired_root / "gan_off_completion.json")
  remember(bindings, checkpoint["checkpoint"], checkpoint["checkpoint_sha256"])
  mask = mi.protected_mask(2048)
  paths = {arm: root / block / f"{arm}_input.npy" for arm in ARMS[:2]}
  results = {arm: np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=z.shape)
             for arm, path in paths.items()}
  max_replay = dict.fromkeys(paths, 0.0)
  own_peak = {arm: np.empty(len(z), dtype=np.float32) for arm in paths}
  for start in range(0, len(z), 64):
    stop = min(start + 64, len(z))
    sl = slice(start, stop)
    sim = np.asarray(z[sl])
    d = divisor[sl]
    roi_peak = np.hypot(sim[:, 0, 0, mask], sim[:, 0, 1, mask]).max(axis=1)
    np.testing.assert_array_equal(roi_peak.astype(np.float64) * factor[sl], d)
    np.testing.assert_array_equal(
        mi._mrsnet_order((sim.astype(np.float64) / d[:, None, None, None]).astype(np.float32)),
        old_sim[sl],
    )
    donor_rows = np.ascontiguousarray(donor[assigned[sl]])
    network_input, network_scale = mi.finalise_pair(sim, mask, False)
    with torch.no_grad():
      texture = _highpass(torch.from_numpy(donor_rows), 33).numpy()
      generated = generator(torch.from_numpy(network_input[:, 0]).to("cuda")).cpu().numpy()
    roi = sim[:, 0] + np.float32(0.5) * texture
    fills = {
        "Paste_e": sim[:, 0] + donor_rows - mean_off[None],
        "GAN_e": mi.restore_gan_acquisition(generated.astype(np.float32), network_scale),
    }
    for arm, own_input in (("Paste_e", old_paste), ("GAN_e", old_gan)):
      raw = sim.copy()
      raw[:, 0] = np.where(mask[None, None], roi, fills[arm])
      historical, scale = mi.finalise_mrsnet_pair(raw, mask, False)
      own_peak[arm][sl] = scale
      gap = float(np.max(np.abs(mi._mrsnet_order(historical) - own_input[sl])))
      max_replay[arm] = max(max_replay[arm], gap)
      allowed = 0.0 if arm == "Paste_e" else EXPORT_TOLERANCE
      full.require(gap <= allowed, f"{block}/{arm} legacy spectrum replay gap {gap}")
      results[arm][sl] = mi._mrsnet_order(
          (raw.astype(np.float64) / d[:, None, None, None]).astype(np.float32)
      )
      full.require(np.isfinite(results[arm][sl]).all(), f"nonfinite {block}/{arm} input")
    np.testing.assert_array_equal(results["Paste_e"][sl, 0][..., mask],
                                  results["GAN_e"][sl, 0][..., mask])
    np.testing.assert_array_equal(results["Paste_e"][sl, 1], old_sim[sl, 1])
    np.testing.assert_array_equal(results["GAN_e"][sl, 1], old_sim[sl, 1])
  for result in results.values():
    result.flush()
  saved = root / block / "training_divisors.npz"
  np.savez(saved, shared=divisor, factor=factor, **own_peak)
  remember(bindings, saved)
  print(f"{block}: verified common denominator, ON, augmentation ROI; old bank replay {max_replay}", flush=True)
  return paths, max_replay


def freeze(root):
  full.require(not root.exists() and root.is_relative_to((ROOT / "outputs").resolve()),
               "choose a new output path")
  prior, extension, origins = historical_cells()
  bindings = {}
  for directory, status in (
      (full.PREVIOUS, "FCNN_INDEPENDENT_AUDIT_PASS"),
      (full.DEFAULT_ROOT, "FCNN_FULLBAND_CONTROLS_INDEPENDENT_AUDIT_PASS"),
  ):
    audit_path = directory / "independent_audit.json"
    receipt = full.read(directory / "queue_status.json")
    full.require(receipt["status"] == "COMPLETE" and full.read(audit_path)["status"] == status,
                 f"missing accepted FCNN audit: {directory}")
    remember(bindings, audit_path, receipt["audit_sha256"])
    remember(bindings, directory / "launch.json")
  fcnn.verify_hashes(prior["source_sha256"] | extension["source_sha256"])
  root.mkdir()
  environment = full.PREVIOUS / "tensorflow_environment.json"
  shutil.copyfile(environment, root / environment.name)
  remember(bindings, root / environment.name)
  cells, old_cells, diagnostics = {}, {}, {}
  for block in fcnn.BLOCKS:
    (root / block).mkdir()
    past_cells = {}
    for arm, (directory, source_arm, manifest) in origins.items():
      old = manifest["cells"][f"{block}/{source_arm}"]
      for key, path in old["paths"].items():
        remember(bindings, path, old["sha256"][key])
      past_cells[arm] = old
      for repeat in fcnn.REPEATS:
        receipt = full.receipt_metrics(directory, block, source_arm, repeat, old)
        folder = fcnn.cell_dir(directory, block, source_arm, repeat)
        remember(bindings, folder / "evaluation_completion.json")
        old_cells[f"{block}/{arm}/Q{repeat}"] = {
            "directory": str(folder / receipt["attempt"]), "receipt": receipt,
            "phantom": old["paths"]["phantom"],
        }
    native = past_cells["GAN_peak"]
    sim = past_cells["SIM_e"]
    for past in past_cells.values():
      full.require(past["seeds"] == native["seeds"] and all(
          past["sha256"][key] == native["sha256"][key] for key in ("labels", "membership", "native")
      ), f"existing FCNN contracts differ at {block}")
    for repeat in fcnn.REPEATS:
      name = f"Q{repeat}_initial_weights.json"
      target = root / block / name
      shutil.copyfile(full.PREVIOUS / block / name, target)
      remember(bindings, target)

    new_banks, diagnostics[block] = banks(
        root, block, past_cells["Paste_peak"], native, sim, bindings
    )
    f_parent = OFF_GUIDED / (
        "matched_off_guided_on_pilot_20261110_v1" if block == "block01"
        else "matched_off_guided_on_three_block_20261110_v1"
    ) / block
    new_banks["F"] = f_parent / "banks/H_input.npy"
    new_banks["D"] = fcnn.RSH_ROOT / block / "banks/D_input.npy"
    f_bank, d_bank = (np.load(new_banks[arm], mmap_mode="r") for arm in ("F", "D"))
    o_bank = np.load(native["paths"]["spectrum"], mmap_mode="r")
    np.testing.assert_array_equal(f_bank[:, 0], o_bank[:, 0])
    np.testing.assert_array_equal(d_bank[:, 0], o_bank[:, 0])
    for directory in (f_parent, fcnn.RSH_ROOT / block):
      for key in ("labels", "membership", "native"):
        source = directory / Path(native["paths"][key]).name
        if key == "labels":
          source = directory / "banks/labels_sum.npy"
        remember(bindings, source, native["sha256"][key])
    for arm in ARMS:
      base = sim if arm in ARMS[:2] else native
      paths = {**base["paths"], "spectrum": str(new_banks[arm])}
      cells[f"{block}/{arm}"] = {
          "paths": paths, "sha256": {name: full.sha(path) for name, path in paths.items()},
          "seeds": base["seeds"],
      }
  source = Path(__file__).resolve()
  full.write(root / "launch.json", {
      "protocol": "MIDL common-SIM_e-numerical-divisor, fixed FCNN and original-noise F/D",
      "acquisitions": prior["acquisitions"], "datatypes": prior["datatypes"],
      "fit_settings": fcnn.FIT_SETTINGS, "primary_endpoint": fcnn.METRIC,
      "source_sha256": extension["source_sha256"] | {str(source): full.sha(source)},
      "upstream_sha256": bindings, "cells": cells, "old_cells": old_cells,
      "new_fits": EXPECTED, "peak_to_empirical_replays": EXPECTED_REPLAYS,
      "cycleGAN_old_normalised_input_replay_atol": EXPORT_TOLERANCE, "old_replay": diagnostics,
  })
  full.write(root / "queue_status.json", {"status": "FROZEN_NOT_STARTED", "completed": 0, "expected": EXPECTED})


def queue(root):
  with (root / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launch = full.read(root / "launch.json")
    fcnn.verify_hashes(launch["source_sha256"] | launch["upstream_sha256"])
    completed = 0
    for arm in ARMS:
      for block in fcnn.BLOCKS:
        for repeat in fcnn.REPEATS:
          job = fcnn.cell_dir(root, block, arm, repeat)
          receipt = job / "evaluation_completion.json"
          status = {"block": block, "arm": arm, "repeat": repeat,
                    "completed": completed, "expected": EXPECTED}
          if not receipt.is_file():
            job.mkdir(parents=True, exist_ok=True)
            count = len(list(job.glob("attempt*")))
            full.require(count < 2, f"retry limit: {job}")
            attempt = job / f"attempt{count + 1:02d}"
            attempt.mkdir()
            command = [str(ROOT / "run-tfgpu.sh"), "-m", __spec__.name, "--stage", "cell",
                       "--root", str(root), "--arm", arm, "--block", block,
                       "--repeat", str(repeat), "--attempt", str(attempt)]
            with (attempt / "training.log").open("x") as log:
              child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
              full.write(root / "queue_status.json", status | {
                  "status": "RUNNING", "worker_pid": child.pid, "attempt": str(attempt)
              })
              code = child.wait()
            if code or not receipt.is_file():
              full.write(root / "queue_status.json", status | {"status": "FAILED", "exit_code": code})
              raise RuntimeError(f"FCNN cell failed: {attempt}")
          full.receipt_metrics(root, block, arm, repeat, launch["cells"][f"{block}/{arm}"])
          completed += 1
          print(f"{completed}/{EXPECTED} verified: {block}/{arm}/Q{repeat}", flush=True)
    full.write(root / "queue_status.json", {"status": "FITS_VERIFIED", "completed": completed, "expected": EXPECTED})


def replay(root):
  from mrsnet.analyse import analyse_model
  from mrsnet.fcnn import FoundationalCNN

  launch = full.read(root / "launch.json")
  fcnn.verify_hashes(launch["source_sha256"] | launch["upstream_sha256"])
  tf, cfg = fcnn.matched.tf_environment(root)
  cfg.val.update(fcnn.FIT_SETTINGS)
  completed = 0
  for arm in PEAK_ARMS:
    for block in fcnn.BLOCKS:
      cell = launch["cells"][f"{block}/Paste_e"]
      phantom = np.load(cell["paths"]["phantom"])
      with np.load(cell["paths"]["native"]) as data:
        reference, ids = data["reference"], data["ids"].tolist()
      for repeat in fcnn.REPEATS:
        old = launch["old_cells"][f"{block}/{arm}/Q{repeat}"]
        previous = Path(old["directory"])
        dest = root / "replay" / block / arm / f"Q{repeat}"
        receipt_path = dest / "completion.json"
        if not receipt_path.is_file():
          dest.mkdir(parents=True, exist_ok=True)
          source_score = previous / "benchmark_all_max_concentration_errors.json"
          fcnn.verify_hashes({
              str(source_score): old["receipt"]["official_JSON_sha256"],
              str(previous / "model.keras"): old["receipt"]["model_sha256"],
              old["phantom"]: old["receipt"]["benchmark_input_sha256"],
          })
          model = FoundationalCNN.load(str(previous))
          raw = model.predict(np.load(old["phantom"]))
          saved = np.asarray(full.read(source_score)["predicted"])
          delta = float(np.max(np.abs(raw / raw.max(axis=1, keepdims=True) - saved)))
          full.require(delta <= 1e-3, f"original evaluation replay changed: {previous}")
          raw = model.predict(phantom)
          full.require(raw.shape == (144, 5) and np.isfinite(raw).all()
                       and np.all(raw.max(axis=1) > 0), f"bad empirical phantom prediction: {dest}")
          model.predict = lambda _input, verbose=0: raw.copy()
          analyse_model(model, phantom, reference.copy(), str(dest), "benchmark_all_max",
                        id=ids, norm="max", save_conc=True, image_dpi=[], create_plots=False)
          result = dest / "benchmark_all_max_concentration_errors.json"
          score, components = fcnn.official_metrics(result)
          full.write(receipt_path, {
              "status": "REPLAY_VERIFIED", "score_sha256": full.sha(result),
              "model_sha256": old["receipt"]["model_sha256"],
              "phantom_sha256": cell["sha256"]["phantom"], "original_replay_max_difference": delta,
              "official_5met_MAE": score, "per_metabolite_MAE": components,
          })
          del model
          tf.keras.backend.clear_session()
          gc.collect()
        completed += 1
        print(f"Empirical phantom replay {completed}/{EXPECTED_REPLAYS} {block}/{arm}/Q{repeat}", flush=True)
  full.write(root / "replay_status.json", {"status": "COMPLETE", "completed": completed, "expected": EXPECTED_REPLAYS})


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=("freeze", "queue", "cell", "replay"), required=True)
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--arm", choices=ARMS)
  parser.add_argument("--block", choices=fcnn.BLOCKS)
  parser.add_argument("--repeat", type=int, choices=fcnn.REPEATS)
  parser.add_argument("--attempt", type=Path)
  args = parser.parse_args()
  root = args.root.resolve()
  if args.stage == "cell":
    fcnn.run_cell(root, args.block, args.arm, args.repeat, args.attempt.resolve())
  else:
    {"freeze": freeze, "queue": queue, "replay": replay}[args.stage](root)
