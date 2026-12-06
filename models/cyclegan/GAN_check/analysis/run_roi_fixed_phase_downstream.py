#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched three-arm ROI source pilot, reusing the native exporter/shared CAEQ.

This orchestrator is separate from the single-source CycleGAN exporter because it
needs matched noise, clean targets, frozen splits and sequential downstream jobs.
No training/loss/benchmark implementation is forked here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
SETTINGS = ROOT / "experiments/2026-10-roi-downstream-pilot/settings.json"


def sha(path):
  h = hashlib.sha256()
  with open(path, "rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      h.update(block)
  return h.hexdigest()


def write(path, data):
  tmp = path.with_suffix(path.suffix + ".tmp")
  tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
  tmp.replace(path)


def export(fid, basis):
  from models.cyclegan.peakshape_sim import _rescale_adc
  z = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in fid])
  scale = np.abs(z[0]).max()
  if not np.isfinite(scale) or scale <= 0:
    raise ValueError("invalid shared OFF scalar")
  z /= scale
  return np.stack([z.imag, z.real], axis=1).astype(np.float32)


def q_worker(spectrum):
  return Q_WORKER.fit(spectrum)


def q_init(bank, sigmas):
  from models.cyclegan.GAN_check.analysis.probe_roi_physical_identifiability import ProfiledQv1
  global Q_WORKER
  Q_WORKER = ProfiledQv1(bank, sigmas)


def prepare(cfg, out):
  from models.cyclegan.GAN_check.analysis.export_peakshape_sim_source import (
      METABOLITES, COMPONENT_SCALES, load_truth, sample_empirical_params,
      load_fida_basis_time_domain, sample_peakshape_parameters)
  from models.cyclegan.peakshape_sim import peakshape_decay
  from models.cyclegan.GAN_check.analysis.probe_roi_physical_identifiability import phase_function_modes
  import multiprocessing
  from concurrent.futures import ProcessPoolExecutor

  out.mkdir(parents=True, exist_ok=False)
  write(out / "settings.json", cfg)
  (out / "plan.md").write_bytes(SETTINGS.with_name("plan.md").read_bytes())
  recipe_path = ROOT / cfg["source_recipe"]
  recipe_full = json.loads(recipe_path.read_text())
  recipe = recipe_full["args"]
  for key, path in [("info_joblib", ROOT / recipe["sim_dir"] / "info.joblib"),
                    ("donor_params", ROOT / recipe["donor_params"])]:
    if sha(path) != recipe_full["input_sha256"][key]:
      raise ValueError("changed A1 recipe input: " + key)
  calibrated = json.loads((ROOT / cfg["q_receipt"]).read_text())
  if sha(ROOT / "models/cyclegan/peakshape_sim.py") != calibrated["implementation_hashes"]["renderer"]:
    raise ValueError("renderer differs from the independently verified native/Q replay")
  # The original exporter predates the optional physical-envelope extension.
  # Bind the verified current renderer and additionally replay the original A1.
  import joblib
  old_source_path = ROOT / recipe["output_joblib"]
  assert sha(old_source_path) == recipe_full["output_sha256"]
  old_source = joblib.load(old_source_path, mmap_mode="r")
  truth_all = load_truth(ROOT / recipe["sim_dir"], METABOLITES)
  nuisance, _, _ = sample_empirical_params(ROOT / recipe["donor_params"], truth_all,
      METABOLITES, "stratified", recipe["assignment_seed"], 32, 150, 0.357473843547298)
  parameters = sample_peakshape_parameters(nuisance[:, 0], COMPONENT_SCALES,
      seed=recipe["peakshape_seed"], bin_hz=3.5 * 123.23 / 2048,
      component_log_sd=recipe["component_log_sd"],
      gaussian_share_range=(recipe["gaussian_share_lo"], recipe["gaussian_share_hi"]), double_voigt=False)
  n = cfg["n_samples"]
  ids = np.random.default_rng(cfg["sample_seed"]).choice(len(truth_all), n, replace=False)
  truth = truth_all[ids]
  labels = (truth / truth.sum(axis=1, keepdims=True)).astype(np.float32)
  order = np.random.default_rng(cfg["split_seed"]).permutation(n)
  cutoff = int(n * cfg["train_fraction"])
  train, val = order[:cutoff], order[cutoff:]
  basis = load_fida_basis_time_domain(METABOLITES)
  t = np.arange(4096) / basis.sample_rate
  modes, _ = phase_function_modes(t)
  prior = json.loads((ROOT / cfg["phase_bank"]).read_text())
  rows = [r for r in prior["donor_rows"] if not r["null"] and r["family"] == "in_family"
          and r["template"] == "matched" and r["native_rms_snr"] is None]
  if len(rows) != 24 or len({r["identity"] for r in rows}) != 24:
    raise ValueError("expected frozen 24 synthetic truth fields")
  coefficients = np.array([r["truth_shape_coefficients"] for r in rows])
  field = coefficients @ modes
  tail = t[-100:] - np.mean(t[-100:])
  slope = field[:, -100:] @ tail / (tail @ tail)
  field -= field[:, :1].copy() + slope[:, None] * t
  modulation = np.exp(1j * field)
  assert np.max(np.abs(np.abs(modulation) - 1)) < 1e-14
  ranks = np.random.default_rng(cfg["phase_assignment_seed"]).integers(0, 24, n)
  rng = np.random.default_rng(cfg["noise_seed"])
  shape = (n, 2, 2, 2048)
  arrays = {arm: np.lib.format.open_memmap(out / (arm + ".npy"), mode="w+", dtype="float32", shape=shape)
            for arm in cfg["arms"]}
  clean = np.lib.format.open_memmap(out / "clean_target.npy", mode="w+", dtype="float32", shape=shape)
  clean_q = np.empty((2, cfg["q_rows"], 2, 2048), dtype=np.float32)
  replay_rows = []
  old_source_errors = []
  noise_hash = hashlib.sha256()
  base = np.stack([basis.acquisitions[a] for a in ["edit_off", "edit_on"]])
  for row, identity in enumerate(ids):
    decay = np.array([peakshape_decay(t, parameters["target_fwhm_hz"][identity, j],
        parameters["gaussian_share"][identity, j], base_lorentz_fwhm_hz=basis.base_lorentz_fwhm_hz)
        for j in range(5)])
    original = np.einsum("amt,m->at", base, truth[row])
    a1 = np.einsum("amt,m->at", base * decay, truth[row])
    a1_phase = a1 * modulation[ranks[row]][None, :]
    noise_sigma = np.sqrt(np.mean(np.abs(a1[:, :400]) ** 2)) / cfg["native_early_rms_snr"] / np.sqrt(2)
    noise = noise_sigma * (rng.standard_normal(a1.shape) + 1j * rng.standard_normal(a1.shape))
    noise_hash.update(np.ascontiguousarray(noise).tobytes())
    clean[row] = export(original, basis)
    for arm, fid in zip(cfg["arms"], [original, a1, a1_phase], strict=True):
      arrays[arm][row] = export(fid + noise, basis)
    if row < cfg["q_rows"]:
      # Checker expects real/imag OFF, not the training imaginary/real order.
      clean_q[0, row] = export(a1, basis)[0, ::-1]
      clean_q[1, row] = export(a1_phase, basis)[0, ::-1]
    if row < 8:
      old_pair = np.array([old_source[a][identity, 0, ::-1] for a in ["edit_off", "edit_on"]])
      old_error = float(np.max(np.abs(export(a1, basis) - old_pair)))
      old_source_errors.append(old_error)
      np.testing.assert_allclose(export(a1, basis), old_pair, rtol=0, atol=2e-7)
      # Independent concentration mix / explicit damping replays all lanes.
      from models.cyclegan.peakshape_sim import _voigt_extra_components, FWHM_TO_SIGMA
      independently_mixed = np.zeros((2, 4096), complex)
      for j in range(5):
        extra_l, g = _voigt_extra_components(float(parameters["target_fwhm_hz"][identity, j]),
            float(parameters["gaussian_share"][identity, j]), basis.base_lorentz_fwhm_hz)
        damping = np.exp(-np.pi * extra_l * t - 2 * (np.pi * g * FWHM_TO_SIGMA * t) ** 2)
        independently_mixed += truth[row, j] * base[:, j] * damping
      err = float(np.max(np.abs(independently_mixed - a1)))
      replay_rows.append(err)
      np.testing.assert_allclose(independently_mixed, a1, rtol=1e-12, atol=1e-12)
      for arm, fid in [("a1_width", independently_mixed), ("a1_width_phase", independently_mixed * modulation[ranks[row]])]:
        np.testing.assert_allclose(export(fid + noise, basis), arrays[arm][row], rtol=0, atol=2e-7)
    if (row + 1) % 256 == 0:
      print(f"[prepare] native paired exports {row+1}/{n}", flush=True)
  for x in [*arrays.values(), clean]:
    x.flush()
    assert np.isfinite(x).all()
    np.testing.assert_allclose(np.sqrt(x[:, 0, 0] ** 2 + x[:, 0, 1] ** 2).max(axis=1), 1, atol=2e-7)
  assert len(set(ids[train]) & set(ids[val])) == 0 and len(set(ids)) == n
  np.savez_compressed(out / "metadata.npz", identities=ids, labels=labels, concentrations=truth,
      train_indices=train, val_indices=val, phase_indices=ranks, phase_fields=field, phase_coefficients=coefficients,
      native_basis=base, time_s=t, target_fwhm_hz=parameters["target_fwhm_hz"][ids],
      gaussian_share=parameters["gaussian_share"][ids])
  np.save(out / "clean_q_inputs.npy", clean_q)
  q_receipt = json.loads((ROOT / cfg["q_receipt"]).read_text())
  bank_path = Path(q_receipt["basis_artifact"]["path"])
  assert sha(bank_path) == q_receipt["basis_artifact"]["sha256"] and q_receipt["calibration_pass"]
  bank = np.load(bank_path)
  with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"),
          initializer=q_init, initargs=(bank["complex_bank"], bank["sigmas"])) as pool:
    fits = list(pool.map(q_worker, clean_q.reshape(-1, 2, 2048), chunksize=4))
  fractions = np.array([f["best"]["fractions"] for f in fits]).reshape(2, cfg["q_rows"], 5)
  corr = np.array([[np.corrcoef(fractions[a, :, j], labels[:cfg["q_rows"], j])[0, 1]
                    for j in range(5)] for a in range(2)])
  metrics = {"fraction_delta_rmse": float(np.sqrt(np.mean((fractions[1] - fractions[0]) ** 2))),
      "mean4_correlation_drop": float(np.mean(corr[0, :4] - corr[1, :4])),
      "gaba_correlation_drop": float(corr[0, 1] - corr[1, 1]),
      "optimizer_success": float(np.mean([f["best"]["success"] for f in fits])),
      "multistart_spread_p90": float(np.percentile([f["fraction_rms_spread"] for f in fits], 90)),
      "correlations_before_after": corr.tolist()}
  gates = cfg["q_gates"]
  passed = all(metrics[k[:-4]] <= v if k.endswith("_max") else metrics[k[:-4]] >= v for k, v in gates.items())
  write(out / "q_preflight.json", {"passed": bool(passed), "metrics": metrics, "gates": gates,
      "recipient_identities": ids[:cfg["q_rows"]].tolist(), "fits": fits, "basis_sha256": sha(bank_path)})
  artifacts = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
  code_paths = [Path(__file__), ROOT / "mrsnet/ae_quantifier.py", ROOT / "mrsnet.py",
                ROOT / "models/cyclegan/peakshape_sim.py",
                ROOT / "models/cyclegan/GAN_check/analysis/probe_roi_physical_identifiability.py"]
  benchmark_path = ROOT / "data/benchmark" / cfg["benchmark_sequences"]
  write(out / "preflight.json", {"passed": bool(passed), "settings_sha256": sha(SETTINGS),
      "artifact_sha256": artifacts, "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code_paths},
      "input_sha256": {str(p): sha(p) for p in [recipe_path, ROOT / cfg["phase_bank"], ROOT / cfg["q_receipt"], benchmark_path]},
      "train_rows": len(train), "validation_rows": len(val), "independent_replay_max_errors": replay_rows,
      "original_A1_source_replay_max_errors": old_source_errors,
      "renderer_lineage": {"original_export": recipe_full["implementation_sha256"]["renderer"],
                           "verified_current": calibrated["implementation_hashes"]["renderer"]},
      "shared_noise_sha256": noise_hash.hexdigest(), "limitations": ["NAA full source acceptance incomplete",
      "single split/seed diagnostic", "historical benchmark preparation grouping incomplete"]})
  if not passed:
    raise RuntimeError("frozen Q source-protection gate failed; do not train")
  print("[prepare] PASS: matched sources ready for GPU training", flush=True)


def setup_training(cfg, out):
  import tensorflow as tf
  from mrsnet.cfg import Cfg
  Cfg.init(str(ROOT / "mrsnet.py"))
  Cfg.val.update(cfg["training_overrides"])
  Cfg.val["path_model"] = str(out / "models")
  gpus = tf.config.list_physical_devices("GPU")
  if len(gpus) != 1:
    raise RuntimeError(f"pilot requires one visible GPU, found {gpus}")
  for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
  tf.keras.utils.set_random_seed(cfg["model_seed"])
  return tf, Cfg


def model_folder(cfg, out, model, arm):
  return out / "models" / str(model) / str(cfg["batch_size"]) / str(cfg["epochs"]) / cfg["run_id"] / arm


def train_arm(cfg, out, arm):
  tf, Cfg = setup_training(cfg, out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  METABOLITES = json.loads((ROOT / cfg["source_recipe"]).read_text())["metabolites"]
  model = AutoencoderQuantifier(cfg["architecture"], METABOLITES, "megapress",
                                ["edit_off", "edit_on"], ["imaginary", "real"], "sum")
  model.seed = cfg["model_seed"]
  model.shuffle_seed = cfg["shuffle_seed"]
  folder = model_folder(cfg, out, model, arm)
  folder.mkdir(parents=True, exist_ok=False)
  meta = np.load(out / "metadata.npz")
  source = np.load(out / (arm + ".npy"), mmap_mode="r")
  clean = np.load(out / "clean_target.npy", mmap_mode="r")
  labels = meta["labels"]
  train, val = meta["train_indices"], meta["val_indices"]
  construct = model._construct
  initial_hashes = []

  def audited_construct(*args, **kwargs):
    construct(*args, **kwargs)
    h = hashlib.sha256()
    for weight in model.caeq.get_weights():
      h.update(np.ascontiguousarray(weight).tobytes())
    digest = h.hexdigest()
    initial_hashes.append(digest)
    path = out / "initial_weights.json"
    if path.exists():
      assert json.loads(path.read_text())["sha256"] == digest, "different initial model weights"
    else:
      write(path, {"sha256": digest, "seed": cfg["model_seed"]})
    write(folder / "initialization.json", {"sha256": digest, "tensorflow": tf.__version__, "seed": model.seed,
                                           "shuffle_seed": model.shuffle_seed, "gpu": str(tf.config.list_physical_devices("GPU"))})
  model._construct = audited_construct
  write(folder / "effective_config.json", Cfg.val)
  print(f"[train] arm={arm} GPU confirmed; rows={len(train)}/{len(val)} epochs={cfg['epochs']}", flush=True)
  d_score, v_score = model.train([source[train], clean[train], labels[train]],
      [source[val], clean[val], labels[val]], cfg["epochs"], cfg["batch_size"], str(folder),
      verbose=1, image_dpi=[], train_dataset_name=cfg["run_id"])
  model.save(str(folder))
  with open(folder / "caeq_history.csv") as stream:
    rows = list(csv.reader(stream))
  start = next(i for i, row in enumerate(rows) if row == ["History"])
  header, values = rows[start + 1], rows[start + 2:]
  assert len(values) == cfg["epochs"], "not all requested epochs completed"
  history = {k: [float(r[j]) for r in values] for j, k in enumerate(header)}
  write(folder / "completion.json", {"status": "trained", "arm": arm, "epochs_completed": len(values),
      "checkpoint_rule": "restore lowest validation sum-normalized q_mae", "best_epoch": int(np.argmin(history["val_q_mae"])) + 1,
      "initial_weight_hashes": initial_hashes, "train": {k: float(v) for k, v in d_score.items()},
      "validation": {k: float(v) for k, v in v_score.items()}, "history": history,
      "files_sha256": {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
  print(f"[train] completed {arm}: {folder}", flush=True)


def evaluate_arm(cfg, out, arm):
  _, Cfg = setup_training(cfg, out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  METABOLITES = json.loads((ROOT / cfg["source_recipe"]).read_text())["metabolites"]
  stub = AutoencoderQuantifier(cfg["architecture"], METABOLITES, "megapress", ["edit_off", "edit_on"], ["imaginary", "real"], "sum")
  folder = model_folder(cfg, out, stub, arm)
  assert (folder / "completion.json").exists()
  spec = importlib.util.spec_from_file_location("roi_shared_mrsnet_cli", ROOT / "mrsnet.py")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  module.benchmark(SimpleNamespace(model=str(folder), verbose=0, norm=cfg["benchmark_norm"],
      benchmark_sequences=cfg["benchmark_sequences"], exclude_recipes="", gradient=False))
  path = folder / "benchmark_all_max_quantify.csv"
  ids, labels, predictions = [], [], []
  with open(path) as stream:
    rows = list(csv.reader(stream))
  for i, row in enumerate(rows):
    if row and row[0].startswith("Spectrum: "):
      block = rows[i+1:i+6]
      assert [r[0] for r in block] == METABOLITES
      ids.append(row[0][len("Spectrum: "):])
      predictions.append([float(r[1]) for r in block])
      labels.append([float(r[2]) for r in block])
  assert len(ids) == cfg["benchmark_expected_rows"]
  assert np.isfinite(np.array(predictions)).all()
  err = np.mean(np.abs(np.array(predictions) - labels), axis=0)
  write(folder / "benchmark_receipt.json", {"arm": arm, "n_rows": len(ids), "ids": ids, "labels": labels,
      "mae_by_metabolite": dict(zip(METABOLITES, err.tolist(), strict=True)), "gaba_mae": float(err[1]),
      "mean4_mae": float(np.mean(err[:4])), "quantify_sha256": sha(path),
      "errors_json_sha256": sha(folder / "benchmark_all_max_concentration_errors.json")})


def run(cfg, out):
  pre = json.loads((out / "preflight.json").read_text())
  assert pre["passed"] and pre["settings_sha256"] == sha(SETTINGS)
  for name, digest in pre["artifact_sha256"].items():
    assert sha(out / name) == digest, "changed prepared artifact: " + name
  for name, digest in {**pre["code_sha256"], **pre["input_sha256"]}.items():
    path = ROOT / name
    if path.resolve() == Path(__file__).resolve() and (out / "prepare_producer.py").exists():
      path = out / "prepare_producer.py"
    assert sha(path) == digest, "changed bound preparation code/input: " + name
  launch_path = out / "training_launch.json"
  assert not launch_path.exists(), "do not overwrite a launched training receipt"
  write(launch_path, {"pid": os.getpid(), "started_unix": time.time(), "training_code_sha256": sha(__file__),
      "preflight_sha256": sha(out / "preflight.json"), "python": sys.executable,
      "preparation_producer_snapshot": "prepare_producer.py",
      "startup_fix": "read bound metabolite metadata without importing CPU preparation/PyTorch dependency"})
  for stage in ["train-arm", "evaluate-arm"]:
    for arm in cfg["arms"]:
      write(out / "status.json", {"status": "running", "stage": stage, "arm": arm, "pid": os.getpid(), "updated_unix": time.time()})
      subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stage", stage, "--arm", arm], cwd=ROOT, check=True)
  receipts = list((out / "models").rglob("benchmark_receipt.json"))
  result = {json.loads(p.read_text())["arm"]: json.loads(p.read_text()) for p in receipts}
  assert set(result) == set(cfg["arms"])
  for value in result.values():
    assert value["ids"] == result["a1_width"]["ids"] and value["labels"] == result["a1_width"]["labels"]
  write(out / "comparison.json", {"status": "complete_single_seed_diagnostic", "arms": result,
      "primary_phase_minus_width": {k: result["a1_width_phase"][k] - result["a1_width"][k] for k in ["gaba_mae", "mean4_mae"]},
      "preflight_sha256": sha(out / "preflight.json"), "limitations": pre["limitations"]})
  write(out / "status.json", {"status": "complete", "pid": os.getpid(), "completed_unix": time.time(), "comparison_sha256": sha(out / "comparison.json")})


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=["prepare", "run", "train-arm", "evaluate-arm"], required=True)
  parser.add_argument("--arm", choices=["sim_reference", "a1_width", "a1_width_phase"])
  args = parser.parse_args()
  cfg = json.loads(SETTINGS.read_text())
  out = ROOT / "outputs/roi_downstream" / cfg["run_id"]
  try:
    if args.stage == "prepare":
      prepare(cfg, out)
    elif args.stage == "run":
      run(cfg, out)
    else:
      assert args.arm
      {"train-arm": train_arm, "evaluate-arm": evaluate_arm}[args.stage](cfg, out, args.arm)
  except Exception:
    if out.exists():
      write(out / ("failure_" + args.stage + ("_" + args.arm if args.arm else "") + "_" + str(os.getpid()) + ".json"),
          {"status": "failed", "stage": args.stage, "arm": args.arm, "traceback": traceback.format_exc(), "time_unix": time.time()})
    raise


if __name__ == "__main__":
  main()
