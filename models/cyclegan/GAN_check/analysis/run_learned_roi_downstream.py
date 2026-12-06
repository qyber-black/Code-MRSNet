#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Frozen exploratory learned-linewidth pilot, using shared CAEQ and benchmark.

CPU renderer and GPU trainer run in separate environments. All generated state
is under outputs; neither the shared trainer nor the historical bank is edited.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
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
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write
from models.cyclegan.roi_sampler import make_codebook, draw_actions, normalized_action_rewards

SETTINGS = ROOT / "experiments/2026-10-roi-learned-perturbation-design/pilot_settings.json"
METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
ACQS = ["edit_off", "edit_on"]
COORDS = ["sample_rate", "omega", "center_ppm", "b0_shift_ppm"]


def bound_sources():
  return [Path(__file__), SETTINGS, SETTINGS.with_name("pilot_plan.md"),
          ROOT / "models/cyclegan/roi_sampler.py", ROOT / "models/cyclegan/peakshape_sim.py",
          ROOT / "models/cyclegan/GAN_check/analysis/audit_ppm_roi_mask_norm.py",
          ROOT / "models/cyclegan/GAN_check/analysis/run_roi_fixed_phase_downstream.py",
          ROOT / "models/nuisance_invariance/training.py",
          ROOT / "models/nuisance_invariance/objectives.py", ROOT / "models/nuisance_invariance/data.py",
          ROOT / "mrsnet/ae_quantifier.py", ROOT / "mrsnet/spectrum.py", ROOT / "mrsnet/basis.py",
          ROOT / "mrsnet/dataset.py", ROOT / "mrsnet.py", ROOT / "cfg.json", ROOT / "run-tfgpu.sh"]


def verify_binding(out, *, evaluation_only=False):
  receipt = json.loads((out / "launch.json").read_text())
  recovery = out / "evaluation_recovery_launch.json"
  if evaluation_only and recovery.exists():
    recovery = json.loads(recovery.read_text())
    assert sha(out / "launch.json") == recovery["original_launch_sha256"]
    own_name = str(Path(__file__).relative_to(ROOT))
    assert sha(out / "evaluation_producer_before_path_fix.py") == receipt["code_settings_sha256"][own_name]
    receipt["code_settings_sha256"][own_name] = recovery["evaluation_code_sha256"]
    for name, digest in recovery["inputs_sha256"].items():
      assert sha(Path(name)) == digest, "changed evaluation input: " + name
  for name, digest in receipt["code_settings_sha256"].items():
    if sha(ROOT / name) != digest:
      raise RuntimeError("changed frozen code/settings: " + name)
  preflight = out / "preflight.json"
  if preflight.exists():
    for name, digest in json.loads(preflight.read_text())["artifact_sha256"].items():
      if sha(out / name) != digest:
        raise RuntimeError("changed prepared artifact: " + name)


def prepare(cfg, out):
  from mrsnet.cfg import Cfg
  from mrsnet.dataset import Dataset
  from mrsnet.basis import Basis
  from models.nuisance_invariance.data import make_fold_assignments
  from models.cyclegan.peakshape_sim import load_fida_basis_time_domain
  from models.cyclegan.GAN_check.analysis.audit_ppm_roi_mask_norm import load_frozen_nuisance_source
  for key, hash_key in [("bank", "bank_sha256"), ("prior_receipt", "prior_sha256"),
                        ("clean_probe_receipt", "clean_probe_sha256")]:
    assert sha(ROOT / cfg[key]) == cfg[hash_key], "changed frozen input: " + key
  manifest = json.loads((ROOT / cfg["bank"]).with_suffix(".json").read_text())
  assert manifest["metabolites"] == METS and manifest["acquisitions"] == ACQS
  assert manifest["datatypes"] == ["imaginary", "real"]
  source = Path(manifest["sim_path"])
  old_receipt = json.loads((ROOT / cfg["prior_receipt"]).read_text())
  for path, digest in old_receipt["input_sha256"].items():
    assert sha(path) == digest, "changed original source: " + path
  Cfg.init(str(ROOT / "mrsnet.py"))
  print("[prepare] verified source hashes; exporting clean SIM", flush=True)
  ds = Dataset.load(str(source), force_clean=True)
  clean, labels = ds.export(metabolites=METS, acquisitions=ACQS, datatype=["imaginary", "real"],
                          n_fft_pts=2048, norm="sum", normalise=True, verbose=0)
  clean, labels = np.asarray(clean, np.float32), np.asarray(labels, np.float32)
  assert clean.shape == (10000, 2, 2, 2048) and labels.shape == (10000, 5)
  truth = np.asarray([[r[m] for m in METS] for r in ds.concentrations], np.float64)
  np.testing.assert_allclose(labels, truth / truth.sum(axis=1, keepdims=True), atol=1e-7, rtol=0)
  coordinates = np.empty((len(clean), 4), np.float64)
  ids = []
  for i, row in enumerate(ds.spectra):
    for j, key in enumerate(COORDS):
      assert getattr(row[ACQS[0]], key) == getattr(row[ACQS[1]], key)
      coordinates[i, j] = getattr(row[ACQS[0]], key)
    assert str(row[ACQS[0]].id) == str(row[ACQS[1]].id)
    ids.append(str(row[ACQS[0]].id))
  assert len(set(ids)) == len(clean)
  del ds
  folds = make_fold_assignments(len(clean), 5, cfg["fold_seed"])
  train, val = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
  inner = np.random.default_rng(cfg["split_seed"]).permutation(train)
  t = cfg["teacher_train_rows"]
  v = t + cfg["teacher_validation_rows"]
  teacher_train, teacher_val, generator = inner[:t], inner[t:v], inner[v:]
  assert len(generator) == cfg["generator_rows"]
  sets = [set(x.tolist()) for x in (teacher_train, teacher_val, generator, val)]
  assert all(not sets[i] & sets[j] for i in range(4) for j in range(i))
  base = load_fida_basis_time_domain(METS)
  obj = Basis(metabolites=METS, source="fid-a-2d", manufacturer="siemens", omega=123.23,
              linewidth=2.0, pulse_sequence="megapress", sample_rate=2000, samples=4096
              ).setup(Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])
  native = np.stack([[obj.spectra[m][a].get_t()[0] for m in METS] for a in ACQS])
  np.save(out / "clean.npy", clean)
  np.savez_compressed(out / "metadata.npz", labels=labels, truth=truth, coordinates=coordinates,
      identities=np.asarray(ids), train=train, val=val, teacher_train=teacher_train, teacher_val=teacher_val,
      generator=generator, native_basis=native,
      codebook=make_codebook(cfg["width_cap_extra_hz"], cfg["codebook_seed"]))
  write(out / "basis.json", {"metabolites": list(base.metabolites),
      "base_lorentz_fwhm_hz": base.base_lorentz_fwhm_hz,
      "component_scales": {a: [float(obj.spectra[m][a].scale) for m in METS] for a in ACQS}})
  frozen = load_frozen_nuisance_source(ROOT / "outputs/roi_design/roi_randomization_paired_nuisance_original.py")
  prior = frozen.NuisancePrior(**manifest["prior"])
  rng = np.random.default_rng(manifest["seed"])
  bank = np.load(ROOT / cfg["bank"], mmap_mode="r")
  draws, states = [], []
  for i in range(len(clean)):
    for k in range(2):
      draw = frozen.sample_nuisance(prior, rng)
      if k == 1:
        draws.append(asdict(draw))
        states.append(rng.bit_generator.state)
      replay = frozen.apply_paired_nuisance(clean[i], draw, rng, baseline_knots=prior.baseline_knots)
      assert np.array_equal(replay, bank[i, k]), f"historical replay mismatch row={i} view={k}"
    if (i + 1) % 1000 == 0:
      print(f"[prepare] exact old-bank replay {i+1}/10000", flush=True)
  write(out / "draws.json", {"draws": draws, "states": states, "baseline_knots": prior.baseline_knots})
  files = [out / p for p in ("clean.npy", "metadata.npz", "basis.json", "draws.json")]
  write(out / "preflight.json", {"passed": True, "full_bank_exact_rows": len(clean),
      "full_bank_exact_views": len(clean) * 2, "train_rows": len(train), "validation_rows": len(val),
      "teacher_train_rows": t, "teacher_validation_rows": v-t, "generator_rows": len(generator),
      "disjoint_inner_and_outer": True, "source_sha256": old_receipt["input_sha256"],
      "artifact_sha256": {p.name: sha(p) for p in files},
      "source_scope": "identity replay only; previous noisy/NAA source limitations remain"})
  print("[prepare] PASS full-bank exact replay and frozen splits", flush=True)


def physical_factory(out):
  from models.cyclegan.peakshape_sim import BasisTimeDomain, identity_peakshape_parameters, render_megapress_batch
  from models.cyclegan.GAN_check.analysis.audit_ppm_roi_mask_norm import pack, load_frozen_nuisance_source
  meta = np.load(out / "metadata.npz")
  clean = np.load(out / "clean.npy", mmap_mode="r")
  info = json.loads((out / "basis.json").read_text())
  draws = json.loads((out / "draws.json").read_text())
  frozen = load_frozen_nuisance_source(ROOT / "outputs/roi_design/roi_randomization_paired_nuisance_original.py")
  base = BasisTimeDomain(metabolites=tuple(METS), acquisitions=dict(zip(ACQS, meta["native_basis"])),
      **dict(zip(COORDS, meta["coordinates"][0])), base_lorentz_fwhm_hz=info["base_lorentz_fwhm_hz"])

  def physical(row, action):
    if action == 0:
      native = clean[row]
    else:
      local = replace(base, **dict(zip(COORDS, meta["coordinates"][row])))
      params = identity_peakshape_parameters(1, 5)
      params["target_fwhm_hz"][:] = meta["codebook"][action]
      native = pack(render_megapress_batch(meta["truth"][[row]], local, params,
                                          n_freqs=2048, normalise=True), ACQS)[0]
    rng = np.random.default_rng()
    rng.bit_generator.state = draws["states"][row]
    return frozen.apply_paired_nuisance(native, frozen.NuisanceDraw(**draws["draws"][row]), rng,
                                        baseline_knots=draws["baseline_knots"])
  return physical


def candidates(cfg, out):
  meta = np.load(out / "metadata.npz")
  physical = physical_factory(out)
  ids = meta["generator"]
  array = np.lib.format.open_memmap(out / "candidates.npy", mode="w+", dtype="float32",
                                    shape=(len(ids), 16, 2, 2, 2048))
  old = np.load(ROOT / cfg["bank"], mmap_mode="r")
  for j, row in enumerate(ids):
    for action in range(16):
      array[j, action] = physical(row, action)
    assert np.array_equal(array[j, 0], old[row, 1])
    assert np.isfinite(array[j]).all()
    if (j+1) % 100 == 0:
      print(f"[candidates] {j+1}/{len(ids)} rows x16 actions", flush=True)
  array.flush()
  write(out / "candidates_receipt.json", {"rows": len(ids), "actions": 16,
      "outer_validation_seen": False, "sha256": sha(out / "candidates.npy"),
      "identities": ids.tolist(), "identity_actions_exact": True})


def gpu_setup(cfg):
  import tensorflow as tf
  from mrsnet.cfg import Cfg
  Cfg.init(str(ROOT / "mrsnet.py"))
  Cfg.val.update({"caeq_weight_ae": cfg["reconstruction_weight"],
      "caeq_weight_q_start": cfg["quantification_weight_start"],
      "caeq_weight_q": cfg["quantification_weight_target"],
      "caeq_weight_ramp_warmup_epochs": cfg["warmup_epochs"], "caeq_weight_ramp": True})
  gpus = tf.config.list_physical_devices("GPU")
  if len(gpus) != 1:
    raise RuntimeError(f"exactly one GPU required, found {gpus}")
  tf.config.experimental.set_memory_growth(gpus[0], True)
  print(f"[GPU] TensorFlow {tf.__version__} {gpus}", flush=True)
  return tf, Cfg


def weights_sha(model):
  h = hashlib.sha256()
  for weight in model.get_weights():
    h.update(str(weight.shape).encode())
    h.update(str(weight.dtype).encode())
    h.update(np.ascontiguousarray(weight).tobytes())
  return h.hexdigest()


def train(cfg, out, arm):
  tf, Cfg = gpu_setup(cfg)
  from models.nuisance_invariance.training import build_quantifier, train_arm, publish_benchmark_link
  meta = np.load(out / "metadata.npz")
  teacher = arm == "teacher"
  seed = cfg["teacher_seed"] if teacher else cfg["model_seed"]
  epochs = cfg["teacher_epochs"] if teacher else cfg["epochs"]
  model = build_quantifier((2, 2, 2048), seed=seed)
  folder = out / arm
  folder.mkdir(exist_ok=False)
  initial = weights_sha(model.caeq)
  if not teacher:
    prior = out / "downstream_initialization.json"
    if prior.exists():
      assert json.loads(prior.read_text())["sha256"] == initial
    else:
      write(prior, {"sha256": initial, "seed": seed})
  write(folder / "initialization.json", {"sha256": initial, "seed": seed, "tensorflow": tf.__version__,
      "gpu": str(tf.config.list_physical_devices("GPU")), "shuffle_seed": seed})
  write(folder / "effective_config.json", Cfg.val)
  if teacher or arm == "B":
    path = ROOT / cfg["bank"]
  else:
    receipt = json.loads((out / "export_receipt.json").read_text())
    path = out / (arm + ".npy")
    assert receipt["passed"] and sha(path) == receipt["banks_sha256"][arm]
  bank = np.load(path, mmap_mode="r")
  fit, val = (meta["teacher_train"], meta["teacher_val"]) if teacher else (meta["train"], meta["val"])
  print(f"[train] {arm} rows={len(fit)}/{len(val)} epochs={epochs} initial={initial}", flush=True)
  history = train_arm(model, arm="randomized_erm", clean=np.load(out / "clean.npy", mmap_mode="r"),
      concentrations=meta["labels"], views=bank, train_indices=fit, validation_indices=val,
      output_dir=folder, epochs=epochs, batch_size=cfg["batch_size"], lambda_counterfactual=0,
      seed=seed, restore_best_validation=True)
  assert len(history["loss"]) == epochs and np.isfinite(history["loss"]).all()
  selection = json.loads((folder / "selection.json").read_text())
  link = None if teacher else publish_benchmark_link(folder, benchmark_root=out / "model_links",
      experiment_id=cfg["run_id"], arm=arm, fold=0, batch_size=cfg["batch_size"], epochs=epochs)
  write(folder / "completion.json", {"status": "trained", "epochs_completed": epochs,
      "selection": selection, "benchmark_link": str(link) if link else None,
      "checkpoint_sha256": {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
  print(f"[train] completed {arm}: {selection}", flush=True)


def sampler(cfg, out):
  tf, _ = gpu_setup(cfg)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from models.nuisance_invariance.training import predict_views
  from models.cyclegan.roi_sampler import build_sampler
  teacher = AutoencoderQuantifier.load(out / "teacher")
  frozen_hash = weights_sha(teacher.caeq)
  meta = np.load(out / "metadata.npz")
  raw = np.load(out / "candidates.npy", mmap_mode="r")
  assert sha(out / "candidates.npy") == json.loads((out / "candidates_receipt.json").read_text())["sha256"]
  ids = meta["generator"]
  pred = predict_views(teacher.caeq, raw, batch_size=8)
  squared = np.square(pred[:, :, 1] - meta["labels"][ids, None, 1])
  rewards = normalized_action_rewards(squared)
  assert np.isfinite(rewards).all()
  net = build_sampler(cfg["sampler_seed"])
  initial = [w.copy() for w in net.get_weights()]
  optimizer = tf.keras.optimizers.Adam(cfg["sampler_lr"])
  x = tf.constant(meta["labels"][ids])
  r = tf.constant(rewards)
  rng = np.random.default_rng(cfg["sampler_seed"])

  def terms(logits, reward):
    logp = tf.nn.log_softmax(logits)
    p = tf.exp(logp)
    er = tf.reduce_mean(tf.reduce_sum(p * reward, axis=1))
    kl = tf.reduce_mean(tf.reduce_sum(p * (logp + np.log(16.0)), axis=1))
    return er, kl

  @tf.function
  def step(indices):
    with tf.GradientTape() as tape:
      er, kl = terms(net(tf.gather(x, indices), training=True), tf.gather(r, indices))
      loss = -er + cfg["uniform_kl_weight"] * kl
    gradients = tape.gradient(loss, net.trainable_variables)
    for grad in gradients:
      tf.debugging.assert_all_finite(grad, "nonfinite sampler gradient")
    optimizer.apply_gradients(zip(gradients, net.trainable_variables))
    return loss

  trace = []
  for iteration in range(cfg["sampler_steps"] + 1):
    if iteration:
      step(rng.integers(0, len(ids), cfg["sampler_batch"]))
    if iteration % 50 == 0 or iteration == cfg["sampler_steps"]:
      er, kl = terms(net(x, training=False), r)
      row = {"step": iteration, "expected_reward": float(er), "kl_uniform": float(kl),
             "entropy": float(np.log(16.0) - kl)}
      trace.append(row)
      print(f"[sampler] {row}", flush=True)
  train = meta["train"]
  probability = tf.nn.softmax(net(meta["labels"][train], training=False)).numpy()
  actions = draw_actions(probability, cfg["draw_seed"])
  control = np.random.default_rng(cfg["control_seed"]).permutation(actions)
  delta = float(np.sqrt(sum(np.sum((a-b)**2) for a, b in zip(net.get_weights(), initial))))
  assert delta > 0 and frozen_hash == weights_sha(teacher.caeq)
  assert np.array_equal(np.bincount(actions, minlength=16), np.bincount(control, minlength=16))
  net.save(out / "sampler.keras")
  np.savez_compressed(out / "sampler.npz", probabilities=probability, D_actions=actions, C_actions=control,
      train_indices=train, generator_indices=ids, rewards=rewards, teacher_predictions=pred)
  write(out / "sampler_receipt.json", {"status": "trained", "steps": cfg["sampler_steps"],
      "parameter_count": net.count_params(), "weight_change_l2": delta, "trace": trace,
      "frozen_teacher_before_after_sha256": frozen_hash, "action_counts": np.bincount(actions, minlength=16).tolist(),
      "generator_rows": len(ids), "outer_validation_seen": False, "benchmark_seen": False,
      "scope": "learned finite-support joint linewidth assignment; not free-waveform/real-domain learning",
      "keras_sha256": sha(out / "sampler.keras"), "data_sha256": sha(out / "sampler.npz")})


def export_banks(cfg, out):
  meta = np.load(out / "metadata.npz")
  draws = np.load(out / "sampler.npz")
  assert sha(out / "sampler.npz") == json.loads((out / "sampler_receipt.json").read_text())["data_sha256"]
  physical = physical_factory(out)
  old = np.load(ROOT / cfg["bank"], mmap_mode="r")
  train, val = meta["train"], meta["val"]
  assert np.array_equal(train, draws["train_indices"])
  assert np.array_equal(np.sort(draws["C_actions"]), np.sort(draws["D_actions"]))
  checks = {}
  for arm in ("C", "D"):
    target = np.lib.format.open_memmap(out / (arm + ".npy"), mode="w+", dtype="float32", shape=old.shape)
    target[:] = old
    dose = []
    for j, row in enumerate(train):
      target[row, 1] = physical(row, int(draws[arm + "_actions"][j]))
      dose.append(float(np.sqrt(np.mean((target[row, 1] - old[row, 1])**2))))
      assert np.isfinite(target[row, 1]).all()
      if (j + 1) % 1000 == 0:
        print(f"[export] {arm} {j+1}/8000", flush=True)
    target.flush()
    assert np.array_equal(target[:, 0], old[:, 0]) and np.array_equal(target[val], old[val])
    checks[arm] = {"anchor_exact": True, "common_validation_exact": True,
        "spectral_rms_dose_mean": float(np.mean(dose)), "spectral_rms_dose_p10_p50_p90": np.percentile(dose, [10,50,90]).tolist()}
  write(out / "export_receipt.json", {"passed": True, "checks": checks,
      "joint_action_multiset_exact": True, "labels_unchanged": True,
      "banks_sha256": {arm: sha(out / (arm + ".npy")) for arm in ("C", "D")},
      "limitations": ["equal widths do not imply equal spectral RMS dose", "nonROI tails and shared normalization change",
                       "clean synthetic native tests do not establish noisy/real source safety"]})


def evaluate(cfg, out):
  _, Cfg = gpu_setup(cfg)
  Cfg.val["image_dpi"] = []
  # Shared benchmark writes through path_model, not the loaded model folder.
  Cfg.val["path_model"] = str(out / "model_links")
  assert all((out / arm / "completion.json").exists() for arm in cfg["arms"])
  spec = importlib.util.spec_from_file_location("learned_roi_shared_mrsnet_cli", ROOT / "mrsnet.py")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  results = {}
  for arm in cfg["arms"]:
    folder = out / arm
    link = json.loads((folder / "completion.json").read_text())["benchmark_link"]
    results[arm] = {}
    for norm in cfg["benchmark_norms"]:
      print(f"[benchmark] {arm} norm={norm}", flush=True)
      module.benchmark(SimpleNamespace(model=link, verbose=0, norm=norm,
          benchmark_sequences=cfg["benchmark_sequences"], exclude_recipes="", gradient=False))
      path = folder / f"benchmark_all_{norm}_quantify.csv"
      rows = list(csv.reader(path.open()))
      identities, labels, predictions = [], [], []
      for i, row in enumerate(rows):
        if row and row[0].startswith("Spectrum: "):
          block = rows[i+1:i+6]
          assert [r[0] for r in block] == METS
          identities.append(row[0][10:])
          predictions.append([float(r[1]) for r in block])
          labels.append([float(r[2]) for r in block])
      assert len(identities) == cfg["benchmark_expected_rows"]
      errors_path = folder / f"benchmark_all_{norm}_concentration_errors.json"
      official = json.loads(errors_path.read_text())
      full_predictions, full_labels = np.asarray(official["predicted"]), np.asarray(official["true"])
      assert official["norm"] == norm
      assert full_predictions.shape == full_labels.shape == (cfg["benchmark_expected_rows"], 5)
      np.testing.assert_allclose(predictions, full_predictions, rtol=0, atol=5.1e-7)
      np.testing.assert_allclose(labels, full_labels, rtol=0, atol=5.1e-7)
      err = np.abs(full_predictions - full_labels)
      assert np.isfinite(err).all()
      mae = err.mean(axis=0)
      official_mean = float(official["total"]["abserror"]["mean"])
      np.testing.assert_allclose(err.mean(), official_mean, rtol=0, atol=1e-12)
      results[arm][norm] = {"ids": identities, "labels": full_labels.tolist(), "n_rows": len(identities),
          "mae_by_metabolite": dict(zip(METS, mae.tolist())), "gaba_mae": float(mae[1]),
          "mean4_mae": float(mae[:4].mean()), "mean5_mae": official_mean,
          "metric_source": "official total.abserror.mean; full-precision JSON verified against CSV",
          "quantify_sha256": sha(path), "errors_json_sha256": sha(errors_path)}
    write(folder / "benchmark_receipt.json", results[arm])
  contrasts = {}
  for norm in cfg["benchmark_norms"]:
    base = results["B"][norm]
    assert all(results[a][norm]["ids"] == base["ids"] and results[a][norm]["labels"] == base["labels"] for a in ("C", "D"))
    contrasts[norm] = {}
    for control in ("B", "C"):
      d, c = results["D"][norm], results[control][norm]
      contrasts[norm]["D_minus_" + control] = {k: d[k]-c[k] for k in ("gaba_mae", "mean4_mae", "mean5_mae")}
      contrasts[norm]["D_minus_" + control]["per_metabolite"] = {m: d["mae_by_metabolite"][m]-c["mae_by_metabolite"][m] for m in METS}
  primary = contrasts["max"]
  passes = all(all(primary["D_minus_"+c][k] <= 0 for k in ("gaba_mae", "mean4_mae", "mean5_mae")) and
               all(primary["D_minus_"+c]["per_metabolite"][m] <= 0 for m in ("NAA", "Glu")) for c in ("B", "C"))
  write(out / "comparison.json", {"status": "complete_single_fold_seed_exploratory", "arms": results,
      "contrasts": contrasts, "descriptive_screening_direction_pass": passes,
      "limitations": ["one fold/seed only, not replication or significance", "historically explored benchmark",
          "D-C tests conditional assignment beyond D-derived marginals", "no noisy/real source acceptance claim"]})


def run(cfg, out):
  # B starts first to obtain a current downstream baseline, not an old score.
  stages = [("prepare", None), ("train", "B"), ("train", "teacher"), ("candidates", None),
            ("sampler", None), ("export", None), ("train", "C"), ("train", "D"), ("evaluate", None)]
  gpu_stages = {"train", "sampler", "evaluate"}
  for stage, arm in stages:
    verify_binding(out)
    name = stage + ("_" + arm if arm else "")
    command = [str(ROOT / "run-tfgpu.sh")] if stage in gpu_stages else [str(ROOT / ".venv/bin/python")]
    command += [str(Path(__file__).resolve()), "--stage", stage]
    if arm:
      command += ["--arm", arm]
    with (out / (name + ".log")).open("x") as stream:
      child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
      write(out / "status.json", {"status": "running", "stage": stage, "arm": arm,
          "supervisor_pid": os.getpid(), "child_pid": child.pid, "log": name + ".log", "updated_unix": time.time()})
      code = child.wait()
    if code:
      raise RuntimeError(f"stage {name} failed exit={code}; see {name}.log")
  write(out / "status.json", {"status": "complete", "supervisor_pid": os.getpid(), "completed_unix": time.time(),
      "comparison_sha256": sha(out / "comparison.json")})


def launch(cfg, out):
  if not (ROOT / "outputs").is_symlink() or not os.path.ismount("/media/jiayuxu/data"):
    raise RuntimeError("expected outputs symlink and mounted data drive")
  out.mkdir(parents=True, exist_ok=False)
  write(out / "settings.json", cfg)
  (out / "plan.md").write_bytes(SETTINGS.with_name("pilot_plan.md").read_bytes())
  hashes = {str(p.relative_to(ROOT)): sha(p) for p in bound_sources()}
  receipt = {"pid": None, "session_pid": None, "started_unix": time.time(),
      "code_settings_sha256": hashes, "settings_sha256": sha(SETTINGS),
      "scope": "authorized exploratory teacher/sampler and matched B/C/D downstream", "benchmark_before_generator": False}
  write(out / "launch.json", receipt)
  with (out / "pipeline.log").open("x") as stream:
    child = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(Path(__file__).resolve()), "--stage", "run"],
        cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    receipt.update(pid=child.pid, session_pid=child.pid)
    write(out / "launch.json", receipt)
  print(f"launched pid={child.pid} output={out}", flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=["launch", "run", "prepare", "candidates", "train", "sampler", "export", "evaluate"])
  parser.add_argument("--arm", choices=["B", "C", "D", "teacher"])
  args = parser.parse_args()
  cfg = json.loads(SETTINGS.read_text())
  out = ROOT / "outputs/roi_downstream" / cfg["run_id"]
  try:
    if args.stage == "launch":
      launch(cfg, out)
    else:
      # Launch writes the binding before the first expensive child stage.
      verify_binding(out, evaluation_only=args.stage == "evaluate")
      if args.stage == "train":
        assert args.arm
        train(cfg, out, args.arm)
      else:
        {"run": run, "prepare": prepare, "candidates": candidates, "sampler": sampler,
         "export": export_banks, "evaluate": evaluate}[args.stage](cfg, out)
  except Exception:
    if out.exists():
      failure = {"status": "failed", "stage": args.stage, "arm": args.arm,
                 "pid": os.getpid(), "traceback": traceback.format_exc(), "time_unix": time.time()}
      write(out / f"failure_{args.stage}_{args.arm or 'all'}_{os.getpid()}.json", failure)
      if args.stage == "run":
        current = json.loads((out / "status.json").read_text()) if (out / "status.json").exists() else {}
        current.update(status="failed", failure=failure)
        write(out / "status.json", current)
    raise


if __name__ == "__main__":
  main()
