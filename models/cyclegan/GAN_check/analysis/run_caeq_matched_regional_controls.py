#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Full-band CAEQ RMS-matched Gaussian outer-band control at the matched divisor.

The Synthetic_outer arm keeps the Paste texture inside the reference windows and
replaces the Paste residual outside them by a centred Gaussian residual with the
per-spectrum RMS of that residual. It is the FCNN Synthetic_outer bank of
fcnn_matched_regional_controls_20261127_v2, rebuilt here with the same function
and seed and checked byte for byte against the released bank, then trained as
full-band CAEQ with the clean targets, labels, splits, seeds, initial weights
and phantom inputs of caeq_midl_matched_scaling_20261125_v1. The optional
Texture_only arm (Paste inside, Simulation outside) is built the same way.

Stages: freeze (rebuild, verify and pin the banks), queue (CAEQ fits and
official phantom evaluation on GPUs), analyse (paired bootstrap over ten
phantom experiments and three blocks against the released CAEQ arms) and
validate (the analysis on released fits only, substituting an existing arm for
each new one, to check the bootstrap replays the released tensors).
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import audit_roi_window_width_curve as audit
from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as statistics
from models.cyclegan.GAN_check.analysis import run_fcnn_matched_regional_controls as regional
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import hardlink_or_copy
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / "outputs/cycle_gan_run"
WIDTH = RUNS / "roi_window_width_curve_20261117_v1"
CAEQ = RUNS / "caeq_midl_matched_scaling_20261125_v1"
FCNN = RUNS / "fcnn_midl_followup_20261124_v1"
REGIONAL = RUNS / "fcnn_matched_regional_controls_20261127_v2"
FULLBAND = RUNS / "fcnn_fullband_controls_20261118_v1"
DONOR_FREE = RUNS / "donor_free_roi_controls_20261116_v1"
EXPERIMENTS = ROOT / "outputs/analysis/midl_phantom_experiment_bootstrap_20261127/v1"
DEFAULT_ROOT = RUNS / "caeq_matched_regional_controls_20261130_v1"
WORKER = "models.cyclegan.GAN_check.analysis.run_roi_single_window_width"
BLOCKS = ("block01", "block02", "block03")
REPEATS = (1, 2, 3, 4, 5)
METRICS = ("5met", *mi.METABOLITES)
OFFICIAL = "benchmark_all_max_concentration_errors.json"
QUANTIFIED = "benchmark_all_max_quantify.csv"
ARMS = {
    "Synthetic_outer": "Paste inside the reference windows, Simulation plus RMS-matched centred Gaussian residual outside",
    "Texture_only": "Paste inside the reference windows, Simulation outside",
}
CONTROLS = ("Simulation", "Paste", "CycleGAN")
CONTRASTS = {
    "Synthetic_outer": (("Synthetic_outer", "Simulation"), ("Paste", "Synthetic_outer"),
                        ("CycleGAN", "Synthetic_outer")),
    "Texture_only": (("Texture_only", "Simulation"), ("Paste", "Texture_only"),
                     ("Synthetic_outer", "Texture_only")),
}
FILES = {
    "spectrum": "banks/A_input.npy",
    "target": "banks/full_target.npy",
    "labels": "banks/labels_sum.npy",
    "phantom": "banks/benchmark_input.npy",
    "membership": "membership_labels.npz",
    "native": "benchmark_native.npz",
}


def require(condition, message):
  if not condition:
    raise ValueError(message)


def rel(path):
  """Repository-relative form of a path, also for paths resolved through outputs/."""
  path = Path(path).absolute()
  for base, prefix in (((ROOT / "outputs").resolve(), Path("outputs")), (ROOT, Path("."))):
    if path.is_relative_to(base):
      return str(prefix / path.relative_to(base))
  raise ValueError(f"path outside the repository: {path}")


def at(path):
  path = Path(path)
  return path if path.is_absolute() else ROOT / path


def bind(bindings, path, expected=None):
  digest = sha(at(path))
  if expected is not None:
    require(digest == expected, f"changed frozen file: {path}")
  bindings[rel(at(path))] = digest
  return digest


def verify(bindings):
  for path, digest in bindings.items():
    require(sha(at(path)) == digest, f"changed frozen file: {path}")


def code_hashes(*modules):
  paths = [Path(m.__file__).resolve() for m in (mi, matched, width, audit, regional, statistics, *modules)]
  paths += [ROOT / p for p in ("run-tfgpu.sh", "cfg.json", "mrsnet/ae_quantifier.py", "mrsnet/analyse.py",
                               "mrsnet/fcnn.py", "mrsnet/train.py", "mrsnet/cfg.py")]
  return {rel(p): sha(p) for p in paths if p.is_file()}


def block_seeds(block):
  """Seed record of a block: five matched quantifier seeds of the released FCNN/CAEQ arms."""
  fcnn_launch = matched.read(REGIONAL / "launch.json")
  seeds = fcnn_launch["cells"][f"{block}/Synthetic_outer"]["seeds"]
  record = dict(matched.read(DONOR_FREE / "launch.json")["blocks"][block]["block"])
  for role in ("initialisation", "shuffle"):
    key = f"quantifier_{role}_seeds"
    require(len(seeds[role]) == len(REPEATS) and seeds[role][:len(record[key])] == record[key],
            f"{block}: quantifier {role} seeds disagree between released runs")
    record[key] = list(seeds[role])
  require(record["id"] == block, f"{block}: wrong block record")
  return record


def caeq_fits():
  """Released CAEQ fits and their official score hashes, bound to the analysis receipt."""
  receipt = matched.read(CAEQ / "analysis/receipt.json")
  summary_path = CAEQ / "analysis/summary.json"
  require(receipt["status"] == "COMPLETE", "unaccepted CAEQ matched-scaling analysis")
  for name in ("paired_contrasts.csv", "series_block_errors.npz"):
    require(sha(CAEQ / "analysis" / name) == receipt["output_sha256"][name], f"changed CAEQ analysis {name}")
  # The released summary.json no longer matches its receipt (rewritten on release).
  # Each fit used below is instead bound through its official score file hash,
  # which the analyses re-derive from the official predictions.
  summary = matched.read(summary_path)
  require(summary["status"] == "MIDL_CAEQ_MATCHED_SCALING_AUDIT_PASS", "CAEQ matched scaling not audited")
  return summary["fits"], {rel(CAEQ / "analysis/receipt.json"): sha(CAEQ / "analysis/receipt.json"),
                           rel(summary_path): sha(summary_path)}


def control_folder(block, arm, q):
  if arm == "Simulation":
    return WIDTH / block / "FULL/CAEQ" / f"Q{q}" / "A"
  return CAEQ / block / arm / "CAEQ" / f"Q{q}" / "A"


def expected_initial_weights(fits, block):
  expected = {}
  for q in REPEATS:
    digests = {fits[f"{block}/{arm}/Q{q}"]["initial_weights_sha256"] for arm in CONTROLS}
    require(len(digests) == 1, f"{block}/Q{q}: released CAEQ arms differ in initial weights")
    expected[f"Q{q}"] = digests.pop()
  return expected


def place(source, destination):
  destination.parent.mkdir(parents=True, exist_ok=True)
  return hardlink_or_copy(source, destination)


def write_arm(root, block, arm, spectrum, record, expected, sources, inputs, extra):
  """Write one CAEQ arm folder in the layout read by run_roi_single_window_width.worker."""
  out = root / block / arm
  (out / "banks").mkdir(parents=True)
  links = {"A_input.npy": "constructed"}
  os.replace(spectrum, out / FILES["spectrum"])
  for key in ("target", "labels", "phantom", "membership", "native"):
    links[Path(FILES[key]).name] = place(WIDTH / block / "FULL" / FILES[key], out / FILES[key])
  bank_hashes = {p.name: sha(p) for p in sorted((out / "banks").iterdir())}
  acceptance = out / "suite_export_acceptance.json"
  write(acceptance, {"status": "CAEQ_MATCHED_REGIONAL_BANKS_ACCEPTED", "block": block, "arm": arm,
                     "rows": 10000, "benchmark_rows": 144, "artifact_sha256": bank_hashes, **extra})
  for q in REPEATS:
    write(out / f"Q{q}_initial_weights.json", {
        "sha256": expected[f"Q{q}"], "seed": record["quantifier_initialisation_seeds"][q - 1],
        "shuffle_seed": record["quantifier_shuffle_seeds"][q - 1]})
  bound = dict(inputs)
  for name in FILES.values():
    bound[rel(out / name)] = sha(out / name)
  for q in REPEATS:
    bound[rel(out / f"Q{q}_initial_weights.json")] = sha(out / f"Q{q}_initial_weights.json")
  bound[rel(acceptance)] = sha(acceptance)
  bound[rel(root / "launch.json")] = sha(root / "launch.json")
  write(out / "launch.json", {
      "status": "CAEQ_MATCHED_REGIONAL_ARM_FROZEN", "block": record, "arm": arm, "condition": ARMS.get(arm, arm),
      "expected_initial_weight_sha256": expected, "CAEQ": {
          "architecture": mi.CAEQ_ARCH, "epochs": 200, "batch_size": 16, "overrides": mi.CAEQ_OVERRIDES,
          "loss_weights": {"ae": 1.0, "q": 0.1}, "dtype": "float32", "AMP": False},
      "baseline": rel(WIDTH / block / "FULL"), "links": links,
      "source_sha256": sources, "input_sha256": bound,
  })
  matched.binding(out)
  return out


def freeze(root, blocks, texture_only):
  require(root.is_relative_to((ROOT / "outputs").resolve()) and not root.exists(),
          "choose a new run directory under outputs/")
  arms = ("Synthetic_outer", "Texture_only") if texture_only else ("Synthetic_outer",)
  previous = matched.read(REGIONAL / "launch.json")
  fits, inputs = caeq_fits()
  bind(inputs, REGIONAL / "launch.json")
  bind(inputs, DONOR_FREE / "launch.json")
  fullband = matched.read(FULLBAND / "launch.json")
  bind(inputs, FULLBAND / "launch.json")
  sources = code_hashes() | {rel(Path(__file__).resolve()): sha(Path(__file__).resolve())}
  require(previous["synthetic_rng"].startswith(f"NumPy default_rng([{regional.NOISE_SEED}"),
          "released Synthetic_outer bank used a different noise seed")
  root.mkdir(parents=True)
  n_fits = len(blocks) * len(REPEATS) * len(arms)
  write(root / "launch.json", {
      "protocol": "Full-band CAEQ regional augmentation controls at the matched FCNN divisor",
      "primary_endpoint": "Official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "arms": {arm: ARMS[arm] for arm in arms}, "controls": CONTROLS, "blocks": blocks, "repeats": REPEATS,
      "contrasts": [c for arm in arms for c in CONTRASTS[arm]], "new_fits": n_fits,
      "reused_fits": len(blocks) * len(REPEATS) * len(CONTROLS),
      "construction": "run_fcnn_matched_regional_controls.build_banks on the released Simulation and Paste_e banks",
      "synthetic_rng": previous["synthetic_rng"], "statistical_protocol":
          "10 phantom experiments and 3 training blocks, 10000 frozen paired draws, seeds averaged within block",
      "source_sha256": sources, "upstream_sha256": inputs,
  })
  bank_audit = {}
  for block in blocks:
    sim = previous["cells"][f"{block}/Synthetic_outer"]
    record = block_seeds(block)
    expected = expected_initial_weights(fits, block)
    full_cell = fullband["cells"][f"{block}/FullEmpirical"]
    sim_path = WIDTH / block / "FULL" / FILES["spectrum"]
    paste_path = FCNN / block / "Paste_e_input.npy"
    require(rel(sim_path) == full_cell["paths"]["spectrum"], f"{block}: Simulation bank moved")
    block_inputs = dict(inputs)
    bind(block_inputs, sim_path, full_cell["sha256"]["spectrum"])
    bind(block_inputs, paste_path, previous["upstream_sha256"][rel(paste_path)])
    for key in ("labels", "membership", "native", "phantom"):
      bind(block_inputs, sim["paths"][key], sim["sha256"][key])
      require(rel(WIDTH / block / "FULL" / FILES[key]) == sim["paths"][key], f"{block}: {key} moved")
    bind(block_inputs, WIDTH / block / "FULL" / FILES["target"])
    for q in REPEATS:
      for arm in CONTROLS:
        folder = control_folder(block, arm, q)
        bind(block_inputs, folder / OFFICIAL, fits[f"{block}/{arm}/Q{q}"]["official_JSON_sha256"])
    # Rebuild all three FCNN regional banks with the released function and seed.
    stage = root / "construction"
    (stage / block).mkdir(parents=True)
    paths, bank_audit[block] = regional.build_banks(stage, block, sim_path, paste_path)
    require(bank_audit[block] == previous["bank_audit"][block], f"{block}: bank audit differs from release")
    for arm, path in paths.items():
      digest = sha(path)
      require(digest == previous["cells"][f"{block}/{arm}"]["sha256"]["spectrum"],
              f"{block}/{arm}: rebuilt bank differs from the released FCNN bank")
      print(f"{block}/{arm}: rebuilt bank equals released FCNN bank byte for byte ({digest[:16]})", flush=True)
    for arm in arms:
      out = write_arm(root, block, arm, paths[arm], record, expected, sources, block_inputs, {
          "construction": ARMS[arm], "released_fcnn_bank": previous["cells"][f"{block}/{arm}"]["paths"]["spectrum"],
          "released_fcnn_bank_sha256": previous["cells"][f"{block}/{arm}"]["sha256"]["spectrum"],
          "bank_audit": bank_audit[block]})
      check_bank(out, block)
    for path in paths.values():
      if path.exists():
        path.unlink()
    (stage / block).rmdir()
  (root / "construction").rmdir()
  write(root / "bank_audit.json", {"status": "FROZEN_BANKS_VERIFIED", "bank_audit": bank_audit,
                                   "launch_sha256": sha(root / "launch.json")})
  write(root / "queue_status.json", {"status": "FROZEN", "completed": 0, "planned": n_fits})
  print(f"Frozen {n_fits} CAEQ fits in {root}", flush=True)


def check_bank(out, block):
  """Shapes, finiteness and the regional structure of a frozen CAEQ arm."""
  values = np.load(out / FILES["spectrum"], mmap_mode="r")
  sim = np.load(WIDTH / block / "FULL" / FILES["spectrum"], mmap_mode="r")
  paste = np.load(FCNN / block / "Paste_e_input.npy", mmap_mode="r")
  target = np.load(out / FILES["target"], mmap_mode="r")
  phantom = np.load(out / FILES["phantom"], mmap_mode="r")
  labels = np.load(out / FILES["labels"], mmap_mode="r")
  require(values.shape == target.shape == (10000, 2, 2, 2048) and values.dtype == np.float32, "bank shape")
  require(phantom.shape == (144, 2, 2, 2048) and np.isfinite(phantom).all(), "phantom input")
  require(labels.shape == (10000, 5) and np.allclose(labels.sum(axis=1), 1), "sum labels")
  with np.load(out / FILES["membership"]) as membership:
    mi._partition(membership["train"], membership["validation"], 10000)
    require((len(membership["train"]), len(membership["validation"])) == (8000, 2000), "split size")
  roi = mi.protected_mask(2048)
  for start in range(0, 10000, 500):
    rows = slice(start, start + 500)
    chunk = values[rows]
    require(np.isfinite(chunk).all() and np.isfinite(target[rows]).all(), f"{out}: nonfinite rows")
    np.testing.assert_array_equal(chunk[:, 1], sim[rows, 1])
    np.testing.assert_array_equal(chunk[:, 0][..., roi], paste[rows, 0][..., roi])


def cell_dir(out, q):
  return out / "CAEQ" / f"Q{q}" / "A"


def run_cell(root, out, q, completed, planned):
  folder = cell_dir(out, q)
  if (folder / "evaluation_completion.json").exists():
    return
  attempts = out / "attempts"
  attempts.mkdir(exist_ok=True)
  for retry in range(2):
    log = attempts / f"Q{q}-{time.time_ns()}.log"
    if folder.exists() and not (folder / "completion.json").exists():
      shutil.move(folder, attempts / f"{log.stem}-partial-checkpoint")
    command = [str(ROOT / "run-tfgpu.sh"), "-m", WORKER, "worker", str(out), "--repeat", str(q)]
    with log.open("x") as stream:
      child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
      write(root / "queue_status.json", {
          "status": "RUNNING", "block": out.parent.name, "arm": out.name, "repeat": q,
          "completed": completed, "planned": planned, "log": str(log),
          "pipeline_pid": os.getpid(), "worker_pid": child.pid, "updated_unix": time.time(),
      })
      code = child.wait()
    if code == 0 and (folder / "evaluation_completion.json").is_file():
      return
    transient = code in (-15, -9) or any(issue in log.read_text(errors="replace")[-32768:] for issue in (
        "CUDA_ERROR_LAUNCH_TIMEOUT", "CUDA_ERROR_UNKNOWN", "CUDA_ERROR_NOT_READY"))
    if retry or not transient:
      raise RuntimeError(f"{out.parent.name}/{out.name}/Q{q} exited {code}; see {log}")
    time.sleep(10)


def queue(root, analysis=None):
  """Fit the frozen cells in order, audit each, then run ``analysis`` (default: this runner's)."""
  with (root / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launch = matched.read(root / "launch.json")
    verify(launch["source_sha256"] | launch["upstream_sha256"])
    completed = 0
    try:
      for block in launch["blocks"]:
        for q in REPEATS:
          for arm in launch["arms"]:
            run_cell(root, root / block / arm, q, completed, launch["new_fits"])
            audit.audit_cell(width, root, block, arm, q)
            completed += 1
            print(f"{completed}/{launch['new_fits']} verified: {block}/{arm}/Q{q}", flush=True)
      write(root / "queue_status.json", {"status": "AUDITING", "completed": completed, "planned": launch["new_fits"]})
      (analysis or analyse)(root)
    except Exception as error:
      write(root / "failure.json", {"completed": completed, "error": repr(error),
                                    "traceback": traceback.format_exc(), "unix": time.time()})
      raise


# Paired experiment-weighted bootstrap shared by the four runners.

def acquisitions(blocks):
  """Phantom ids, series and max-normalised references, identical across blocks."""
  ordered = []
  for block in blocks:
    with np.load(WIDTH / block / "FULL" / FILES["native"]) as data:
      ordered.append(tuple(data[key] for key in ("ids", "series", "reference")))
  for other in ordered[1:]:
    for left, right in zip(ordered[0], other, strict=True):
      np.testing.assert_array_equal(left, right)
  ids, series, reference = ordered[0]
  require(len(set(ids)) == 144 and len(set(series)) == 14, "official benchmark changed")
  return ids, series, reference / reference.max(axis=1, keepdims=True)


def errors(folder, digest, ids, truth):
  """144 x 6 absolute errors (5-met mean and metabolites) of one official score file."""
  return regional.checked_error(Path(folder), {"official_JSON_sha256": digest}, ids, truth)


def frozen_draws(hashes):
  """Released ten-experiment draws and the block draws they share with S7."""
  receipt = matched.read(EXPERIMENTS / "receipt.json")
  require(receipt["status"] == "COMPLETE", "ten-experiment bootstrap incomplete")
  hashes[rel(EXPERIMENTS / "receipt.json")] = sha(EXPERIMENTS / "receipt.json")
  path = EXPERIMENTS / "experiment_block_errors.npz"
  require(sha(path) == receipt["output_sha256"][path.name], "ten-experiment tensors changed")
  hashes[rel(path)] = sha(path)
  data = np.load(path)
  require(tuple(data["experiments"]) == tuple(statistics.GROUPS) and tuple(data["endpoints"]) == METRICS,
          "experiment or endpoint order changed")
  return data


def experiment_means(difference, series, labels):
  """Block x experiment x endpoint means; seeds and acquisitions averaged within experiment."""
  mapping = {s: group for group, members in statistics.GROUPS.items() for s in members}
  experiments = np.asarray([mapping[s] for s in series])
  return np.stack([difference[:, :, experiments == group].mean(axis=(1, 2)) for group in labels], axis=1)


def bootstrap(tensors, series, data, out, hashes, status, extra=None):
  """Percentile intervals over the frozen experiment and block draws for every tensor."""
  labels, block_draws, experiment_draws = (data[k] for k in ("experiments", "blocks", "draws"))
  block_weights = (block_draws[..., None] == np.arange(3)).mean(axis=1)
  experiment_weights = (experiment_draws[..., None] == np.arange(len(labels))).mean(axis=1)
  mapping = {s: group for group, members in statistics.GROUPS.items() for s in members}
  counts = np.array([sum(mapping[s] == group for s in series) for group in labels], dtype=np.float64)
  rows, kept = [], {}
  for name, means in tensors.items():
    require(means.shape == (3, len(labels), len(METRICS)) and np.isfinite(means).all(), f"bad tensor {name}")
    kept[name] = means
    draws = means[block_draws[:, :, None], experiment_draws[:, None, :]].mean(axis=(1, 2))
    np.testing.assert_allclose(draws, np.einsum("db,de,bem->dm", block_weights, experiment_weights, means),
                               atol=1e-14, rtol=0)
    lo, hi = np.quantile(draws, (0.025, 0.975), axis=0)
    per_experiment = means.mean(axis=0)
    loo = np.stack([np.delete(per_experiment, i, axis=0).mean(axis=0) for i in range(len(labels))])
    weighted = (per_experiment * counts[:, None]).sum(axis=0) / counts.sum()
    for j, endpoint in enumerate(METRICS):
      rows.append((name, endpoint, weighted[j], per_experiment[:, j].mean(), lo[j], hi[j],
                   int((per_experiment[:, j] < 0).sum()), loo[:, j].min(), loo[:, j].max()))
  out.mkdir(parents=True, exist_ok=True)
  csv_path = out / "paired_contrasts.csv"
  with csv_path.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("contrast", "endpoint", "acquisition_weighted", "equal_experiment", "CI95_lower",
                     "CI95_upper", "experiments_with_negative_difference", "leave_one_min", "leave_one_max"))
    writer.writerows(rows)
  npz = out / "experiment_block_errors.npz"
  np.savez_compressed(npz, experiments=labels, endpoints=np.array(METRICS), **kept)
  summary = out / "summary.json"
  write(summary, {"status": status, "contrasts": {r[0] + "/" + r[1]: dict(zip(
      ("acquisition_weighted", "equal_experiment", "CI95_lower", "CI95_upper", "experiments_negative",
       "leave_one_min", "leave_one_max"), map(float, r[2:]), strict=True)) for r in rows},
      "input_sha256": hashes, **(extra or {})})
  write(out / "receipt.json", {"status": "COMPLETE", "output_sha256": {
      p.name: sha(p) for p in (csv_path, npz, summary)}})
  return rows


def control_errors(blocks, ids, truth, fits, hashes):
  by_arm = {}
  for arm in CONTROLS:
    matrices = []
    for block in blocks:
      rows = []
      for q in REPEATS:
        fit = fits[f"{block}/{arm}/Q{q}"]
        folder = control_folder(block, arm, q)
        error = errors(folder, fit["official_JSON_sha256"], ids, truth)
        require(abs(error[:, 0].mean() - fit["official_5met_MAE"]) < 1e-15, f"score mismatch: {folder}")
        hashes[rel(folder / OFFICIAL)] = fit["official_JSON_sha256"]
        rows.append(error)
      matrices.append(np.stack(rows))
    by_arm[arm] = np.stack(matrices)
  return by_arm


def replay_released(by_arm, series, data, pairs):
  """The released ten-experiment tensors must follow from the reused fits."""
  labels = data["experiments"]
  for name, (left, right) in pairs.items():
    np.testing.assert_allclose(experiment_means(by_arm[left] - by_arm[right], series, labels), data[name],
                               atol=1e-14, rtol=0)


def analyse(root, substitute=None):
  launch = matched.read(root / "launch.json")
  verify(launch["source_sha256"] | launch["upstream_sha256"])
  require(tuple(launch["blocks"]) == BLOCKS, "the bootstrap needs all three blocks")
  hashes = {}
  fits, _ = caeq_fits()
  ids, series, truth = acquisitions(BLOCKS)
  by_arm = control_errors(BLOCKS, ids, truth, fits, hashes)
  data = frozen_draws(hashes)
  replay_released(by_arm, series, data, {"CAEQ_Paste_minus_Simulation": ("Paste", "Simulation"),
                                          "CAEQ_CycleGAN_minus_Paste": ("CycleGAN", "Paste")})
  fit_records = {}
  for arm in launch["arms"]:
    if substitute:
      by_arm[arm] = by_arm[substitute[arm]]
      continue
    matrices = []
    for block in BLOCKS:
      rows = []
      for q in REPEATS:
        result = audit.audit_cell(width, root, block, arm, q)
        folder = cell_dir(root / block / arm, q)
        rows.append(errors(folder, result["official_JSON_sha256"], ids, truth))
        np.testing.assert_allclose(rows[-1][:, 0].mean(), result["official_5met_MAE"], rtol=0, atol=1e-15)
        fit_records[f"{block}/{arm}/Q{q}"] = result
      matrices.append(np.stack(rows))
    by_arm[arm] = np.stack(matrices)
  tensors = {f"{left}_minus_{right}": experiment_means(by_arm[left] - by_arm[right], series, data["experiments"])
             for left, right in launch["contrasts"]}
  conditions = {arm: {m: values.mean(axis=2)[..., j].mean(axis=1).tolist() for j, m in enumerate(METRICS)}
                for arm, values in by_arm.items()}
  out = root / ("validation" if substitute else "analysis")
  bootstrap(tensors, series, data, out, hashes, "VALIDATION_ONLY_NO_NEW_FITS" if substitute
            else "CAEQ_MATCHED_REGIONAL_AUDIT_PASS",
            {"block_means_by_arm": conditions, "fits": fit_records, "substitute": substitute,
             "launch_sha256": sha(root / "launch.json")})
  if substitute:
    return
  write(root / "queue_status.json", {"status": "COMPLETE", "completed": launch["new_fits"],
                                     "planned": launch["new_fits"],
                                     "summary_sha256": sha(out / "summary.json")})


def validate(root):
  """Run the analysis with released fits in the new slots; no new result is produced."""
  launch = matched.read(root / "launch.json")
  analyse(root, substitute=dict.fromkeys(launch["arms"], "Paste"))
  with np.load(root / "validation/experiment_block_errors.npz") as checked:
    np.testing.assert_allclose(checked["Synthetic_outer_minus_Simulation"],
                               frozen_draws({})["CAEQ_Paste_minus_Simulation"], atol=1e-14, rtol=0)
  print("validation: substituted Paste slot reproduces the released CAEQ Paste - Simulation tensor", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("freeze", "queue", "analyse", "validate"))
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--blocks", nargs="+", choices=BLOCKS, default=list(BLOCKS))
  parser.add_argument("--texture-only", action="store_true",
                      help="also freeze the CAEQ Texture_only arm (15 more fits)")
  args = parser.parse_args()
  root = args.root.resolve()
  if args.stage == "freeze":
    freeze(root, tuple(args.blocks), args.texture_only)
  else:
    {"queue": queue, "analyse": analyse, "validate": validate}[args.stage](root)
