# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CAEQ full-band Paste and CycleGAN follow-up at the frozen FCNN divisor."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import audit_roi_window_width_curve as audit
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as scoring
from models.cyclegan.GAN_check.analysis import run_roi_single_window_width as single
from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import hardlink_or_copy
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


ROOT = matched.ROOT
MODULE = "models.cyclegan.GAN_check.analysis.run_midl_caeq_matched_scaling"
RUNS = ROOT / "outputs/cycle_gan_run"
FCNN = RUNS / "fcnn_midl_followup_20261124_v1"
DEFAULT_ROOT = RUNS / "caeq_midl_matched_scaling_20261125_v1"
S7 = ROOT / "outputs/analysis/matched_fullband_t5_bootstrap_20261016/v2"
BLOCKS = ("block01", "block02", "block03")
REPEATS = (1, 2, 3, 4, 5)
NEW_ARMS = {"Paste": "Paste_e", "CycleGAN": "GAN_e"}
ARMS = ("Simulation", *NEW_ARMS)
N_FITS = len(BLOCKS) * len(REPEATS) * len(NEW_ARMS)
METRICS = ("5met", *mi.METABOLITES)
CONTRASTS = (("Paste", "Simulation"), ("CycleGAN", "Simulation"), ("CycleGAN", "Paste"))
OFFICIAL = "benchmark_all_max_concentration_errors.json"
QUANTIFIED = "benchmark_all_max_quantify.csv"
FILES = {
    "spectrum": "banks/A_input.npy",
    "labels": "banks/labels_sum.npy",
    "membership": "membership_labels.npz",
    "native": "benchmark_native.npz",
    "phantom": "banks/benchmark_input.npy",
    "target": "banks/full_target.npy",
}


def require(condition, message):
  if not condition:
    raise ValueError(message)


def check_divisors(block, baseline, bank_paths):
  fcnn_divisors = FCNN / block / "training_divisors.npz"
  with np.load(fcnn_divisors) as data:
    shared, factor = data["shared"], data["factor"]
  with np.load(baseline["paths"]["draws"]) as data:
    np.testing.assert_array_equal(shared, data["train_DFScale_divisor"])
    np.testing.assert_array_equal(factor, data["train_factor"])
  require(shared.shape == (10000,) and np.isfinite(shared).all()
          and np.all(shared > 0), f"{block}: invalid shared divisor")
  noisy = np.load(baseline["paths"]["noisy"], mmap_mode="r")
  sim, paste, gan = (np.load(bank_paths[arm], mmap_mode="r") for arm in ARMS)
  require(all(bank.shape == (10000, 2, 2, 2048) and bank.dtype == np.float32
              for bank in (noisy, sim, paste, gan)), f"{block}: bank dimensions")
  mask = mi.protected_mask(2048)
  for start in range(0, len(sim), 128):
    sl = slice(start, start + 128)
    chunk = noisy[sl]
    off_peak = np.hypot(chunk[:, 0, 0, mask], chunk[:, 0, 1, mask]).max(axis=1)
    np.testing.assert_array_equal(off_peak * factor[sl], shared[sl])
    replay = (chunk.astype(np.float64) / shared[sl, None, None, None]).astype(np.float32)
    np.testing.assert_array_equal(mi._mrsnet_order(replay), sim[sl])
    for augmented in (paste, gan):
      require(np.isfinite(augmented[sl]).all(), f"{block}: nonfinite augmentation")
      np.testing.assert_array_equal(augmented[sl, 1], sim[sl, 1])
    np.testing.assert_array_equal(paste[sl, 0][..., mask], gan[sl, 0][..., mask])
  return fcnn_divisors


def freeze(root):
  fcnn_launch = FCNN / "launch.json"
  fcnn = matched.read(fcnn_launch)
  fcnn_analysis = FCNN / "analysis/final/receipt.json"
  require(matched.read(fcnn_analysis)["status"] == "COMPLETE", "unaccepted FCNN source")
  width_audit = width.DEFAULT_ROOT / "independent_audit.json"
  require(matched.read(width_audit)["status"].endswith("PASS"), "unaccepted Simulation baseline")
  draws = S7 / "bootstrap_draws.npz"
  s7_receipt = S7 / "receipt.json"
  require(sha(draws) == matched.read(s7_receipt)["output_sha256"][draws.name], "S7 draws changed")
  source = Path(__file__).resolve()
  common = {str(p): sha(p) for p in (fcnn_launch, fcnn_analysis, width_audit, draws, s7_receipt)}
  planned = {}
  for block in BLOCKS:
    baseline_dir = width.DEFAULT_ROOT / block / "FULL"
    baseline = matched.binding(baseline_dir)
    require(baseline["retained_bins"] == 2048, f"{block}: Simulation is not full-band")
    accepted = matched.read(baseline_dir / "suite_export_acceptance.json")["artifact_sha256"]
    paths = {key: baseline_dir / value for key, value in FILES.items()}
    digests = {key: sha(path) for key, path in paths.items()}
    for key in ("spectrum", "labels", "phantom", "target"):
      require(digests[key] == accepted[paths[key].name], f"{block}: baseline {key} changed")
    seeds = {role: baseline["block"][f"quantifier_{role}_seeds"][:len(REPEATS)]
             for role in ("initialisation", "shuffle")}
    training = {}
    for arm, source_arm in NEW_ARMS.items():
      fc = fcnn["cells"][f"{block}/{source_arm}"]
      require(fc["seeds"] == seeds, f"{block}/{arm}: seed mismatch")
      for key in ("labels", "membership", "native", "phantom"):
        require(digests[key] == fc["sha256"][key] == sha(fc["paths"][key]),
                f"{block}/{arm}: {key} mismatch")
      train_path = Path(fc["paths"]["spectrum"])
      require(sha(train_path) == fc["sha256"]["spectrum"], f"{block}/{arm}: bank mismatch")
      training[arm] = train_path
    divisor_path = check_divisors(block, baseline, {"Simulation": paths["spectrum"], **training})
    require(sha(divisor_path) == fcnn["upstream_sha256"][str(divisor_path.resolve())],
            f"{block}: divisor file changed")
    sources = baseline["source_sha256"] | {str(p): sha(p) for p in (
        source, Path(single.__file__), Path(audit.__file__), Path(scoring.__file__),
        ROOT / "run-tfgpu.sh", ROOT / "cfg.json",
    )}
    env = baseline_dir / "tensorflow_environment.json"
    inputs = common | {str(p): sha(p) for p in (
        divisor_path, env, baseline_dir / "launch.json", baseline_dir / "suite_export_acceptance.json",
    )}
    for q in REPEATS:
      audit.audit_cell(width, width.DEFAULT_ROOT, block, "FULL", q)
      folder = baseline_dir / "CAEQ" / f"Q{q}" / "A"
      for path in (folder / OFFICIAL, folder / QUANTIFIED, folder / "completion.json",
                   folder / "evaluation_completion.json"):
        inputs[str(path)] = sha(path)
    planned[block] = (baseline_dir, baseline, paths, training, sources, inputs, env)
    print(f"{block}: verified frozen divisor replay, matching inputs and all five baseline scores", flush=True)

  root.mkdir(parents=True)
  write(root / "launch.json", {
      "protocol": "MIDL CAEQ full-band with common numerical training divisor and common phantom inputs",
      "primary_endpoint": "Official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "new_fits": N_FITS, "reused_fits": len(BLOCKS) * len(REPEATS),
      "blocks": BLOCKS, "repeats": REPEATS, "arms": ARMS,
      "contrasts": CONTRASTS, "bootstrap": "Frozen S7 equal-series and training-block draws",
      "baseline_dirs": {block: str(plan[0]) for block, plan in planned.items()},
      "matched_fcnn_launch": str(fcnn_launch), "common_receipts": common,
  })
  for block, (baseline_dir, baseline, paths, training, sources, inputs, env) in planned.items():
    for arm in NEW_ARMS:
      out = root / block / arm
      (out / "banks").mkdir(parents=True)
      arm_paths = paths | {"spectrum": training[arm]}
      links = {key: hardlink_or_copy(path, out / FILES[key]) for key, path in arm_paths.items()}
      bound_inputs = inputs | {str(out / FILES[key]): sha(path) for key, path in arm_paths.items()}
      acceptance = out / "suite_export_acceptance.json"
      write(acceptance, {
          "status": "MIDL_CAEQ_MATCHED_SCALING_BANKS_ACCEPTED",
          "block": block, "arm": arm, "rows": 10000, "benchmark_rows": 144,
          "artifact_sha256": {path.name: sha(path) for path in (out / "banks").iterdir()},
      })
      shutil.copyfile(env, out / env.name)
      write(out / "launch.json", {
          "status": "MIDL_CAEQ_MATCHED_SCALING_FROZEN",
          "block": baseline["block"], "arm": arm,
          "expected_initial_weight_sha256": baseline["expected_initial_weight_sha256"],
          "baseline": str(baseline_dir), "source_paths": {k: str(p) for k, p in arm_paths.items()},
          "links": links, "source_sha256": sources,
          "input_sha256": bound_inputs | {
              str(acceptance): sha(acceptance), str(out / env.name): sha(env),
              str(root / "launch.json"): sha(root / "launch.json"),
          },
      })
      matched.binding(out)
  write(root / "queue_status.json", {"status": "FROZEN", "completed": 0, "planned": N_FITS})


def cell_dir(out, q):
  return out / "CAEQ" / f"Q{q}" / "A"


def run_cell(root, out, q, completed):
  folder = cell_dir(out, q)
  if (folder / "evaluation_completion.json").exists():
    return
  attempts = out / "attempts"
  attempts.mkdir(exist_ok=True)
  for retry in range(2):
    log = attempts / f"Q{q}-{time.time_ns()}.log"
    if folder.exists() and not (folder / "completion.json").exists():
      shutil.move(folder, attempts / f"{log.stem}-partial-checkpoint")
    command = [str(ROOT / "run-tfgpu.sh"), "-m",
               "models.cyclegan.GAN_check.analysis.run_roi_single_window_width",
               "worker", str(out), "--repeat", str(q)]
    with log.open("x") as stream:
      child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
      write(root / "queue_status.json", {
          "status": "RUNNING", "block": out.parent.name, "arm": out.name, "repeat": q,
          "completed": completed, "planned": N_FITS, "log": str(log),
          "pipeline_pid": os.getpid(), "worker_pid": child.pid, "updated_unix": time.time(),
      })
      code = child.wait()
    if code == 0 and (folder / "evaluation_completion.json").is_file():
      return
    transient = code in (-15, -9) or any(
        issue in log.read_text(errors="replace")[-32768:] for issue in (
            "CUDA_ERROR_LAUNCH_TIMEOUT", "CUDA_ERROR_UNKNOWN", "CUDA_ERROR_NOT_READY",
        )
    )
    if retry or not transient:
      raise RuntimeError(f"{out.parent.name}/{out.name}/Q{q} exited {code}; see {log}")
    time.sleep(10)


def official_errors(folder, native, sources):
  ids, reference = native
  official_path = folder / OFFICIAL
  quantified_path = folder / QUANTIFIED
  official = matched.read(official_path)
  np.testing.assert_allclose(official["true"], reference, atol=1e-12, rtol=0)
  error = np.abs(np.asarray(official["error"], dtype=np.float64))
  require(official["norm"] == "max" and error.shape == (144, 5), f"invalid official score: {folder}")
  np.testing.assert_allclose(error, np.abs(np.asarray(official["predicted"]) - reference),
                             atol=1e-12, rtol=0)
  with quantified_path.open() as stream:
    rows = csv.reader(stream)
    next(rows)
    require(next(rows)[1:] == list(mi.METABOLITES), f"wrong metabolite columns: {folder}")
    csv_ids = [row[0].removeprefix("Spectrum: ") for row in rows
               if row and row[0].startswith("Spectrum: ")]
  np.testing.assert_array_equal(csv_ids, ids)
  sources.update({str(p): sha(p) for p in (official_path, quantified_path)})
  return np.column_stack((error.mean(axis=1), error))


def analyse(root):
  launch = matched.read(root / "launch.json")
  scoring.verify_hashes(launch["common_receipts"])
  values, source_digests, fit_audit = {}, {}, {}
  ids = membership = reference = None
  for block in BLOCKS:
    baseline = Path(launch["baseline_dirs"][block])
    with np.load(baseline / "benchmark_native.npz") as native:
      if ids is None:
        ids, membership, reference = native["ids"], native["series"], native["reference"]
      else:
        for saved, key in ((ids, "ids"), (membership, "series"), (reference, "reference")):
          np.testing.assert_array_equal(saved, native[key])
    benchmark = (ids, reference / reference.max(axis=1, keepdims=True))
    for arm in ARMS:
      out = baseline if arm == "Simulation" else root / block / arm
      if arm != "Simulation":
        matched.binding(out)
      errors = []
      for q in REPEATS:
        if arm == "Simulation":
          result = audit.audit_cell(width, baseline.parents[1], block, "FULL", q)
        else:
          result = audit.audit_cell(width, root, block, arm, q)
        folder = cell_dir(out, q)
        error = official_errors(folder, benchmark, source_digests)
        np.testing.assert_allclose(error[:, 0].mean(), result["official_5met_MAE"], rtol=0, atol=1e-15)
        fit_audit[f"{block}/{arm}/Q{q}"] = result
        errors.append(error)
      values[arm, block] = np.stack(errors)

  with np.load(S7 / "bootstrap_draws.npz") as data:
    series, block_draws, series_draws = (data[key] for key in ("series", "block_indices", "series_indices"))
  require(len(set(ids)) == 144 and len(set(membership)) == 14
          and set(series) == set(membership), "S7 does not match the official benchmark")
  require(block_draws.shape == (10000, 3) and series_draws.shape == (10000, 14), "S7 draw shape")
  block_counts = (block_draws[..., None] == np.arange(len(BLOCKS))).sum(axis=1)
  series_counts = (series_draws[..., None] == np.arange(len(series))).sum(axis=1)
  arrays = {arm: np.stack([values[arm, block] for block in BLOCKS]) for arm in ARMS}
  conditions = {}
  for arm, array in arrays.items():
    scores = array.mean(axis=2)
    conditions[arm] = {
        metric: scoring.aggregate({b: scores[i, :, j].tolist() for i, b in enumerate(BLOCKS)})
        for j, metric in enumerate(METRICS)
    }
  results, tensors = {}, {}
  for left, right in CONTRASTS:
    name = f"{left}_minus_{right}"
    difference = arrays[left] - arrays[right]
    series_delta = np.stack([difference[:, :, membership == s].mean(axis=(1, 2))
                             for s in series], axis=1)
    tensors[name] = series_delta
    draws = series_delta[block_draws[:, :, None], series_draws[:, None, :]].mean(axis=(1, 2))
    independent = np.einsum("db,ds,bsm->dm", block_counts, series_counts, series_delta)
    np.testing.assert_allclose(draws, independent / (len(BLOCKS) * len(series)), rtol=0, atol=1e-14)
    point = dict(zip(METRICS, series_delta.mean(axis=(0, 1)).tolist(), strict=True))
    bounds = dict(zip(METRICS, np.quantile(draws, (0.025, 0.975), axis=0).T.tolist(), strict=True))
    results[name] = {
        "acquisition_weighted": dict(zip(METRICS, difference.mean(axis=(0, 1, 2)).tolist(), strict=True)),
        "equal_series": point, "CI95": bounds,
        "leave_one_block": {b: np.delete(series_delta, i, axis=0).mean(axis=(0, 1)).tolist()
                            for i, b in enumerate(BLOCKS)},
        "leave_one_series": {s: np.delete(series_delta, i, axis=1).mean(axis=(0, 1)).tolist()
                             for i, s in enumerate(series)},
    }
    print(f"{name} series-weighted 5-met: {point['5met']:+.6f} {bounds['5met']}", flush=True)
  np.testing.assert_allclose(tensors["CycleGAN_minus_Simulation"],
                             tensors["Paste_minus_Simulation"] + tensors["CycleGAN_minus_Paste"],
                             rtol=0, atol=1e-14)
  out = root / "analysis"
  out.mkdir(exist_ok=True)
  np.savez_compressed(out / "series_block_errors.npz", block_indices=block_draws, series_indices=series_draws,
                      series=series, endpoints=np.asarray(METRICS), **tensors)
  with (out / "paired_contrasts.csv").open("w", newline="") as stream:
    csv_writer = csv.writer(stream)
    csv_writer.writerow(("contrast", "endpoint", "acquisition_weighted", "equal_series", "CI95_lower", "CI95_upper"))
    for contrast, result in results.items():
      for metric in METRICS:
        csv_writer.writerow((contrast, metric, result["acquisition_weighted"][metric],
                             result["equal_series"][metric], *result["CI95"][metric]))
  summary = out / "summary.json"
  write(summary, {
      "status": "MIDL_CAEQ_MATCHED_SCALING_AUDIT_PASS", "conditions": conditions, "contrasts": results,
      "fits": fit_audit, "official_source_sha256": source_digests, "S7_draws_sha256": sha(S7 / "bootstrap_draws.npz"),
      "bootstrap": "Pointwise percentile intervals; 10000 paired draws, 3 training blocks, 14 series, seeds averaged",
  })
  write(out / "receipt.json", {
      "status": "COMPLETE", "new_fits": N_FITS, "all_audited_fits": len(fit_audit),
      "output_sha256": {p.name: sha(p) for p in (summary, out / "paired_contrasts.csv", out / "series_block_errors.npz")},
  })


def queue(root):
  completed = 0
  try:
    for block in BLOCKS:
      for q in REPEATS:
        for arm in NEW_ARMS:
          run_cell(root, root / block / arm, q, completed)
          completed += 1
    analyse(root)
  except Exception as exc:
    write(root / "failure.json", {"completed": completed, "error": str(exc), "unix": time.time()})
    raise
  write(root / "queue_status.json", {"status": "COMPLETE", "completed": completed, "planned": N_FITS})


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("freeze", "queue", "analyse"))
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  arguments = parser.parse_args()
  {"freeze": freeze, "queue": queue, "analyse": analyse}[arguments.stage](arguments.root)
