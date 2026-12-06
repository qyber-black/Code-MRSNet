#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Non-generator ROI scale x paired-texture factorial without duplicate R0.

Three native constructions are built once per block (no texture, OFF texture,
same-donor OFF/ON texture).  They produce five new ROI-only arms and two new
full-spectrum Paste arms.  R0 is reused only after exact identity with the
accepted protected-scale B arm; its six CAEQ fits are never repeated.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import hardlink_or_copy
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


OLD_ROOT = ROOT / "outputs/cycle_gan_run/matched_five_arm_20261006"
FULL_ROOT = ROOT / "outputs/cycle_gan_run/matched_fullband_mrsnet_20261014_v1"
PAIRED_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/roi_scale_paired_texture_factorial_20261115_v1"
REUSED_ARM = "R0"
NEW_ARMS = ("RO", "RP", "F0", "FO", "FP", "Full-O", "Full-P")
FACTORIAL_NEW_ARMS = ("RO", "RP", "F0", "FO", "FP")
FULL_ARMS = ("Full-O", "Full-P")
ALL_ARMS = (REUSED_ARM, *NEW_ARMS)
METABOLITES = tuple(mi.METABOLITES)
CONDITIONS = {
    "R0": "ROI scale; no donor texture; ROI-only (exact reused protected B)",
    "RO": "ROI scale; OFF donor texture; ROI-only",
    "RP": "ROI scale; same-donor OFF/ON texture; ROI-only",
    "F0": "full-band Paste OFF scale; no donor texture; ROI-only",
    "FO": "full-band Paste OFF scale; OFF donor texture; ROI-only",
    "FP": "full-band Paste OFF scale; same-donor OFF/ON texture; ROI-only",
    "Full-O": "full-band OFF scale; MEGA-only OFF Paste; full input",
    "Full-P": "full-band OFF scale; same-donor OFF/ON Paste; full input",
}
SCALE_RULE = {
    "RO": "roi_restricted", "RP": "roi_restricted",
    "F0": "full_restricted", "FO": "full_restricted", "FP": "full_restricted",
    "Full-O": "full", "Full-P": "full",
}
TARGET_KIND = {
    "RO": "roi", "RP": "roi",
    "F0": "full_restricted", "FO": "full_restricted", "FP": "full_restricted",
    "Full-O": "full", "Full-P": "full",
}


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def plain(value):
  if isinstance(value, dict):
    return {str(key): plain(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [plain(item) for item in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  return value


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def block_binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      require(sha(path) == digest, f"changed frozen {group}: {path}")
  return cfg


def arm_binding(out: Path) -> dict:
  return matched.binding(out)


def finalise(pair: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray]:
  mask = mi.protected_mask(pair.shape[-1])
  if rule == "roi_restricted":
    result, scale = mi.finalise_pair(pair, mask, True)
  elif rule == "full_restricted":
    result, scale = mi.finalise_mrsnet_pair(pair, mask, True)
  elif rule == "full":
    result, scale = mi.finalise_mrsnet_pair(pair, mask, False)
  else:
    raise ValueError(rule)
  return mi._mrsnet_order(result), scale


def freeze(root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  root.mkdir(parents=True)
  code_paths = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet/dataset.py",
      ROOT / "run-tfgpu.sh",
  ]
  for index in range(1, 4):
    block_id = f"block{index:02d}"
    old = OLD_ROOT / block_id
    full = FULL_ROOT / block_id
    paired = PAIRED_ROOT / block_id
    old_launch = read(old / "launch.json")
    full_launch = read(full / "launch.json")
    paired_launch = read(paired / "launch.json")
    require(old_launch["block"]["id"] == full_launch["block"]["id"] == paired_launch["block"]["id"] == block_id, "block identity")
    require(old_launch["block"]["quantifier_initialisation_seeds"] == paired_launch["block"]["quantifier_initialisation_seeds"], "Q seeds")
    require(old_launch["block"]["quantifier_shuffle_seeds"] == paired_launch["block"]["quantifier_shuffle_seeds"], "shuffle seeds")
    old_acceptance = read(old / "export_acceptance.json")
    full_acceptance = read(full / "export_acceptance.json")
    require(old_acceptance["status"] == "FULL_FIVE_ARM_EXPORT_ACCEPTED", "old source acceptance")
    require(full_acceptance["status"] == "FULL_FIVE_ARM_EXPORT_ACCEPTED", "full source acceptance")
    paired_acceptance = read(paired / "suite_export_acceptance.json")
    require(paired_acceptance["status"] == "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED", "paired donor source acceptance")

    construction = Path(paired_launch["block"]["construction_source"])
    if not construction.is_absolute():
      construction = ROOT / construction
    source_paths = {
        "old_launch": old / "launch.json",
        "old_acceptance": old / "export_acceptance.json",
        "old_benchmark": old / "benchmark_completion.json",
        "old_R0_input": old / "banks/B_input.npy",
        "old_roi_target": old / "banks/restricted_target.npy",
        "old_Q1_weights": old / "Q1_initial_weights.json",
        "old_Q2_weights": old / "Q2_initial_weights.json",
        "full_launch": full / "launch.json",
        "full_acceptance": full / "export_acceptance.json",
        "full_restricted_target": full / "banks/restricted_target.npy",
        "full_target": full / "banks/full_target.npy",
        "labels": full / "banks/labels_sum.npy",
        "paired_launch": paired / "launch.json",
        "paired_acceptance": paired / "suite_export_acceptance.json",
        "paired_donors": paired / "paired_donors.npz",
        "paired_manifest": paired / "paired_donor_manifest.csv",
        "membership": paired / "membership_labels.npz",
        "benchmark": paired / "benchmark_native.npz",
        "noisy_pair": Path(paired_launch["paths"]["noisy_pair"]),
        "clean_pair": Path(paired_launch["paths"]["clean_pair"]),
        "construction": construction,
    }
    for path in source_paths.values():
      require(path.is_file(), f"missing source: {path}")
    require(sha(old / "membership_labels.npz") == sha(source_paths["membership"]), "membership differs")
    require(sha(old / "benchmark_native.npz") == sha(source_paths["benchmark"]), "benchmark differs")
    require(sha(old / "banks/labels_sum.npy") == sha(source_paths["labels"]), "labels differ")
    with np.load(source_paths["paired_donors"]) as donors:
      require(donors["scaled_off"].shape == donors["scaled_on"].shape == (len(donors["scaled_off"]), 2, 2048), "paired donor shape")
      require(donors["assignment"].shape == (10000,), "assignment shape")
      require(len(donors["train_indices"]) + len(donors["validation_indices"]) == len(donors["scaled_off"]), "paired donor split")

    out = root / block_id
    out.mkdir()
    cfg = {
        "status": "ROI_SCALE_PAIRED_TEXTURE_BLOCK_FROZEN",
        "protocol_version": "roi-scale-x-paired-texture-no-duplicate-v1-20261115",
        "authorization": "2026-11-15 user: 好的开始; 不要跑重复的实验",
        "block": old_launch["block"],
        "reused_arm": "R0 is exact accepted protected-scale B; no new CAEQ fit",
        "new_arms": list(NEW_ARMS),
        "conditions": CONDITIONS,
        "construction": {
            "pair0": "Paste OFF Non-ROI; original noisy OFF ROI; original noisy ON",
            "pairO": "Paste OFF Non-ROI plus 0.5*HP33 donor OFF ROI; original noisy ON",
            "pairP": "same-donor OFF/ON Paste Non-ROI plus respective 0.5*HP33 ROI textures",
            "untouched_simulation": "original noisy spectra retained",
            "generator_training": False,
            "donors": "paired MEGA-PRESS only; jointly scaled by measured OFF",
        },
        "primary_endpoint": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
        "selection": "Q1/Q2 only; no benchmark selection; no 10-seed expansion",
        "prespecified_comparisons": [
            "F0-R0", "FO-RO", "FP-RP", "RO-R0", "FO-F0",
            "RP-RO", "FP-FO", "Full-P-Full-O", "Full-O-FO", "Full-P-FP",
        ],
        "paths": {name: str(path) for name, path in source_paths.items()},
        "source_sha256": {str(path): sha(path) for path in code_paths},
        "input_sha256": {str(path): sha(path) for path in source_paths.values()},
        "created_unix": time.time(),
    }
    write(out / "launch.json", plain(cfg))
    block_binding(out)
    write(out / "status.json", {"status": "FROZEN_NOT_EXPORTED", "created_unix": time.time()})
  write(root / "queue_status.json", {
      "status": "THREE_BLOCKS_FROZEN_NOT_EXPORTED",
      "reused_CAEQ_fits": 6,
      "new_CAEQ_fits": 42,
      "new_official_evaluations": 42,
      "created_unix": time.time(),
  })
  print(f"[freeze] {root} PASS; R0 reused, 42 new CAEQ fits", flush=True)


def export_block(out: Path) -> None:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass

  cfg = block_binding(out)
  paths = {name: Path(path) for name, path in cfg["paths"].items()}
  noisy = np.load(paths["noisy_pair"], mmap_mode="r")
  clean = np.load(paths["clean_pair"], mmap_mode="r")
  old_r0 = np.load(paths["old_R0_input"], mmap_mode="r")
  old_roi_target = np.load(paths["old_roi_target"], mmap_mode="r")
  with np.load(paths["membership"]) as membership:
    train = np.asarray(membership["train"], dtype=np.int64)
  with np.load(paths["paired_donors"]) as donors:
    donor_off = np.asarray(donors["scaled_off"], dtype=np.float32)
    donor_on = np.asarray(donors["scaled_on"], dtype=np.float32)
    assignment = np.asarray(donors["assignment"], dtype=np.int64)
  with np.load(paths["construction"]) as construction:
    mean_off = np.asarray(construction["mean_sim_off"], dtype=np.float32)
  mean_on = np.asarray(np.mean(noisy[train, 1], axis=0, dtype=np.float64), dtype=np.float32)
  expected = (10000, 2, 2, 2048)
  require(noisy.shape == clean.shape == old_r0.shape == expected, "source pair shape")
  mask = mi.protected_mask(2048)
  banks = out / "banks"
  banks.mkdir()
  arrays = {
      arm: np.lib.format.open_memmap(banks / f"{arm}_input.npy", mode="w+", dtype="float32", shape=expected)
      for arm in NEW_ARMS
  }
  checks = {
      "R0_vs_reused_B_max_difference": 0.0,
      "R0_target_replay_max_difference": 0.0,
      "ROI_nonROI_absolute_max": 0.0,
      "FO_vs_FullO_ROI_max_difference": 0.0,
      "FP_vs_FullP_ROI_max_difference": 0.0,
      "pairO_ON_native_max_difference": 0.0,
      "pairP_OFF_vs_pairO_OFF_max_difference": 0.0,
  }
  for start in range(0, 10000, 64):
    stop = min(start + 64, 10000)
    z = np.asarray(noisy[start:stop])
    c = np.asarray(clean[start:stop])
    indices = assignment[start:stop]
    doff = np.ascontiguousarray(donor_off[indices])
    don = np.ascontiguousarray(donor_on[indices])
    with torch.no_grad():
      hp_off = _highpass(torch.from_numpy(doff), 33).numpy().astype(np.float32)
      hp_on = _highpass(torch.from_numpy(don), 33).numpy().astype(np.float32)
    paste_off = z[:, 0] + doff - mean_off[None]
    paste_on = z[:, 1] + don - mean_on[None]

    pair0 = z.copy()
    pair0[:, 0] = np.where(mask[None, None], z[:, 0], paste_off)
    pair_o = z.copy()
    pair_o[:, 0] = np.where(mask[None, None], z[:, 0] + np.float32(0.5) * hp_off, paste_off)
    pair_p = z.copy()
    pair_p[:, 0] = pair_o[:, 0]
    pair_p[:, 1] = np.where(mask[None, None], z[:, 1] + np.float32(0.5) * hp_on, paste_on)

    r0, _ = finalise(pair0, "roi_restricted")
    ro, _ = finalise(pair_o, "roi_restricted")
    rp, _ = finalise(pair_p, "roi_restricted")
    f0, _ = finalise(pair0, "full_restricted")
    fo, _ = finalise(pair_o, "full_restricted")
    fp, _ = finalise(pair_p, "full_restricted")
    full_o, _ = finalise(pair_o, "full")
    full_p, _ = finalise(pair_p, "full")
    values = {"RO": ro, "RP": rp, "F0": f0, "FO": fo, "FP": fp, "Full-O": full_o, "Full-P": full_p}
    for arm, value in values.items():
      arrays[arm][start:stop] = value

    roi_target, _ = mi.finalise_pair(c, mask, True)
    checks["R0_vs_reused_B_max_difference"] = max(checks["R0_vs_reused_B_max_difference"], float(np.max(np.abs(r0 - old_r0[start:stop]))))
    checks["R0_target_replay_max_difference"] = max(checks["R0_target_replay_max_difference"], float(np.max(np.abs(mi._mrsnet_order(roi_target) - old_roi_target[start:stop]))))
    checks["ROI_nonROI_absolute_max"] = max(checks["ROI_nonROI_absolute_max"], max(float(np.max(np.abs(value[..., ~mask]))) for value in (ro, rp, f0, fo, fp)))
    checks["FO_vs_FullO_ROI_max_difference"] = max(checks["FO_vs_FullO_ROI_max_difference"], float(np.max(np.abs(fo[..., mask] - full_o[..., mask]))))
    checks["FP_vs_FullP_ROI_max_difference"] = max(checks["FP_vs_FullP_ROI_max_difference"], float(np.max(np.abs(fp[..., mask] - full_p[..., mask]))))
    checks["pairO_ON_native_max_difference"] = max(checks["pairO_ON_native_max_difference"], float(np.max(np.abs(pair_o[:, 1] - z[:, 1]))))
    checks["pairP_OFF_vs_pairO_OFF_max_difference"] = max(checks["pairP_OFF_vs_pairO_OFF_max_difference"], float(np.max(np.abs(pair_p[:, 0] - pair_o[:, 0]))))
    if start % 2048 == 0:
      print(f"[export {out.name}] {stop}/10000", flush=True)
  for array in arrays.values():
    array.flush()
  require(all(value == 0.0 for value in checks.values()), f"construction identity failed: {checks}")

  np.save(out / "mean_sim_on_train.npy", mean_on)
  acceptance = {
      "status": "ROI_SCALE_PAIRED_TEXTURE_EXPORT_ACCEPTED",
      "rows": 10000,
      "reused_arm": "R0/B exact; no new bank or CAEQ model",
      "new_arms": list(NEW_ARMS),
      "checks": checks,
      "mean_sim_on_train_sha256": sha(out / "mean_sim_on_train.npy"),
      "artifact_sha256": {path.name: sha(path) for path in banks.iterdir()},
  }
  write(out / "export_acceptance.json", acceptance)

  target_source = {
      "roi": paths["old_roi_target"],
      "full_restricted": paths["full_restricted_target"],
      "full": paths["full_target"],
  }
  expected_initial = {
      f"Q{repeat}": read(paths[f"old_Q{repeat}_weights"])["sha256"] for repeat in (1, 2)
  }
  for arm in NEW_ARMS:
    arm_out = out / arm
    arm_banks = arm_out / "banks"
    arm_banks.mkdir(parents=True)
    links = {
        "membership": hardlink_or_copy(paths["membership"], arm_out / "membership_labels.npz"),
        "benchmark": hardlink_or_copy(paths["benchmark"], arm_out / "benchmark_native.npz"),
        "input": hardlink_or_copy(banks / f"{arm}_input.npy", arm_banks / "A_input.npy"),
        "target": hardlink_or_copy(target_source[TARGET_KIND[arm]], arm_banks / "full_target.npy"),
        "labels": hardlink_or_copy(paths["labels"], arm_banks / "labels_sum.npy"),
    }
    artifact_sha = {path.name: sha(path) for path in arm_banks.iterdir()}
    write(arm_out / "suite_export_acceptance.json", {
        "status": "ROI_SCALE_PAIRED_TEXTURE_ARM_ACCEPTED",
        "external_arm": arm,
        "internal_arm": "A",
        "artifact_sha256": artifact_sha,
    })
    arm_cfg = {
        "status": "ROI_SCALE_PAIRED_TEXTURE_ARM_FROZEN",
        "protocol_version": cfg["protocol_version"],
        "block": cfg["block"],
        "arm": arm,
        "condition": CONDITIONS[arm],
        "scale_rule": SCALE_RULE[arm],
        "target_kind": TARGET_KIND[arm],
        "expected_initial_weight_sha256": expected_initial,
        "CAEQ": read(paths["old_launch"])["CAEQ"],
        "paths": {"block_launch": str(out / "launch.json"), "block_acceptance": str(out / "export_acceptance.json")},
        "links": links,
        "source_sha256": cfg["source_sha256"],
        "input_sha256": {
            str(out / "launch.json"): sha(out / "launch.json"),
            str(out / "export_acceptance.json"): sha(out / "export_acceptance.json"),
            **{str(path): sha(path) for path in (arm_out / "banks").iterdir()},
            str(arm_out / "membership_labels.npz"): sha(arm_out / "membership_labels.npz"),
            str(arm_out / "benchmark_native.npz"): sha(arm_out / "benchmark_native.npz"),
        },
        "created_unix": time.time(),
    }
    write(arm_out / "launch.json", arm_cfg)
    arm_binding(arm_out)
    write(arm_out / "status.json", {"status": "FROZEN_NOT_STARTED", "new_CAEQ_fits": 2})
  write(out / "status.json", {"status": "EXPORTED_ARMS_FROZEN", "new_CAEQ_fits": 14, "completed_unix": time.time()})
  print(f"[export {out.name}] PASS: R0 exact; seven new arms", flush=True)


def environment(out: Path) -> None:
  arm_binding(out)
  matched.tf_environment(out)


def caeq(out: Path, repeat: int) -> None:
  cfg = arm_binding(out)
  matched.caeq(out, "A", repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  require(actual == cfg["expected_initial_weight_sha256"][f"Q{repeat}"], f"{cfg['arm']} Q{repeat}: unmatched initial weights")


def evaluate(out: Path) -> None:
  cfg = arm_binding(out)
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  with np.load(out / "benchmark_native.npz") as data:
    pairs = data["pairs"]
    reference = data["reference"]
    ids = data["ids"].tolist()
  benchmark_input, _ = finalise(pairs, cfg["scale_rule"])
  results = {}
  for repeat in (1, 2):
    folder = out / "CAEQ" / f"Q{repeat}" / "A"
    done = read(folder / "completion.json")
    require(sha(folder / "model.keras") == done["model_sha256"], "changed model")
    model = AutoencoderQuantifier.load(str(folder))
    raw = model.predict(benchmark_input, verbose=0)
    require(np.isfinite(raw).all() and np.all(raw.max(axis=1) > 0), "invalid prediction")
    model.predict = lambda inp, verbose=0, values=raw: values.copy()
    analyse_model(model, benchmark_input, reference.copy(), str(folder), "benchmark_all_max",
                  id=ids, norm="max", save_conc=True, verbose=0, image_dpi=[], create_plots=False)
    official_path = folder / "benchmark_all_max_concentration_errors.json"
    official = read(official_path)
    require(official["norm"] == "max" and len(official["predicted"]) == 144, "official output")
    results[f"Q{repeat}"] = {
        "official_5met_MAE": official["total"]["abserror"]["mean"],
        "per_metabolite_MAE": {met: official[met]["abserror"]["mean"] for met in METABOLITES},
        "official_JSON_sha256": sha(official_path),
    }
    tf.keras.backend.clear_session()
  write(out / "benchmark_completion.json", {
      "status": "ROI_SCALE_PAIRED_TEXTURE_ARM_BENCHMARK_COMPLETE",
      "arm": cfg["arm"],
      "condition": cfg["condition"],
      "scale_rule": cfg["scale_rule"],
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
  })


def run_worker(out: Path, stage: str, repeat: int | None = None) -> None:
  command = [str(ROOT / "run-tfgpu.sh"), str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-Q{repeat}" if repeat else "")
  log = out / f"{label}.log"
  with log.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {"status": "RUNNING", "stage": stage, "repeat": repeat, "pipeline_pid": os.getpid(), "worker_pid": child.pid, "command": command, "log": str(log), "updated_unix": time.time()})
    code = child.wait()
  if code:
    raise RuntimeError(f"{out} {label} exited {code}; inspect {log}")


def run_arm(out: Path) -> None:
  arm_binding(out)
  if not (out / "tensorflow_environment.json").is_file():
    run_worker(out, "environment")
  for repeat in (1, 2):
    if not (out / "CAEQ" / f"Q{repeat}" / "A" / "completion.json").is_file():
      run_worker(out, "caeq", repeat)
  if not (out / "benchmark_completion.json").is_file():
    run_worker(out, "evaluate")
  write(out / "status.json", {"status": "ARM_COMPLETE", "completed_unix": time.time()})


def reused_r0_result(block_id: str) -> dict:
  return read(OLD_ROOT / block_id / "benchmark_completion.json")["results"]


def mean_sd(values: list[float]) -> dict:
  array = np.asarray(values, dtype=np.float64)
  return {"block_values": array.tolist(), "mean": float(array.mean()), "sample_SD": float(array.std(ddof=1))}


def summarise(root: Path) -> None:
  rows = {}
  for arm in ALL_ARMS:
    block_values = []
    per_met = {met: [] for met in METABOLITES}
    q_values = {}
    for index in range(1, 4):
      block_id = f"block{index:02d}"
      if arm == "R0":
        results = reused_r0_result(block_id)
        values = [float(results[f"Q{repeat}/B"]["official_5met_MAE"]) for repeat in (1, 2)]
        met_values = {met: [float(results[f"Q{repeat}/B"]["per_metabolite_MAE"][met]) for repeat in (1, 2)] for met in METABOLITES}
      else:
        results = read(root / block_id / arm / "benchmark_completion.json")["results"]
        values = [float(results[f"Q{repeat}"]["official_5met_MAE"]) for repeat in (1, 2)]
        met_values = {met: [float(results[f"Q{repeat}"]["per_metabolite_MAE"][met]) for repeat in (1, 2)] for met in METABOLITES}
      q_values[block_id] = values
      block_values.append(float(np.mean(values)))
      for met in METABOLITES:
        per_met[met].append(float(np.mean(met_values[met])))
    rows[arm] = {
        "condition": CONDITIONS[arm],
        "reused": arm == "R0",
        "Q_values": q_values,
        "official_5met_MAE": mean_sd(block_values),
        "per_metabolite": {met: mean_sd(values) for met, values in per_met.items()},
    }
  comparisons = {}
  for left, right in (("F0", "R0"), ("FO", "RO"), ("FP", "RP"), ("RO", "R0"), ("FO", "F0"), ("RP", "RO"), ("FP", "FO"), ("Full-P", "Full-O"), ("Full-O", "FO"), ("Full-P", "FP")):
    comparisons[f"{left}-{right}"] = mean_sd([a - b for a, b in zip(rows[left]["official_5met_MAE"]["block_values"], rows[right]["official_5met_MAE"]["block_values"])])
  write(root / "three_block_summary.json", {
      "status": "ROI_SCALE_PAIRED_TEXTURE_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "replication_unit": "upstream block mean after nested Q1/Q2",
      "duplicate_avoidance": "R0 reused exact accepted B; seven new arms only",
      "rows": rows,
      "matched_comparisons": comparisons,
  })


def queue(root: Path) -> None:
  write(root / "queue_status.json", {"status": "RUNNING", "pid": os.getpid(), "new_CAEQ_fits": 42, "reused_CAEQ_fits": 6, "started_unix": time.time()})
  try:
    for index in range(1, 4):
      block_id = f"block{index:02d}"
      for arm in (*FACTORIAL_NEW_ARMS, *FULL_ARMS):
        write(root / "queue_status.json", {"status": "RUNNING", "pid": os.getpid(), "block": block_id, "arm": arm, "updated_unix": time.time(), "new_CAEQ_fits": 42})
        run_arm(root / block_id / arm)
    summarise(root)
    write(root / "queue_status.json", {"status": "COMPLETE_PENDING_INDEPENDENT_AUDIT", "pid": os.getpid(), "new_CAEQ_fits": 42, "new_official_evaluations": 42, "reused_CAEQ_fits": 6, "summary_sha256": sha(root / "three_block_summary.json"), "completed_unix": time.time()})
  except Exception as exc:
    write(root / "failure.json", {"status": "FAILED", "error": repr(exc), "traceback": traceback.format_exc(), "failed_unix": time.time()})
    write(root / "queue_status.json", {"status": "FAILED", "pid": os.getpid(), "error": repr(exc), "failed_unix": time.time()})
    raise


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=("freeze", "export", "queue", "environment", "caeq", "evaluate", "summarise"))
  parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  out = args.output.resolve()
  if args.stage == "freeze":
    freeze(out)
  elif args.stage == "export":
    export_block(out)
  elif args.stage == "queue":
    queue(out)
  elif args.stage == "environment":
    environment(out)
  elif args.stage == "caeq":
    require(args.repeat is not None, "repeat required")
    caeq(out, args.repeat)
  elif args.stage == "evaluate":
    evaluate(out)
  elif args.stage == "summarise":
    summarise(out)


if __name__ == "__main__":
  main()
