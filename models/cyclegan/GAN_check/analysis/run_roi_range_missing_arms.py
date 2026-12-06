#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run the three missing frozen-checkpoint ROI export/MRSNet arms.

This file is intentionally implemented in Python despite its historical-style
launcher name: it keeps subprocess arguments explicit, makes the run resumable,
and records the newly allocated KFold directory without shell glob ambiguity.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
OUT_DEFAULT = ROOT / "outputs/analysis/roi_range_energy_audit_20261023/v1/matched_missing_arms"
SIM_PATH = ROOT / "data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
BIGGABA_ROOT = Path(__file__).resolve().parents[4] / "data/data-biggaba/processed_big_gaba"
CKPT_DIR = ROOT / "outputs/runs2/cyc_5met_4096sobol_roi_noise_inject_off_seed123_v1/checkpoint_sweep_10_20_30_40_50/exports/ep020"
MODEL_ARCH = "caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
SIM_PREFIX = "fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_sobol_1.0-adc_normal-0.0-0.03_10000-1"
KFOLD_BASE = ROOT / f"data/model/{MODEL_ARCH}/Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/{SIM_PREFIX}"
ARMS = {
    "probe_u": "4.05:3.65, 3.35:2.85, 2.55:1.80",
    "auto_fwhm": "3.95:3.68, 3.19:2.85, 2.64:1.71",
    "levelset_t005": "4.052027357107963:3.6382510991695165, 3.169760625305325:2.8466047874938933, 2.6619443087445043:1.7574499267220323",
}


def run_logged(args: list[str], log_path: Path, env: dict[str, str] | None = None) -> None:
  log_path.parent.mkdir(parents=True, exist_ok=True)
  with log_path.open("w") as handle:
    subprocess.run(args, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def completed_benchmarks(kfold_dir: Path) -> bool:
  return all(
      (kfold_dir / f"fold-{fold}/benchmark_all_max_concentration_errors.json").is_file()
      for fold in range(5)
  )


def run_arm(arm: str, ranges: str, out_root: Path) -> None:
  arm_dir = out_root / arm
  arm_dir.mkdir(parents=True, exist_ok=True)
  export_path = arm_dir / f"{arm}_off.joblib"
  export_summary = export_path.with_suffix(".summary.json")
  if export_path.is_file() and export_summary.is_file():
    print(f"[{arm}] export already complete; reusing {export_path}", flush=True)
  else:
    print(f"[{arm}] exporting matched 10,000-row OFF spectra", flush=True)
    run_logged([
        str(ROOT / ".venv/bin/python"),
        "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
        "--ckpt_dir", str(CKPT_DIR),
        "--mode", "off",
        "--sim_path", str(SIM_PATH),
        "--biggaba_root", str(BIGGABA_ROOT),
        "--output_joblib", str(export_path),
        "--target_spec_len", "2048",
        "--batch_size", "16",
        "--noise_seed", "0",
        "--roi_noise_source", "real",
        "--roi_ppm_ranges_override", ranges,
    ], arm_dir / "export.log")

  pointer = arm_dir / "kfold_dir.txt"
  kfold_dir = Path(pointer.read_text().strip()) if pointer.is_file() else None
  if kfold_dir is not None and kfold_dir.is_dir():
    print(f"[{arm}] reusing KFold directory {kfold_dir}", flush=True)
  else:
    KFOLD_BASE.mkdir(parents=True, exist_ok=True)
    before = {p.resolve() for p in KFOLD_BASE.glob("KFold_5-*") if p.is_dir()}
    (arm_dir / "kfold_dirs_before.json").write_text(
        json.dumps(sorted(str(p) for p in before), indent=2) + "\n"
    )
    print(f"[{arm}] training MRSNet 5-fold (200 epochs)", flush=True)
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "MPLCONFIGDIR": "/tmp/mplconfig", "MPLBACKEND": "Agg"})
    run_logged([
        str(ROOT / "run-tfgpu.sh"), "mrsnet.py", "train",
        "--metabolites", "Cr", "GABA", "Gln", "Glu", "NAA",
        "--dataset", str(SIM_PATH),
        "--epochs", "200",
        "--batchsize", "16",
        "--norm", "sum",
        "--model", MODEL_ARCH,
        "--acquisitions", "edit_off", "edit_on",
        "--datatype", "imaginary", "real",
        "--validate", "5",
        "--gan_path", str(export_path),
    ], arm_dir / "kfold.log", env=env)
    after = {p.resolve() for p in KFOLD_BASE.glob("KFold_5-*") if p.is_dir()}
    created = sorted(after - before)
    if len(created) != 1:
      raise RuntimeError(f"{arm}: expected one new KFold directory, found {created}")
    kfold_dir = created[0]
    pointer.write_text(str(kfold_dir) + "\n")
    print(f"[{arm}] KFold directory: {kfold_dir}", flush=True)

  if completed_benchmarks(kfold_dir):
    print(f"[{arm}] five max-normalized benchmarks already complete", flush=True)
    return

  benchmark_log = arm_dir / "benchmark.log"
  with benchmark_log.open("a") as handle:
    for fold in range(5):
      result = kfold_dir / f"fold-{fold}/benchmark_all_max_concentration_errors.json"
      if result.is_file():
        continue
      print(f"[{arm}] benchmarking fold-{fold} with --norm max", flush=True)
      subprocess.run(
          [str(ROOT / "run-tfgpu.sh"), "mrsnet.py", "benchmark",
           "--model", str(kfold_dir / f"fold-{fold}"), "--norm", "max"],
          cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True,
      )
  if not completed_benchmarks(kfold_dir):
    raise RuntimeError(f"{arm}: one or more benchmark outputs are missing")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
  parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
  args = parser.parse_args()
  out_root = args.output if args.output.is_absolute() else ROOT / args.output
  for required in (SIM_PATH, BIGGABA_ROOT, CKPT_DIR):
    if not required.exists():
      raise FileNotFoundError(required)
  out_root.mkdir(parents=True, exist_ok=True)
  (out_root / "run_config.json").write_text(json.dumps({
      "scope": "frozen Probe T ep020 export-only completion of missing ROI table arms",
      "arms": {arm: ARMS[arm] for arm in args.arms},
      "sim_path": str(SIM_PATH.resolve()),
      "biggaba_root": str(BIGGABA_ROOT.resolve()),
      "checkpoint": str(CKPT_DIR.resolve()),
      "mrsnet": {"folds": 5, "epochs": 200, "training_norm": "sum", "benchmark_norm": "max", "batchsize": 16, "model": MODEL_ARCH},
  }, indent=2) + "\n")
  for arm in args.arms:
    run_arm(arm, ARMS[arm], out_root)
  subprocess.run([
      str(ROOT / ".venv/bin/python"),
      "models/cyclegan/GAN_check/analysis/summarise_roi_range_missing_arms.py",
      "--output", str(out_root),
  ], cwd=ROOT, check=True)


if __name__ == "__main__":
  main()
