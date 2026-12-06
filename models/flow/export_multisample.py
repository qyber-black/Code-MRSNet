# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Multi-sample posterior augmentation export wrapper (Plan step 3).

For each content c, sample K independent fakes from the SAME flow ckpt with K different seeds, then
concatenate the K joblibs along the sample axis. Optionally writes a Kx-expanded MRSNet dataset
folder so stock MRSNet can pair each fake with the corresponding content metadata.

Avoids the opposing-bias trap of the qpres_v1 ⊕ flow_v7 hybrid (KFold_5-24): all K samples come from
the same flow ckpt, so per-metabolite inductive bias is consistent across replicas.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np


def _write_mrsnet_dataset_copy(src_dataset: Path, out_dataset: Path, k: int) -> None:
  """Create a Kx-expanded MRSNet dataset folder for a Kx gan_path payload."""
  if k <= 1:
    raise ValueError("K must be greater than 1 to create an expanded dataset")
  info_path = src_dataset / "info.joblib"
  if not info_path.is_file():
    raise FileNotFoundError(f"Missing MRSNet dataset info file: {info_path}")

  out_dataset.mkdir(parents=True, exist_ok=True)

  for item in src_dataset.iterdir():
    if item.is_file() and item.name not in {"info.joblib", "spectra_clean.joblib", "spectra_noisy.joblib"}:
      shutil.copy2(item, out_dataset / item.name)

  info = joblib.load(info_path)
  if "concentrations" in info:
    info["concentrations"] = list(info["concentrations"]) * k
  info["name"] = f"{info.get('name', src_dataset.name)}_K{k}"
  joblib.dump(info, out_dataset / "info.joblib", compress=0)

  wrote_spectra = False
  for spectra_name in ("spectra_clean.joblib", "spectra_noisy.joblib"):
    spectra_path = src_dataset / spectra_name
    if spectra_path.is_file():
      spectra = joblib.load(spectra_path)
      joblib.dump(list(spectra) * k, out_dataset / spectra_name, compress=0)
      wrote_spectra = True
  if not wrote_spectra:
    raise FileNotFoundError(
        f"Expected at least one spectra joblib in {src_dataset}: "
        "spectra_clean.joblib or spectra_noisy.joblib"
    )


def _run_single_export(args: argparse.Namespace, seed: int, out_joblib: Path, out_summary: Path) -> None:
  cmd = [
      sys.executable, "-m", "flow.export_paired_mrsnet_gan" if args.paired else "flow.export_mrsnet_gan",
      "--sim-path", args.sim_path,
      "--biggaba-root", args.biggaba_root,
      "--target-spec-len", str(args.target_spec_len),
      "--batch-size", str(args.batch_size),
      "--sampling-steps", str(args.sampling_steps),
      "--keep-ratio", str(args.keep_ratio),
      "--max-teacher-mae", str(args.max_teacher_mae),
      "--seed", str(seed),
      "--output-joblib", str(out_joblib),
      "--output-summary", str(out_summary),
  ]
  if args.paired:
    cmd += [
        "--off-qpm-ckpt", args.off_qpm_ckpt,
        "--on-qpm-ckpt", args.on_qpm_ckpt,
        "--off-ae-ckpt", args.off_ae_ckpt,
        "--on-ae-ckpt", args.on_ae_ckpt,
        "--paired-flow-ckpt", args.flow_ckpt,
        "--sim-data", args.sim_data,
    ]
  else:
    cmd += [
        "--mode", args.mode,
        "--qpm-ckpt", args.off_qpm_ckpt,
        "--ae-ckpt", args.off_ae_ckpt,
        "--flow-ckpt", args.flow_ckpt,
        "--base-sim-data", args.sim_data,
    ]
  print(f"[multisample] seed={seed} -> {out_joblib}", flush=True)
  subprocess.run(cmd, check=True)


def main() -> None:
  p = argparse.ArgumentParser(description="K-sample posterior augmentation export wrapper")
  p.add_argument("--K", type=int, default=4, help="Number of fakes per content (multiplies dataset Kx)")
  p.add_argument("--seeds", nargs="+", type=int, default=None,
                 help="Optional explicit seeds (length must equal K). Defaults to 7,13,42,123,256... up to K.")
  p.add_argument("--paired", action="store_true", help="Use paired export pipeline")
  p.add_argument("--sim-path", required=True)
  p.add_argument("--biggaba-root", required=True)
  p.add_argument("--mode", choices=["on", "off"], default="off")
  p.add_argument("--target-spec-len", type=int, default=2048)
  p.add_argument("--sim-data", choices=["clean", "noisy"], default="noisy")
  p.add_argument("--batch-size", type=int, default=64)
  p.add_argument("--sampling-steps", type=int, default=4)
  p.add_argument("--keep-ratio", type=float, default=0.2)
  p.add_argument("--max-teacher-mae", type=float, default=0.08)
  p.add_argument("--off-qpm-ckpt", required=True)
  p.add_argument("--on-qpm-ckpt", default="")
  p.add_argument("--off-ae-ckpt", required=True)
  p.add_argument("--on-ae-ckpt", default="")
  p.add_argument("--flow-ckpt", required=True)
  p.add_argument("--output-joblib", required=True, help="Final K-sample joblib")
  p.add_argument("--output-summary", default="", help="Optional summary JSON path")
  p.add_argument("--output-mrsnet-dataset", default="",
                 help="Optional Kx-expanded dataset folder to pass to MRSNet with --gan_path.")
  p.add_argument("--keep-singles", action="store_true",
                 help="Keep the K intermediate single-seed joblibs (otherwise deleted after concat).")
  args = p.parse_args()

  K = int(args.K)
  if args.seeds is not None:
    if len(args.seeds) != K:
      raise SystemExit(f"--seeds length {len(args.seeds)} != K={K}")
    seeds = list(args.seeds)
  else:
    defaults = [7, 13, 42, 123, 256, 512, 1024, 2048, 4096, 8192]
    seeds = defaults[:K] if K <= len(defaults) else list(range(K))

  out_path = Path(args.output_joblib)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  tmp_dir = out_path.parent / f"_multisample_tmp_{out_path.stem}"
  tmp_dir.mkdir(exist_ok=True)

  single_paths: list[Path] = []
  summary_paths: list[Path] = []
  for k, s in enumerate(seeds):
    sub_jb = tmp_dir / f"seed{s}.joblib"
    sub_su = tmp_dir / f"seed{s}.summary.json"
    _run_single_export(args, s, sub_jb, sub_su)
    single_paths.append(sub_jb)
    summary_paths.append(sub_su)

  print(f"[multisample] concatenating {K} joblibs along sample axis...", flush=True)
  payload: dict[str, np.ndarray] = {}
  for jb_path in single_paths:
    sub = joblib.load(jb_path)
    for key, arr in sub.items():
      arr_np = np.asarray(arr, dtype=np.float32)
      payload.setdefault(key, []).append(arr_np)
  payload = {k: np.concatenate(v, axis=0) for k, v in payload.items()}
  joblib.dump(payload, out_path, compress=0)
  for key, arr in payload.items():
    print(f"  {key}: shape={tuple(arr.shape)}")

  if args.output_mrsnet_dataset:
    ds_out = Path(args.output_mrsnet_dataset)
    print(f"[multisample] writing Kx MRSNet dataset: {ds_out}", flush=True)
    _write_mrsnet_dataset_copy(Path(args.sim_path), ds_out, K)
    print(
        "[multisample] MRSNet usage: "
        f"--dataset {ds_out} --gan_path {out_path}",
        flush=True,
    )

  if args.output_summary:
    import json
    # combine summaries: for each metric, take mean across the K runs (rough overview only)
    summaries = [json.load(open(p)) for p in summary_paths]
    combined = {
        "K": K,
        "seeds": seeds,
        "single_summaries": summaries,
        "joblib_total_samples": int(next(iter(payload.values())).shape[0]),
    }
    Path(args.output_summary).write_text(json.dumps(combined, indent=2))

  if not args.keep_singles:
    shutil.rmtree(tmp_dir)
  print(f"[multisample] done: {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
  main()
