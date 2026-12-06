# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Export full-dataset REG-CycleGAN generations in the legacy joblib format used by MRSNet --gan_path.

Mirrors flow/export_mrsnet_gan.py output schema: ``{lane_key: arr[:, None, :, :]}`` with
``arr`` shape ``(N, 2, L)`` (real, imaginary). Selection / filtering uses the in-graph
quantifier head netQ as the "teacher" for ranking; matches KFold_5-8 protocol when
called with ``--sim-data noise --base-sim-data noise --max-teacher-mae 0.08 --keep-ratio 0.2``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from mrsnet.generative_data import build_sim_reg_arrays, export_ds_with_concentrations
from mrsnet.gan_torch.reg_cyclegan_1d import load_reg_model_for_inference


def _device_from_arg(name: str) -> torch.device:
  if name == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  return torch.device(name)


def _load_sim_for_mode(
    sim_path: str,
    mode: str,
    target_len: int,
    *,
    force_clean: bool,
):
  sim_ds, sim_on, conc_on, sim_off, conc_off = build_sim_reg_arrays(
      sim_path,
      mode,
      target_len,
      force_clean=force_clean,
      normalise=True,
      norm="none",
  )
  if mode == "off":
    return sim_ds, sim_off, conc_off
  if mode == "on":
    return sim_ds, sim_on, conc_on
  raise RuntimeError(f"unsupported mode: {mode}")


def _metric_summary(values: np.ndarray, selected: np.ndarray) -> dict:
  quantiles = [0.5, 0.75, 0.9, 0.95, 0.99]
  sel = values[selected]
  rej = values[~selected]
  return {
      "all_mean": float(np.mean(values)) if values.size else None,
      "all_quantiles": {str(q): float(np.quantile(values, q)) for q in quantiles} if values.size else None,
      "selected_mean": float(np.mean(sel)) if sel.size else None,
      "rejected_mean": float(np.mean(rej)) if rej.size else None,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="Export REG-CycleGAN generations for MRSNet --gan_path training")
  parser.add_argument("--reg-base-dir", required=True,
                      help="REG train_result root (the directory holding <prefix>_Q.pth and outputs/checkpoints/)")
  parser.add_argument("--ckpt-prefix", default="OFF_REG", help="Checkpoint prefix; OFF_REG by default")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--mode", choices=["off", "on"], default="off")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--sim-data", choices=["clean", "noise"], default="clean",
                      help="SIM variant fed into the REG generator. Must match training --sim_data.")
  parser.add_argument("--base-sim-data", choices=["clean", "noise"], default="noise",
                      help="SIM variant kept at unselected positions. KFold_5-8 used noise.")
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--num-samples", type=int, default=0,
                      help="Truncate to first N samples; 0 = all (full 10000 for the standard SIM dataset).")
  parser.add_argument("--keep-ratio", type=float, default=1.0,
                      help="Fraction of samples to replace with REG outputs; rest stay as base SIM.")
  parser.add_argument("--max-teacher-mae", type=float, default=0.0,
                      help="Drop fakes whose netQ-vs-conc MAE exceeds this; 0 disables.")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--output-joblib", required=True)
  parser.add_argument("--output-summary", default="")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  args = parser.parse_args()

  device = _device_from_arg(args.device)
  print(f"[export-reg] loading REG checkpoint from {args.reg_base_dir} (prefix={args.ckpt_prefix})", flush=True)
  model = load_reg_model_for_inference(args.reg_base_dir, args.ckpt_prefix, device)
  model.eval()
  cfg = model.cfg
  print(f"[export-reg] cfg: in_channels={cfg.in_channels} out_channels={cfg.out_channels} "
        f"q_aux_channels={cfg.q_aux_channels} paired_joint_q={cfg.paired_joint_q} "
        f"style_source={cfg.style_source}", flush=True)

  force_clean_input = (args.sim_data == "clean")
  print(f"[export-reg] loading SIM input ({args.sim_data}) for forward pass", flush=True)
  sim_ds, sim_input_arr, conc_arr = _load_sim_for_mode(
      args.sim_path, args.mode, args.target_spec_len, force_clean=force_clean_input,
  )
  if args.base_sim_data == args.sim_data:
    sim_base = sim_input_arr.copy()
  else:
    print(f"[export-reg] loading base SIM ({args.base_sim_data})", flush=True)
    _, sim_base, _ = _load_sim_for_mode(
        args.sim_path, args.mode, args.target_spec_len,
        force_clean=(args.base_sim_data == "clean"),
    )

  n_total = int(sim_input_arr.shape[0])
  if args.num_samples > 0:
    n_total = min(n_total, args.num_samples)
    sim_input_arr = sim_input_arr[:n_total]
    sim_base = sim_base[:n_total]
    conc_arr = conc_arr[:n_total]
  print(f"[export-reg] sim samples={n_total}", flush=True)

  q_aux_arr = None
  if cfg.q_aux_channels > 0:
    if args.mode != "off":
      raise RuntimeError("q_aux (off_diff) only supported for --mode off")
    diff_arr, _ = export_ds_with_concentrations(
        sim_ds, "difference", args.target_spec_len, normalise=True, norm="none",
    )
    q_aux_arr = diff_arr[:n_total]
    if q_aux_arr.shape[1] != cfg.q_aux_channels:
      raise RuntimeError(
          f"q_aux channel mismatch: dataset diff has {q_aux_arr.shape[1]}, "
          f"model expects {cfg.q_aux_channels}"
      )
    print(f"[export-reg] using off_diff q_aux: shape={q_aux_arr.shape}", flush=True)

  fake_batches: list[np.ndarray] = []
  teacher_mae_batches: list[np.ndarray] = []
  rec_q_batches: list[np.ndarray] = []
  for start in range(0, n_total, args.batch_size):
    stop = min(start + args.batch_size, n_total)
    sim_batch = torch.from_numpy(np.asarray(sim_input_arr[start:stop], dtype=np.float32)).to(device)
    conc_batch_np = np.asarray(conc_arr[start:stop], dtype=np.float32)
    conc_batch = torch.from_numpy(conc_batch_np).to(device)
    aux_batch = (
        None if q_aux_arr is None
        else torch.from_numpy(np.asarray(q_aux_arr[start:stop], dtype=np.float32)).to(device)
    )
    with torch.no_grad():
      (
          _pred_params,
          _ideal_pred,
          fake_exp,
          rec_params,
          _joint_pred,
          _joint_rec,
      ) = model.forward_step(sim_batch, q_aux_input=aux_batch)
      rec_q = model.physics.param_to_quantity(rec_params)
      tm = torch.abs(rec_q - conc_batch).mean(dim=1)
    fake_batches.append(fake_exp.detach().cpu().numpy().astype(np.float32))
    teacher_mae_batches.append(tm.detach().cpu().numpy().astype(np.float32))
    rec_q_batches.append(rec_q.detach().cpu().numpy().astype(np.float32))
  fake_full = np.concatenate(fake_batches, axis=0)
  teacher_mae_full = np.concatenate(teacher_mae_batches, axis=0)
  rec_q_full = np.concatenate(rec_q_batches, axis=0)

  eligible = np.ones(fake_full.shape[0], dtype=bool)
  if args.max_teacher_mae > 0:
    eligible &= teacher_mae_full <= float(args.max_teacher_mae)
  keep_ratio = float(np.clip(args.keep_ratio, 0.0, 1.0))
  target_count = int(round(keep_ratio * fake_full.shape[0]))
  target_count = max(0, min(target_count, fake_full.shape[0]))
  selected = np.zeros(fake_full.shape[0], dtype=bool)
  if target_count > 0:
    candidate_idx = np.flatnonzero(eligible)
    effective = min(target_count, int(candidate_idx.shape[0]))
    if effective > 0:
      ranked = candidate_idx[np.argsort(teacher_mae_full[candidate_idx], kind="stable")]
      selected[ranked[:effective]] = True

  mixed = np.asarray(sim_base, dtype=np.float32).copy()
  mixed[selected] = fake_full[selected]
  lane_key = "edit_off" if args.mode == "off" else "edit_on"
  legacy_joblib = {lane_key: mixed[:, None, :, :]}

  out_path = Path(args.output_joblib)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(legacy_joblib, out_path)
  print(f"[export-reg] wrote gan_path joblib to {out_path} (shape={legacy_joblib[lane_key].shape})", flush=True)

  summary = {
      "reg_base_dir": str(Path(args.reg_base_dir).resolve()),
      "ckpt_prefix": args.ckpt_prefix,
      "mode": args.mode,
      "sim_path": args.sim_path,
      "sim_data": args.sim_data,
      "base_sim_data": args.base_sim_data,
      "num_samples": int(fake_full.shape[0]),
      "joblib_key": lane_key,
      "joblib_shape": list(legacy_joblib[lane_key].shape),
      "keep_ratio": keep_ratio,
      "max_teacher_mae": float(args.max_teacher_mae),
      "eligible_count": int(eligible.sum()),
      "selected_count": int(selected.sum()),
      "selected_fraction": float(np.mean(selected.astype(np.float32))),
      "model_cfg": {
          "in_channels": cfg.in_channels,
          "out_channels": cfg.out_channels,
          "num_metabolites": cfg.num_metabolites,
          "q_aux_channels": cfg.q_aux_channels,
          "paired_joint_q": cfg.paired_joint_q,
          "lambda_q_ensemble": cfg.lambda_q_ensemble,
          "style_source": cfg.style_source,
          "exp_discriminator_view": cfg.exp_discriminator_view,
          "lambda_delta_smooth": cfg.lambda_delta_smooth,
      },
      "selection_metrics": {
          "teacher_mae": _metric_summary(teacher_mae_full, selected),
      },
      "metabolites": list(sim_ds.metabolites),
  }
  summary_path = Path(args.output_summary) if args.output_summary else out_path.with_suffix(".summary.json")
  summary_path.write_text(json.dumps(summary, indent=2))
  print(f"[export-reg] wrote summary to {summary_path}", flush=True)


if __name__ == "__main__":
  main()
