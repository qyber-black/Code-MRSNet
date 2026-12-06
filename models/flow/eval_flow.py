# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Benchmark-blind evaluation for the standalone flow framework."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mrsnet.generative_data import build_benchmark_arrays
from models.flow.config import DataConfig
from models.flow.data import build_style_view, load_biggaba_data, load_sim_data, roi_mask, split_arrays, to_torch
from models.flow.io import load_content_ae_bundle, load_flow_bundle, load_legacy_reg_quantifier, load_qpm_bundle
from models.flow.losses import apply_residual_roi_gate, apply_residual_tanh_clamp
from models.flow.metrics import concentration_summary, domain_gap_summary, roi_pair_metrics
from models.flow.models import FlowCondition, sample_rectified_flow


def _device_from_arg(name: str) -> torch.device:
  if name == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  return torch.device(name)


def _resolve_ckpt(path_like: str, default_name: str) -> Path:
  path = Path(path_like)
  if path.is_dir():
    candidate = path / default_name
    if candidate.exists():
      return candidate
  return path


def _log(message: str) -> None:
  print(message, flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description="Evaluate the standalone flow framework")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--biggaba-root", required=True)
  parser.add_argument("--benchmark-path", default="")
  parser.add_argument("--mode", choices=["on", "off"], default="off")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--val-ratio", type=float, default=0.1)
  parser.add_argument("--val-seed", type=int, default=42)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--sampling-steps", type=int, default=16)
  parser.add_argument("--max-eval-batches", type=int, default=0)
  parser.add_argument("--style-bank-limit", type=int, default=0)
  parser.add_argument("--legacy-reg-ckpt", default="")
  parser.add_argument("--qpm-ckpt", required=True)
  parser.add_argument("--ae-ckpt", required=True)
  parser.add_argument("--flow-ckpt", required=True)
  parser.add_argument("--output-dir", default="outputs/flow_runs/eval")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  args = parser.parse_args()

  device = _device_from_arg(args.device)
  out_dir = Path(args.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  _log(f"[eval] output_dir={out_dir}")
  _log(f"[eval] device={device}")
  _log(f"[eval] loading qpm bundle from {_resolve_ckpt(args.qpm_ckpt, 'qpm_best.pt')}")

  qpm_bundle = load_qpm_bundle(_resolve_ckpt(args.qpm_ckpt, "qpm_best.pt"), device)
  _log(f"[eval] loading content ae bundle from {_resolve_ckpt(args.ae_ckpt, 'content_ae_best.pt')}")
  ae_bundle = load_content_ae_bundle(_resolve_ckpt(args.ae_ckpt, "content_ae_best.pt"), device)
  _log(f"[eval] loading flow bundle from {_resolve_ckpt(args.flow_ckpt, 'flow_best.pt')}")
  flow_bundle = load_flow_bundle(_resolve_ckpt(args.flow_ckpt, "flow_best.pt"), device)

  teacher = qpm_bundle["teacher"]
  physics = qpm_bundle["physics"]
  content_ae = ae_bundle["model"]
  residual_decoder = flow_bundle["residual_decoder"]
  style_encoder = flow_bundle["style_encoder"]
  flow = flow_bundle["flow"]
  aux_quantifier = flow_bundle["aux_quantifier"]
  metabolites = list(qpm_bundle["metabolites"])
  residual_tanh_ratio = float(flow_bundle["cfg"].get("residual_tanh_ratio", 0.0))
  residual_roi_attenuation = float(flow_bundle["cfg"].get("residual_roi_attenuation", 1.0))
  peak_binary = torch.from_numpy(roi_mask(args.target_spec_len, invert=False)).to(device=device, dtype=torch.float32).view(1, 1, -1)
  legacy_quantifier = None
  if args.legacy_reg_ckpt:
    prefix = "ON_REG" if args.mode == "on" else "OFF_REG"
    _log(f"[eval] loading legacy REG quantifier from {args.legacy_reg_ckpt}")
    legacy_quantifier = load_legacy_reg_quantifier(args.legacy_reg_ckpt, prefix, device)["quantifier"]

  data_cfg = DataConfig(
      sim_path=args.sim_path,
      biggaba_root=args.biggaba_root,
      benchmark_path=args.benchmark_path,
      mode=args.mode,
      target_spec_len=args.target_spec_len,
      sim_data="clean",
      val_ratio=args.val_ratio,
      val_seed=args.val_seed,
  )
  _log(f"[eval] loading sim data from {data_cfg.sim_path}")
  sim_clean, conc, _ = load_sim_data(
      data_cfg,
      normalise=True,
      force_clean=True,
  )
  sim_split = split_arrays(sim_clean, conc, args.val_ratio, args.val_seed)
  sim_eval = sim_split.val_x if sim_split.val_x is not None else sim_split.train_x
  conc_eval = sim_split.val_y if sim_split.val_y is not None else sim_split.train_y
  _log(
      "[eval] sim eval sizes: "
      f"train={sim_split.train_x.shape[0]} val={0 if sim_split.val_x is None else sim_split.val_x.shape[0]} "
      f"eval={sim_eval.shape[0]}"
  )

  _log(f"[eval] loading BigGABA data from {data_cfg.biggaba_root}")
  biggaba = load_biggaba_data(data_cfg)
  biggaba_split = split_arrays(biggaba, None, args.val_ratio, args.val_seed + 101)
  style_bank = biggaba_split.val_x if biggaba_split.val_x is not None else biggaba_split.train_x
  if style_bank.shape[0] == 0:
    raise RuntimeError("No BigGABA holdout/style bank available for evaluation.")
  if args.style_bank_limit > 0 and style_bank.shape[0] > args.style_bank_limit:
    style_bank = style_bank[:args.style_bank_limit]
  _log(
      "[eval] style bank sizes: "
      f"train={biggaba_split.train_x.shape[0]} val={0 if biggaba_split.val_x is None else biggaba_split.val_x.shape[0]} "
      f"used={style_bank.shape[0]}"
  )

  rng = np.random.default_rng(args.val_seed + 999)
  fake_batches = []
  pred_batches = []
  aux_pred_batches = []
  legacy_pred_batches = []
  total_batches = (sim_eval.shape[0] + args.batch_size - 1) // args.batch_size
  if args.max_eval_batches > 0:
    total_batches = min(total_batches, args.max_eval_batches)
  _log(f"[eval] generating fake spectra: batches={total_batches} sampling_steps={args.sampling_steps}")
  for batch_idx, start in enumerate(range(0, sim_eval.shape[0], args.batch_size)):
    if args.max_eval_batches > 0 and batch_idx >= args.max_eval_batches:
      break
    stop = min(start + args.batch_size, sim_eval.shape[0])
    conc_batch = conc_eval[start:stop]
    style_idx = rng.choice(style_bank.shape[0], size=stop - start, replace=True)
    style_np = style_bank[style_idx]
    with torch.no_grad():
      q_batch = to_torch(conc_batch, device)
      content = physics(physics.quantity_to_param(q_batch))
      z_c = content_ae.encoder(content)
      base_content = content_ae.decoder(z_c)
      style_view = to_torch(build_style_view(style_np), device)
      style = style_encoder(style_view)
      cond = FlowCondition(z_content=z_c, concentrations=q_batch, style=style)
      z_r = sample_rectified_flow(flow, cond, steps=args.sampling_steps, device=device)
      r_hat = residual_decoder(z_r, z_c)
      r_hat = apply_residual_tanh_clamp(r_hat, base_content, ratio=residual_tanh_ratio)
      r_hat = apply_residual_roi_gate(r_hat, peak_binary, attenuation=residual_roi_attenuation)
      fake = base_content + r_hat
      pred_q = teacher(fake)
      aux_pred_q = aux_quantifier(fake) if aux_quantifier is not None else None
      legacy_pred_q = legacy_quantifier(fake) if legacy_quantifier is not None else None
    fake_batches.append(fake.detach().cpu().numpy().astype(np.float32))
    pred_batches.append(pred_q.detach().cpu().numpy().astype(np.float32))
    if aux_pred_q is not None:
      aux_pred_batches.append(aux_pred_q.detach().cpu().numpy().astype(np.float32))
    if legacy_pred_q is not None:
      legacy_pred_batches.append(legacy_pred_q.detach().cpu().numpy().astype(np.float32))

  fake_eval = np.concatenate(fake_batches, axis=0)
  pred_eval = np.concatenate(pred_batches, axis=0)
  sim_eval = sim_eval[:fake_eval.shape[0]]
  conc_eval = conc_eval[:pred_eval.shape[0]]
  conc_metrics = concentration_summary(conc_eval, pred_eval, metabolites)
  aux_conc_metrics = None
  if aux_pred_batches:
    aux_pred_eval = np.concatenate(aux_pred_batches, axis=0)
    aux_conc_metrics = concentration_summary(conc_eval, aux_pred_eval, metabolites)
  legacy_conc_metrics = None
  if legacy_pred_batches:
    legacy_pred_eval = np.concatenate(legacy_pred_batches, axis=0)
    legacy_conc_metrics = concentration_summary(conc_eval, legacy_pred_eval, metabolites)
  content_metrics = roi_pair_metrics(sim_eval, fake_eval)

  real_target = style_bank
  if args.benchmark_path:
    _log(f"[eval] loading benchmark target from {args.benchmark_path}")
    bench_on, bench_off = build_benchmark_arrays(args.benchmark_path, metabolites, args.mode, args.target_spec_len)
    benchmark = bench_on if args.mode == "on" else bench_off
    if benchmark.size > 0:
      real_target = benchmark
  _log(f"[eval] real target source={'benchmark' if (args.benchmark_path and real_target is not style_bank) else 'biggaba_holdout'} count={real_target.shape[0]}")

  gap_metrics = domain_gap_summary(sim_eval, fake_eval, real_target)
  summary = {
      "mode": args.mode,
      "num_samples": int(sim_eval.shape[0]),
      "metabolites": metabolites,
      "concentration": conc_metrics,
      "aux_concentration": aux_conc_metrics,
      "legacy_reg_concentration": legacy_conc_metrics,
      "content_gap": content_metrics,
      "domain_gap": gap_metrics,
      "real_target_source": "benchmark" if (args.benchmark_path and real_target is not style_bank) else "biggaba_holdout",
      "sampling_steps": args.sampling_steps,
  }
  Path(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  np.save(out_dir / "fake_eval.npy", fake_eval)
  np.save(out_dir / "sim_eval.npy", sim_eval)
  np.save(out_dir / "pred_q.npy", pred_eval)
  if aux_pred_batches:
    np.save(out_dir / "aux_pred_q.npy", aux_pred_eval)
  if legacy_pred_batches:
    np.save(out_dir / "legacy_pred_q.npy", legacy_pred_eval)
  _log(f"[eval] saved summary to {out_dir / 'summary.json'}")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
