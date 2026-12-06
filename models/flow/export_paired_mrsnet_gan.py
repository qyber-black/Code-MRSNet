# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Export paired off/on generations directly to a dual-lane MRSNet gan_path joblib."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from models.flow.data import roi_mask, to_torch
from models.flow.io import load_content_ae_bundle, load_qpm_bundle
from models.flow.losses import apply_residual_roi_gate, apply_residual_tanh_clamp
from models.flow.metrics import concentration_summary
from models.flow.paired.data import (
    PairedDataConfig,
    build_paired_style_view,
    load_paired_biggaba_data,
    load_paired_sim_data,
)
from models.flow.paired.models import (
    PairedConditionalRectifiedFlow,
    PairedFlowCondition,
    PairedResidualAutoencoder,
    PairedResidualDecoder,
    PairedStyleEncoder,
    sample_paired_rectified_flow,
)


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


def _magnitude_phase_view(x: np.ndarray) -> np.ndarray:
  real = np.asarray(x[:, 0, :], dtype=np.float32)
  imag = np.asarray(x[:, 1, :], dtype=np.float32)
  mag = np.sqrt(np.maximum(real**2 + imag**2, 0.0)).astype(np.float32)
  mag_scale = np.maximum(np.max(mag, axis=1, keepdims=True), 1e-8).astype(np.float32)
  mag = (mag / mag_scale).astype(np.float32)
  phase = ((np.arctan2(imag, real).astype(np.float32) / np.float32(np.pi)) + 1.0) / 2.0
  return np.stack([mag, phase.astype(np.float32)], axis=1).astype(np.float32)


def _combined_score(
    teacher_mae: np.ndarray,
    roi_l1: np.ndarray,
    downstream_l1: np.ndarray,
    diff_l1: np.ndarray,
    *,
    roi_weight: float,
    downstream_weight: float,
    diff_weight: float,
) -> np.ndarray:
  def _scale(x: np.ndarray) -> float:
    mean = float(np.mean(x))
    return mean if mean > 0 else 1.0

  return (
      (teacher_mae / _scale(teacher_mae))
      + (float(roi_weight) * (roi_l1 / _scale(roi_l1)))
      + (float(downstream_weight) * (downstream_l1 / _scale(downstream_l1)))
      + (float(diff_weight) * (diff_l1 / _scale(diff_l1)))
  )


def _load_paired_bundle(path: Path, device: torch.device) -> dict[str, object]:
  ckpt = torch.load(path, map_location=device, weights_only=False)
  cfg = ckpt["model_cfg"]
  latent_channels = int(cfg["latent_channels"])
  base_channels = int(cfg["base_channels"])
  style_dim = int(cfg["style_dim"])
  style_base = int(cfg["style_base"])
  hidden_dim = int(cfg["hidden_dim"])
  num_flow_layers = int(cfg["num_flow_layers"])
  target_spec_len = int(cfg["target_spec_len"])

  latent_len = target_spec_len // 8
  style_encoder = PairedStyleEncoder(in_channels=6, style_dim=style_dim, base=style_base).to(device)
  style_encoder.load_state_dict(ckpt["paired_style_encoder_state"])
  style_encoder.eval()

  residual_ae = PairedResidualAutoencoder(latent_channels=latent_channels, base=base_channels).to(device)
  residual_ae.load_state_dict(ckpt["paired_residual_ae_state"])
  residual_ae.eval()

  residual_decoder = PairedResidualDecoder(
      latent_channels=latent_channels,
      content_channels=latent_channels,
      base=base_channels,
  ).to(device)
  residual_decoder.load_state_dict(ckpt["paired_residual_decoder_state"])
  residual_decoder.eval()

  flow = PairedConditionalRectifiedFlow(
      residual_shape=(latent_channels, latent_len),
      concentration_dim=int(cfg["num_metabolites"]),
      style_dim=style_dim,
      hidden_dim=hidden_dim,
      num_layers=num_flow_layers,
  ).to(device)
  flow.load_state_dict(ckpt["paired_flow_state"])
  flow.eval()

  return {"style_encoder": style_encoder, "residual_ae": residual_ae, "residual_decoder": residual_decoder, "flow": flow, "cfg": cfg, "ckpt": ckpt}


def main() -> None:
  parser = argparse.ArgumentParser(description="Export paired off/on flow generations for MRSNet")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--biggaba-root", required=True)
  parser.add_argument("--paired-flow-ckpt", required=True)
  parser.add_argument("--off-qpm-ckpt", default="")
  parser.add_argument("--on-qpm-ckpt", default="")
  parser.add_argument("--off-ae-ckpt", default="")
  parser.add_argument("--on-ae-ckpt", default="")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--sampling-steps", type=int, default=4)
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--keep-ratio", type=float, default=0.2)
  parser.add_argument("--num-candidates", type=int, default=1)
  parser.add_argument("--style-bank-limit", type=int, default=0)
  parser.add_argument("--num-samples", type=int, default=0)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--max-teacher-mae", type=float, default=0.0)
  parser.add_argument("--max-roi-l1", type=float, default=0.0)
  parser.add_argument("--score-roi-weight", type=float, default=1.0)
  parser.add_argument("--score-downstream-weight", type=float, default=1.0)
  parser.add_argument("--score-diff-weight", type=float, default=1.0)
  parser.add_argument(
      "--residual-tanh-ratio",
      type=float,
      default=0.0,
      help="Residual tanh clamp ratio. If 0, read from checkpoint model_cfg (preferred). Only set explicitly to override.",
  )
  parser.add_argument(
      "--sim-data",
      choices=["clean", "noisy"],
      default="noisy",
      help="Which SIM variant to load for non-replaced samples in the joblib (default: noisy).",
  )
  parser.add_argument(
      "--include-edit-on",
      action="store_true",
      default=False,
      help="Include generated edit_on in the joblib. Default: False (edit_on comes from the original dataset).",
  )
  parser.add_argument("--output-joblib", required=True)
  parser.add_argument("--output-summary", default="")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  args = parser.parse_args()

  device = _device_from_arg(args.device)
  paired_ckpt = _resolve_ckpt(args.paired_flow_ckpt, "paired_flow_best.pt")
  paired_bundle = _load_paired_bundle(paired_ckpt, device)
  paired_cfg = paired_bundle["cfg"]
  raw_ckpt = paired_bundle["ckpt"]

  off_qpm_ckpt = args.off_qpm_ckpt or raw_ckpt["off_qpm_ckpt"]
  on_qpm_ckpt = args.on_qpm_ckpt or raw_ckpt["on_qpm_ckpt"]
  off_ae_ckpt = args.off_ae_ckpt or raw_ckpt["off_ae_ckpt"]
  on_ae_ckpt = args.on_ae_ckpt or raw_ckpt["on_ae_ckpt"]

  off_qpm = load_qpm_bundle(_resolve_ckpt(off_qpm_ckpt, "qpm_best.pt"), device)
  on_qpm = load_qpm_bundle(_resolve_ckpt(on_qpm_ckpt, "qpm_best.pt"), device)
  off_ae = load_content_ae_bundle(_resolve_ckpt(off_ae_ckpt, "content_ae_best.pt"), device)
  on_ae = load_content_ae_bundle(_resolve_ckpt(on_ae_ckpt, "content_ae_best.pt"), device)

  data_cfg = PairedDataConfig(
      sim_path=args.sim_path,
      biggaba_root=args.biggaba_root,
      target_spec_len=args.target_spec_len,
      sim_data=args.sim_data,
      val_ratio=0.0,
      val_seed=args.seed,
  )
  sim = load_paired_sim_data(data_cfg, normalise=True, force_clean=None)
  if args.num_samples > 0:
    sim.edit_off = sim.edit_off[: args.num_samples]
    sim.edit_on = sim.edit_on[: args.num_samples]
    sim.concentrations = sim.concentrations[: args.num_samples]

  style_bank = load_paired_biggaba_data(data_cfg)
  if args.style_bank_limit > 0 and style_bank.edit_off.shape[0] > args.style_bank_limit:
    style_bank.edit_off = style_bank.edit_off[: args.style_bank_limit]
    style_bank.edit_on = style_bank.edit_on[: args.style_bank_limit]
  if style_bank.edit_off.shape[0] == 0:
    raise RuntimeError("No paired BigGABA samples available for style bank")

  peak_mask = roi_mask(args.target_spec_len, invert=False).astype(np.float32).reshape(1, 1, -1)
  peak_binary = torch.from_numpy(peak_mask[:, 0, :]).to(device=device, dtype=torch.float32).view(1, 1, -1)

  style_encoder = paired_bundle["style_encoder"]
  residual_decoder = paired_bundle["residual_decoder"]
  flow = paired_bundle["flow"]
  residual_tanh_ratio = float(args.residual_tanh_ratio) if args.residual_tanh_ratio > 0.0 else float(paired_cfg.get("residual_tanh_ratio", 0.2))
  residual_roi_attenuation = float(paired_cfg.get("residual_roi_attenuation", 1.0))

  rng = np.random.default_rng(args.seed)
  fake_off_batches: list[np.ndarray] = []
  fake_on_batches: list[np.ndarray] = []
  pred_off_batches: list[np.ndarray] = []
  pred_on_batches: list[np.ndarray] = []
  teacher_mae_batches: list[np.ndarray] = []
  roi_l1_batches: list[np.ndarray] = []
  downstream_l1_batches: list[np.ndarray] = []
  diff_l1_batches: list[np.ndarray] = []

  for start in range(0, sim.edit_off.shape[0], args.batch_size):
    stop = min(start + args.batch_size, sim.edit_off.shape[0])
    conc_batch = sim.concentrations[start:stop]
    q_batch = to_torch(conc_batch, device)
    with torch.no_grad():
      off_content = off_qpm["physics"](off_qpm["physics"].quantity_to_param(q_batch))
      on_content = on_qpm["physics"](on_qpm["physics"].quantity_to_param(q_batch))
      z_off = off_ae["model"].encoder(off_content)
      z_on = on_ae["model"].encoder(on_content)
      base_off = off_ae["model"].decoder(z_off)
      base_on = on_ae["model"].decoder(z_on)
      z_content_pair = torch.stack([z_off, z_on], dim=1)
      base_pair = torch.stack([base_off, base_on], dim=1)

    original_pair = np.stack([sim.edit_off[start:stop], sim.edit_on[start:stop]], axis=1).astype(np.float32)
    original_downstream = np.stack(
        [_magnitude_phase_view(sim.edit_off[start:stop]), _magnitude_phase_view(sim.edit_on[start:stop])],
        axis=1,
    ).astype(np.float32)
    original_diff = sim.edit_on[start:stop] - sim.edit_off[start:stop]
    best_payload = None
    best_score = None

    for _ in range(max(1, int(args.num_candidates))):
      style_idx = rng.choice(style_bank.edit_off.shape[0], size=stop - start, replace=True)
      style_view = to_torch(
          build_paired_style_view(style_bank.edit_off[style_idx], style_bank.edit_on[style_idx]),
          device,
      )
      with torch.no_grad():
        style = style_encoder(style_view)
        cond = PairedFlowCondition(z_content_pair=z_content_pair, concentrations=q_batch, style=style)
        z_pair = sample_paired_rectified_flow(flow, cond, steps=args.sampling_steps, device=device)
        delta_pair = residual_decoder(z_pair, z_content_pair)
        delta_pair = apply_residual_tanh_clamp(
            delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3]),
            base_pair.view(-1, base_pair.shape[2], base_pair.shape[3]),
            ratio=residual_tanh_ratio,
        ).view_as(delta_pair)
        delta_pair = apply_residual_roi_gate(
            delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3]),
            peak_binary,
            attenuation=residual_roi_attenuation,
        ).view_as(delta_pair)
        fake_pair = base_pair + delta_pair
        pred_off = off_qpm["teacher"](fake_pair[:, 0])
        pred_on = on_qpm["teacher"](fake_pair[:, 1])

      fake_np = fake_pair.detach().cpu().numpy().astype(np.float32)
      pred_off_np = pred_off.detach().cpu().numpy().astype(np.float32)
      pred_on_np = pred_on.detach().cpu().numpy().astype(np.float32)
      teacher_mae = 0.5 * (
          np.mean(np.abs(pred_off_np - conc_batch), axis=1) + np.mean(np.abs(pred_on_np - conc_batch), axis=1)
      )
      roi_l1 = np.mean(np.abs((fake_np - original_pair) * peak_mask.reshape(1, 1, 1, -1)), axis=(1, 2, 3)).astype(np.float32)
      fake_downstream = np.stack([_magnitude_phase_view(fake_np[:, 0]), _magnitude_phase_view(fake_np[:, 1])], axis=1)
      downstream_l1 = np.mean(np.abs(fake_downstream - original_downstream), axis=(1, 2, 3)).astype(np.float32)
      diff_l1 = np.mean(np.abs((fake_np[:, 1] - fake_np[:, 0]) - original_diff), axis=(1, 2)).astype(np.float32)
      score = _combined_score(
          teacher_mae.astype(np.float32),
          roi_l1,
          downstream_l1,
          diff_l1,
          roi_weight=float(args.score_roi_weight),
          downstream_weight=float(args.score_downstream_weight),
          diff_weight=float(args.score_diff_weight),
      ).astype(np.float32)
      if best_score is None:
        best_score = score
        best_payload = (fake_np, pred_off_np, pred_on_np, teacher_mae.astype(np.float32), roi_l1, downstream_l1, diff_l1)
      else:
        better = score < best_score
        if np.any(better):
          assert best_payload is not None
          bf, bpo, bpn, btm, br, bd, bdf = best_payload
          bf[better] = fake_np[better]
          bpo[better] = pred_off_np[better]
          bpn[better] = pred_on_np[better]
          btm[better] = teacher_mae.astype(np.float32)[better]
          br[better] = roi_l1[better]
          bd[better] = downstream_l1[better]
          bdf[better] = diff_l1[better]
          best_score[better] = score[better]
          best_payload = (bf, bpo, bpn, btm, br, bd, bdf)

    assert best_payload is not None
    fake_np, pred_off_np, pred_on_np, teacher_mae, roi_l1, downstream_l1, diff_l1 = best_payload
    fake_off_batches.append(fake_np[:, 0])
    fake_on_batches.append(fake_np[:, 1])
    pred_off_batches.append(pred_off_np)
    pred_on_batches.append(pred_on_np)
    teacher_mae_batches.append(teacher_mae)
    roi_l1_batches.append(roi_l1)
    downstream_l1_batches.append(downstream_l1)
    diff_l1_batches.append(diff_l1)

  fake_off = np.concatenate(fake_off_batches, axis=0)
  fake_on = np.concatenate(fake_on_batches, axis=0)
  pred_off = np.concatenate(pred_off_batches, axis=0)
  pred_on = np.concatenate(pred_on_batches, axis=0)
  teacher_mae = np.concatenate(teacher_mae_batches, axis=0)
  roi_l1 = np.concatenate(roi_l1_batches, axis=0)
  downstream_l1 = np.concatenate(downstream_l1_batches, axis=0)
  diff_l1 = np.concatenate(diff_l1_batches, axis=0)

  eligible = np.ones(fake_off.shape[0], dtype=bool)
  if args.max_teacher_mae > 0:
    eligible &= teacher_mae <= float(args.max_teacher_mae)
  if args.max_roi_l1 > 0:
    eligible &= roi_l1 <= float(args.max_roi_l1)

  score = _combined_score(
      teacher_mae,
      roi_l1,
      downstream_l1,
      diff_l1,
      roi_weight=float(args.score_roi_weight),
      downstream_weight=float(args.score_downstream_weight),
      diff_weight=float(args.score_diff_weight),
  )
  target_count = int(round(float(np.clip(args.keep_ratio, 0.0, 1.0)) * fake_off.shape[0]))
  target_count = max(0, min(target_count, fake_off.shape[0]))
  selected = np.zeros(fake_off.shape[0], dtype=bool)
  if target_count > 0:
    candidate_idx = np.flatnonzero(eligible)
    effective = min(target_count, candidate_idx.shape[0])
    if effective > 0:
      ranked = candidate_idx[np.argsort(score[candidate_idx], kind="stable")]
      selected[ranked[:effective]] = True

  mixed_off = sim.edit_off.copy()
  mixed_off[selected] = fake_off[selected]
  payload: dict[str, np.ndarray] = {"edit_off": mixed_off[:, None, :, :]}
  if args.include_edit_on:
    mixed_on = sim.edit_on.copy()
    mixed_on[selected] = fake_on[selected]
    payload["edit_on"] = mixed_on[:, None, :, :]

  out_path = Path(args.output_joblib)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(payload, out_path)

  summary = {
      "sim_path": args.sim_path,
      "biggaba_root": args.biggaba_root,
      "paired_flow_ckpt": str(paired_ckpt),
      "num_samples": int(fake_off.shape[0]),
      "sampling_steps": int(args.sampling_steps),
      "num_candidates": int(max(1, int(args.num_candidates))),
      "keep_ratio": float(np.clip(args.keep_ratio, 0.0, 1.0)),
      "selected_count": int(np.sum(selected)),
      "selected_fraction": float(np.mean(selected.astype(np.float32))),
      "joblib_shapes": {k: list(v.shape) for k, v in payload.items()},
      "filters": {
          "max_teacher_mae": float(args.max_teacher_mae),
          "max_roi_l1": float(args.max_roi_l1),
      },
      "score_weights": {
          "roi": float(args.score_roi_weight),
          "downstream": float(args.score_downstream_weight),
          "diff": float(args.score_diff_weight),
      },
      "teacher_concentration_off": concentration_summary(sim.concentrations, pred_off, sim.metabolites),
      "teacher_concentration_on": concentration_summary(sim.concentrations, pred_on, sim.metabolites),
      "selection_metrics": {
          "teacher_mae": {
              "all_mean": float(np.mean(teacher_mae)),
              "selected_mean": float(np.mean(teacher_mae[selected])) if np.any(selected) else None,
          },
          "roi_l1": {
              "all_mean": float(np.mean(roi_l1)),
              "selected_mean": float(np.mean(roi_l1[selected])) if np.any(selected) else None,
          },
          "downstream_l1": {
              "all_mean": float(np.mean(downstream_l1)),
              "selected_mean": float(np.mean(downstream_l1[selected])) if np.any(selected) else None,
          },
          "diff_l1": {
              "all_mean": float(np.mean(diff_l1)),
              "selected_mean": float(np.mean(diff_l1[selected])) if np.any(selected) else None,
          },
      },
  }
  summary_path = Path(args.output_summary) if args.output_summary else out_path.with_suffix(".summary.json")
  summary_path.write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
