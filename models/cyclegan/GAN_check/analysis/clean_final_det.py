#!/usr/bin/env python3
#
# clean_final_det.py - MRSNet - deterministic generator inference for the clean final 100K stage
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Run a run_clean_final stage with recorded torch numerics on an RTX PRO 6000.

MRSNET_FINAL_NUMERICS selects the numerics: "default" (torch defaults, TF32 allowed, as when the frozen
10K banks were built; the setting of record) or "strict" (allow_tf32 False for matmul and cuDNN,
cudnn.deterministic True, cudnn.benchmark False). Under "strict" the rebuilt 10K core CycleGAN bank
differs from the frozen one (max 9.6e-3) because the frozen banks were built with TF32; under "default" it
is bit for bit. The visible device must be an RTX PRO 6000 (not the RTX 5090). The settings are recorded
in clean_final_100k_v1/generator_inference.jsonl before the stage given on the command line runs
(banks, verify-10k).

Extra stage verify-channels: rebuild the 10K channel banks (J, H, L, U, V) with run_clean_final's row
functions under these settings and report, per bank, the maximum absolute difference to the frozen bank
and the per-row difference relative to the row's OFF complex maximum. The decided tolerance for the
channel banks is a maximum absolute difference of 3e-3 in bank units; the result is written to
clean_final_100k_v1/verify_10k_channels.json.
"""

import json
import runpy
import sys
import time

import numpy as np
import torch

TOLERANCE = 3e-3


def settings():
  """Apply and return the selected inference numerics; require an RTX PRO 6000."""
  import os
  mode = os.environ.get("MRSNET_FINAL_NUMERICS", "default")
  if mode not in ("default", "strict"):
    raise SystemExit(f"STOP: unknown MRSNET_FINAL_NUMERICS {mode}")
  if mode == "strict":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
  name = torch.cuda.get_device_name(0)
  if "RTX PRO 6000" not in name:
    raise SystemExit(f"STOP: generator inference must run on an RTX PRO 6000, got {name}")
  return {"numerics": mode, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
          "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "cudnn_deterministic": torch.backends.cudnn.deterministic,
          "cudnn_benchmark": torch.backends.cudnn.benchmark, "device": name, "torch": torch.__version__, "cuda": torch.version.cuda,
          "cudnn": torch.backends.cudnn.version()}


def verify_channels(final, record):
  """Per-row comparison of rebuilt and frozen 10K channel banks."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import run_clean_core as core
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  mask = mi.protected_mask(2048)
  result = {}

  def compare(tag, built, frozen_path, sl):
    frozen = np.asarray(np.load(frozen_path, mmap_mode="r")[sl])
    diff = np.abs(built.astype(np.float64) - frozen).reshape(len(frozen), -1).max(axis=1)
    off_max = np.hypot(frozen[:, 0, 0], frozen[:, 0, 1]).max(axis=1)
    rel = diff / off_max
    e = result.setdefault(tag, {"rows": 0, "bitwise_rows": 0, "max_abs": 0.0, "max_rel_to_row_OFF_max": 0.0,
                                "rel": []})
    e["rows"] += len(frozen)
    e["bitwise_rows"] += int((diff == 0).sum())
    e["max_abs"] = max(e["max_abs"], float(diff.max()))
    e["max_rel_to_row_OFF_max"] = max(e["max_rel_to_row_OFF_max"], float(rel.max()))
    e["rel"].append(rel)

  for bid in core.BLOCKS:
    gan = core.CORE / bid / "gan"
    cfg = paired.binding(gan)
    noisy = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      divisor = d["train_divisor"]
    banks = core.CORE / bid / "caeq/banks"
    chan = final.CHANNELS / bid / "caeq/banks"
    models = final.channel_models(bid, {"J", "H", "L", "U", "V"})
    sim = np.load(banks / "S_input.npy", mmap_mode="r")
    gbank = np.load(banks / "G_input.npy", mmap_mode="r")
    kbank = np.load(banks / "K_input.npy", mmap_mode="r")
    with np.load(final.CHANNELS / bid / "J/paired_donors.npz") as donors:
      j_off, j_on, j_assigned = donors["scaled_off"], donors["scaled_on"], donors["assignment"]
    for start in range(0, len(noisy), 64):
      sl = slice(start, min(start + 64, len(noisy)))
      compare("J", final.joint_rows(np.asarray(noisy[sl]), divisor[sl], np.ascontiguousarray(j_on[j_assigned[sl]]),
                                    np.ascontiguousarray(j_off[j_assigned[sl]]), models["J"], mask),
              chan / "J_input.npy", sl)
    model, rng, _ = models["H"]
    for start in range(0, len(gbank), 64):
      sl = slice(start, min(start + 64, len(gbank)))
      compare("H", final.guided_rows(np.asarray(gbank[sl]), model, rng), chan / "H_input.npy", sl)
    model, rng, _ = models["L"]
    for start in range(0, len(gbank), 64):
      sl = slice(start, min(start + 64, len(gbank)))
      made = final.preserving_rows(np.asarray(sim[sl]), np.asarray(gbank[sl]), np.asarray(kbank[sl]), model, rng, mask)
      for x, rows_x in made.items():
        compare(x, rows_x, chan / f"{x}_input.npy", sl)
    print(f"[verify-channels] {bid} done", flush=True)
  for e in result.values():
    rel = np.concatenate(e.pop("rel"))
    e["p99_rel_to_row_OFF_max"] = float(np.quantile(rel, 0.99))
    e["median_rel_to_row_OFF_max"] = float(np.median(rel))
    e["within_tolerance"] = e["max_abs"] <= TOLERANCE
  out = {"status": "CHANNEL_BANKS_WITHIN_TOLERANCE" if all(e["within_tolerance"] for e in result.values())
         else "CHANNEL_BANKS_EXCEED_TOLERANCE", "tolerance_max_abs_bank_units": TOLERANCE,
         "settings": record, "banks": result, "unix": time.time()}
  final.write(final.FINAL / f"verify_10k_channels_{record['numerics']}.json", out)
  print(json.dumps(out, indent=2), flush=True)


def main():
  """Apply the settings, record them, run the stage."""
  record = settings()
  from models.cyclegan.GAN_check.analysis import run_clean_final as final
  final.FINAL.mkdir(parents=True, exist_ok=True)
  with (final.FINAL / "generator_inference.jsonl").open("a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "unix": time.time(), **record}) + "\n")
  if sys.argv[1:2] == ["verify-channels"]:
    verify_channels(final, record)
    return
  sys.argv = ["run_clean_final", *sys.argv[1:]]
  runpy.run_module("models.cyclegan.GAN_check.analysis.run_clean_final", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
  main()
