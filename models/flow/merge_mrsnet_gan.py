# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Merge single-lane MRSNet gan_path joblibs into one multi-acquisition joblib."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def _normalise_payload(path: Path) -> dict[str, np.ndarray]:
  payload = joblib.load(path)
  if not isinstance(payload, dict):
    raise RuntimeError(f"{path} does not contain a dict payload")
  normalised: dict[str, np.ndarray] = {}
  for key, value in payload.items():
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 1 and arr.shape[2] == 2:
      arr = arr[:, 0, :, :]
    if arr.ndim != 3 or arr.shape[1] != 2:
      raise RuntimeError(f"{path} has unsupported tensor for {key}: shape={arr.shape}")
    normalised[key] = arr
  return normalised


def main() -> None:
  parser = argparse.ArgumentParser(description="Merge edit_off/edit_on gan_path joblibs")
  parser.add_argument("--off-joblib", default="", help="Joblib containing edit_off tensors")
  parser.add_argument("--on-joblib", default="", help="Joblib containing edit_on tensors")
  parser.add_argument("--output-joblib", required=True)
  parser.add_argument("--output-summary", default="")
  args = parser.parse_args()

  merged: dict[str, np.ndarray] = {}
  sources: dict[str, str] = {}

  for label, raw_path in (("edit_off", args.off_joblib), ("edit_on", args.on_joblib)):
    if not raw_path:
      continue
    path = Path(raw_path)
    payload = _normalise_payload(path)
    if label not in payload:
      raise RuntimeError(f"{path} does not contain expected key {label}")
    arr = payload[label]
    if merged:
      sample_count = min([arr.shape[0], *[value.shape[0] for value in merged.values()]])
      merged = {key: value[:sample_count] for key, value in merged.items()}
      arr = arr[:sample_count]
    merged[label] = arr
    sources[label] = str(path)

  if not merged:
    raise RuntimeError("Nothing to merge; provide at least one of --off-joblib or --on-joblib")

  legacy_payload = {key: value[:, None, :, :] for key, value in merged.items()}
  out_path = Path(args.output_joblib)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(legacy_payload, out_path)

  summary = {
      "sources": sources,
      "keys": sorted(legacy_payload.keys()),
      "sample_count": int(next(iter(merged.values())).shape[0]),
      "shapes": {key: list(value.shape) for key, value in legacy_payload.items()},
  }
  summary_path = Path(args.output_summary) if args.output_summary else out_path.with_suffix(".summary.json")
  summary_path.write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
