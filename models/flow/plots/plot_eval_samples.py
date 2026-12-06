# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plot selected flow evaluation samples against the original SIM spectra."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PLOT_MODES = ("real", "imaginary", "magnitude", "phase")


def _parse_indices(value: str) -> list[int]:
  indices: list[int] = []
  for token in value.split(","):
    token = token.strip()
    if not token:
      continue
    indices.append(int(token))
  if not indices:
    raise argparse.ArgumentTypeError("No sample indices were provided.")
  return indices


def _load_arrays(eval_dir: str, sim_npy: str, fake_npy: str) -> tuple[np.ndarray, np.ndarray, dict]:
  summary: dict = {}
  if eval_dir:
    eval_path = Path(eval_dir)
    sim_path = Path(sim_npy) if sim_npy else eval_path / "sim_eval.npy"
    fake_path = Path(fake_npy) if fake_npy else eval_path / "fake_eval.npy"
    summary_path = eval_path / "summary.json"
    if summary_path.exists():
      summary = json.loads(summary_path.read_text())
  else:
    if not sim_npy or not fake_npy:
      raise ValueError("Provide either --eval-dir or both --sim-npy and --fake-npy.")
    sim_path = Path(sim_npy)
    fake_path = Path(fake_npy)
  sim_eval = np.load(sim_path)
  fake_eval = np.load(fake_path)
  if sim_eval.shape != fake_eval.shape:
    raise ValueError(f"Shape mismatch: sim={sim_eval.shape}, fake={fake_eval.shape}")
  return sim_eval, fake_eval, summary


def _component(spec: np.ndarray, mode: str) -> np.ndarray:
  real = spec[0]
  imag = spec[1]
  if mode == "real":
    return real
  if mode == "imaginary":
    return imag
  complex_spec = real + 1j * imag
  if mode == "magnitude":
    return np.abs(complex_spec)
  if mode == "phase":
    return np.unwrap(np.angle(complex_spec))
  raise ValueError(f"Unsupported plot mode: {mode}")


def _default_output(eval_dir: str, indices: list[int]) -> Path:
  stem = "samples_" + "_".join(str(i) for i in indices)
  if eval_dir:
    out_dir = Path(eval_dir) / "plots"
  else:
    out_dir = Path("flow_runs") / "plots"
  out_dir.mkdir(parents=True, exist_ok=True)
  return out_dir / f"{stem}.png"


def main() -> None:
  parser = argparse.ArgumentParser(description="Plot selected flow evaluation spectra against original SIM spectra")
  parser.add_argument("--eval-dir", default="", help="Directory produced by flow.eval_flow")
  parser.add_argument("--sim-npy", default="", help="Optional override for sim_eval.npy")
  parser.add_argument("--fake-npy", default="", help="Optional override for fake_eval.npy")
  parser.add_argument("--indices", type=_parse_indices, required=True, help="Comma-separated sample indices, e.g. 0,5,10")
  parser.add_argument(
      "--plot-mode",
      choices=["all", *PLOT_MODES],
      default="all",
      help="Which spectral views to plot",
  )
  parser.add_argument("--output", default="", help="PNG output path")
  parser.add_argument("--dpi", type=int, default=160)
  parser.add_argument("--title", default="", help="Optional custom title")
  args = parser.parse_args()

  sim_eval, fake_eval, summary = _load_arrays(args.eval_dir, args.sim_npy, args.fake_npy)
  modes = list(PLOT_MODES) if args.plot_mode == "all" else [args.plot_mode]
  indices = args.indices
  for idx in indices:
    if idx < 0 or idx >= sim_eval.shape[0]:
      raise IndexError(f"Sample index {idx} is out of range for {sim_eval.shape[0]} samples.")

  x = np.arange(sim_eval.shape[-1], dtype=np.int32)
  n_rows = len(indices)
  n_cols = len(modes)
  fig, axes = plt.subplots(
      n_rows,
      n_cols,
      figsize=(4.8 * n_cols, 2.8 * n_rows),
      squeeze=False,
      constrained_layout=True,
  )

  mode_label = summary.get("mode", "unknown")
  title = args.title or f"Flow Sample Compare ({mode_label})"
  fig.suptitle(title)

  for row, idx in enumerate(indices):
    sim_spec = sim_eval[idx]
    fake_spec = fake_eval[idx]
    for col, mode in enumerate(modes):
      ax = axes[row][col]
      ax.plot(x, _component(sim_spec, mode), label="original", linewidth=1.4, alpha=0.95)
      ax.plot(x, _component(fake_spec, mode), label="flow", linewidth=1.2, alpha=0.9)
      ax.set_title(f"sample {idx} | {mode}")
      ax.set_xlabel("point")
      ax.grid(alpha=0.2)
      if col == 0:
        ax.set_ylabel("amplitude")
      if row == 0 and col == n_cols - 1:
        ax.legend(loc="best", fontsize=9)

  output_path = Path(args.output) if args.output else _default_output(args.eval_dir, indices)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(output_path, dpi=args.dpi)
  plt.close(fig)
  print(output_path)


if __name__ == "__main__":
  main()
