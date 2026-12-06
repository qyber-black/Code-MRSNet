# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plot paired Flow diagnostic arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LANE_NAMES = ("OFF", "ON")
CHANNEL_NAMES = ("real", "imag")


def _load_pair(eval_dir: Path) -> tuple[np.ndarray, np.ndarray]:
  base = np.load(eval_dir / "base_pair.npy")
  fake = np.load(eval_dir / "fake_pair.npy")
  if base.shape != fake.shape:
    raise ValueError(f"base/fake shape mismatch: {base.shape} vs {fake.shape}")
  if base.ndim != 4 or base.shape[1] != 2 or base.shape[2] != 2:
    raise ValueError(f"expected pair arrays shaped (N,2,2,L), got {base.shape}")
  return base, fake


def _sample_indices(n: int, count: int) -> list[int]:
  count = max(1, min(count, n))
  return np.linspace(0, n - 1, count, dtype=int).tolist()


def plot_sample_overlays(base: np.ndarray, fake: np.ndarray, out: Path, count: int) -> None:
  idxs = _sample_indices(base.shape[0], count)
  x = np.arange(base.shape[-1])
  rows = [("OFF", base[:, 0, 0], fake[:, 0, 0]), ("ON", base[:, 1, 0], fake[:, 1, 0])]
  diff_base = base[:, 1, 0] - base[:, 0, 0]
  diff_fake = fake[:, 1, 0] - fake[:, 0, 0]
  rows.append(("DIFF", diff_base, diff_fake))

  fig, axes = plt.subplots(len(rows), len(idxs), figsize=(4.2 * len(idxs), 7.5), sharex=True)
  if len(idxs) == 1:
    axes = axes[:, None]
  for r, (name, base_view, fake_view) in enumerate(rows):
    for c, idx in enumerate(idxs):
      ax = axes[r, c]
      ax.plot(x, base_view[idx], color="#222222", linewidth=1.0, label="base")
      ax.plot(x, fake_view[idx], color="#d62728", linewidth=0.9, alpha=0.9, label="fake")
      ax.plot(x, fake_view[idx] - base_view[idx], color="#1f77b4", linewidth=0.7, alpha=0.75, label="residual")
      ax.set_title(f"{name} sample {idx}", fontsize=10)
      if c == 0:
        ax.set_ylabel("a.u.")
      ax.grid(alpha=0.18, linewidth=0.5)
  axes[0, 0].legend(loc="upper right", fontsize=8, frameon=False)
  for ax in axes[-1]:
    ax.set_xlabel("spectral index")
  fig.tight_layout()
  fig.savefig(out, dpi=180)
  plt.close(fig)


def plot_mean_overlays(base: np.ndarray, fake: np.ndarray, out: Path) -> None:
  x = np.arange(base.shape[-1])
  rows = [
      ("OFF real", base[:, 0, 0], fake[:, 0, 0]),
      ("ON real", base[:, 1, 0], fake[:, 1, 0]),
      ("DIFF real", base[:, 1, 0] - base[:, 0, 0], fake[:, 1, 0] - fake[:, 0, 0]),
  ]

  fig, axes = plt.subplots(len(rows), 1, figsize=(12, 8), sharex=True)
  for ax, (name, base_view, fake_view) in zip(axes, rows):
    base_mean = base_view.mean(axis=0)
    fake_mean = fake_view.mean(axis=0)
    resid_mean = (fake_view - base_view).mean(axis=0)
    resid_abs = np.abs(fake_view - base_view).mean(axis=0)
    ax.plot(x, base_mean, color="#222222", linewidth=1.1, label="base mean")
    ax.plot(x, fake_mean, color="#d62728", linewidth=1.0, label="fake mean")
    ax.plot(x, resid_mean, color="#1f77b4", linewidth=0.8, label="mean residual")
    ax.fill_between(x, -resid_abs, resid_abs, color="#1f77b4", alpha=0.12, linewidth=0, label="mean |residual|")
    ax.set_title(name, fontsize=11)
    ax.set_ylabel("a.u.")
    ax.grid(alpha=0.18, linewidth=0.5)
  axes[0].legend(loc="upper right", fontsize=8, frameon=False)
  axes[-1].set_xlabel("spectral index")
  fig.tight_layout()
  fig.savefig(out, dpi=180)
  plt.close(fig)


def plot_residual_heatmap(base: np.ndarray, fake: np.ndarray, out: Path) -> None:
  residual = np.abs(fake - base)
  views = [
      ("OFF real", residual[:, 0, 0]),
      ("ON real", residual[:, 1, 0]),
      ("DIFF real", np.abs((fake[:, 1, 0] - fake[:, 0, 0]) - (base[:, 1, 0] - base[:, 0, 0]))),
  ]

  vmax = max(np.percentile(view, 99.0) for _, view in views)
  fig, axes = plt.subplots(len(views), 1, figsize=(12, 7.5), sharex=True)
  for ax, (name, view) in zip(axes, views):
    im = ax.imshow(view, aspect="auto", interpolation="nearest", cmap="magma", vmin=0.0, vmax=vmax)
    ax.set_title(name, fontsize=11)
    ax.set_ylabel("sample")
  axes[-1].set_xlabel("spectral index")
  cbar = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015)
  cbar.set_label("|fake - base|")
  fig.savefig(out, dpi=180, bbox_inches="tight")
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--eval-dir", required=True, type=Path)
  parser.add_argument("--sample-count", type=int, default=6)
  args = parser.parse_args()

  base, fake = _load_pair(args.eval_dir)
  fig_dir = args.eval_dir / "figures"
  fig_dir.mkdir(parents=True, exist_ok=True)

  plot_sample_overlays(base, fake, fig_dir / "sample_overlays.png", args.sample_count)
  plot_mean_overlays(base, fake, fig_dir / "mean_overlays.png")
  plot_residual_heatmap(base, fake, fig_dir / "residual_heatmap.png")

  for path in sorted(fig_dir.glob("*.png")):
    print(path)


if __name__ == "__main__":
  main()
