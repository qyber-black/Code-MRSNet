# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare REG-generated fake_off spectra against the original SIM (and optionally
against another REG run side-by-side).

Reads each REG run dir (the ``--train_result`` directory used at training time)
and expects to find:

- ``reg_fake_off.joblib`` (produced by ``mrsnet.gan_torch.export_reg_mrsnet_gan``)
- ``run_config.json`` (written by ``reg_cyclegan_train_torch.train_with_args``;
  used to locate the SIM cache).

Outputs side-by-side overlay+residual plots (real / imag / magnitude) for a
sample of both-selected positions, plus an aggregate per-ROI mean
``|fake_real - SIM_real|`` table written to the console and to a CSV. ROI bands
shaded on the figure: Cr 3.0 ppm, Glx 2.25 ppm, NAA 2.0 ppm.

Run for every new REG export: a quick visual check that fake_off does not
rewrite metabolite peaks AND a quantitative ROI-aggregate diagnostic.

Example
-------

::

    python -m GAN_check.plot_reg_vs_sim \\
      --reg-base-dirs models/cyclegan/GAN_check/reg_v1_pilot/A1_active_best \\
                       models/cyclegan/GAN_check/reg_v1_pilot/B1_lambda3p0 \\
      --labels A1 B1.2 \\
      --num-samples 6 \\
      --output-dir models/cyclegan/GAN_check/reg_v1_pilot/compare_a1_vs_b12_vs_sim
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_ROIS: dict[str, tuple[float, float, str]] = {
    "Cr_3ppm": (-3.2, -2.8, "tab:purple"),
    "Glx_2p25ppm": (-2.4, -2.1, "tab:green"),
    "NAA_2ppm": (-2.2, -1.8, "tab:orange"),
}
COLORS = ["tab:blue", "tab:red", "tab:olive", "tab:cyan", "tab:pink"]


def _load_sim_cache(sim_path: str, target_len: int) -> tuple[np.ndarray, np.ndarray]:
  """Return (sim_clean, sim_noisy) memory-maps in (N, 2, L) layout.

  Falls back gracefully if one variant is missing (returns same array twice).
  """
  cache = Path(sim_path) / "_reg_cache"
  clean_p = cache / f"edit_off_{target_len}_clean_normon_none_input.npy"
  noisy_p = cache / f"edit_off_{target_len}_auto_normon_none_input.npy"
  if not clean_p.exists() and not noisy_p.exists():
    raise FileNotFoundError(
        f"No SIM cache under {cache}; expected at least one of "
        f"{clean_p.name} / {noisy_p.name}. Run REG training first to populate."
    )
  if clean_p.exists():
    sim_clean = np.load(clean_p, mmap_mode="r")
  else:
    sim_clean = None
  if noisy_p.exists():
    sim_noisy = np.load(noisy_p, mmap_mode="r")
  else:
    sim_noisy = None
  if sim_clean is None:
    sim_clean = sim_noisy
  if sim_noisy is None:
    sim_noisy = sim_clean
  return sim_clean, sim_noisy


def _selected_mask(fake_arr: np.ndarray, base_arr: np.ndarray, atol: float = 1e-7) -> np.ndarray:
  diff = np.max(np.abs(fake_arr - base_arr[: fake_arr.shape[0]]), axis=(1, 2))
  return diff > atol


def _resolve_run(reg_dir: Path) -> tuple[np.ndarray, str, int]:
  """Load fake_off and resolve sim_path/target_spec_len from run_config.json."""
  cfg_path = reg_dir / "run_config.json"
  if not cfg_path.exists():
    raise FileNotFoundError(f"{cfg_path} missing — was this dir produced by reg_cyclegan_train_torch.py?")
  cfg = json.loads(cfg_path.read_text())
  sim_path = cfg["options"].get("sim_path") or cfg.get("dataset_summary", {}).get("sim_path")
  if not sim_path:
    raise RuntimeError(f"sim_path not found in {cfg_path}")
  target_len = int(
      cfg["options"].get("target_spec_len")
      or cfg.get("dataset_summary", {}).get("target_spec_len")
      or 2048
  )
  joblib_path = reg_dir / "reg_fake_off.joblib"
  if not joblib_path.exists():
    raise FileNotFoundError(
        f"{joblib_path} missing — run mrsnet.gan_torch.export_reg_mrsnet_gan first."
    )
  payload = joblib.load(joblib_path)
  if "edit_off" not in payload:
    raise RuntimeError(f"{joblib_path} missing 'edit_off' key (current keys: {list(payload)})")
  fake = payload["edit_off"][:, 0, :, :]  # (N, 2, L)
  return fake, str(sim_path), target_len


def _roi_mean_abs(fake_real: np.ndarray, ref_real: np.ndarray, ri: np.ndarray) -> float:
  return float(np.mean(np.abs(fake_real[:, ri] - ref_real[:, ri])))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument(
      "--reg-base-dirs",
      nargs="+",
      required=True,
      help="One or more REG train_result directories. Each must contain reg_fake_off.joblib and run_config.json.",
  )
  parser.add_argument(
      "--labels",
      nargs="*",
      default=None,
      help="Display labels in the same order as --reg-base-dirs. Defaults to dir basenames.",
  )
  parser.add_argument("--num-samples", type=int, default=6, help="How many sample plots to write")
  parser.add_argument("--seed", type=int, default=0, help="RNG seed for sample-index selection")
  parser.add_argument(
      "--output-dir",
      type=str,
      default="",
      help=(
          "Output directory; defaults to <first reg-base-dir>/compare_vs_sim/ when one dir is "
          "given, else parent_of_first/compare_<labelA>_vs_<labelB>_vs_sim/."
      ),
  )
  parser.add_argument(
      "--explicit-indices",
      type=str,
      default="",
      help="Comma-separated sample indices; overrides --num-samples / --seed.",
  )
  parser.add_argument("--dpi", type=int, default=150)
  args = parser.parse_args()

  reg_dirs = [Path(d).resolve() for d in args.reg_base_dirs]
  labels = args.labels if args.labels else [d.name for d in reg_dirs]
  if len(labels) != len(reg_dirs):
    raise SystemExit(f"--labels length ({len(labels)}) must match --reg-base-dirs length ({len(reg_dirs)})")

  fakes: list[np.ndarray] = []
  sim_paths: list[str] = []
  target_lens: list[int] = []
  for d in reg_dirs:
    fake, sim_path, tlen = _resolve_run(d)
    fakes.append(fake)
    sim_paths.append(sim_path)
    target_lens.append(tlen)
    print(f"[plot-reg-vs-sim] loaded {d.name}: fake shape={fake.shape} sim_path={sim_path}")
  if len(set(sim_paths)) != 1:
    raise SystemExit(f"All runs must share sim_path; got {set(sim_paths)}")
  if len(set(target_lens)) != 1:
    raise SystemExit(f"All runs must share target_spec_len; got {set(target_lens)}")
  sim_path = sim_paths[0]
  target_len = target_lens[0]

  sim_clean, sim_noisy = _load_sim_cache(sim_path, target_len)
  print(f"[plot-reg-vs-sim] sim_clean: shape={sim_clean.shape} dtype={sim_clean.dtype}")
  print(f"[plot-reg-vs-sim] sim_noisy: shape={sim_noisy.shape} dtype={sim_noisy.dtype}")

  if args.output_dir:
    out_dir = Path(args.output_dir)
  elif len(reg_dirs) == 1:
    out_dir = reg_dirs[0] / "compare_vs_sim"
  else:
    joined = "_vs_".join(labels)
    out_dir = reg_dirs[0].parent / f"compare_{joined}_vs_sim"
  out_dir.mkdir(parents=True, exist_ok=True)
  print(f"[plot-reg-vs-sim] output -> {out_dir}")

  # Find sample indices that are SELECTED (non-passthrough) in every run.
  sel_mask = np.ones(fakes[0].shape[0], dtype=bool)
  for f in fakes:
    sel_mask &= _selected_mask(f, sim_noisy)
  sel_idx = np.flatnonzero(sel_mask)
  print(f"[plot-reg-vs-sim] both-selected count: {sel_idx.size}/{sel_mask.size}")
  if sel_idx.size == 0:
    raise SystemExit("No sample positions are 'selected' (REG-generated, not noisy passthrough) across all runs.")

  if args.explicit_indices:
    chosen = np.array([int(s) for s in args.explicit_indices.split(",") if s.strip() != ""], dtype=np.int64)
    chosen = chosen[np.isin(chosen, sel_idx)]
  else:
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(sel_idx, size=min(args.num_samples, sel_idx.size), replace=False)
    chosen.sort()
  print(f"[plot-reg-vs-sim] chosen indices: {chosen.tolist()}")

  ppm = np.linspace(-4.5, -1.0, target_len)

  for idx in chosen:
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    s_clean = sim_clean[idx]
    s_noisy = sim_noisy[idx]
    s_clean_real, s_clean_imag = s_clean[0], s_clean[1]
    s_noisy_real, s_noisy_imag = s_noisy[0], s_noisy[1]
    s_clean_mag = np.sqrt(s_clean_real**2 + s_clean_imag**2)
    s_noisy_mag = np.sqrt(s_noisy_real**2 + s_noisy_imag**2)
    run_data = []
    for k, fake in enumerate(fakes):
      real, imag = fake[idx, 0], fake[idx, 1]
      mag = np.sqrt(real**2 + imag**2)
      run_data.append((real, imag, mag))

    sim_views = [
        ("Real", s_noisy_real, s_clean_real, "real"),
        ("Imag", s_noisy_imag, s_clean_imag, "imag"),
        ("Magnitude", s_noisy_mag, s_clean_mag, "mag"),
    ]
    for col, (lbl, sim_n, sim_c, channel) in enumerate(sim_views):
      ax_top = axes[0, col]
      ax_bot = axes[1, col]
      ax_top.plot(ppm, sim_n, label="SIM noisy", color="#666", linewidth=1.0, alpha=0.9)
      if channel == "mag":
        ax_top.plot(
            ppm, sim_c, label="SIM clean", color="#bbb", linewidth=0.8, alpha=0.7, linestyle="--"
        )
      for k, label in enumerate(labels):
        color = COLORS[k % len(COLORS)]
        ax_top.plot(ppm, run_data[k][col], label=f"{label} fake_off", color=color, linewidth=1.0, alpha=0.85)
        ax_bot.plot(ppm, run_data[k][col] - sim_n, label=f"{label} − SIM", color=color, linewidth=0.9)
      ax_top.set_title(f"{lbl} — sample {idx}")
      ax_top.invert_xaxis()
      ax_top.legend(fontsize=8, loc="upper right")
      ax_top.grid(alpha=0.25)
      if col == 0:
        ax_top.set_ylabel("amplitude")
      ax_bot.axhline(0, color="black", linewidth=0.5)
      ax_bot.invert_xaxis()
      ax_bot.set_title(f"{lbl} residual: fake_off − SIM noisy")
      ax_bot.set_xlabel("ppm")
      ax_bot.legend(fontsize=8, loc="upper right")
      ax_bot.grid(alpha=0.25)
      if col == 0:
        ax_bot.set_ylabel("Δ")
      for lo, hi, color in DEFAULT_ROIS.values():
        ax_top.axvspan(lo, hi, alpha=0.06, color=color)
        ax_bot.axvspan(lo, hi, alpha=0.06, color=color)

    title_runs = " vs ".join(labels)
    fig.suptitle(f"Sample {idx} — REG fake_off vs SIM noisy ({title_runs})")
    fig.tight_layout()
    out_path = out_dir / f"compare_sample_{int(idx):05d}.png"
    fig.savefig(out_path, dpi=args.dpi)
    plt.close(fig)
    print(f"[plot-reg-vs-sim] wrote {out_path.name}")

  # Aggregate ROI table over both-selected positions.
  rows = []
  print("\n=== Aggregate per-ROI mean |fake_real − reference_real| over both-selected samples ===")
  header = f"{'ROI':<14}"
  for label in labels:
    header += f"{label + ' vs noisy':>22}{label + ' vs clean':>22}"
  print(header)
  for name, (lo, hi, _color) in DEFAULT_ROIS.items():
    ri = np.where((ppm >= min(lo, hi)) & (ppm <= max(lo, hi)))[0]
    row = {"roi": name, "lo_ppm": lo, "hi_ppm": hi}
    line = f"{name:<14}"
    for k, label in enumerate(labels):
      sub_fake = fakes[k][sel_idx]
      sub_noisy = sim_noisy[sel_idx]
      sub_clean = sim_clean[sel_idx]
      v_n = _roi_mean_abs(sub_fake[:, 0, :], sub_noisy[:, 0, :], ri)
      v_c = _roi_mean_abs(sub_fake[:, 0, :], sub_clean[:, 0, :], ri)
      row[f"{label}_vs_noisy"] = v_n
      row[f"{label}_vs_clean"] = v_c
      line += f"{v_n:>22.5f}{v_c:>22.5f}"
    print(line)
    rows.append(row)

  csv_path = out_dir / "roi_aggregate.csv"
  with open(csv_path, "w", newline="") as f:
    if rows:
      writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
      writer.writeheader()
      for r in rows:
        writer.writerow(r)
  print(f"\n[plot-reg-vs-sim] wrote {csv_path.name}")


if __name__ == "__main__":
  main()
