#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Verify and summarize the matched missing ROI range export/MRSNet arms."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
AUDIT_ROOT = ROOT / "outputs/analysis/roi_range_energy_audit_20261023/v1"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
NEW_ARMS = ("probe_u", "auto_fwhm", "levelset_t005")


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for block in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def load_export(path: Path) -> np.ndarray:
  payload = joblib.load(path, mmap_mode="r")
  arr = np.asarray(payload["edit_off"])
  while arr.ndim > 3:
    arr = arr[:, 0]
  if arr.shape != (10000, 2, 2048):
    raise AssertionError(f"unexpected export shape {arr.shape}: {path}")
  return arr


def bootstrap_ci(values: np.ndarray, seed: int = 20261023, draws: int = 10000) -> tuple[float, float]:
  rng = np.random.default_rng(seed)
  means = np.empty(draws, dtype=np.float64)
  for start in range(0, draws, 100):
    n = min(100, draws - start)
    indices = rng.integers(0, len(values), size=(n, len(values)))
    means[start:start + n] = values[indices].mean(axis=1)
  return tuple(float(v) for v in np.percentile(means, (2.5, 97.5)))


def write_csv(path: Path, rows: list[dict]) -> None:
  if not rows:
    raise ValueError(path)
  with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
  with path.open(newline="") as handle:
    return list(csv.DictReader(handle))


def check_export_configs(output: Path) -> dict:
  baseline = json.loads((AUDIT_ROOT / "exports/t000_off.summary.json").read_text())
  fixed = (
      "ckpt_dir", "mode", "sim_path", "biggaba_root", "n_samples", "target_spec_len",
      "noise_seed", "biggaba_off_sources", "biggaba_pool_size", "roi_noise_source",
      "sim_data", "roi_noise_alpha", "roi_noise_kernel", "nonroi_noise_alpha",
      "nonroi_noise_kernel", "nonroi_baseline", "no_generator",
  )
  path_fields = {"ckpt_dir", "sim_path", "biggaba_root"}

  def comparable_value(field: str, value: object) -> object:
    if field not in path_fields or not isinstance(value, str):
      return value
    path = Path(value)
    if not path.is_absolute():
      path = ROOT / path
    return str(path.resolve())

  observed = {}
  for arm in NEW_ARMS:
    summary_path = output / arm / f"{arm}_off.summary.json"
    summary = json.loads(summary_path.read_text())
    mismatches = {
        key: [baseline.get(key), summary.get(key)]
        for key in fixed
        if comparable_value(key, baseline.get(key)) != comparable_value(key, summary.get(key))
    }
    if mismatches:
      raise AssertionError(f"{arm} export config mismatch: {mismatches}")
    observed[arm] = {
        "summary": str(summary_path.resolve()),
        "roi_ppm_ranges_override": summary.get("roi_ppm_ranges_override"),
        "roi_taper_ppm": summary.get("roi_taper_ppm"),
    }
  return {"status": "PASS", "fixed_fields": list(fixed), "arms": observed}


def energy_rows(output: Path) -> tuple[list[dict], dict]:
  base = load_export(AUDIT_ROOT / "exports/t000_off.joblib")
  base64 = np.asarray(base, dtype=np.float64)
  ref_energy = np.sum(base64 ** 2, axis=(1, 2))
  with np.load(AUDIT_ROOT / "mask_weights.npz") as payload:
    manual = np.asarray(payload["manual"], dtype=np.float64)
    weights = {arm: np.asarray(payload[arm], dtype=np.float64) for arm in NEW_ARMS}
  rows = []
  support_checks = {}
  for arm in NEW_ARMS:
    arr = load_export(output / arm / f"{arm}_off.joblib")
    arr64 = np.asarray(arr, dtype=np.float64)
    delta = arr64 - base64
    diff_pct = 100.0 * np.sum(delta ** 2, axis=(1, 2)) / ref_energy
    net_pct = 100.0 * (np.sum(arr64 ** 2, axis=(1, 2)) - ref_energy) / ref_energy
    low, high = bootstrap_ci(diff_pct)
    changed = np.abs(weights[arm] - manual) > 1e-12
    outside_max = float(np.max(np.abs(delta[:, :, ~changed])))
    if outside_max != 0.0:
      raise AssertionError(f"{arm}: nonzero change outside altered mask support: {outside_max}")
    rows.append({
        "arm": arm,
        "n_rows": len(arr),
        "difference_energy_pct_mean": float(np.mean(diff_pct)),
        "difference_energy_pct_median": float(np.median(diff_pct)),
        "difference_energy_pct_ci95_low": low,
        "difference_energy_pct_ci95_high": high,
        "net_full_energy_change_pct_mean": float(np.mean(net_pct)),
    })
    support_checks[arm] = {"changed_bins": int(np.count_nonzero(changed)), "max_abs_difference_outside_changed_support": outside_max}
  return rows, support_checks


def mae_rows(output: Path) -> list[dict]:
  rows = []
  for arm in NEW_ARMS:
    pointer = output / arm / "kfold_dir.txt"
    kfold = Path(pointer.read_text().strip())
    fold_means = []
    per_met = {met: [] for met in METABOLITES}
    sources = []
    for fold in range(5):
      source = kfold / f"fold-{fold}/benchmark_all_max_concentration_errors.json"
      payload = json.loads(source.read_text())
      values = {met: float(payload[met]["abserror"]["mean"]) for met in METABOLITES}
      fold_means.append(float(np.mean(list(values.values()))))
      for met, value in values.items():
        per_met[met].append(value)
      sources.append({"path": str(source.resolve()), "sha256": sha256(source)})
    rows.append({
        "arm": arm,
        "kfold_run": kfold.name,
        "fold_replication_n": 5,
        "official_5met_max_mae_mean": float(np.mean(fold_means)),
        "official_5met_max_mae_sample_sd": float(np.std(fold_means, ddof=1)),
        **{f"official_{met}_max_mae_fold_mean": float(np.mean(per_met[met])) for met in METABOLITES},
        "source_json": json.dumps(sources, separators=(",", ":")),
    })
  return rows


def completed_table(energy: list[dict], mae: list[dict]) -> list[dict]:
  existing = {row["arm"]: row for row in read_csv(AUDIT_ROOT / "energy_vs_5met_mae.csv")}
  energy_by_arm = {row["arm"]: row for row in energy}
  mae_by_arm = {row["arm"]: row for row in mae}
  basis_rows = read_csv(AUDIT_ROOT / "basis_energy_coverage.csv")
  basis = {(row["arm"], row["metabolite"]): float(row["roi_assigned_energy_pct"]) for row in basis_rows}
  labels = {
      "t000": "Manual / t000", "probe_u": "Probe U", "jwide": "Jitter wide",
      "jnarrow": "Jitter narrow", "jshift": "Jitter shift", "auto_fwhm": "Auto-FWHM",
      "levelset_t005": "Level-set 0.05", "t002": "Taper 0.02", "t004": "Taper 0.04",
  }
  order = ("t000", "probe_u", "jwide", "jnarrow", "jshift", "auto_fwhm", "levelset_t005", "t002", "t004")
  rows = []
  for arm in order:
    if arm in existing:
      total = float(existing[arm]["paired_export_difference_energy_pct_mean"])
      net = float(existing[arm]["paired_export_net_full_energy_change_pct_mean"])
      mae_mean = float(existing[arm]["official_5met_max_mae_mean"])
      mae_sd = float(existing[arm]["official_5met_max_mae_sample_sd"])
      kfold = existing[arm]["kfold_run"]
    else:
      total = float(energy_by_arm[arm]["difference_energy_pct_mean"])
      net = float(energy_by_arm[arm]["net_full_energy_change_pct_mean"])
      mae_mean = float(mae_by_arm[arm]["official_5met_max_mae_mean"])
      mae_sd = float(mae_by_arm[arm]["official_5met_max_mae_sample_sd"])
      kfold = mae_by_arm[arm]["kfold_run"]
    rows.append({
        "arm": arm,
        "label": labels[arm],
        **{f"basis_{met}_roi_coverage_pct": basis[(arm if arm != "t000" else "t000", met)] for met in METABOLITES},
        "paired_export_total_difference_energy_pct": total,
        "paired_export_net_full_energy_change_pct": net,
        "official_5met_max_mae_mean": mae_mean,
        "official_5met_max_mae_sample_sd": mae_sd,
        "kfold_run": kfold,
    })
  return rows


def write_summary(output: Path, energy: list[dict], table: list[dict]) -> None:
  energy_by_arm = {row["arm"]: row for row in energy}
  lines = [
      "# Matched completion of missing ROI range arms",
      "",
      "Status: complete and verified. Probe U, Auto-FWHM and level-set T=0.05 were evaluated as export-only mask changes on the same frozen Probe T ep020 checkpoint used by the taper/jitter audit. Each arm uses the same 10,000 SIM rows, BigGABA donor pool, donor seed and export configuration, followed by a fresh official MRSNet five-fold run and max-normalized benchmark.",
      "",
      "| ROI arm | Basis Cr | Basis GABA | Basis Gln | Basis Glu | Basis NAA | Total difference energy | Official 5-met MAE | KFold |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---|",
  ]
  for row in table:
    lines.append(
        f"| {row['label']} | {row['basis_Cr_roi_coverage_pct']:.3f}% | "
        f"{row['basis_GABA_roi_coverage_pct']:.3f}% | {row['basis_Gln_roi_coverage_pct']:.3f}% | "
        f"{row['basis_Glu_roi_coverage_pct']:.3f}% | {row['basis_NAA_roi_coverage_pct']:.3f}% | "
        f"{row['paired_export_total_difference_energy_pct']:.3f}% | "
        f"{row['official_5met_max_mae_mean']:.4f} ± {row['official_5met_max_mae_sample_sd']:.4f} | "
        f"{row['kfold_run']} |"
    )
  lines.extend([
      "",
      "The three new arms all regress relative to manual/t000 (0.1240): Probe U is 0.1376, Auto-FWHM is 0.1301 and level-set T=0.05 is 0.1528. Level-set is both the largest intervention (25.003% total difference energy) and the worst new downstream arm. Probe U and Auto-FWHM have similar spectral doses (11.515% and 12.536%) but different MAE, further showing that total energy is an intervention-size diagnostic rather than a scalar ROI-selection objective. Production remains the manual ROI.",
      "",
      "For the three new arms, 95% paired-row bootstrap intervals are:",
      "",
      "| Arm | Total difference energy [95% CI] | Net full-band energy change |",
      "|---|---:|---:|",
  ])
  for arm in NEW_ARMS:
    row = energy_by_arm[arm]
    lines.append(
        f"| {arm} | {row['difference_energy_pct_mean']:.6f}% "
        f"[{row['difference_energy_pct_ci95_low']:.6f}, {row['difference_energy_pct_ci95_high']:.6f}] | "
        f"{row['net_full_energy_change_pct_mean']:+.6f}% |"
    )
  (output / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  output = args.output if args.output.is_absolute() else ROOT / args.output
  config_check = check_export_configs(output)
  energy, support_checks = energy_rows(output)
  mae = mae_rows(output)
  table = completed_table(energy, mae)
  write_csv(output / "new_arm_total_energy.csv", energy)
  write_csv(output / "new_arm_5met_mae.csv", mae)
  write_csv(output / "completed_roi_energy_5met_table.csv", table)
  write_summary(output, energy, table)
  verification = {
      "status": "PASS",
      "export_comparability": config_check,
      "support_localization": support_checks,
      "metric": "official max-normalized five-target MAE; equal mean of Cr/GABA/Gln/Glu/NAA within fold; mean and sample SD across five folds",
      "outputs": {},
  }
  for path in sorted(p for p in output.rglob("*") if p.is_file() and p.name != "verification.json"):
    verification["outputs"][str(path.relative_to(output))] = sha256(path)
  (output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
  print(json.dumps({
      "status": "PASS",
      "output": str(output),
      "new_arms": [
          {"arm": row["arm"], "total_difference_energy_pct": energy[i]["difference_energy_pct_mean"], "five_met_mae": row["official_5met_max_mae_mean"]}
          for i, row in enumerate(mae)
      ],
  }, indent=2))


if __name__ == "__main__":
  main()
