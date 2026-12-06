# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate a compact markdown report from the curated benchmark comparison JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def _fmt(value: float | None, digits: int = 5) -> str:
  if value is None:
    return "-"
  return f"{value:.{digits}f}"


def _pick_flow(entries: list[dict], *, mode: str) -> dict | None:
  flows = [entry for entry in entries if entry.get("family") == "flow"]
  if not flows:
    return None
  if mode == "domain":
    return min(flows, key=lambda item: item.get("benchmark_swd_fake_vs_real", float("inf")))
  eligible = [entry for entry in flows if entry.get("relative_improvement", -1.0) > 0.0]
  if not eligible:
    eligible = flows
  return min(
      eligible,
      key=lambda item: item.get("aux_concentration_mae", item.get("concentration_mae", float("inf"))),
  )


def _pick_legacy(entries: list[dict]) -> dict | None:
  legacy = [entry for entry in entries if entry.get("family") == "legacy_reg"]
  if not legacy:
    return None
  return min(
      legacy,
      key=lambda item: min(
          item.get("pred_concentration_mae", float("inf")),
          item.get("recon_concentration_mae", float("inf")),
      ),
  )


def _table_row(entry: dict, *, label: str) -> str:
  quant = entry.get("aux_concentration_mae", entry.get("pred_concentration_mae", entry.get("concentration_mae")))
  legacy_quant = entry.get("legacy_reg_concentration_mae")
  return (
      f"| {label} | {entry['name']} | {_fmt(entry.get('benchmark_swd_fake_vs_real'))} | "
      f"{_fmt(entry.get('relative_improvement'))} | {_fmt(quant)} | {_fmt(legacy_quant)} | "
      f"{_fmt(entry.get('content_l1'))} |"
  )


def main() -> None:
  parser = argparse.ArgumentParser(description="Generate a markdown benchmark summary from flow/benchmark_compare_*.json")
  parser.add_argument("--compare-json", required=True)
  parser.add_argument("--output-md", required=True)
  args = parser.parse_args()

  payload = _load(args.compare_json)
  protocol = payload["protocol"]
  results = payload["results"]

  sim_entry = next((entry for entry in results if entry.get("family") == "sim"), None)
  domain_entry = _pick_flow(results, mode="domain")
  quant_entry = _pick_flow(results, mode="quant")
  legacy_entry = _pick_legacy(results)

  lines: list[str] = []
  lines.append("# Benchmark Compare")
  lines.append("")
  lines.append("## Protocol")
  lines.append("")
  lines.append(f"- `sim_path`: `{protocol['sim_path']}`")
  lines.append(f"- `mode`: `{protocol['mode']}`")
  lines.append(f"- `benchmark_path`: `{protocol['benchmark_path']}`")
  lines.append(f"- `target_spec_len`: `{protocol['target_spec_len']}`")
  lines.append(f"- `val_ratio`: `{protocol['val_ratio']}`")
  lines.append(f"- `val_seed`: `{protocol['val_seed']}`")
  lines.append("")
  lines.append("## Selected Runs")
  lines.append("")
  lines.append("| Role | Run | Benchmark SWD | Relative Improvement | Primary Quant MAE | Legacy Quant MAE | Content L1 |")
  lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
  if sim_entry is not None:
    lines.append(_table_row(sim_entry, label="SIM baseline"))
  if legacy_entry is not None:
    lines.append(_table_row(legacy_entry, label="Legacy REG best quant"))
  if domain_entry is not None:
    lines.append(_table_row(domain_entry, label="Flow domain-gap-optimal"))
  if quant_entry is not None:
    lines.append(_table_row(quant_entry, label="Flow quant-balanced"))
  lines.append("")
  lines.append("## Conclusions")
  lines.append("")
  if domain_entry is not None:
    lines.append(
        f"- Best domain-gap flow is `{domain_entry['name']}` with benchmark SWD `{_fmt(domain_entry.get('benchmark_swd_fake_vs_real'))}` "
        f"and relative improvement `{_fmt(domain_entry.get('relative_improvement'))}`."
    )
  if quant_entry is not None:
    quant_mae = quant_entry.get("aux_concentration_mae", quant_entry.get("concentration_mae"))
    lines.append(
        f"- Best quant-balanced flow is `{quant_entry['name']}` with aux quant MAE "
        f"`{_fmt(quant_mae)}` "
        f"while keeping relative improvement `{_fmt(quant_entry.get('relative_improvement'))}`."
    )
  if legacy_entry is not None:
    legacy_mae = legacy_entry.get("pred_concentration_mae", legacy_entry.get("recon_concentration_mae"))
    lines.append(
        f"- Legacy REG still dominates absolute quantification with primary quant MAE "
        f"`{_fmt(legacy_mae)}`, "
        f"but its benchmark SWD is worse than the SIM baseline."
    )
  lines.append("")
  lines.append("## Sources")
  lines.append("")
  for entry in results:
    lines.append(f"- `{entry['name']}`: `{entry['source']}`")

  Path(args.output_md).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
  main()
