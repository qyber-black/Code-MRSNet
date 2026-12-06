#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Frozen eight-reference feasibility diagnostic, not a metabolite fit/export."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models.cyclegan.GAN_check.analysis.audit_paper_evidence_return import read_siemens_protocol_headers
MANIFEST = ROOT / "outputs/roi_design/roi_acquisition_metadata_v3_split_identity.json"
MANIFEST_SHA = "c6f326dce84d99677cc36396e6ad6f1325ff06fdeb4f90a33f6af0532941bce6"
READER = ROOT / "outputs/roi_design/water_reader_pymapvbvd_0_6_1"
WHEEL_SHA = "1b988dc84bc70408ba9f6eb5b73b76b88de5f7faeb6bd1726fa9859f0a59c344"
NAMES = (
    "S1_MP_S02_GABA_68", "S5_MP_S01_GABA_68", "S6_MP_S01_GABA_68",
    "S1_MP_S03_GABA_68", "S5_MP_S02_GABA_68", "S6_MP_S02_GABA_68",
    "S1_MP_S04_GABA_68", "S5_MP_S03_GABA_68",
)
GEOMETRY = (
    "sSpecPara.sVoI.dPhaseFOV", "sSpecPara.sVoI.dReadoutFOV",
    "sSpecPara.sVoI.dThickness", "sSpecPara.sVoI.sPosition.dCor",
    "sSpecPara.sVoI.sPosition.dSag", "sSpecPara.sVoI.sPosition.dTra",
)


def sha256(path):
  h = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def geometry(path, protocol):
  """Consume only previously verified bounded protocol buffers; no full export."""
  values = {key: set() for key in GEOMETRY}
  with Path(path).open("rb", buffering=0) as stream:
    for scan in protocol["scans"]:
      stream.seek(scan["offset"])
      blob = stream.read(scan["header_bytes"])
      if hashlib.sha256(blob).hexdigest() != scan["header_sha256"]:
        raise ValueError("protocol changed while reading geometry")
      text = blob[4:].decode("latin1")
      for key in GEOMETRY:
        matches = re.findall(r"^\s*" + re.escape(key) + r"\s*=\s*([-+0-9.eE]+)\s*$", text, re.M)
        values[key].update(float(x) for x in matches)
  return {key: sorted(v) for key, v in values.items()}


def half_phase_metrics(odd, even, dwell):
  """Amplitude-squared weighted affine removal; no fitted eddy parameters."""
  means = np.asarray([odd, even], dtype=np.complex128)
  t = np.arange(means.shape[1], dtype=float) * dwell
  tail = means[:, int(np.floor(0.8 * len(t))):]
  scales = []
  for z in tail:
    mad_re = np.median(np.abs(z.real - np.median(z.real))) * 1.4826
    mad_im = np.median(np.abs(z.imag - np.median(z.imag))) * 1.4826
    scales.append(float(np.hypot(mad_re, mad_im)))
  amp = np.abs(means)
  early = t < 0.200
  mask = early & (amp[0] > 20 * scales[0]) & (amp[1] > 20 * scales[1])
  fraction = float(mask.sum() / early.sum())
  last = float(t[mask][-1]) if mask.any() else None
  result = {"noise_scale_odd_even": scales, "early_bins": int(early.sum()),
            "common_bins": int(mask.sum()), "common_fraction": fraction,
            "last_common_time_s": last, "phase_p90_rad": None,
            "support_pass": bool(fraction >= 0.8 and last is not None and last >= 0.180)}
  residual = np.full(means.shape, np.nan)
  if mask.sum() >= 3:
    # One common weighting for both halves, fixed before real signal access.
    weights = np.minimum(amp[0, mask], amp[1, mask]) ** 2
    weights /= np.max(weights)
    design = np.column_stack([np.ones(mask.sum()), t[mask]])
    phases = np.unwrap(np.angle(means), axis=1)
    coefficients = []
    for half in range(2):
      coeff = np.linalg.lstsq(design * np.sqrt(weights[:, None]),
                              phases[half, mask] * np.sqrt(weights), rcond=None)[0]
      residual[half] = phases[half] - coeff[0] - coeff[1] * t
      coefficients.append(coeff.tolist())
    result["affine_coefficients_rad_and_rad_per_s"] = coefficients
    result["phase_p90_rad"] = float(np.percentile(np.abs(residual[0, mask] - residual[1, mask]), 90))
  result["repeatability_pass"] = bool(result["support_pass"] and
      result["phase_p90_rad"] is not None and result["phase_p90_rad"] <= 0.05)
  return result, mask, residual


def phase_diagnostic(data, dwell):
  n_early_coil = max(1, int(np.ceil(0.008 / dwell)))
  pooled = data.astype(np.complex128).mean(axis=2)
  energy = np.sum(np.abs(pooled[:n_early_coil]) ** 2, axis=0)
  coil = int(np.argmax(energy))
  odd = data[:, coil, 0::2].astype(np.complex128).mean(axis=1)
  even = data[:, coil, 1::2].astype(np.complex128).mean(axis=1)
  result, mask, residual = half_phase_metrics(odd, even, dwell)
  result.update({"selected_coil_zero_based": coil, "early_energy_by_coil": energy.tolist(),
                 "odd_even_acquisitions": [len(range(0, data.shape[2], 2)), len(range(1, data.shape[2], 2))]})
  return result, {"odd_mean": odd, "even_mean": even, "dwell_s": np.array(dwell),
                  "common_mask": mask, "phase_residual": residual}


def select_rows(manifest):
  sites = defaultdict(list)
  for row in manifest["training_rows"]:
    if row["vendor"] != "Siemens" or not row["is_representative"] or row["name_TE_ms"] != 68:
      continue
    if row["training_membership"] != "TRAIN" or len(row["raw_candidates"]) != 1:
      continue
    c = row["raw_candidates"][0]
    if not c["reference_candidate"]:
      continue
    protocols = [c.get(key, {}) for key in ("metabolite_protocol_header", "reference_protocol_header")]
    if all(p.get("protocol_TE_ms_if_unique") == 68 and
           p.get("dwell_time_positive_values_ns") == [250000] for p in protocols):
      sites[row["sample_name"].split("_MP_")[0]].append(row)
  for rows in sites.values():
    rows.sort(key=lambda r: r["sample_name"])
  ordered = [sites[site][i] for i in range(max(map(len, sites.values())))
             for site in sorted(sites) if i < len(sites[site])][:8]
  assert tuple(row["sample_name"] for row in ordered) == NAMES
  return ordered, {site: len(rows) for site, rows in sites.items()}


def run_one(row, output_dir, mapvbvd):
  c = row["raw_candidates"][0]
  result = {key: row[key] for key in ("sample_name", "training_rank", "paired_shared_OFF_content_sha1")}
  result["pass"] = False
  try:
    paths = [Path(c["acquisition"]["path"]), Path(c["reference_candidate"]["path"])]
    expected = [c["expected_lfs_sha256_NOT_payload_verified"], c["reference_expected_lfs_sha256_NOT_payload_verified"]]
    actual = [sha256(p) for p in paths]
    result["payload_sha256_metabolite_reference"] = actual
    if actual != expected or any(x is None for x in expected):
      raise ValueError("raw/reference checksum differs from source LFS identity")
    result["payload_identity_pass"] = True
    protocols = [read_siemens_protocol_headers(p) for p in paths]
    if protocols != [c["metabolite_protocol_header"], c["reference_protocol_header"]]:
      raise ValueError("protocol header differs from content-bound manifest")
    result["protocol_TE_dwell_pass"] = all(p["protocol_TE_ms_if_unique"] == 68 and
        p["dwell_time_positive_values_ns"] == [250000] for p in protocols)
    g = [geometry(p, proto) for p, proto in zip(paths, protocols)]
    result["geometry_metabolite_reference"] = g
    result["geometry_pass"] = all(len(g[0][key]) == len(g[1][key]) == 1 and
        np.isfinite(g[0][key][0]) and np.isfinite(g[1][key][0]) and
        abs(g[0][key][0] - g[1][key][0]) <= 1e-6 for key in GEOMETRY)
    # ONLY the matched reference is passed to the signal reader.
    twix = mapvbvd.mapVBVD(str(paths[1]), quiet=True, removeOS=False, regrid=False)
    if isinstance(twix, list):
      raise ValueError("unexpected multiraid reference; do not silently choose a scan")
    image = twix["image"]
    image.flagRemoveOS = False
    image.flagRampSampRegrid = False
    image.flagAverageDim = np.zeros(16, dtype=bool)
    image.flagDisableReflect = True  # keep native acquisition order/orientation
    result["reader_flags"] = {"removeOS": image.flagRemoveOS, "regrid": image.flagRampSampRegrid,
        "average_dim": image.flagAverageDim.tolist(), "disableReflect": image.flagDisableReflect}
    data = image.unsorted()
    result["shape_col_cha_acq"] = list(data.shape)
    result["MDH_NAcq"] = int(image.NAcq)
    result["reflected_MDH_count"] = int(np.count_nonzero(image.IsReflected))
    result["read_pass"] = bool(data.ndim == 3 and data.shape[2] == image.NAcq and
                               np.isfinite(data).all() and np.any(data != 0))
    result["time_coverage_s"] = float((data.shape[0] - 1) * 0.00025)
    result["coverage_repeats_pass"] = bool(result["time_coverage_s"] >= 0.2 and data.shape[2] >= 4)
    if result["read_pass"] and result["coverage_repeats_pass"]:
      phase, arrays = phase_diagnostic(data, 0.00025)
      result["phase_diagnostic"] = phase
      artifact = output_dir / (row["sample_name"] + "_water_qc.npz")
      if artifact.exists():
        raise FileExistsError(str(artifact))
      np.savez_compressed(artifact, **arrays)
      result["diagnostic_arrays"] = {"path": str(artifact), "sha256": sha256(artifact)}
    result["pass"] = bool(result["protocol_TE_dwell_pass"] and result["geometry_pass"] and
        result["read_pass"] and result["coverage_repeats_pass"] and
        result.get("phase_diagnostic", {}).get("repeatability_pass", False))
  except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {exc}"
  return result


def self_test():
  t = np.arange(4096) * 0.00025
  z = np.exp(-t / .08 + 1j * (0.2 * np.exp(-t / .04) + 2 * np.pi * 10 * t))
  metrics, _, _ = half_phase_metrics(z, z * np.exp(1j * (0.6 + 4 * t)), .00025)
  assert metrics["repeatability_pass"] and metrics["phase_p90_rad"] < 1e-12
  bad, _, _ = half_phase_metrics(z, z * np.exp(1j * np.sin(2 * np.pi * 30 * t)), .00025)
  assert not bad["repeatability_pass"] and bad["phase_p90_rad"] > .05
  weak, _, _ = half_phase_metrics(z * 0, z, .00025)
  assert not weak["repeatability_pass"]
  rows, sites = select_rows(json.loads(MANIFEST.read_text()))
  assert len(rows) == 8 and sum(sites.values()) == 33
  print("PASS: affine invariance, non-affine failure, zero-signal failure, fixed metadata selection")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--self-test", action="store_true")
  parser.add_argument("--output", type=Path, default=ROOT / "outputs/roi_design/roi_water_reference_qc_v1.json")
  args = parser.parse_args()
  assert sha256(MANIFEST) == MANIFEST_SHA
  if args.self_test:
    self_test()
    return
  output = args.output.resolve()
  if not output.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("generated artifacts must remain under outputs")
  if output.exists():
    raise FileExistsError(str(output))
  assert sha256(READER / "pyMapVBVD-0.6.1-py3-none-any.whl") == WHEEL_SHA
  sys.path.insert(0, str(READER))
  import mapvbvd
  start = time.perf_counter()
  rows, sites = select_rows(json.loads(MANIFEST.read_text()))
  array_dir = output.parent / "roi_water_reference_qc_v1_arrays"
  array_dir.mkdir(exist_ok=False)
  results = []
  for row in rows:
    result = run_one(row, array_dir, mapvbvd)
    results.append(result)
    print(json.dumps({"sample": row["sample_name"], "pass": result["pass"],
                      "error": result.get("error"), "phase": result.get("phase_diagnostic")}), flush=True)
  n_pass = sum(r["pass"] for r in results)
  payload = {"run_id": "roi_water_reference_qc_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
      "decision": "REFERENCE_PILOT_READY_FOR_CONSTRAINED_SYNTHETIC_DESIGN" if n_pass >= 6 else "REFERENCE_PILOT_NOT_READY",
      "n_named_acquisitions": 8, "n_pass": n_pass, "eligible_metadata_counts": sites,
      "results": results, "manifest_sha256": MANIFEST_SHA, "reader_wheel_sha256": WHEEL_SHA,
      "implementation_sha256": sha256(__file__), "header_helper_sha256": sha256(Path(__file__).with_name("audit_paper_evidence_return.py")),
      "plan_sha256": sha256(ROOT / "experiments/2026-10-roi-physical-identifiability/water_reference_pilot_plan.md"),
      "reader_source_sha256": {str(p.relative_to(READER)): sha256(p) for p in sorted((READER / "mapvbvd").glob("*.py"))},
      "phase_weight_rule": "common minimum half-amplitude squared; normalised to max before WLS",
      "boundaries": ["8 TRAIN references only; metabolite byte hashing and headers only, no metabolite signal arrays",
                     "no held-out signal read or metrics, no processing replacement or downstream training/evaluation",
                     "technical phase repeatability is not physical parameter identifiability or ROI source acceptance",
                     "voxel comparison covers six dimensions/position fields, not all sequence timing or gradient histories"],
      "elapsed_seconds": time.perf_counter() - start}
  output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
  print(json.dumps({"output": str(output), "sha256": sha256(output), "n_pass": n_pass, "decision": payload["decision"]}), flush=True)


if __name__ == "__main__":
  main()
