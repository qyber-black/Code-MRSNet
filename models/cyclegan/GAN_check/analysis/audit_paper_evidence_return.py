# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independently validate a returned paper-evidence directory without executing it.

The default mode parses JSON/CSV/text; other attachments are checked by size and hash.
Data-role mode additionally reads selected DICOM tags, ODS cells and an NPY header.
Acquisition-metadata mode reads bounded CSV/Siemens headers; explicit identity
recovery reads processed OFF arrays solely to match an immutable cache and split.
This mode also needs the frozen physical/paired receipts and original physical
probe snapshot at outputs/roi_design/roi_physical_identifiability_original_script.py
(or --physical-source). The snapshot is hashed against the receipt, never executed.
No training, fitting, pickle loading, or modification of the received files.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from collections import Counter, defaultdict
import zipfile
from datetime import datetime, timezone
import math
import struct
import sys
import time

import numpy as np

METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
ARMS = {"phase_baseline": [1000], "off_phase": [1001, 1002, 1003, 1004],
        "envelope": [1005, 1006, 1007], "shared_phase": [1008, 1009, 1010],
        "nuisance_baseline": [1029, 1030, 1031], "nuisance_uniform": [1032, 1033, 1034],
        "physics": [1035, 1036, 1037]}


def audit_training_config(root: Path, outdir: Path, gan_run: Path | None) -> dict:
  """Read existing five-fold JSON/CSV/archive metadata without loading models."""
  repo = Path(__file__).resolve().parents[4]
  if not outdir.resolve().is_relative_to((repo / "outputs").resolve()):
    raise ValueError("generated receipts belong under outputs/")
  target = outdir / "training_config_receipt.json"
  if target.exists():
    raise FileExistsError("preserve existing receipt; select a fresh outdir")
  hashes, rows = {}, []

  def read_json(path):
    raw = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

  for fold in range(5):
    folder = root / f"fold-{fold}"
    model_info = read_json(folder / "mrsnet.json")
    history_path = folder / "caeq_history.csv"
    raw = history_path.read_bytes()
    hashes[str(history_path)] = hashlib.sha256(raw).hexdigest()
    lines = raw.decode().splitlines()
    history = list(csv.DictReader(lines[lines.index("History") + 1:]))
    if not history or len(history) <= 25:
      raise ValueError("no post-warmup history")
    with zipfile.ZipFile(folder / "model.keras") as archive:
      config_raw = archive.read("config.json")
      hashes[str(folder / "model.keras") + "::config.json"] = hashlib.sha256(config_raw).hexdigest()
      config = json.loads(config_raw)
      metadata = json.loads(archive.read("metadata.json"))
    coefficients = {}
    for prefix in ("", "val_"):
      weights = [(float(r[prefix + "loss"]) - float(r[prefix + "ae_loss"])) /
                 float(r[prefix + "q_loss"]) for r in history[25:]]
      coefficients[prefix or "train_"] = [min(weights), max(weights)]
    classes = Counter(layer["class_name"] for layer in config.get("config", {}).get("layers", []))
    rows.append({"fold": fold, "model_info": model_info,
                 "archive_metadata": metadata, "saved_compile_config": config.get("compile_config"),
                 "serialized_layer_classes": dict(classes), "epochs_observed": len(history),
                 "initial_history_lr": float(history[0]["learning_rate"]),
                 "final_history_lr": float(history[-1]["learning_rate"]),
                 "q_weight_from_loss_identity_after_epoch25": coefficients,
                 "restored_epoch": None, "executed_source_revision": None})
  snapshots = {}
  if gan_run is not None:
    for name, path in {
        "training": gan_run / "run_config.json",
        "export_model": gan_run / "checkpoint_sweep/exports/ep020/OFF_model_config.json",
        "export_summary": gan_run / (gan_run.name + "_off.summary.json"),
    }.items():
      snapshots[name] = {"path": str(path), "contents": read_json(path)}
  for path in (repo / "cfg.json", repo / "mrsnet/cfg.py", repo / "mrsnet/ae_quantifier.py"):
    hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
  receipt = {"status": "HISTORICAL_CONFIG_AUDIT_ONLY", "run": str(root),
             "folds": rows, "gan_receipts": snapshots, "source_sha256": hashes,
             "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "limitations": ["No training or prediction performed",
                             "Current cfg/source hashes do not establish historical executed revision",
                             "Saved optimiser LR is final, not initial",
                             "Loss-weight identity is checked only on this run's recorded histories",
                             "Archive config hashes cover JSON only, not model weights"]}
  outdir.mkdir(parents=True, exist_ok=True)
  target.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
  print(f"Historical five-fold configuration receipt -> {target}")
  return receipt


def phantom_file_metadata(path: Path) -> dict:
  """Read bounded CSV headers or selected public DICOM tags, never signal arrays."""
  if path.suffix.lower() == ".csv":
    fields = {}
    with path.open("rb", buffering=0) as stream:
      for _ in range(24):
        line = stream.readline(1024)
        key = line.split(b",", 1)[0].decode("utf-8", errors="strict").strip()
        if key in ("t", "FID", "FID_real", "FID_imag") or not line:
          break
        if not line.endswith(b"\n"):
          raise ValueError(f"unexpected long metadata line: {path}")
        if b"," in line:
          fields[key] = line.decode("utf-8").strip().split(",", 1)[1]
    return {"kind": "csv_header", "ID": fields.get("ID", ""), "fields": fields}
  import pydicom
  tags = ["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID",
          "StudyDate", "AcquisitionDate", "AcquisitionNumber", "ProtocolName"]
  ds = pydicom.dcmread(path, specific_tags=tags, stop_before_pixels=True)
  return {"kind": "dicom_selected_tags", **{tag: str(getattr(ds, tag, "")) for tag in tags}}


def read_ods_identity_rows(path: Path) -> list[dict]:
  """Expose source sample/state IDs without treating them as independent preparations."""
  import xml.etree.ElementTree as ET
  ns = {"t": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
        "p": "urn:oasis:names:tc:opendocument:xmlns:text:1.0"}
  with zipfile.ZipFile(path) as archive:
    doc = ET.fromstring(archive.read("content.xml"))
  result = []
  for table in doc.findall(".//t:table", ns):
    for number, row in enumerate(table.findall("t:table-row", ns), 1):
      values = []
      for cell in row:
        if cell.tag.endswith("table-cell"):
          value = " | ".join("".join(p.itertext()) for p in cell.findall(".//p:p", ns))
          repeat = int(cell.get("{" + ns["t"] + "}number-columns-repeated", "1"))
          values.extend([value] * min(repeat, 20))
      if values and re.fullmatch(r"E\d+\.\d+", values[0]):
        result.append({"sheet": table.get("{" + ns["t"] + "}name"),
                       "row_one_based": number, "sample_or_state_id": values[0],
                       "recipe_name": values[1], "independent_preparation_asserted": False})
  return result


def phantom_identity(directory_id: str, headers: dict) -> tuple[str, str, str]:
  """Return historical join ID, exact native loader ID, and CSV header ID.

  The historical acquisition tables strip native DICOM trailing slashes.
  CSV IDs are concatenated, not used as concentration recipe keys.
  """
  kinds = {h["kind"] for h in headers.values()}
  if kinds == {"csv_header"}:
    ids = {h.get("ID", "") for h in headers.values()}
    if len(ids) != 1:
      raise ValueError(f"inconsistent paired CSV IDs: {directory_id}")
    csv_id = next(iter(ids))
    return directory_id + csv_id, directory_id + csv_id, csv_id
  if kinds == {"dicom_selected_tags"}:
    suffixes = {"/" if not h.get("PatientID", "") else "" for h in headers.values()}
    if len(suffixes) != 1:
      raise ValueError(f"inconsistent native paired DICOM IDs: {directory_id}")
    native = directory_id + next(iter(suffixes))
    return native.rstrip("/"), native, ""
  raise ValueError(f"mixed or absent paired file kinds: {directory_id}")


def parse_caeq_history(text: str) -> list[dict]:
  """Count actual epoch rows, excluding the ten-line report preamble."""
  lines = text.splitlines()
  rows = list(csv.DictReader(lines[lines.index("History") + 1:]))
  if not rows or any(not np.isfinite(float(r["val_q_mae"])) for r in rows):
    raise ValueError("invalid or empty CAEQ history")
  return rows


def prediction_absolute_errors(data: dict, expected_rows: int = 144) -> np.ndarray:
  """Verify stored independently max-normalised predictions before averaging."""
  pred, truth = np.asarray(data["predicted"]), np.asarray(data["true"])
  if data["norm"] != "max" or pred.shape != truth.shape or pred.shape != (expected_rows, 5):
    raise ValueError("wrong evaluation population or normalisation")
  if not np.isfinite(pred).all() or not np.isfinite(truth).all():
    raise ValueError("nonfinite predictions/references")
  np.testing.assert_allclose(pred.max(axis=1), 1, atol=1e-10, rtol=0)
  np.testing.assert_allclose(truth.max(axis=1), 1, atol=1e-10, rtol=0)
  error = pred - truth
  np.testing.assert_allclose(error, data["error"], atol=1e-10, rtol=0)
  absolute = np.abs(error)
  np.testing.assert_allclose(absolute.mean(axis=0),
                             [data[m]["abserror"]["mean"] for m in METS], atol=1e-10, rtol=0)
  return absolute


def historical_row_bootstrap(values: np.ndarray) -> list[float]:
  """Historical acquisition-row interval, NOT preparation/block uncertainty."""
  draws = np.random.default_rng(20260705).integers(0, len(values), (10000, len(values)))
  return np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()


def phase1_definition(text: str) -> dict:
  """Read explicit historical table definitions with AST, never import/execute it."""
  import ast
  tree = ast.parse(text)
  constants = {}
  for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
      if node.targets[0].id in ("MD", "ROWS"):
        constants[node.targets[0].id] = ast.literal_eval(node.value)
  root = Path(constants["MD"])
  if root.is_absolute() or ".." in root.parts:
    raise ValueError("Phase-1 model root must be repository relative")
  groups = {}
  for label, runs, _ in constants["ROWS"]:
    if label in groups or len(runs) != 3 or len(set(runs)) != 3 or any(type(r) is not int or r < 1 for r in runs):
      raise ValueError("Phase-1 groups must contain three distinct named runs")
    groups[label] = runs
  functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "agg_4met"]
  if len(functions) != 1:
    raise ValueError("missing Phase-1 aggregate definition")
  returns = [n for n in functions[0].body if isinstance(n, ast.Return)]
  if len(returns) != 1 or not isinstance(returns[0].value, ast.Tuple) or len(returns[0].value.elts) != 2:
    raise ValueError("unrecognised Phase-1 spread definition")
  spread = returns[0].value.elts[1]
  if not isinstance(spread, ast.Call) or not isinstance(spread.func, ast.Attribute) or spread.func.attr != "std" or spread.args or spread.keywords:
    raise ValueError("Phase-1 historical spread must be std() with default ddof=0")
  return {"model_root": str(root), "groups": groups, "aggregate_spread_ddof": 0}


def phase1_log_events(text: str) -> list[dict]:
  """Retain explicit named log events; a basename is not a full run-root binding."""
  events, current_arm, current_date, export_path = [], None, None, None
  for number, line in enumerate(text.splitlines(), 1):
    header = re.match(r"^#+ (\d{4}-\d{2}-\d{2}) \S+ (?:ARM (\w+)|NO-FLOW)", line)
    if header:
      current_date, current_arm, export_path = header[1], header[2] or "simulation", None
    exported = re.match(r"^---- export exists, skip: (.+) ----$", line)
    if exported:
      export_path = exported[1]
    new = re.match(r"^>>> ARM (\w+) seed-run (\d+) -> KFold_5-(\d+)$", line)
    baseline = re.match(r"^>>> seed-run (\d+) produced KFold_5-(\d+)$", line)
    previous = re.match(r"^---- (?:backfill SELECTION on seed-1|seed-1) KFold_5-(\d+)\b", line)
    if new:
      arm, ordinal, run, kind = new[1], int(new[2]), int(new[3]), "NEW_RUN_RECORDED"
      if current_arm != arm:
        raise ValueError("Phase-1 log arm differs from current header")
    elif baseline:
      if current_arm != "simulation":
        raise ValueError("baseline event without NO-FLOW header")
      arm, ordinal, run, kind = "simulation", int(baseline[1]), int(baseline[2]), "NEW_RUN_RECORDED"
    elif previous:
      if current_arm is None:
        raise ValueError("previous-run event without arm header")
      arm, ordinal, run, kind = current_arm, 1, int(previous[1]), "PRIOR_SEED_EVALUATION_OR_EXISTENCE_RECORDED"
    else:
      continue
    events.append({"arm": arm, "run": run, "seed_run_ordinal_NOT_random_seed": ordinal,
                   "kind": kind, "recorded_date": current_date, "line_one_based": number,
                   "text": line, "export_path_recorded_in_this_log": export_path,
                   "full_original_run_root_binding_verified": False})
  return events


def extended_condition_plan(key: tuple, rows: list[dict], phase1: dict | None = None) -> dict:
  """Interpret the renderer's explicit semantics, never infer runs from a value.

  In particular Figure 7's `run` column contains FOLD indices, and S3b contains
  directed pairs. A KFold integer alone is not a globally unique run identity.
  """
  figure, panel, condition = key
  phase1_labels = {
      ("4", "a", "Simulation only"): ("no-flow baseline", "simulation"),
      ("4", "a", "ROI texture only"): (r"ROI-noise-only (no $G$)", "roi_only"),
      ("4", "a", "Fixed mean only"): (r"fixed-template-only (no $G$)", "template_only"),
      ("4", "a", "Generator non-ROI only"): ("G-non-ROI-only", "g_nonroi"),
      ("4", "a", "Texture + fixed mean"): (r"ROI-noise $+$ fixed-template", "direct_full"),
      ("4", "a", "Generator + empirical texture"): ("CycleGAN (real ROI texture)", "real"),
      ("4", "b", "Empirical high-pass"): ("CycleGAN (real ROI texture)", "real"),
      ("4", "b", "Dose-matched white"): (r"\quad ROI $\to$ white Gaussian", "gauss_white"),
      ("4", "b", "PSD-matched coloured"): (r"\quad ROI $\to$ PSD-matched", "gauss_psd"),
  }
  if phase1 is not None and key in phase1_labels:
    label, arm = phase1_labels[key]
    return {"kind": "phase1_mean", "family": "local", "runs": phase1["groups"][label],
            "phase1_source_label": label, "phase1_arm": arm,
            "reported_spread_ddof": phase1["aggregate_spread_ddof"],
            "mapping_source": "phase1_make_tables.py literal ROWS/MD; named Phase-1 run-log events"}
  if (figure, panel) == ("7", "a"):
    runs = {"Simulation-trained": 1, "CycleGAN-trained": 9}
    if condition not in runs or any(r["spread_type"] != "fold result" for r in rows):
      raise ValueError("unrecognised preprocessing fold comparison")
    if any(r["run"] not in {str(f) for f in range(5)} for r in rows):
      raise ValueError("invalid preprocessing fold index")
    return {"kind": "preprocessing_folds", "family": "local", "runs": [runs[condition]],
            "mapping_source": "plot_manuscript_core.py: prep loop and numeric provenance"}
  if (figure, panel) == ("S3", "b"):
    pairs = {"pair 1": (214, 215), "pair 2": (216, 217), "pair 3": (218, 219)}
    a, b = pairs[condition]
    if any(r["run"] != f"{a}->{b}" for r in rows):
      raise ValueError("paired delta must retain its direction")
    return {"kind": "paired_delta", "family": "local", "runs": [a, b],
            "mapping_source": "plot_manuscript_core.py: S3 pairs; mix minus control"}
  mean_groups = {
      ("4", "c", "SN on, IN off"): [148, 149, 150],
      ("4", "c", "SN on, IN on"): [152, 156, 157],
      ("4", "c", "SN off, IN off"): [160, 161, 162],
      ("4", "c", "SN off, IN on"): [151, 158, 159],
      ("5", "b", "Envelope control"): [1053, 1054, 1055],
      ("5", "b", "Locked CFM"): [1050, 1051, 1052],
      ("5", "b", "Locked real residual"): [1056, 1057, 1058],
      ("S3", "c", "observed mix"): [215, 217, 219],
  }
  if key in mean_groups:
    return {"kind": "group_mean", "family": "returned" if figure == "5" else "local",
            "runs": mean_groups[key], "mapping_source":
            "S1 run record and EXPERIMENTS_INDEX.csv entries s1_arma2/2x2" if figure == "4"
            else "plot_manuscript_core.py: trio/obs definitions"}
  if all(r["run"].isdigit() for r in rows):
    family = "returned" if figure == "5" else "local"
    if any(r["spread_type"] == "fold result" for r in rows):
      raise ValueError("fold indices cannot be treated as training run IDs")
    return {"kind": "run_mean", "family": family,
            "runs": sorted({int(r["run"]) for r in rows}),
            "mapping_source": "explicit source-data run IDs plus renderer run-root definition"}
  if any(r["run"] for r in rows):
    raise ValueError(f"unrecognised historical run syntax: {key}")
  if figure == "4" and panel in ("a", "b"):
    kind = "component_summary_unbound"
  elif figure == "6" and panel in ("a", "c"):
    kind = "spectral_diagnostic_record_only"
  elif (figure, panel) == ("7", "c"):
    kind = "slope_record_only"
  elif key == ("S3", "c", "equal-share prediction"):
    kind = "calculated_reference_not_observed_run"
  else:
    raise ValueError(f"unclassified condition: {key}")
  return {"kind": kind, "family": None, "runs": [],
          "mapping_source": rows[0]["source"], "numeric_verification": "not recomputed"}


def audit_extended_history(package: Path, outdir: Path, main_receipt: Path) -> dict:
  """T1b extended source-data audit, retaining documentary-only items and gaps."""
  repo = Path(__file__).resolve().parents[4]
  outdir = outdir.resolve()
  if not outdir.is_relative_to((repo / "outputs").resolve()) or outdir.exists():
    raise ValueError("choose a NEW extended-audit directory under outputs/")
  package = package.resolve()
  hashes = {}

  def digest(path):
    path = Path(path).resolve()
    if str(path) not in hashes:
      h = hashlib.sha256()
      with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
          h.update(chunk)
      hashes[str(path)] = h.hexdigest()
    return hashes[str(path)]

  prior = json.loads(main_receipt.read_text())
  digest(main_receipt)
  if prior["status"] != "T1B_MAIN_TABLE_NUMERIC_AUDIT_PASSED_FULL_HISTORY_INVENTORY_PARTIAL":
    raise ValueError("need the verified main-table checkpoint")
  for name, expected in prior["output_sha256"].items():
    if digest(main_receipt.parent / name) != expected:
      raise ValueError(f"main checkpoint artifact changed: {name}")
  manifest_path = package / "evidence_manifest.csv"
  with manifest_path.open() as stream:
    manifest = list(csv.DictReader(stream))
  digest(manifest_path)
  if hashes[str(manifest_path.resolve())] != prior["source_sha256"][str(manifest_path.resolve())]:
    raise ValueError("returned manifest changed since main checkpoint")
  declared = {r["relative_path"]: r for r in manifest}

  def checked(path):
    path = Path(path).resolve()
    actual = digest(path)
    if path.is_relative_to(package):
      entry = declared[path.relative_to(package).as_posix()]
      if actual != entry["sha256"] or path.stat().st_size != int(entry["size_bytes"]):
        raise ValueError(f"returned source checksum mismatch: {path}")
    return path

  def read_json(path):
    return json.loads(checked(path).read_text())

  mirror = repo.parent / "cyclegan_dataflow_overleaf"
  source = checked(mirror / "figures/source_data_extended.csv")
  if hashes[str(source)] != prior["source_sha256"][str(source)]:
    raise ValueError("extended source data changed since main checkpoint")
  with source.open(newline="") as stream:
    source_rows = list(csv.DictReader(stream))
  grouped = defaultdict(list)
  for row in source_rows:
    grouped[row["figure"], row["panel"], row["condition"]].append(row)
  if len(grouped) != 66:
    raise ValueError("unexpected extended condition inventory")
  table_path = checked(repo / "models/cyclegan/GAN_check/phase1_make_tables.py")
  table_text = table_path.read_text()
  phase1 = phase1_definition(table_text)
  plans = {key: extended_condition_plan(key, rows, phase1) for key, rows in grouped.items()}
  provenance = read_json(repo / "outputs/manuscript/component_rewrite_20260913/numeric_provenance.json")
  local_root = Path(provenance["source_root"])
  if (repo / phase1["model_root"]).resolve() != local_root.resolve():
    raise ValueError("Phase-1 table and numeric provenance point to different model roots")
  phase1_runs = {r for p in plans.values() if p["kind"] == "phase1_mean" for r in p["runs"]}
  role_root = repo / "outputs/analysis/matched_protocol_20261003/data_roles_v2"
  roles = read_json(role_root / "receipt.json")
  selection_manifest = checked(role_root / "selection34.csv")
  if digest(selection_manifest) != roles["output_sha256"]["selection34.csv"]:
    raise ValueError("selection identity checkpoint changed")
  with selection_manifest.open() as stream:
    selection_source = {r["acquisition_id"]: json.loads(r["reference_max_normalised"]) for r in csv.DictReader(stream)}
  if len(selection_source) != 34:
    raise ValueError("selection identity checkpoint must contain 34 acquisitions")
  returned_files = {}
  for entry in manifest:
    relative = entry["relative_path"]
    match = re.search(r"/KFold_5-(\d+)/fold-([0-4])/benchmark_all_max_concentration_errors\.json$", relative)
    if match:
      key = int(match[1]), int(match[2])
      if key in returned_files:
        raise ValueError("ambiguous returned run/fold root")
      returned_files[key] = package / relative
  preprocessing = {(r["method"], r["run"], r["fold"]): Path(r["file"])
                   for r in provenance["rows"] if r.get("method") in
                   ("preprocessing_official", "preprocessing_osprey")}
  # Preserve consumed documentary versions: other research work may append to
  # the live dashboard/index while this read-only historical audit is running.
  documentary = {}
  documentary[str(table_path)] = {"sha256": digest(table_path), "text": table_text}
  # These are documentary anchors, not source-code execution certificates.
  for path in (Path(__file__), repo / "models/cyclegan/GAN_check/analysis/plot_manuscript_core.py",
               repo / "experiments/cyclegan/roi-noise-inject/run_s1_spectral_norm_d_kfold_5-148.md",
               repo / "experiments/EXPERIMENTS_INDEX.csv", repo / "experiments/DASHBOARD.md",
               repo / "experiments/2026-09-c2st-attention/runs.md"):
    path = path.resolve()
    if path.suffix in (".md", ".csv"):
      raw = path.read_bytes()
      sha = hashlib.sha256(raw).hexdigest()
      hashes[str(path)] = sha
      documentary[str(path)] = {"sha256": sha, "text": raw.decode("utf-8")}
    else:
      checked(path)
  phase1_events = []
  launcher_root = repo / "experiments/cyclegan/2026-04-redesign"
  for name in ("run_noflow_baseline_3seed.sh", "run_phase1_wave1_3seed.sh",
               "run_phase1_wave1_resume.sh", "run_phase1_wave3_3seed.sh",
               "noflow_baseline_3seed_run.log", "phase1_wave1_3seed_run.log",
               "phase1_wave1_resume_run.log", "phase1_wave3_3seed_run.log"):
    path = (launcher_root / name).resolve()
    raw = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    documentary[str(path)] = {"sha256": hashes[str(path)], "text": text}
    if path.suffix == ".log":
      phase1_events.extend({"source_file": str(path), **e} for e in phase1_log_events(text))
  for plan in plans.values():
    if plan["kind"] == "phase1_mean":
      if any(not any(e["run"] == r and e["arm"] == plan["phase1_arm"] for e in phase1_events) for r in plan["runs"]):
        raise ValueError("Phase-1 table group lacks corresponding named log events")
  binding_paths = list((repo / "outputs/cycle_gan_run").rglob("kfold_dir*.txt"))
  binding_paths += [package / r["relative_path"] for r in manifest
                    if Path(r["relative_path"]).name.startswith("kfold_dir")
                    and r["relative_path"].endswith(".txt")]
  bindings = defaultdict(list)
  for path in binding_paths:
    target = path.read_text().strip()
    if target:
      bindings[str(Path(target).resolve())].append(path)
  fold_rows, run_rows, means, fold_means = [], [], {}, {}
  names_reference, truth_reference = {}, {}
  row_errors = {}

  def prediction(path, run, fold, variant, expected_rows=144):
    nonlocal names_reference, truth_reference
    path = checked(path)
    data = read_json(path)
    absolute = prediction_absolute_errors(data, expected_rows=expected_rows)
    quantify = checked(path.with_name(path.name.replace("concentration_errors.json", "quantify.csv")))
    with quantify.open() as stream:
      rows = list(csv.reader(stream))
    names = [r[0][len("Spectrum: "):].rstrip("/") for r in rows
             if r and r[0].startswith("Spectrum: ")]
    numeric_rows = [r for r in rows if r and r[0] in METS]
    if [r[0] for r in numeric_rows] != METS * expected_rows or len(set(names)) != len(names) or len(names) != expected_rows:
      raise ValueError("unexpected quantified acquisition/metabolite identities")
    numeric = np.asarray([[float(v) for v in r[1:4]] for r in numeric_rows]).reshape(expected_rows, 5, 3)
    for i, key in enumerate(("predicted", "true", "error")):
      np.testing.assert_allclose(numeric[:, :, i], data[key], atol=1e-10, rtol=0)
    # Each preprocessing population must be internally identical. Osprey's
    # CSV IDs use another loader/path convention; do not invent a join to the
    # original acquisition IDs merely because reference arrays agree.
    if variant not in names_reference:
      names_reference[variant], truth_reference[variant] = names, np.asarray(data["true"])
    if names != names_reference[variant]:
      raise ValueError("ordered acquisition IDs differ within evaluation variant")
    np.testing.assert_array_equal(data["true"], truth_reference[variant])
    if variant == "selection":
      if set(names) != set(selection_source):
        raise ValueError("historical selection acquisition IDs differ from T1a identity checkpoint")
      np.testing.assert_allclose(data["true"], [selection_source[n] for n in names], rtol=0, atol=1e-12)
    values = dict(zip(METS, absolute.mean(axis=0).tolist()))
    values["four_met"] = float(absolute[:, :4].mean())
    fold_means[run, fold, variant] = values
    if run in phase1_runs:
      row_errors[run, fold, variant] = absolute
    return path, values

  wanted = sorted({(p["family"], r) for p in plans.values() for r in p["runs"]})
  for family, run in wanted:
    folds, values, roots = [], [], set()
    for fold in range(5):
      path = returned_files[run, fold] if family == "returned" else local_root / f"KFold_5-{run}/fold-{fold}/benchmark_all_max_concentration_errors.json"
      path, val = prediction(path, run, fold, "official")
      original = Path(declared[path.relative_to(package).as_posix()]["source_path"]) if family == "returned" else path
      roots.add(str(original.parents[1].resolve()))
      config = read_json(path.with_name("mrsnet.json"))
      if config["norm"] != "sum" or config["metabolites"] != METS or config["acquisitions"] != ["edit_off", "edit_on"] or config["datatype"] != ["imaginary", "real"]:
        raise ValueError("CAEQ input/target conventions differ")
      history = parse_caeq_history(checked(path.with_name("caeq_history.csv")).read_text())
      q_weights = [(float(r["loss"]) - float(r["ae_loss"])) / float(r["q_loss"])
                   for r in history[25:] if float(r["q_loss"]) != 0]
      split_metrics = {}
      for split in ("train", "validation"):
        split_path = path.with_name(split + "_concentration_errors.json")
        stored = read_json(split_path) if split_path.is_file() else None
        split_metrics[split] = {"norm": stored["norm"], "n_rows": len(stored["true"]),
                                "means": {m: stored[m]["abserror"]["mean"] for m in METS}} if stored else None
      item = {"family": family, "run": run, "fold": fold, "prediction_file": str(path),
              "quantify_file": str(path.with_name("benchmark_all_max_quantify.csv")),
              "configuration_file": str(path.with_name("mrsnet.json")), "saved_configuration": config,
              "actual_history_epochs": len(history), "restored_epoch": None, "executed_revision": None,
              "history_q_weight_identity_range_after_epoch25": [min(q_weights), max(q_weights)] if q_weights else None,
              "saved_train_validation_metrics": split_metrics, "benchmark_mean": val}
      folds.append(item)
      values.append(val)
      fold_rows.append(item)
      if run in phase1_runs:
        sel_path, sel_val = prediction(path.with_name("selection_benchmark_all_max_concentration_errors.json"), run, fold, "selection", expected_rows=34)
        fold_rows.append({"family": family, "run": run, "fold": fold, "variant": "selection",
                          "prediction_file": str(sel_path), "quantify_file": str(sel_path.with_name("selection_benchmark_all_max_quantify.csv")),
                          "benchmark_mean": sel_val, "named_acquisitions": 34})
    if len(roots) != 1:
      raise ValueError("folds do not share one original run root")
    root = next(iter(roots))
    records = []
    for binding in bindings.get(root, []):
      checked(binding)
      for summary in sorted(binding.parent.parent.glob("*.summary.json")):
        contents = read_json(summary)
        records.append({"binding_file": str(binding), "export_summary": str(summary),
                        "recorded_export_configuration": contents,
                        "generator_checkpoint_recorded": contents.get("ckpt_dir"),
                        "exported_dataset_recorded": contents.get("output_joblib"),
                        "original_export_content_to_training_linkage_verified": False})
    mean = {m: float(np.mean([v[m] for v in values])) for m in METS + ["four_met"]}
    means[run] = mean
    run_rows.append({"family": family, "run": run, "original_run_root": root,
                     "saved_run_root": str(Path(folds[0]["prediction_file"]).parents[1]),
                     "means": mean, "five_fold_sample_SD_four_met": float(np.std([v["four_met"] for v in values], ddof=1)),
                     "model_seed_by_fold": [r["saved_configuration"].get("seed") for r in folds],
                     "shuffle_seed_by_fold": [r["saved_configuration"].get("shuffle_seed") for r in folds],
                     "actual_epochs_by_fold": [r["actual_history_epochs"] for r in folds],
                     "configured_batch_size_and_epochs_from_directory": [16, 200],
                     "export_receipts": records or None, "executed_revision": None,
                     "phase1_named_log_events_not_byte_binding": [e for e in phase1_events if e["run"] == run] if run in phase1_runs else None,
                     "selection_means": {m: float(np.mean([fold_means[run, f, "selection"][m] for f in range(5)])) for m in METS + ["four_met"]} if run in phase1_runs else None,
                     "restored_epochs": [None] * 5})
  for run in (1, 9):
    for fold in range(5):
      official = checked(preprocessing["preprocessing_official", run, fold])
      expected = checked(local_root / f"KFold_5-{run}/fold-{fold}/benchmark_all_max_concentration_errors.json")
      if official != expected:
        raise ValueError("preprocessing original-run mapping differs")
      path, val = prediction(preprocessing["preprocessing_osprey", run, fold], run, fold, "osprey")
      fold_rows.append({"family": "local", "run": run, "fold": fold, "variant": "osprey",
                        "prediction_file": str(path), "quantify_file": str(path.with_name("osprey_benchmark_all_max_quantify.csv")),
                        "benchmark_mean": val, "new_training": False})
  conditions, checks = [], []
  for key, rows in grouped.items():
    plan = plans[key]
    checked_rows = []
    for row in rows:
      kind, endpoint = plan["kind"], row["endpoint"]
      calculated, calculated_spread = None, None
      if kind == "run_mean":
        calculated = means[int(row["run"])][endpoint]
      elif kind in ("group_mean", "phase1_mean"):
        calculated = float(np.mean([means[r][endpoint] for r in plan["runs"]]))
        if row["spread"]:
          calculated_spread = float(np.std([means[r][endpoint] for r in plan["runs"]], ddof=plan.get("reported_spread_ddof", 1)))
      elif kind == "paired_delta":
        a, b = plan["runs"]
        calculated = means[b][endpoint] - means[a][endpoint]
      elif kind == "preprocessing_folds":
        variant = {"four_met official": "official", "four_met Osprey": "osprey"}[endpoint]
        calculated = fold_means[plan["runs"][0], int(row["run"]), variant]["four_met"]
      tolerance = 5e-5 if kind == "phase1_mean" else 5e-6 if (key[0], key[1]) == ("4", "c") else 1e-12
      if calculated is not None:
        np.testing.assert_allclose(calculated, float(row["value"]), atol=tolerance, rtol=0)
        if row["n"] and kind != "paired_delta" and int(row["n"]) != len(plan["runs"]):
          raise ValueError("reported run population differs")
        if calculated_spread is not None:
          np.testing.assert_allclose(calculated_spread, float(row["spread"]), atol=tolerance, rtol=0)
      result = {"figure": key[0], "panel": key[1], "condition": key[2], "endpoint": endpoint,
                "reported": float(row["value"]), "recomputed": calculated,
                "reported_spread": row["spread"] or None, "recomputed_spread": calculated_spread,
                "recomputed_sample_SD": float(np.std([means[r][endpoint] for r in plan["runs"]], ddof=1)) if kind == "phase1_mean" else None,
                "recomputed_spread_ddof": plan.get("reported_spread_ddof", 1) if calculated_spread is not None else None,
                "numeric_tolerance": tolerance if calculated is not None else None,
                "status": "NUMERIC_MATCH" if calculated is not None else "NOT_RECOMPUTED"}
      checks.append(result)
      checked_rows.append(result)
    selected = [r for r in run_rows if r["run"] in plan["runs"] and r["family"] == plan["family"]]
    paired_seeds_equal = None
    if plan["kind"] == "paired_delta":
      paired_seeds_equal = all(selected[0][k] == selected[1][k] for k in
                               ("model_seed_by_fold", "shuffle_seed_by_fold"))
    conditions.append({"figure": key[0], "panel": key[1], "condition": key[2], **plan,
                       "verification_status": "NUMERIC_MATCH_EXECUTION_PROVENANCE_PARTIAL" if plan["runs"] else "DOCUMENTARY_ONLY_NOT_RECOMPUTED",
                       "original_run_roots": [r["original_run_root"] for r in selected],
                       "prediction_files": [r["prediction_file"] for r in fold_rows if r["run"] in plan["runs"]] or None,
                       "configuration_files": [r["configuration_file"] for r in fold_rows if r["run"] in plan["runs"] and "configuration_file" in r] or None,
                       "recorded_exports": {str(r["run"]): r["export_receipts"] for r in selected} or None,
                       "model_seeds": {str(r["run"]): r["model_seed_by_fold"] for r in selected} or None,
                       "actual_epochs": {str(r["run"]): r["actual_epochs_by_fold"] for r in selected} or None,
                       "executed_revision": None, "restored_epoch": None,
                       "paired_model_and_shuffle_seeds_equal": paired_seeds_equal,
                       "cross_preprocessing_acquisition_pairing_verified": False if plan["kind"] == "preprocessing_folds" else None,
                       "reported_source_rows": rows, "numeric_checks": checked_rows})
  outdir.mkdir(parents=True)
  phase1_summaries = {}
  for plan in plans.values():
    if plan["kind"] != "phase1_mean" or plan["phase1_arm"] in phase1_summaries:
      continue
    runs = plan["runs"]
    official = np.mean([row_errors[r, f, "official"] for r in runs for f in range(5)], axis=0)
    selection = np.mean([row_errors[r, f, "selection"] for r in runs for f in range(5)], axis=0)
    phase1_summaries[plan["phase1_arm"]] = {"runs": runs, "source_label": plan["phase1_source_label"],
        "benchmark_144_mean": dict(zip(METS, official.mean(axis=0).tolist())),
        "benchmark_four_met_mean": float(official[:, :4].mean()),
        "benchmark_four_met_population_SD": float(np.std([means[r]["four_met"] for r in runs])),
        "benchmark_four_met_sample_SD": float(np.std([means[r]["four_met"] for r in runs], ddof=1)),
        "selection_34_mean": dict(zip(METS, selection.mean(axis=0).tolist())),
        "selection_four_met_mean": float(selection[:, :4].mean()),
        "selection_four_met_population_SD": float(np.std([np.mean([fold_means[r, f, "selection"]["four_met"] for f in range(5)]) for r in runs])),
        "selection_four_met_sample_SD": float(np.std([np.mean([fold_means[r, f, "selection"]["four_met"] for f in range(5)]) for r in runs], ddof=1)),
        "historical_acquisition_row_bootstrap_CI_NOT_primary_or_old_CI_check": {m: historical_row_bootstrap(official[:, i]) for i, m in enumerate(METS)},
        "uncertainty_limit": "equal144 acquisition rows conditional on15 fitted models; not preparation/block interval or verification of original published CI RNG stream"}
  for name, payload in (("condition_inventory.json", conditions), ("run_inventory.json", run_rows),
                        ("fold_inventory.json", fold_rows), ("numeric_checks.json", checks),
                        ("documentary_sources.json", documentary), ("phase1_summaries.json", phase1_summaries)):
    (outdir / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
  verified = sum(bool(c["runs"]) for c in conditions)
  from datetime import datetime, timezone
  receipt = {"status": "T1B_EXTENDED_NUMERIC_AUDIT_PASSED_FULL_HISTORY_PARTIAL", "date": datetime.now(timezone.utc).date().isoformat(),
             "conditions": len(conditions), "numeric_verified_conditions": verified,
             "documentary_only_conditions": len(conditions) - verified,
             "source_rows": len(source_rows), "numeric_verified_source_rows": sum(r["recomputed"] is not None for r in checks),
             "runs": len(run_rows), "official_fold_files": len(wanted) * 5, "additional_osprey_fold_files": 10,
             "recorded_export_bound_runs": sum(bool(r["export_receipts"]) for r in run_rows),
             "phase1_component_conditions_verified": sum(p["kind"] == "phase1_mean" for p in plans.values()),
             "phase1_unique_groups": len(phase1_summaries), "phase1_runs": len(phase1_runs), "additional_selection_fold_files": len(phase1_runs) * 5,
             "phase1_reported_spread": "population SD across three quantifier run means (ddof=0); sample SD separately recorded",
             "selection_identity_binding": "34 named acquisitions and labels agree with data_roles_v2; old selection-35 label unsupported",
             "same_ordered_acquisition_IDs_and_references_within_each_variant": True,
             "named_acquisitions_per_variant": {k: len(v) for k, v in names_reference.items()},
             "cross_preprocessing_acquisition_pairing_verified": False,
             "cross_preprocessing_reference_arrays_equal_NOT_identity_proof": bool(np.array_equal(truth_reference["official"], truth_reference["osprey"])),
             "documentary_source_versions": "documentary_sources.json; snapshots, not historical execution certificates",
             "main_checkpoint": str(main_receipt), "training_or_new_predictions": False, "pickle_or_weight_loading": False,
             "limits": ["No primary preparation weighting, clustered CI, causal ranking or untouched-test claim",
                        "Seed IDs, dataset-name equality and root-binding receipts do not certify matched blocks or original export bytes",
                        "Historical executed revisions and restored epochs remain unknown",
                        "Osprey ID namespace differs; numeric fold scores are verified separately, no acquisition-paired interval or identity certificate",
                        "Four diagnostics, four slopes and one calculated reference remain not recomputed",
                        "Phase-1 named log events/table definitions do not establish original export-byte linkage or historical executed revision",
                        "Prose-only arms still need coverage; preparation TODO and production T0/T1a gates unchanged"],
             "source_sha256": hashes, "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in outdir.iterdir()}}
  (outdir / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
  print(json.dumps({k: v for k, v in receipt.items() if k not in ("source_sha256", "output_sha256")}, indent=2))
  return receipt


def audit_historical_runs(package: Path, outdir: Path) -> dict:
  """T1b main-table inventory and paste discrepancy, without running received code."""
  import subprocess
  repo = Path(__file__).resolve().parents[4]
  outdir = outdir.resolve()
  if not outdir.is_relative_to((repo / "outputs").resolve()) or outdir.exists():
    raise ValueError("choose a NEW historical-audit directory under outputs/")
  mirror = repo.parent / "cyclegan_dataflow_overleaf"
  hashes = {}
  def digest(path):
    path = Path(path).resolve()
    if str(path) not in hashes:
      h = hashlib.sha256()
      with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
          h.update(chunk)
      hashes[str(path)] = h.hexdigest()
    return hashes[str(path)]
  manifest_path = package / "evidence_manifest.csv"
  digest(manifest_path)
  with manifest_path.open() as stream:
    manifest = list(csv.DictReader(stream))
  declared = {r["relative_path"]: r["sha256"] for r in manifest}
  def checked(path):
    path = Path(path).resolve()
    actual = digest(path)
    if path.is_relative_to(package.resolve()):
      if actual != declared[path.relative_to(package.resolve()).as_posix()]:
        raise ValueError(f"returned source checksum mismatch: {path}")
    return path
  def read_json(path):
    return json.loads(checked(path).read_text())
  def read_csv(path):
    with checked(path).open(newline="") as stream:
      return list(csv.DictReader(stream))
  core = read_csv(mirror / "figures/source_data_core.csv")
  extended = read_csv(mirror / "figures/source_data_extended.csv")
  checked(mirror / "paper/overleaf_upload_20261002/gen.tex")
  provenance = read_json(repo / "outputs/manuscript/component_rewrite_20260913/numeric_provenance.json")
  local_root = Path(provenance["source_root"])
  groups, files = {}, {}
  for row in core:
    if row["figure"] == "2" and row["level"] == "fold":
      run, fold = int(row["run"]), int(row["fold"])
      groups.setdefault(row["method"], set()).add(run)
      key = run, fold
      if key in files:
        assert files[key] == Path(row["source_file"])
      files[key] = Path(row["source_file"])
  assert len(groups) == 9 and len({r for runs in groups.values() for r in runs}) == 24
  assert groups["paste"] == {135, 136, 137}
  groups.update({"paste_baseline_aug0p5": {141, 143, 144}, "paste_baseline_aug1p0": {142}})
  for run in (141, 142, 143, 144):
    for fold in range(5):
      files[run, fold] = local_root / f"KFold_5-{run}/fold-{fold}/benchmark_all_max_concentration_errors.json"
  # Preserve exact run-root identity, not just a KFold number (reused across eras).
  binding_candidates = list((repo / "outputs/cycle_gan_run").rglob("kfold_dir*.txt"))
  binding_candidates += [package / r["relative_path"] for r in manifest
                         if Path(r["relative_path"]).name.startswith("kfold_dir")
                         and r["relative_path"].endswith(".txt")]
  bindings = defaultdict(list)
  source_for_copy = {str((package / r["relative_path"]).resolve()): r["source_path"] for r in manifest}
  for path in binding_candidates:
    target = path.read_text().strip()
    if target:
      bindings[str(Path(target).resolve())].append(path)
  fold_rows, run_rows, errors, names_reference, truth_reference = [], [], {}, None, None
  export_records = {}
  for run in sorted({r for runs in groups.values() for r in runs}):
    values = []
    for fold in range(5):
      path = checked(files[run, fold])
      data = read_json(path)
      absolute = prediction_absolute_errors(data)
      truth = np.asarray(data["true"])
      if truth_reference is None:
        truth_reference = truth
      np.testing.assert_array_equal(truth, truth_reference)
      quantified = path.with_name("benchmark_all_max_quantify.csv")
      checked(quantified)
      with quantified.open() as stream:
        csv_rows = list(csv.reader(stream))
      names = [x[0][len("Spectrum: "):].rstrip("/") for x in csv_rows
               if x and x[0].startswith("Spectrum: ")]
      numeric = np.asarray([[float(v) for v in x[1:4]] for x in csv_rows if x and x[0] in METS]).reshape(144, 5, 3)
      assert [x[0] for x in csv_rows if x and x[0] in METS] == METS * 144
      assert len(names) == len(set(names)) == 144
      np.testing.assert_allclose(numeric[:, :, 0], data["predicted"], atol=1e-10, rtol=0)
      np.testing.assert_allclose(numeric[:, :, 1], truth, atol=1e-10, rtol=0)
      np.testing.assert_allclose(numeric[:, :, 2], data["error"], atol=1e-10, rtol=0)
      if names_reference is None:
        names_reference = names
      assert names == names_reference
      config = read_json(path.with_name("mrsnet.json"))
      assert config["metabolites"] == METS and config["norm"] == "sum"
      assert config["acquisitions"] == ["edit_off", "edit_on"]
      assert config["datatype"] == ["imaginary", "real"]
      history_path = path.with_name("caeq_history.csv")
      history = parse_caeq_history(checked(history_path).read_text())
      assert len(history) <= 200
      valid = [float(r["val_q_mae"]) for r in history]
      minimum = int(np.argmin(valid[25:])) + 25 if len(history) > 25 else int(np.argmin(valid))
      split_summary = {}
      for split in ("train", "validation"):
        split_path = path.with_name(split + "_concentration_errors.json")
        if split_path.is_file():
          stored = read_json(split_path)
          split_summary[split] = {"norm": stored["norm"], "n_rows": len(stored["true"]),
                                  "means": {m: stored[m]["abserror"]["mean"] for m in METS}}
        else:
          split_summary[split] = None
      compile_config = None
      archive_path = path.with_name("model.keras")
      if archive_path.is_file():
        with zipfile.ZipFile(archive_path) as archive:
          raw = archive.read("config.json")
        hashes[str(archive_path) + "::config.json"] = hashlib.sha256(raw).hexdigest()
        compile_config = json.loads(raw).get("compile_config")
      raw_weights = [(float(r["loss"]) - float(r["ae_loss"])) / float(r["q_loss"])
                     for r in history[25:] if float(r["q_loss"]) != 0]
      means = dict(zip(METS, absolute.mean(axis=0).tolist()))
      means["four_met"] = float(absolute[:, :4].mean())
      values.append(absolute)
      fold_rows.append({"run": run, "fold": fold, "prediction_file": str(path),
                        "configuration_file": str(path.with_name("mrsnet.json")),
                        "saved_configuration": config, "saved_compile_config": compile_config,
                        "code_revision": None, "configured_epochs_from_directory": 200,
                        "configured_batch_size_from_directory": 16,
                        "actual_history_epochs": len(history), "restored_epoch": None,
                        "history_min_val_q_mae_epoch_one_based_NOT_restore_proof": minimum + 1,
                        "history_min_val_q_mae_sum_training_units": valid[minimum],
                        "history_q_weight_identity_range_after_epoch25": [min(raw_weights), max(raw_weights)] if raw_weights else None,
                        "saved_train_validation_metrics": split_summary,
                        "benchmark_mean": means, "evaluation_acquisition_count": 144})
    errors[run] = np.stack(values)  # errors of each model before averaging, never ensemble predictions
    run_root = checked(files[run, 0]).parents[1]
    original = Path(source_for_copy.get(str(checked(files[run, 0])), str(files[run, 0]))).parents[1]
    binding_paths = bindings.get(str(original.resolve()), [])
    records = []
    for binding in binding_paths:
      checked(binding)
      export_dir = binding.parent.parent
      for summary in sorted(export_dir.glob("*.summary.json")):
        contents = read_json(summary)
        record = {"binding_file": str(binding), "export_summary": str(summary),
                  "recorded_export_configuration": contents,
                  "exported_dataset_recorded": contents.get("output_joblib"),
                  "generator_checkpoint_recorded": contents.get("ckpt_dir"),
                  "generator_checkpoint_role": "configuration only; no generator used" if contents.get("no_generator") else "generator candidate; exact historical weight bytes unverified"}
        records.append(record)
    export_records[str(run)] = records
    mean = errors[run].mean(axis=(0, 1))
    run_rows.append({"run": run, "run_root": str(run_root), "code_revision": None,
                     "saved_quantifier_files_not_restored_epoch_proof": [str(files[run, f].with_name("model.keras")) if files[run, f].with_name("model.keras").is_file() else None for f in range(5)],
                     "configuration_files": [r["configuration_file"] for r in fold_rows if r["run"] == run],
                     "generator_checkpoint_and_export_receipts": records or None,
                     "export_binding_status": "recorded root binding found; original content linkage not independently certified" if records else "unknown",
                     "model_seed_by_fold": [r["saved_configuration"].get("seed") for r in fold_rows if r["run"] == run],
                     "shuffle_seed_by_fold": [r["saved_configuration"].get("shuffle_seed") for r in fold_rows if r["run"] == run],
                     "configured_epochs": 200, "actual_epochs_by_fold": [r["actual_history_epochs"] for r in fold_rows if r["run"] == run],
                     "restored_checkpoints_by_fold": [None] * 5,
                     **dict(zip(METS, mean.tolist())), "four_met": float(mean[:4].mean()),
                     "acquisition_weighting": "equal144 rows, equal5 fitted fold models; errors formed before averaging",
                     "preparation_weighting": "not applied; original identities unresolved",
                     "train_validation_test_comparability": "train/validation are synthetic; benchmark is previously examined measured144; no untouched-test claim"})
  for key in ("model", "norm", "metabolites", "acquisitions", "datatype", "train_dataset_name"):
    assert len({json.dumps(r["saved_configuration"][key]) for r in fold_rows}) == 1, key
  by_fold = {(r["run"], r["fold"]): r["benchmark_mean"] for r in fold_rows}
  for row in core:
    if row["figure"] == "2" and row["level"] == "fold":
      np.testing.assert_allclose(float(row["value"]), by_fold[int(row["run"]), int(row["fold"])][row["endpoint"]], rtol=0, atol=1e-12)
  summaries, condition_rows = {}, []
  for group, runs in groups.items():
    runs = sorted(runs)
    stack = np.stack([errors[r].mean(axis=0) for r in runs])
    per_run = stack.mean(axis=1)
    summaries[group] = {"runs": runs, "mean": dict(zip(METS, per_run.mean(axis=0).tolist())),
                        "sample_sd_across_run_means": dict(zip(METS, np.std(per_run, axis=0, ddof=1).tolist())) if len(runs) > 1 else None,
                        "four_met_mean": float(per_run[:, :4].mean()),
                        "four_met_sample_sd": float(np.std(per_run[:, :4].mean(axis=1), ddof=1)) if len(runs) > 1 else float(np.std(errors[runs[0]][:, :, :4].mean(axis=(1, 2)), ddof=1)),
                        "four_met_spread_unit": "run means" if len(runs) > 1 else "five fitted fold models",
                        "four_met_population_sd_across_run_means": float(np.std(per_run[:, :4].mean(axis=1), ddof=0)) if len(runs) > 1 else None,
                        "historical_acquisition_row_bootstrap_CI": {m: historical_row_bootstrap(stack.mean(axis=0)[:, i]) for i, m in enumerate(METS)}}
    condition_rows.append({"condition": group, "scope": "main_table" if not group.startswith("paste_baseline_aug") else "paste_disambiguation",
                           "runs": runs, "code_revision": None,
                           "configuration_files": [r["configuration_files"] for r in run_rows if r["run"] in runs],
                           "generator_checkpoint_and_export_receipts": {str(r): export_records[str(r)] or None for r in runs},
                           "predictions": [str(files[r, f]) for r in runs for f in range(5)],
                           "seeds": {str(r["run"]): {"model": r["model_seed_by_fold"], "shuffle": r["shuffle_seed_by_fold"]} for r in run_rows if r["run"] in runs},
                           "configured_epochs": 200, "actual_epochs": {str(r["run"]): r["actual_epochs_by_fold"] for r in run_rows if r["run"] in runs},
                           "restored_checkpoint": None, "summary": summaries[group],
                           "conclusion": "historical descriptive; unmatched seeds/batches/noise prevent matched causal ranking"})
  comparison = {"reported_0.113": {"run": 135, "value": next(r["GABA"] for r in run_rows if r["run"] == 135)},
                "reported_0.118_and_0.1183_pm_0.0078": summaries["paste"],
                "other_near_0.118_not_plain_paste": summaries["paste_baseline_aug0p5"],
                "same_acquisition_IDs_and_reference_vectors": True,
                "normalisation": "sum targets during CAEQ training; independent max prediction/reference at evaluation",
                "resolution": "0.113 is one run135;0.118 is rounded mean of135/136/137;0.1183+/-0.0078 is that mean with sample SD across run means",
                "uncertainty_limit": "row bootstrap conditions on observed fitted models; not independent preparation/block CI; SD is across3 quantifier run means, not3 independent paste exports"}
  assert all(len(export_records[str(r)]) == 1 for r in (135, 136, 137))
  plain_receipts = [export_records[str(r)][0] for r in (135, 136, 137)]
  assert len({r["export_summary"] for r in plain_receipts}) == 1
  assert all(r["recorded_export_configuration"]["no_generator"] and r["recorded_export_configuration"]["noise_seed"] == 0 for r in plain_receipts)
  comparison["plain_paste_same_recorded_export_noise_seed"] = 0
  comparison["plain_paste_recorded_shared_export_summary"] = plain_receipts[0]["export_summary"]
  # Inventory every condition in the existing extended source-data table, retaining unknowns.
  supplement = {}
  for row in extended:
    key = row["figure"], row["panel"], row["condition"]
    item = supplement.setdefault(key, {"figure": key[0], "panel": key[1], "condition": key[2],
        "reported_source_rows": [], "code_revision": None, "configuration": None,
        "generator_checkpoint": None, "exported_dataset": None, "predictions": None,
        "seeds": None, "configured_epochs": None, "actual_epochs": None,
        "restored_checkpoint": None, "verification_status": "SOURCE_DATA_INVENTORY_ONLY_NOT_RECOMPUTED"})
    item["reported_source_rows"].append(row)
  revision = "f7d6f717bca9b5586b1d47a70db6fbd0da168243"
  old_path = "experiments/2026-05-cyclegan-5met2048-development/SELECTION_PROTOCOL.md"
  historical_text = subprocess.run(["git", "show", revision + ":" + old_path], cwd=repo,
                                   check=True, capture_output=True, text=True).stdout
  assert "3.3% near-match" in historical_text and "all-zero buffer-only" in historical_text
  commit = subprocess.run(["git", "show", "-s", "--format=%H %aI %cI %s", revision], cwd=repo,
                          check=True, capture_output=True, text=True).stdout.strip()
  checked(repo / "experiments/SELECTION_PROTOCOL.md")
  exclusions = {"status": "HISTORICAL_WRITTEN_RATIONALE_RECOVERED_NOT_COMPLETE_DECISION_CHRONOLOGY",
                "commit": commit, "historical_path": old_path,
                "historical_document_sha256": hashlib.sha256(historical_text.encode()).hexdigest(),
                "GLN04": "recorded near concentration match (~3.3%) to E3/GABA05",
                "RUN00": "recorded all-zero buffer, degenerate max normalisation",
                "original_decision_timing_verified": False,
                "disputed_old_leakage_narrative_not_adopted": True}
  for source in [Path(__file__), repo / "models/cyclegan/GAN_check/analysis/plot_manuscript_core.py",
                 repo / "experiments/cyclegan/roi-noise-inject/run_persample_baseline_augment_2026-07.md",
                 repo / "experiments/cyclegan/roi-noise-inject/run_s1_spectral_norm_d_kfold_5-148.md"]:
    checked(source)
  outdir.mkdir(parents=True)
  def write_csv(name, rows):
    with (outdir / name).open("w", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
      writer.writeheader()
      for row in rows:
        writer.writerow({k: "unknown" if v is None else json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
  write_csv("condition_inventory.csv", condition_rows)
  write_csv("run_inventory.csv", run_rows)
  write_csv("fold_inventory.csv", fold_rows)
  write_csv("supplement_condition_inventory.csv", list(supplement.values()))
  for name, data in [("numeric_audit.json", {"conditions": summaries, "runs": run_rows, "folds": fold_rows}),
                     ("paste_gaba_comparison.json", comparison), ("selection_exclusion_note.json", exclusions)]:
    (outdir / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
  (outdir / "selection_protocol_f7d6f717.md").write_text(historical_text)
  receipt = {"status": "T1B_MAIN_TABLE_NUMERIC_AUDIT_PASSED_FULL_HISTORY_INVENTORY_PARTIAL",
             "date": "2026-10-03", "main_conditions": 9, "paste_disambiguation_conditions": 2,
             "runs": len(run_rows), "folds": len(fold_rows), "named_acquisitions": len(names_reference),
             "supplement_source_data_conditions_only": len(supplement),
             "remaining": ["extended conditions/prose-only historical arms need full execution provenance",
                           "historical executed revisions and restored epochs remain unknown where not persisted",
                           "exact export-content-to-training linkage not independently verified",
                           "preparation TODO and prospective T0/T1a gates remain unchanged"],
             "training_or_new_predictions": False, "pickle_or_weight_loading": False,
             "bootstrap": {"unit": "historical acquisition rows, conditional on fitted models", "resamples": 10000, "seed": 20260705},
             "source_sha256": hashes, "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in outdir.iterdir()}}
  (outdir / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
  print(json.dumps({k: receipt[k] for k in ("status", "main_conditions", "runs", "folds", "supplement_source_data_conditions_only")}, indent=2))
  print(json.dumps(comparison["reported_0.113"]))
  print(json.dumps({"paste_mean": summaries["paste"]["mean"]["GABA"], "paste_run_SD": summaries["paste"]["sample_sd_across_run_means"]["GABA"]}))
  return receipt


def audit_data_roles(package: Path, outdir: Path, benchmark: Path, donor_root: Path) -> dict:
  """Metadata-only four-collection inventory; unresolved identities remain unresolved.

  The diagnostic37 source is reconstructed from declared historical source,
  not silently promoted to content-bound identity of each old cache row.
  """
  repo = Path(__file__).resolve().parents[4]
  outdir = outdir.resolve()
  if not outdir.is_relative_to((repo / "outputs").resolve()) or outdir.exists():
    raise ValueError("choose a NEW data-role directory under outputs/")
  hashes = {}
  def file_hash(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
      for chunk in iter(lambda: stream.read(1048576), b""):
        digest.update(chunk)
    hashes[str(path)] = digest.hexdigest()
    return hashes[str(path)]
  manifest_path = package / "evidence_manifest.csv"
  file_hash(manifest_path)
  with manifest_path.open() as stream:
    declared = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream)}
  def package_csv(relative):
    path = package / relative
    assert path.resolve().is_relative_to(package.resolve())
    assert file_hash(path) == declared[relative], relative
    with path.open(newline="") as stream:
      return list(csv.DictReader(stream))
  mapping = package_csv("derived/acquisition_preparation_mapping.csv")
  selection_prior = package_csv("derived/selection_inclusion_current.csv")
  old_by_id = {r["acquisition_id"]: r for r in mapping}
  assert len(old_by_id) == len(mapping) == 144
  local_structure_path = repo / "outputs/manuscript/sim2real_todo_20260915/acquisition_structure.csv"
  file_hash(local_structure_path)
  with local_structure_path.open() as stream:
    structure = {r["acquisition_id"]: r for r in csv.DictReader(stream)}
  file_hash(benchmark / "README.md")
  file_hash(benchmark / "readme-phantoms.md")
  file_hash(benchmark / "readme-experiment.md")
  file_hash(benchmark / "readme-old_names.md")
  file_hash(benchmark / "phantoms.ods")
  file_hash(repo / "experiments/SELECTION_PROTOCOL.md")
  ods_rows = read_ods_identity_rows(benchmark / "phantoms.ods")
  def collection(filename):
    sequence_path = benchmark / filename
    file_hash(sequence_path)
    sequences = json.loads(sequence_path.read_text())
    rows = []
    from mrsnet.molecules import short_name
    for series, variants in sequences.items():
      labels_path = benchmark / series / "concentrations.json"
      file_hash(labels_path)
      labels = json.loads(labels_path.read_text())
      for variant in variants:
        folder = benchmark / series / variant
        assert folder.is_dir(), folder
        for directory in sorted(p for p in folder.iterdir() if p.is_dir()):
          files = sorted(p for p in directory.iterdir()
                         if p.suffix.lower() in (".ima", ".csv"))
          if not files:
            continue
          groups = {}
          for path in files:
            for acquisition in ("OFF", "ON", "DIFF"):
              if f"EDIT_{acquisition}" in path.name.upper():
                assert acquisition not in groups, path
                groups[acquisition] = path
          assert "OFF" in groups and "ON" in groups, directory
          paths = [groups[a] for a in ("OFF", "ON", "DIFF") if a in groups]
          headers = {p.name: phantom_file_metadata(p) for p in paths}
          directory_id = f"{series}/{variant}/{directory.name}"
          native_id, loader_id, csv_id = phantom_identity(directory_id, headers)
          assert directory.name in labels, directory
          values = {short_name(k): float(v) for k, v in labels[directory.name].items()}
          reference = np.asarray([values.get(m, 0.0) for m in METS])
          assert np.isfinite(reference).all() and np.all(reference >= 0)
          raw_paths = sorted((benchmark / series / "RAW" / directory.name).glob("*.dat"))
          old = old_by_id.get(native_id)
          previous = structure.get(native_id, {})
          rows.append({
              "row_index_zero_based": len(rows), "acquisition_id": native_id,
              "native_loader_id_before_historical_trailing_slash_strip": loader_id,
              "directory_id": directory_id, "series": series, "variant": variant,
              "recipe_key": directory.name, "CSV_header_ID": csv_id,
              "reference_raw_order_Cr_GABA_Gln_Glu_NAA": reference.tolist(),
              "reference_max_normalised": (reference / reference.max()).tolist() if reference.max() > 0 else None,
              "reference_source": str(labels_path), "reference_missing_keys_native_zero": [m for m in METS if m not in values],
              "processed_paths_OFF_ON_DIFF": [str(p.resolve()) for p in paths],
              "OFF_file_sha256": file_hash(groups["OFF"]),
              "file_sha256": {str(p.resolve()): file_hash(p) for p in paths},
              "headers": headers,
              "raw_path_candidates": [str(p.resolve()) for p in raw_paths],
              "RAW_filename_FID_tokens_not_global_scan_ids": [re.search(r"FID(\d+)", p.name).group(1) for p in raw_paths if re.search(r"FID(\d+)", p.name)],
              "preparation_id_documented": old["preparation_id"] if old else "",
              "preparation_status": old["mapping_status"] if old else "UNRESOLVED_NO_PREPARATION_RECEIPT",
              "prior_sample_or_concentration_state_id_not_independence": previous.get("documented_sample_or_state_id", ""),
              "prior_repeat_group": previous.get("documented_repeat_group", ""),
              "medium_from_previous_inventory": previous.get("medium", "unknown"),
          })
    return rows
  benchmark_rows = collection("benchmark_sequences.json")
  diagnostic_rows = collection("selection_sequences.json")
  assert [r["acquisition_id"] for r in benchmark_rows] == [r["acquisition_id"] for r in mapping]
  assert len(benchmark_rows) == 144 and len(diagnostic_rows) == 37
  assert len({r["acquisition_id"] for r in diagnostic_rows}) == 37
  prior_inclusion = {r["acquisition_id"]: r for r in selection_prior}
  assert {r["directory_id"] for r in diagnostic_rows} == set(prior_inclusion)
  selection_rows = []
  exclusions = []
  for row in diagnostic_rows:
    expected_kept = row["recipe_key"] not in ("GLN04", "RUN00")
    assert expected_kept == (prior_inclusion[row["directory_id"]]["included_under_recorded_protocol"] == "True")
    if expected_kept:
      selection_rows.append(row)
    else:
      exclusions.append({"acquisition_id": row["acquisition_id"], "directory_id": row["directory_id"],
                         "recorded_current_protocol_reason": prior_inclusion[row["directory_id"]]["exclusion"],
                         "original_decision_timing_verified": False})
  assert len(selection_rows) == 34 and len(exclusions) == 3
  # Compare distributed labels with stored reference vectors only. Never read predictions.
  for row in benchmark_rows:
    expected = json.loads(structure[row["acquisition_id"]]["reference_vector_json"])
    np.testing.assert_allclose(row["reference_max_normalised"], expected, rtol=1e-12, atol=1e-12)
  diagnostic_source = repo / "realism/phantom_reference_metrics.py"
  file_hash(diagnostic_source)
  assert "37 Combi spectra" in diagnostic_source.read_text()
  cache = repo / "outputs/realism/feat_cache/phantom_sel_off.npy"
  cache_shape = None
  if cache.is_file():
    file_hash(cache)
    with cache.open("rb") as stream:
      version = np.lib.format.read_magic(stream)
      shape, _, _ = np.lib.format._read_array_header(stream, version)
      cache_shape = list(shape)
    assert shape == (37, 2, 2048)
  donor_manifest_path = repo / "outputs/roi_design/roi_acquisition_metadata_v3_split_identity.json"
  file_hash(donor_manifest_path)
  donor_manifest = json.loads(donor_manifest_path.read_text())
  donor_by_path = {str(Path(r["processed_off"]["path"]).resolve()): r for r in donor_manifest["pool_identity_rows"]}
  donor_rows = []
  for kind, filename in (("MEGA", "MP_EDIT_OFF.csv"), ("PRESS", "EDIT_OFF.csv")):
    sub = "megapress_csv" if kind == "MEGA" else "press_csv"
    for path in sorted((donor_root / sub).rglob(filename)):
      saved = donor_by_path.get(str(path.resolve()))
      digest = file_hash(path)
      if kind == "MEGA":
        assert saved is not None and digest == saved["off_csv_sha256"]
      match = re.match(r"([GPS]\d+)_(?:MP|P)_(S\d+)_", path.parent.name)
      donor_rows.append({"source_path": str(path.resolve()), "OFF_file_sha256": digest,
                         "sample_name": path.parent.name, "acquisition_kind": kind,
                         "named_site_subject_group_candidate": ":".join(match.groups()) if match else "",
                         "subject_group_evidence": "filename convention only; no person/session receipt",
                         "MEGA_training_membership": saved["training_membership"] if saved else "NOT_APPLICABLE_PRESS",
                         "MEGA_is_representative": saved["is_representative"] if saved else None,
                         "historical_mixed_training_membership": "NOT_VERIFIED",
                         "reference_concentrations": None})
  assert Counter(r["acquisition_kind"] for r in donor_rows) == {"MEGA": 420, "PRESS": 216}
  assert len(donor_by_path) == 420
  collections = {"benchmark144": benchmark_rows, "selection34": selection_rows,
                 "diagnostic37_declared_source": diagnostic_rows}
  overlap = []
  for a, b in (("benchmark144", "selection34"), ("benchmark144", "diagnostic37_declared_source"),
               ("selection34", "diagnostic37_declared_source")):
    left, right = collections[a], collections[b]
    overlap.append({"collections": [a, b],
                    "directory_overlap": sorted({r["directory_id"] for r in left} & {r["directory_id"] for r in right}),
                    "OFF_file_hash_overlap": sorted({r["OFF_file_sha256"] for r in left} & {r["OFF_file_sha256"] for r in right}),
                    "documented_preparation_overlap": sorted({r["preparation_id_documented"] for r in left if r["preparation_id_documented"]} & {r["preparation_id_documented"] for r in right if r["preparation_id_documented"]}),
                    "preparation_disjointness_certified": False})
  for name, rows in collections.items():
    overlap.append({"collections": [name, "current_mixed_donor_sources636"],
                    "resolved_OFF_path_overlap": sorted({r["processed_paths_OFF_ON_DIFF"][0] for r in rows} & {r["source_path"] for r in donor_rows}),
                    "OFF_file_hash_overlap": sorted({r["OFF_file_sha256"] for r in rows} & {r["OFF_file_sha256"] for r in donor_rows}),
                    "person_or_preparation_disjointness_certified": False})
  train_subjects = {r["named_site_subject_group_candidate"] for r in donor_rows
                    if r["MEGA_training_membership"] == "TRAIN" and r["MEGA_is_representative"]}
  excluded_subjects = {r["named_site_subject_group_candidate"] for r in donor_rows
                       if r["MEGA_training_membership"] != "TRAIN" and r["MEGA_is_representative"]}
  subject_overlap = sorted((train_subjects & excluded_subjects) - {""})
  known = [r for r in benchmark_rows if r["preparation_id_documented"]]
  warnings = [
      "112 prior sample/concentration-state IDs are not 112 independent preparations",
      "Solution titration states can share a flask/base solution; preparation resampling unit requires a declared interpretation",
      "Only inherited documented E4 groups are retained as preparation IDs; other IDs are not invented",
      "37 diagnostic source overlaps all34 selection acquisitions; cache shape/source declaration is not a per-row historical cache receipt",
      "Zero file/path overlap does not prove preparation/person disjointness; concentration equality is not identity",
      "RAW FID filename integers are not globally unique scanner identities",
      "Current636 source inventory does not certify historical626 dedup or563/63 mixed training membership",
      "MEGA-only369/41 identity recovery is separate; filename subject groups are candidates, not verified person IDs",
      f"{len(subject_overlap)} filename-derived subject-group candidates occur in both MEGA TRAIN and excluded representatives; this is not a subject-disjoint split certificate",
      "ODS sample/state ID E2.05 is repeated; retain both rows, do not invent a unique preparation mapping",
  ]
  report = {"status": "DATA_ROLE_METADATA_PARTIAL_NOT_T1A_COMPLETE", "date": "2026-10-03",
            "counts": {"benchmark_acquisitions": len(benchmark_rows), "selection_acquisitions": len(selection_rows),
                       "diagnostic_declared_source_acquisitions": len(diagnostic_rows), "selection_exclusions": exclusions,
                       "benchmark_documented_preparation_rows": len(known),
                       "benchmark_documented_preparation_groups": len({r["preparation_id_documented"] for r in known}),
                       "benchmark_unresolved_preparation_rows": len(benchmark_rows) - len(known),
                       "prior_sample_state_groups_not_preparations": len({r["prior_sample_or_concentration_state_id_not_independence"] for r in benchmark_rows}),
                       "current_donor_source_rows": len(donor_rows), "MEGA": 420, "PRESS": 216},
            "diagnostic_cache_header_shape": cache_shape, "diagnostic_cache_row_file_binding_verified": False,
            "MEGA_named_subject_train_excluded_overlap": subject_overlap,
            "overlap": overlap, "warnings": warnings, "T1a_complete": False,
            "no_model_predictions_or_signal_array_loading": True, "source_sha256": hashes}
  outdir.mkdir(parents=True)
  def write_csv(filename, rows):
    with (outdir / filename).open("w", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
      writer.writeheader()
      for row in rows:
        writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
  for name, rows in collections.items():
    write_csv(name + ".csv", rows)
  write_csv("donor_source_inventory.csv", donor_rows)
  for filename, payload in (("phantom_acquisitions.json", collections), ("donor_sources.json", donor_rows),
                            ("preparation_review.json", {"ODS_identity_rows": ods_rows, "warnings": warnings}),
                            ("benchmark_reference_labels.json", {r["acquisition_id"]: r["reference_raw_order_Cr_GABA_Gln_Glu_NAA"] for r in benchmark_rows}),
                            ("overlap.json", overlap)):
    (outdir / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
  for path in (Path(__file__), repo / "mrsnet/spectrum.py", repo / "mrsnet/dataset.py", repo / "mrsnet/molecules.py"):
    file_hash(path)
  report["output_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in outdir.iterdir() if p.is_file()}
  (outdir / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(json.dumps({k: report[k] for k in ("status", "counts", "MEGA_named_subject_train_excluded_overlap")}, indent=2))
  return report


ROOT = Path(__file__).resolve().parents[4]
HEADER_FIELDS = ("Sampling_frequency", "Center_ppm", "Transmitter_frequency", "TE", "Samples")
FROZEN_PHYSICAL_SHA256 = "fc5f2b9869c4d169d131598f3ce7d86e8ad99336d157cf49861d4e2c016c366b"


def _normalise_acquisition_pair(edit_on: np.ndarray, edit_off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Use the MRSNet convention: one max-|OFF| denominator per pair."""

  off_magnitude = np.sqrt(np.square(edit_off, dtype=np.float64).sum(axis=1))
  denominator = off_magnitude.max(axis=1)
  if np.any(~np.isfinite(denominator)) or np.any(denominator <= 0):
    raise ValueError("invalid paired BigGABA OFF normalisation denominator")
  denominator = denominator[:, None, None]
  return (
      (edit_on / denominator).astype(np.float32),
      (edit_off / denominator).astype(np.float32),
  )

def _acquisition_train_split(
    edit_on: np.ndarray,
    edit_off: np.ndarray,
    *,
    seed: int,
    heldout_fraction: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
  """Reproduce the seed split while keeping ON/OFF rows paired.

  Duplicate identity is defined by the OFF row, matching the existing
  CycleGAN BigGABA split.  The held-out indices are discarded and never
  returned to the caller.
  """

  if edit_on.shape != edit_off.shape:
    raise ValueError(f"paired BigGABA shape mismatch: {edit_on.shape} vs {edit_off.shape}")
  seen: set[str] = set()
  keep: list[int] = []
  for idx, row in enumerate(np.ascontiguousarray(edit_off, dtype=np.float32)):
    key = hashlib.sha1(row.tobytes()).hexdigest()
    if key not in seen:
      seen.add(key)
      keep.append(idx)
  unique_on = edit_on[keep]
  unique_off = edit_off[keep]
  heldout_n = max(
      1,
      min(int(round(len(keep) * heldout_fraction)), len(keep) - 1),
  )
  order = np.random.default_rng(seed).permutation(len(keep))
  train_indices = order[heldout_n:]
  return (
      unique_on[train_indices],
      unique_off[train_indices],
      {
          "raw_pairs": int(len(edit_off)),
          "unique_pairs_by_off": int(len(keep)),
          "discarded_heldout_pairs": int(heldout_n),
          "training_pairs": int(len(train_indices)),
          "split_seed": int(seed),
          "heldout_fraction": float(heldout_fraction),
      },
  )

def sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()

def file_identity(path: Path) -> dict:
  st = path.stat()
  return {
      "path": str(path), "resolved_path": str(path.resolve()),
      "size_bytes": st.st_size, "inode": st.st_ino, "device": st.st_dev,
      "hard_link_count": st.st_nlink, "is_symlink": path.is_symlink(),
  }

def read_header(path: Path) -> dict:
  # Unbuffered, exactly six lines: never consume the t/FID_real/FID_imag rows.
  with path.open("rb", buffering=0) as stream:
    lines = [stream.readline() for _ in range(6)]
  decoded = [line.decode("utf-8").strip() for line in lines]
  if decoded[0] != "WriteSpec2asc-v2":
    raise ValueError(f"unsupported six-line header: {path}")
  values = {}
  for expected, line in zip(HEADER_FIELDS, decoded[1:]):
    key, value = line.split(",", 1)
    if key != expected or not math.isfinite(float(value)):
      raise ValueError(f"invalid {expected} metadata: {path}")
    values[key] = float(value)
  if any(values[key] <= 0 for key in ("Sampling_frequency", "Transmitter_frequency", "TE", "Samples")):
    raise ValueError(f"non-positive acquisition metadata: {path}")
  if not values["Samples"].is_integer():
    raise ValueError(f"non-integer sample count: {path}")
  return {"values": values, "six_line_header_sha256": hashlib.sha256(b"".join(lines)).hexdigest()}

def normalised_raw_name(path: Path) -> str:
  base = re.sub(r"_act$", "", path.stem, flags=re.I)
  subject = path.parent.name
  if not base.lower().startswith(subject.lower() + "_"):
    base = subject + "_" + base
  return path.parent.parent.name + "_" + base

def read_siemens_protocol_headers(path: Path) -> dict:
  """Read bounded VB/VD protocol buffers only, not MDHs or signal samples.

  Layout follows pehses/mapVBVD mapVBVD.m; alTE units follow spec2nii's
  Siemens/twixfunctions.py. Retain conflicting/missing tags as unresolved.
  """
  size = path.stat().st_size
  with path.open("rb", buffering=0) as stream:
    first, second = struct.unpack("<II", stream.read(8))
    version = "VD" if first < 10000 and second <= 64 else "VB"
    if version == "VD":
      if not 1 <= second <= 64:
        raise ValueError(f"invalid VD scan count: {path}")
      offsets = []
      for scan in range(second):
        stream.seek(16 + 152 * scan)
        offset, length = struct.unpack("<QQ", stream.read(16))
        if offset < 8 + second * 152 or offset + length > size:
          raise ValueError(f"invalid VD scan directory: {path}")
        offsets.append(offset)
    else:
      offsets = [0]
    scans = []
    for offset in offsets:
      stream.seek(offset)
      length_bytes = stream.read(4)
      length = struct.unpack("<I", length_bytes)[0]
      if not 8 <= length <= 8 * 1024 * 1024 or offset + length > size:
        raise ValueError(f"unsafe protocol header boundary: {path}")
      payload = stream.read(length - 4)
      if len(payload) != length - 4:
        raise ValueError(f"truncated protocol header: {path}")
      text = payload.decode("latin1")
      tags = {}
      for tag in ("alTE[0]", "alTR[0]", "sRXSPEC.alDwellTime[0]"):
        matches = re.findall(r"^\s*" + re.escape(tag) + r"\s*=\s*([0-9]+)\s*$", text, re.M)
        tags[tag] = sorted({int(value) for value in matches})
      scans.append({"offset": offset, "header_bytes": length,
                    "header_sha256": hashlib.sha256(length_bytes + payload).hexdigest(),
                    "numeric_protocol_tags": tags})
  # Scan-level values stay visible; do not choose one silently when ambiguous.
  all_te = sorted({v for s in scans for v in s["numeric_protocol_tags"]["alTE[0]"] if v > 0})
  all_dwell = sorted({v for s in scans for v in s["numeric_protocol_tags"]["sRXSPEC.alDwellTime[0]"] if v > 0})
  return {"format": version, "scans": scans, "alTE_positive_values_us": all_te,
          "protocol_TE_ms_if_unique": all_te[0] / 1000 if len(all_te) == 1 else None,
          "dwell_time_positive_values_ns": all_dwell,
          "custom_sequence_actual_timing": "NOT_ADJUDICATED_BY_PROTOCOL_TAG_ALONE"}

def recover_split_identity(data_root: Path, output: Path, start: float, paired_path: Path) -> None:
  """Replay the unchanged paired split using content IDs, not filenames.

  The historical channel-normalised cache is only an identity bridge. The
  production split is reproduced with the existing shared complex OFF maximum.
  No amplitude/distribution/Q/linewidth or held-out performance is scored.
  """
  sys.path.insert(0, str(ROOT))
  import numpy as np
  from mrsnet.generative_data import _fid_csv_to_2ch, apply_2ch_normalization
  inventory_path = ROOT / "outputs/roi_design/roi_acquisition_metadata_v2_rawheaders.json"
  if sha256(inventory_path) != "63301acbc7ff7f2903c3552ba94d0f4b75f0b18f66ee0a359b7f07c2e6d643ab":
    raise ValueError("changed metadata checkpoint")
  inventory = json.loads(inventory_path.read_text())
  historical_receipt_path = ROOT / "outputs/roi_design/roi_mean_structure_train_seed143.json"
  historical_receipt = json.loads(historical_receipt_path.read_text())
  cache_path = ROOT / historical_receipt["args"]["real_cache"]
  if sha256(cache_path) != historical_receipt["inputs"]["real_cache_sha256"]:
    raise ValueError("historical cache bytes changed")
  cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
  if cache.shape != (636, 2, 2048) or cache.dtype != np.float32:
    raise ValueError("unexpected historical cache shape/type")
  on_paths = sorted((data_root / "processed_big_gaba/megapress_csv").rglob("MP_EDIT_ON.csv"))
  if len(on_paths) != 420:
    raise ValueError("changed paired path pool")
  raw_off = []
  payload_hashes = []
  for i, on in enumerate(on_paths):
    old = inventory["rows"][i]
    if str(on) != old["processed_on"]["path"]:
      raise ValueError("changed metadata path order")
    off = on.with_name("MP_EDIT_OFF.csv")
    for lane, path in (("on", on), ("off", off)):
      if read_header(path) != old[lane + "_header"]:
        raise ValueError(f"changed acquisition header: {path}")
    row = _fid_csv_to_2ch(str(off), 2048)
    if row is None or row.shape != (2, 2048) or not np.isfinite(row).all():
      raise ValueError(f"invalid identity replay row: {off}")
    legacy = apply_2ch_normalization(row[None], method="max")[0]
    if not np.array_equal(legacy, cache[i]):
      raise ValueError(f"OFF row no longer matches historical cache position{i}: {off}")
    raw_off.append(row)
    payload_hashes.append({"on_csv_sha256": sha256(on), "off_csv_sha256": sha256(off),
                           "historical_off_cache_row_sha256": hashlib.sha256(cache[i].tobytes()).hexdigest()})
    if (i + 1) % 100 == 0:
      print(f"[identity-only] historical OFF rows matched {i + 1}/420", flush=True)
  raw_off = np.stack(raw_off)
  # Only OFF is used for identity; ON arguments are placeholders, not real ON data.
  _, off = _normalise_acquisition_pair(raw_off, raw_off)
  _, train_off, split = _acquisition_train_split(off, off, seed=143, heldout_fraction=0.1)
  paired_receipt = json.loads(paired_path.read_text())
  if split != paired_receipt["real_split"]:
    raise ValueError("replayed split does not match frozen paired receipt")
  ids = [hashlib.sha1(row.tobytes()).hexdigest() for row in off]
  groups = defaultdict(list)
  for i, content_id in enumerate(ids):
    groups[content_id].append(i)
  keep = [indices[0] for indices in groups.values()]
  order = np.random.default_rng(143).permutation(len(keep))
  heldout_n = 41
  train_positions = [keep[int(i)] for i in order[heldout_n:]]
  if not np.array_equal(train_off, off[train_positions]):
    raise ValueError("independent index replay disagrees with original split function")
  train_rank = {ids[position]: rank for rank, position in enumerate(train_positions)}
  train_ids = set(train_rank)
  excluded_ids = set(groups) - train_ids
  if len(train_ids) != 369 or len(excluded_ids) != 41 or train_ids & excluded_ids:
    raise ValueError("unexpected identity partition")
  rows = inventory["rows"]
  for i, row in enumerate(rows):
    content_id = ids[i]
    row.update(payload_hashes[i])
    row.update({"paired_shared_OFF_content_sha1": content_id,
                "representative_pool_position": groups[content_id][0],
                "is_representative": i == groups[content_id][0],
                "training_membership": "TRAIN" if content_id in train_ids else "EXCLUDED_HELDOUT",
                "training_rank": train_rank.get(content_id)})
  training_rows = [rows[i] for i in train_positions]
  summary = {}
  for vendor in ("GE", "Philips", "Siemens"):
    selected = [row for row in training_rows if row["vendor"] == vendor]
    summary[vendor] = {
        "verified_training_identities": len(selected),
        "reference_path_present": sum(any(c["reference_candidate"] for c in row["raw_candidates"]) for row in selected),
        "protocol_TE_unique": sum(any(c.get("metabolite_protocol_header", {}).get("protocol_TE_ms_if_unique") is not None for c in row["raw_candidates"]) for row in selected),
    }
  result = {
      "status": "TRAINING_FILE_IDENTITY_RECOVERED", "run_id": output.stem,
      "created_at_utc": datetime.now(timezone.utc).isoformat(),
      "decision": "TRAINING_MEMBERSHIP_READY_PROCESSING_AND_REFERENCE_QC_PENDING",
      "frozen_split_contract": split, "historical_OFF_rows_matched_exactly": 420,
      "normalisation_note": "Legacy per-channel max cache is identity bridge only; membership follows existing paired shared complex OFF-max normalisation, not a new normalisation or split.",
      "training_rows": training_rows, "pool_identity_rows": rows,
      "train_excluded_identity_overlap": 0, "vendor_training_summary": summary,
      "duplicate_groups": {key: indices for key, indices in groups.items() if len(indices) > 1},
      "local_processing_receipts_found": False,
      "input_hashes": {"metadata_checkpoint": sha256(inventory_path),
                       "historical_cache": sha256(cache_path),
                       "historical_cache_receipt": sha256(historical_receipt_path),
                       "paired_split_receipt": sha256(paired_path),
                       "generative_data": sha256(ROOT / "mrsnet/generative_data.py"),
                       "paired_split_implementation": sha256(Path(__file__))},
      "implementation_sha256": sha256(Path(__file__)),
      "boundaries": ["processed OFF signal payload accessed only for identity replay and exact historical-cache matching",
                     "all pool rows fingerprinted, including excluded identities; no held-out fitting/performance/distribution metrics",
                     "no raw or water-reference signal payload loaded", "no ROI or split changes, training, reprocessing, phantom or MRSNet",
                     "historical cache match does not prove complete historical raw/ON bytes or per-sample processing execution",
                     "reference paths/header metadata remain candidates, not validated reference signal quality"],
      "next_action": "Use only confirmed TRAIN representatives; adjudicate custom sequence timing and independent water-reference compatibility before freezing a constrained ROI model.",
      "elapsed_seconds": time.monotonic() - start,
  }
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps({"status": result["status"], "split": split, "training": summary}, indent=2))
  print(f"wrote {output}")

def audit_acquisition_metadata(data_root: Path, output: Path, *,
                               read_siemens_headers: bool = False,
                               recover_identity: bool = False,
                               physical_source: Path | None = None) -> None:
  """Inventory headers, or explicitly recover OFF identities without scoring."""
  start = time.monotonic()
  output = ROOT / output
  if not output.resolve().is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("generated output must remain under outputs/")
  if output.exists():
    raise FileExistsError(f"refuse to overwrite {output}")
  if not Path("/media/jiayuxu/data").is_mount():
    raise RuntimeError("artifact disk is not mounted")
  physical_path = ROOT / "outputs/roi_design/roi_physical_identifiability_seed20261003.json"
  if sha256(physical_path) != FROZEN_PHYSICAL_SHA256:
    raise ValueError("synthetic checkpoint changed")
  checkpoint = json.loads(physical_path.read_text())
  physical_source = (ROOT / "outputs/roi_design/roi_physical_identifiability_original_script.py"
                     if physical_source is None else physical_source.resolve())
  for name, path in {
      "probe": physical_source,
      "renderer": ROOT / "models/cyclegan/peakshape_sim.py",
      "spectrum": ROOT / "mrsnet/spectrum.py",
  }.items():
    if sha256(path) != checkpoint["implementation_hashes"][name]:
      raise ValueError(f"changed checkpoint implementation: {name}")
  paired_path = ROOT / "outputs/roi_design/roi_paired_acquisition_subspace_seed20261002.json"
  paired = json.loads(paired_path.read_text())
  if paired["real_split"] != {
      "raw_pairs": 420, "unique_pairs_by_off": 410, "discarded_heldout_pairs": 41,
      "training_pairs": 369, "split_seed": 143, "heldout_fraction": 0.1,
  }:
    raise ValueError("unexpected previous paired split contract")
  data_root = data_root.resolve()
  if recover_identity:
    if read_siemens_headers:
      raise ValueError("identity recovery uses existing header checkpoint; do not repeat header inventory")
    recover_split_identity(data_root, output, start, paired_path)
    return
  processed = data_root / "processed_big_gaba"
  manifest_path = data_root / "dataset_manifest.json"
  manifest = json.loads(manifest_path.read_text())
  raw_by_name = defaultdict(list)
  for path in sorted((data_root / "megapress").rglob("*")):
    if (path.is_file() and path.suffix in (".7", ".dat", ".sdat")
            and not re.search(r"ref|h2o|water", path.name, re.I)):
      raw_by_name[normalised_raw_name(path)].append(path)
  on_paths = sorted((processed / "megapress_csv").rglob("MP_EDIT_ON.csv"))
  if len(on_paths) != paired["real_split"]["raw_pairs"]:
    raise ValueError("paired filename pool differs from frozen count")
  aliases = Counter(path.parent.name for path in on_paths)
  rows = []
  raw_header_cache = {}
  vendor_names = {"G": "GE", "P": "Philips", "S": "Siemens"}
  for order, on in enumerate(on_paths):
    name = on.parent.name
    vendor = vendor_names[name[0]]
    off = on.with_name("MP_EDIT_OFF.csv")
    on_header, off_header = read_header(on), read_header(off)
    raw_candidates = raw_by_name.get(name, [])
    raw_records = []
    for raw in raw_candidates:
      ref = (raw.with_name(raw.stem + "_H2O.dat") if vendor == "Siemens" else
             raw.with_name(raw.name.replace("_act.sdat", "_ref.sdat")) if vendor == "Philips" else None)
      companions = [raw.with_suffix(".spar")] if vendor == "Philips" else []
      if ref is not None and vendor == "Philips":
        companions.append(ref.with_suffix(".spar"))
      raw_records.append({
          "acquisition": file_identity(raw),
          "expected_lfs_sha256_NOT_payload_verified": manifest["lfs_oids"].get(str(raw.relative_to(data_root))),
          "reference_candidate": file_identity(ref) if ref is not None and ref.is_file() else None,
          "reference_expected_lfs_sha256_NOT_payload_verified": manifest["lfs_oids"].get(str(ref.relative_to(data_root))) if ref is not None and ref.is_file() else None,
          "companion_headers": [{"path": str(p), "exists": p.is_file()} for p in companions],
          "reference_format_signal_and_scan_compatibility": "NOT_VERIFIED",
      })
      if read_siemens_headers and vendor == "Siemens":
        for key, path in (("metabolite_protocol_header", raw), ("reference_protocol_header", ref)):
          if path is not None and path.is_file():
            if path not in raw_header_cache:
              raw_header_cache[path] = read_siemens_protocol_headers(path)
            raw_records[-1][key] = raw_header_cache[path]
    header_te = off_header["values"]["TE"]
    token = re.search(r"_GABA_(\d+)$", name)
    rows.append({
        "sorted_pool_position": order, "sample_name": name, "vendor": vendor,
        "site_subject_id": "_".join(name.split("_")[:3]),
        "processed_on": file_identity(on), "processed_off": file_identity(off),
        "on_header": on_header, "off_header": off_header,
        "on_off_headers_equal": on_header["values"] == off_header["values"],
        "name_TE_ms": int(token[1]) if token else None,
        "name_TE_agrees_with_header": bool(token and int(token[1]) == header_te),
        "same_name_processed_path_count": aliases[name],
        "raw_candidates": raw_records,
        "raw_match_evidence": "NAME_AND_DIRECTORY_ONLY_NOT_CONTENT_RECEIPT",
        "training_membership": "UNRESOLVED_NO_ROW_TO_FILE_MANIFEST",
        "processing_policy_from_current_script": "water_reference_enabled_if_present" if vendor == "Philips" else "water_reference_disabled",
        "per_sample_actual_ECC_alignment_and_software_version": "NOT_VERIFIED_NO_EXECUTION_RECEIPT",
    })
  summaries = {}
  for vendor in vendor_names.values():
    selected = [r for r in rows if r["vendor"] == vendor]
    summaries[vendor] = {
        "processed_path_pairs": len(selected),
        "distinct_named_acquisitions": len({r["sample_name"] for r in selected}),
        "unique_name_path_raw_match_pairs": sum(len(r["raw_candidates"]) == 1 for r in selected),
        "reference_path_present_pairs": sum(any(c["reference_candidate"] for c in r["raw_candidates"]) for r in selected),
        "named_acquisitions_with_reference_path": len({r["sample_name"] for r in selected if any(c["reference_candidate"] for c in r["raw_candidates"])}),
        "header_mismatch_pairs": sum(not r["on_off_headers_equal"] for r in selected),
        "name_TE_header_mismatch_pairs": sum(not r["name_TE_agrees_with_header"] for r in selected),
        "TE_ms_counts": dict(Counter(str(r["off_header"]["values"]["TE"]) for r in selected)),
        "sampling_frequency_hz_counts": dict(Counter(str(r["off_header"]["values"]["Sampling_frequency"]) for r in selected)),
        "samples_counts": dict(Counter(str(r["off_header"]["values"]["Samples"]) for r in selected)),
    }
  result = {
      "status": "PARTIAL_METADATA_INVENTORY", "run_id": output.stem,
      "created_at_utc": datetime.now(timezone.utc).isoformat(),
      "scientific_scope": "pool paths and six-line headers only; NOT verified training-only signal analysis",
      "decision": "REFERENCE_PATHS_EXIST_REAL_FIT_NOT_READY",
      "frozen_split_contract": paired["real_split"],
      "exact_training_file_manifest": "MISSING_FROM_INSPECTED_RECORDS",
      "duplicate_note": "Ten repeated sample names agree with the count difference420-410; name aliases do NOT prove spectrum-row equality or exact split mapping.",
      "processed_pool_count": len(rows), "distinct_named_acquisitions": len(aliases),
      "duplicate_sample_names": {k: v for k, v in aliases.items() if v > 1},
      "local_processed_mat_count": len(list(processed.rglob("*.mat"))),
      "local_metadata_csv_count": len(list(processed.rglob("metadata.csv"))),
      "verified_training_signal_count": 0,
      "vendor_summaries": summaries, "rows": rows,
      "checkpoint": {"physical_output_sha256": FROZEN_PHYSICAL_SHA256,
                     "physical_source_path": str(physical_source),
                     "physical_source_sha256": sha256(physical_source),
                     "paired_receipt_sha256": sha256(paired_path)},
      "input_hashes": {"raw_dataset_manifest": sha256(manifest_path),
                       **{name: sha256(processed / name) for name in (
                           "run_osprey_mrs_clean.m", "export_mrs_from_existing_mats.m", "DATA_PIPELINE_V2.md")}},
      "implementation_sha256": sha256(Path(__file__)),
      "siemens_protocol_headers_read": bool(read_siemens_headers),
      "unique_raw_protocol_files_read": len(raw_header_cache),
      "siemens_protocol_TE_summary": dict(Counter(str(c["metabolite_protocol_header"]["protocol_TE_ms_if_unique"]) for r in rows for c in r["raw_candidates"] if "metabolite_protocol_header" in c)),
      "protocol_header_primary_sources": {
          "layout": "https://github.com/pehses/mapVBVD/blob/master/mapVBVD.m",
          "TE_units": "https://github.com/wtclarke/spec2nii/blob/master/spec2nii/Siemens/twixfunctions.py",
      } if read_siemens_headers else {},
      "boundaries": ["no spectral time/real/imag rows read", "no raw or water-reference SIGNAL payload read",
                     "no fit, training, reprocessing, split change, phantom or MRSNet",
                     "pool metadata counts are not training counts; raw matches are candidates",
                     "expected LFS OIDs are not current payload checksum verification"],
      "next_action": "Recover authoritative row-to-file split identity before any signal read; validate matched Siemens water-reference compatibility and processing survival without whole-pipeline replacement.",
      "elapsed_seconds": time.monotonic() - start,
  }
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps({k: result[k] for k in ("status", "decision", "processed_pool_count", "distinct_named_acquisitions", "vendor_summaries")}, indent=2))
  print(f"wrote {output}")

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("package", type=Path, nargs="?")
  parser.add_argument("--outdir", type=Path)
  parser.add_argument("--training-config-only", action="store_true",
                      help="Package is an existing KFold run; inspect only five fold configs/histories")
  parser.add_argument("--gan-run-dir", type=Path, help="Optional historical CycleGAN run receipts")
  parser.add_argument("--data-roles-only", action="store_true", help="Metadata-only benchmark/selection/diagnostic/donor identity audit")
  parser.add_argument("--benchmark-root", type=Path, default=Path("data/benchmark"))
  parser.add_argument("--donor-root", type=Path)
  parser.add_argument("--historical-only", action="store_true", help="T1b main-table historical prediction/configuration audit")
  parser.add_argument("--extended-history-only", action="store_true", help="T1b typed extended source-data audit")
  parser.add_argument("--main-history-receipt", type=Path, help="Verified main-table receipt for extended audit")
  parser.add_argument("--acquisition-metadata-only", action="store_true",
                      help="Inventory BigGABA acquisition metadata, or explicitly replay OFF identities")
  parser.add_argument("--data-root", "--data_root", type=Path)
  parser.add_argument("--output", type=Path, help="Fresh acquisition-metadata JSON under outputs/")
  parser.add_argument("--read-siemens-headers", "--read_siemens_headers", action="store_true")
  parser.add_argument("--recover-split-identity", "--recover_split_identity", action="store_true")
  parser.add_argument("--physical-source", type=Path,
                      help="Original physical probe snapshot for hash validation; never executed")
  args = parser.parse_args()
  if args.acquisition_metadata_only:
    if args.package is not None or args.outdir is not None or any((
            args.training_config_only, args.data_roles_only, args.historical_only,
            args.extended_history_only, args.gan_run_dir is not None,
            args.donor_root is not None, args.main_history_receipt is not None)):
      parser.error("acquisition metadata cannot be combined with package/outdir or other audit modes")
    if args.output is None:
      parser.error("acquisition metadata requires output")
    if args.read_siemens_headers and args.recover_split_identity:
      parser.error("identity recovery consumes the header checkpoint; do not repeat header inventory")
    source_options = {} if args.physical_source is None else {"physical_source": args.physical_source}
    audit_acquisition_metadata(
        ROOT.parent / "data-biggaba" if args.data_root is None else args.data_root,
        args.output, read_siemens_headers=args.read_siemens_headers,
        recover_identity=args.recover_split_identity, **source_options)
    return
  if any((args.data_root is not None, args.output is not None, args.physical_source is not None,
          args.read_siemens_headers, args.recover_split_identity)):
    parser.error("acquisition options require acquisition-metadata-only")
  if args.package is None or args.outdir is None:
    parser.error("package and outdir are required for evidence audit modes")
  root = args.package.resolve()
  if args.extended_history_only:
    if args.historical_only or args.data_roles_only or args.training_config_only or args.gan_run_dir is not None or args.donor_root is not None or args.main_history_receipt is None:
      parser.error("extended-history-only needs main-history-receipt and no other audit modes")
    audit_extended_history(root, args.outdir, args.main_history_receipt.resolve())
    return
  if args.main_history_receipt is not None:
    parser.error("main-history-receipt requires extended-history-only")
  if args.historical_only:
    if args.data_roles_only or args.training_config_only or args.gan_run_dir is not None or args.donor_root is not None:
      parser.error("historical-only cannot be combined with other audit modes")
    audit_historical_runs(root, args.outdir)
    return
  if args.data_roles_only:
    if args.training_config_only or args.gan_run_dir is not None or args.donor_root is None:
      parser.error("data-roles-only needs donor-root and no training-config/gan-run mode")
    audit_data_roles(root, args.outdir, args.benchmark_root.resolve(), args.donor_root.resolve())
    return
  if args.donor_root is not None:
    parser.error("donor-root requires data-roles-only")
  if args.training_config_only:
    audit_training_config(root, args.outdir, args.gan_run_dir)
    return
  if args.gan_run_dir is not None:
    parser.error("--gan-run-dir requires --training-config-only")
  args.outdir.mkdir(parents=True, exist_ok=True)
  assert not args.outdir.resolve().is_relative_to(root)

  def checked_path(relative):
    p = root / relative
    assert not Path(relative).is_absolute() and ".." not in Path(relative).parts, relative
    assert p.resolve().is_relative_to(root) and p.is_file() and not p.is_symlink(), relative
    return p

  files = {}
  for p in root.rglob("*"):
    assert not p.is_symlink(), p
    if p.is_file():
      files[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
  declared = {}
  for line in (root / "SHA256SUMS.txt").read_text().splitlines():
    digest, relative = line.split("  ", 1)
    assert relative not in declared
    checked_path(relative)
    assert files[relative] == digest, relative
    declared[relative] = digest
  assert set(files) - set(declared) == {"SHA256SUMS.txt"}
  with (root / "evidence_manifest.csv").open() as stream:
    manifest = list(csv.DictReader(stream))
  assert len(manifest) == len({r["relative_path"] for r in manifest})
  for row in manifest:
    p = checked_path(row["relative_path"])
    assert p.stat().st_size == int(row["size_bytes"])
    assert files[row["relative_path"]] == row["sha256"]
  # Parse copied JSON/CSV without executing any returned code or deserializing pickle.
  parsed = Counter()
  for relative in declared:
    p = root / relative
    if p.suffix == ".json":
      json.loads(p.read_text())
      parsed["json"] += 1
    elif p.suffix == ".csv":
      with p.open(newline="") as stream:
        list(csv.reader(stream))
      parsed["csv"] += 1

  metrics, configs, identities = [], [], None
  truth_reference, max_discrepancy = None, 0.
  for row in manifest:
    if not row["relative_path"].endswith("/benchmark_all_max_concentration_errors.json"):
      continue
    p = root / row["relative_path"]
    match = re.search(r"KFold_5-(\d+)/fold-(\d+)/", row["relative_path"])
    assert match, p
    run, fold = map(int, match.groups())
    data = json.loads(p.read_text())
    pred, truth = np.asarray(data["predicted"]), np.asarray(data["true"])
    assert pred.shape == truth.shape == (144, 5) and data["norm"] == "max"
    assert np.isfinite(pred).all() and np.isfinite(truth).all()
    error = pred - truth
    np.testing.assert_allclose(error, data["error"], atol=1e-10, rtol=0)
    mae = np.abs(error).mean(axis=0)
    original = [data[m]["abserror"]["mean"] for m in METS]
    np.testing.assert_allclose(mae, original, atol=1e-10, rtol=0)
    max_discrepancy = max(max_discrepancy, float(np.max(np.abs(mae-original))))
    if truth_reference is None:
      truth_reference = truth
    np.testing.assert_array_equal(truth, truth_reference)
    names, values, current_metabolites = [], [], []
    with p.with_name("benchmark_all_max_quantify.csv").open() as stream:
      for entry in csv.reader(stream):
        if entry and entry[0].startswith("Spectrum: "):
          names.append(entry[0][len("Spectrum: "):].rstrip("/"))
        elif entry and entry[0] in METS:
          current_metabolites.append(entry[0])
          values.append([float(v) for v in entry[1:4]])
    assert current_metabolites == METS * 144
    assert len(names) == len(set(names)) == 144
    values = np.asarray(values).reshape(144, 5, 3)
    for i, array in enumerate([pred, truth, error]):
      np.testing.assert_allclose(values[:, :, i], array, atol=1e-10, rtol=0)
    if identities is None:
      identities = names
    assert identities == names
    config = json.loads(p.with_name("mrsnet.json").read_text())
    assert config["acquisitions"] == ["edit_off", "edit_on"]
    assert config["datatype"] == ["imaginary", "real"] and config["norm"] == "sum"
    assert config["metabolites"] == METS
    configs.append({"run": run, "fold": fold, **config})
    metrics.append({"run": run, "fold": fold, "family": row["family"],
                    "file": row["relative_path"], **dict(zip(METS, mae.tolist())),
                    "four_met": float(mae[:4].mean())})
  by_run = defaultdict(list)
  for row in metrics:
    by_run[row["run"]].append(row)
  assert len(metrics) == 365 and len(by_run) == 73
  run_means = {}
  for run, folds in by_run.items():
    assert sorted(f["fold"] for f in folds) == list(range(5)), run
    run_means[run] = {m: float(np.mean([f[m] for f in folds])) for m in METS+["four_met"]}
    run_means[run]["fold_sd"] = float(np.std([f["four_met"] for f in folds], ddof=1))
  with (root / "derived/run_metrics.csv").open() as stream:
    for row in csv.DictReader(stream):
      run = int(row["run_id"].split("-")[-1])
      for met in METS + ["four_met", "fold_sd"]:
        key = "mean4" if met == "four_met" else met
        np.testing.assert_allclose(run_means[run][met], float(row[key]), atol=1e-10, rtol=0)
  arm_summary = {arm: {
      "runs": runs,
      "mean": {m: float(np.mean([run_means[r][m] for r in runs])) for m in METS+["four_met"]},
      "run_sd": {m: float(np.std([run_means[r][m] for r in runs], ddof=1))
                 if len(runs)>1 else None for m in METS+["four_met"]}}
      for arm, runs in ARMS.items()}
  with (root / "derived/acquisition_preparation_mapping.csv").open() as stream:
    mapping = list(csv.DictReader(stream))
  assert [r["acquisition_id"] for r in mapping] == identities
  mapped = [r for r in mapping if r["preparation_id"]]
  # Compare architecture/settings to the earlier locally verified main comparison.
  local_provenance = Path("outputs/manuscript/component_rewrite_20260913/numeric_provenance.json")
  local = json.loads(local_provenance.read_text())
  local_config = json.loads(Path(local["rows"][0]["file"]).with_name("mrsnet.json").read_text())
  common_keys = ["model", "metabolites", "acquisitions", "datatype", "norm", "train_dataset_name"]
  for config in configs:
    for key in common_keys:
      assert config[key] == local_config[key], (config["run"], key)
  receipt = {"package": str(root), "status": "integrity_and_numeric_checks_passed",
             "declared_checksum_files": len(declared), "manifest_rows": len(manifest),
             "parsed_files": dict(parsed), "benchmark_files": len(metrics), "runs": len(by_run),
             "max_mae_discrepancy": max_discrepancy, "named_acquisitions": len(identities),
             "mapped_preparation_rows": len(mapped),
             "mapped_preparation_groups": len({r["preparation_id"] for r in mapped}),
             "unresolved_preparation_rows": len(mapping)-len(mapped),
             "cross_host_equal_config_keys": common_keys,
             "interpretation": "Same stored config fields do not prove matched initialization, execution revision, or input scaling.",
             "manifest_sha256": files["evidence_manifest.csv"],
             "checksums_sha256": files["SHA256SUMS.txt"],
             "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
  for filename, payload in [("receipt.json", receipt), ("numeric_provenance.json", {
      "package_root": str(root), "rows": metrics, "run_means": run_means, "arms": arm_summary,
      "source_hashes": {r["relative_path"]: r["sha256"] for r in manifest}})]:
    (args.outdir / filename).write_text(json.dumps(payload, indent=2) + "\n")
  print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
  main()
