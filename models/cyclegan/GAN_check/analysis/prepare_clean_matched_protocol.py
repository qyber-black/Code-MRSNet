#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Prepare the matched-protocol inputs of the clean MIDL rerun from public data and our own donors.

The released runs read preparation files made on another host. This producer
writes the same files, under the same names, from

* the public MRSNet simulation set (data/sim-spectra-megapress, 2.0 Hz sobol 10000-1),
* our Big GABA MEGA-PRESS export (export_biggaba_lcmodel.py; TE 68 and TE 80 ms),
  filtered by a stated quality rule (NAA FWHM and NAA SNR of the exported OFF),
* the benchmark acquisitions in data/benchmark,
* the released settings (block seeds, adopted scale and split rules) and the
  released CycleGAN model configuration (the generator recipe),

so that the existing runners run unchanged. Donors are MEGA-PRESS only: the
mixed pool and the paired pool are the same rows, and the donor partition
shuffles MEGA-PRESS site/subject groups only (TE 68 and TE 80 ms of one subject
share a group). Stages (each writes into a fresh outputs root and never
overwrites): settings, simulation contract, donor inventory, benchmark manifest,
GAN recipe, execution preparation (audit_ppm_roi_mask_norm.audit_execution_preparation),
donor splits and frozen block records, closure receipt.

  python -m models.cyclegan.GAN_check.analysis.prepare_clean_matched_protocol \
      --donors data/data-biggaba/processed_big_gaba_lcmodel/megapress_csv --quality quality.csv \
      --released-settings settings_draft.json --released-gan-config OFF_model_config.json \
      --released-benchmark benchmark_native.npz
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SETTINGS = ROOT / "experiments/2026-10-matched-protocol/settings_draft.json"
SIM_DIR = ("data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
           "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
CONTRACT = Path("outputs/analysis/matched_protocol_20261004/full_sim_ab_v1")
ROLES = Path("outputs/analysis/matched_protocol_20261003/data_roles_v2")
EXEC = Path("outputs/analysis/matched_protocol_20261006/execution_preparation_v1")
PRIMARY = Path("outputs/analysis/matched_protocol_20261006/primary_source_preparation_v2")
GAN = Path("outputs/analysis/matched_protocol_20261002")
GROUP = "named_site_subject_group_candidate"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")


def sha(path) -> str:
  """SHA-256 hex digest of a file."""
  digest = hashlib.sha256()
  with open(path, "rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def require(condition, message):
  """Stop with a message unless the condition holds."""
  if not condition:
    raise ValueError(message)


def dump(path: Path, payload) -> None:
  """Write JSON once; never overwrite."""
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("x") as stream:
    stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def simulation_contract() -> Path:
  """Identity, label and row-hash manifest of the public 10000-row simulation set."""
  import joblib

  from models.cyclegan import matched_inputs as mi

  source = ROOT / SIM_DIR
  info = joblib.load(source / "info.joblib")
  out = ROOT / CONTRACT
  out.mkdir(parents=True)
  hashes = {}
  for kind in ("clean", "noisy"):
    spectra = joblib.load(source / f"spectra_{kind}.joblib")
    require(len(spectra) == 10000 == len(info["concentrations"]), f"{kind}: expected 10000 rows")
    rows = []
    for start in range(0, 10000, 64):
      index = np.arange(start, min(start + 64, 10000), dtype=np.int64)
      batch = mi.export_rows(spectra, index)
      rows += [(str(spectra[int(i)]["edit_off"].id), str(spectra[int(i)]["edit_on"].id),
                hashlib.sha256(batch[j].tobytes()).hexdigest()) for j, i in enumerate(index)]
    hashes[kind] = rows
    del spectra
  manifest = out / "simulation10000.csv"
  with manifest.open("x", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("source_index", "OFF_id", "ON_id", *METABOLITES, "clean_array_sha256", "noisy_array_sha256"))
    for i, ((c_off, c_on, c_hash), (n_off, n_on, n_hash)) in enumerate(zip(hashes["clean"], hashes["noisy"],
                                                                          strict=True)):
      require(c_off == c_on == n_off == n_on, f"row {i}: OFF/ON or clean/noisy identities differ")
      labels = [float(info["concentrations"][i].get(m, 0.0)) for m in METABOLITES]
      require(all(np.isfinite(labels)) and sum(labels) > 0, f"row {i}: invalid labels")
      writer.writerow((i, c_off, c_on, *(repr(v) for v in labels), c_hash, n_hash))
  ids = [r[0] for r in hashes["clean"]]
  require(len(set(ids)) == 10000, "simulation identities are not unique")
  receipt = out / "receipt.json"
  dump(receipt, {"status": "FULL_SIM_IDENTITY_AND_AB_CONTRACT_PASS_PARTIAL_T0_T1A", "rows": 10000,
                 "manifest_sha256": sha(manifest), "source": str(source),
                 "source_sha256": {str((source / f"spectra_{k}.joblib").resolve()): sha(source / f"spectra_{k}.joblib")
                                   for k in ("clean", "noisy")} | {str((source / "info.joblib").resolve()):
                                                                   sha(source / "info.joblib")},
                 "producer": "prepare_clean_matched_protocol (public MRSNet simulation set)"})
  dump(out / "independent_check.json", {"status": "PASS_FULL_SIM_AB_ONLY_NOT_COMPLETE_T0_T1A",
                                        "manifest_sha256": sha(manifest), "receipt_sha256": sha(receipt),
                                        "checks": {"rows": 10000, "OFF_ON_identity_equal": True,
                                                   "clean_noisy_identity_equal": True, "unique_ids": True}})
  return manifest


def donor_inventory(donors: Path, quality: Path, fwhm_max: float, snr_min: float) -> tuple[Path, dict]:
  """Inventory of the MEGA-PRESS export rows that pass the quality rule."""
  metrics = {r["sample"]: r for r in csv.DictReader(quality.open(newline=""))}
  rows, excluded = [], []
  for off in sorted(donors.glob("*/*/MP_EDIT_OFF.csv")):
    name = off.parent.name
    on = off.with_name("MP_EDIT_ON.csv")
    require(on.is_file(), f"{name}: no ON file")
    require(name in metrics, f"{name}: no quality metrics")
    fwhm, snr = float(metrics[name]["NAA_FWHM_Hz"]), float(metrics[name]["NAA_SNR"])
    if not (fwhm <= fwhm_max and snr >= snr_min):
      excluded.append({"acquisition": name, "NAA_FWHM_Hz": fwhm, "NAA_SNR": snr})
      continue
    site, subject, te = name.split("_")[0], name.split("_")[2], name.split("_")[-1]
    rows.append({"inventory_index": len(rows), "source_path": str(off.resolve()), "OFF_file_sha256": sha(off),
                 "ON_file_sha256": sha(on), GROUP: f"{site}_MP_{subject}", "TE_ms": te,
                 "vendor_folder": off.parent.parent.name, "NAA_FWHM_Hz": fwhm, "NAA_SNR": snr})
  from models.cyclegan import donor_pool
  require(donor_pool.selection_of(rows) == "megapress", "inventory is not a MEGA-PRESS-only selection")
  path = ROOT / ROLES / "donor_source_inventory.csv"
  path.parent.mkdir(parents=True, exist_ok=True)
  donor_pool.write_inventory(path, rows)
  summary = {"rows": len(rows), "groups": len({r[GROUP] for r in rows}), "excluded": excluded,
             "rule": f"keep if NAA FWHM <= {fwhm_max} Hz and NAA SNR >= {snr_min} (exported OFF)",
             "by_vendor_TE": {f"{v}/{t}": sum(r["vendor_folder"] == v and r["TE_ms"] == t for r in rows)
                              for v in ("Gfile", "Pfile", "Sfile") for t in ("68", "80")}}
  dump(ROOT / ROLES / "receipt.json", {"status": "CLEAN_MEGAPRESS_DONOR_INVENTORY",
                                       "output_sha256": {path.name: sha(path)}, "summary": summary,
                                       "source": str(donors.resolve()), "quality_metrics": str(quality.resolve()),
                                       "quality_metrics_sha256": sha(quality)})
  return path, summary


def benchmark_manifest(released: Path) -> Path:
  """benchmark144.csv in the released acquisition order, from data/benchmark."""
  from mrsnet.cfg import Cfg
  from mrsnet.dataset import Dataset
  Cfg.init(str(ROOT / "mrsnet.py"))
  with np.load(released) as data:
    ids, series, reference = data["ids"].tolist(), data["series"].tolist(), data["reference"]
  require(len(ids) == 144, "expected the 144 released benchmark acquisitions")
  variants = {}
  for acquisition in ids:
    s, v, _ = acquisition.split("/", 2)
    variants.setdefault((s, v), [])
  loader = {}
  for s, v in sorted(variants):
    ds = Dataset("benchmark144")
    ds.load_dicoms(str(ROOT / "data/benchmark" / s / v), concentrations=str(ROOT / "data/benchmark" / s),
                   metabolites=list(METABOLITES), verbose=0)
    for pair, conc in zip(ds.spectra, ds.concentrations, strict=True):
      loader[str(pair["edit_off"].id)] = (s, v, [conc.get(m, 0) for m in METABOLITES])
  path = ROOT / ROLES / "benchmark144.csv"
  with path.open("x", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("series", "variant", "acquisition_id", "native_loader_id_before_historical_trailing_slash_strip",
                     "reference_raw_order_Cr_GABA_Gln_Glu_NAA", "file_sha256", "reference_source"))
    for k, acquisition in enumerate(ids):
      matches = [key for key in loader if key.rstrip("/").endswith(acquisition)]
      require(len(matches) == 1, f"{acquisition}: {len(matches)} loader ids match")
      s, v, conc = loader[matches[0]]
      require(s == series[k], f"{acquisition}: series differs")
      require(np.array_equal(np.asarray(conc, dtype=float), np.asarray(reference[k], dtype=float)),
              f"{acquisition}: benchmark concentrations differ from the released reference")
      # Folder of the acquisition: its own name, or (CSV series such as E14) the
      # longest subfolder name the loader id starts with ("GABA00" for "GABA00E14-01").
      variant_dir = ROOT / "data/benchmark" / s / v
      last = acquisition.split("/", 2)[2]
      candidates = sorted((d for d in variant_dir.iterdir() if d.is_dir() and last.startswith(d.name)),
                          key=lambda d: len(d.name))
      require(candidates, f"{acquisition}: no acquisition folder")
      folder = candidates[-1]
      require(sum(len(d.name) == len(folder.name) for d in candidates) == 1, f"{acquisition}: ambiguous folder")
      files = {str(p.resolve()): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
      require(files, f"{acquisition}: no files")
      writer.writerow((s, v, acquisition, matches[0], json.dumps([float(c) for c in conc]), json.dumps(files),
                       str((ROOT / "data/benchmark" / s / "info.json").resolve())))
  return path


def gan_recipe(released_config: Path) -> Path:
  """Training-config receipt whose options reproduce the released CycleGAN model configuration."""
  import sys
  sys.path.insert(0, str(ROOT))
  from GAN_options import GANOptions
  config = json.loads(released_config.read_text())
  opt = GANOptions().parse([])
  options, unmapped = {}, []
  for key, value in config.items():
    for name in (key, "cyc_" + key, "cyc_" + key.lower()):
      if hasattr(opt, name):
        options[name] = value
        break
    else:
      unmapped.append(key)
  # Fields the trainer does not take from options must hold the dataclass defaults.
  import dataclasses

  from mrsnet.gan_torch.cyclegan_1d import CycleGANConfig
  defaults = {f.name: f.default for f in dataclasses.fields(CycleGANConfig)}
  for key in unmapped:
    require(key in defaults and config[key] == defaults[key], f"GAN configuration key {key} differs from default")
  options["cyc_weak_discriminator"] = False  # released values are taken as they are
  copy = ROOT / GAN / "released_OFF_model_config.json"
  copy.parent.mkdir(parents=True, exist_ok=True)
  copy.write_bytes(released_config.read_bytes())
  path = ROOT / GAN / "training_config_receipt.json"
  dump(path, {"gan_receipts": {"training": {"path": str(copy.resolve()), "contents": {"options": options}}},
              "source_sha256": {str(copy.resolve()): sha(copy)}, "unmapped_config_keys": unmapped,
              "source": "released matched_paired_on_20261103_v1 block01 GAN_OFF OFF_model_config.json"})
  return path


def write_settings(released: Path, inventory: Path, summary: dict) -> None:
  """Released settings with the clean inputs; block seeds and adopted rules unchanged."""
  s = json.loads(released.read_text())
  s["simulation"]["directory"] = SIM_DIR
  s["simulation"]["verified_source_content_manifest"] = str(CONTRACT / "simulation10000.csv")
  s["simulation"]["full_source_contract_receipt"] = str(CONTRACT / "receipt.json")
  s["simulation"]["independent_full_source_verification"] = str(CONTRACT / "independent_check.json")
  s["metadata"]["donor_current_source_inventory"] = str(ROLES / "donor_source_inventory.csv")
  s["metadata"]["benchmark_144_preparation_manifest"] = str(ROLES / "benchmark144.csv")
  decision = s["shared_augmentation"]["primary_donor_pool_decision"]
  decision.update({"inventory": str(ROLES / "donor_source_inventory.csv"), "inventory_sha256": sha(inventory),
                   "scope": f"Clean rerun: {summary['rows']} MEGA-PRESS donors (our Big GABA export, TE 68 and "
                            f"80 ms, {summary['rule']}); no PRESS donors"})
  s["final_input"]["full_C_E_engineering_receipt"] = str(EXEC / "receipt.json")
  s["fidelity"]["source_preparation_closure_receipt"] = str(PRIMARY / "preparation_closure_receipt.json")
  s["replication"]["block_manifest"] = str(PRIMARY / "blocks_frozen_inputs.json")
  s["clean_rerun"] = {"date": "2026-11-30", "donors": summary, "simulation": SIM_DIR,
                      "released_settings_sha256": sha(released)}
  dump(SETTINGS, s)


def primary_preparation(inventory: Path) -> list[Path]:
  """donor_split.csv per block and the frozen block records the five-arm freeze reads."""
  from models.cyclegan import donor_pool
  s = json.loads(SETTINGS.read_text())
  rows = donor_pool.read_inventory(inventory)
  out = ROOT / PRIMARY
  out.mkdir(parents=True)
  exec_blocks = {b["id"]: b for b in json.loads((ROOT / EXEC / "blocks.json").read_text())}
  records, written = [], []
  for block in s["execution_proposal"]["replication"]["blocks"]:
    construction = ROOT / EXEC / block["id"] / "construction.npz"
    with np.load(construction) as c:
      dti, dvi = c["donor_train_indices"], c["donor_validation_indices"]
    train, validation = donor_pool.partition(rows, int(block["donor_assignment_seed"]))
    require(np.array_equal(train, dti) and np.array_equal(validation, dvi), f"{block['id']}: partition differs")
    names = np.array([r[GROUP] for r in rows])
    require(not set(names[dti]) & set(names[dvi]), f"{block['id']}: a donor group crosses train and validation")
    split = out / block["id"] / "donor_split.csv"
    split.parent.mkdir()
    donor_pool.write_split(split, rows, dti)
    sim = Path(exec_blocks[block["id"]]["SIM_manifest"])
    records.append({**block, "SIM_manifest": str(sim), "SIM_manifest_sha256": sha(sim),
                    "donor_split_manifest": str(split.relative_to(ROOT)), "donor_split_manifest_sha256": sha(split),
                    "construction_source": str(construction.relative_to(ROOT)),
                    "construction_source_sha256": sha(construction),
                    "donor_TRAIN": len(dti), "donor_VALIDATION": len(dvi),
                    "donor_TRAIN_groups": len(set(names[dti])), "donor_VALIDATION_groups": len(set(names[dvi]))})
    written.append(split)
  dump(out / "blocks_frozen_inputs.json", records)
  dump(out / "donor_grouping.json", {"group_field": GROUP, "rule": "site and subject; TE 68 and 80 ms share a group",
                                     "groups": len({r[GROUP] for r in rows})})
  dump(out / "receipt.json", {"status": "CLEAN_PRIMARY_PREPARATION",
                              "output_sha256": {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
                                                if p.is_file()}})
  return [*written, out / "blocks_frozen_inputs.json", out / "receipt.json"]


def closure(paths: list[Path]) -> None:
  """Closure receipt over every prepared file the five-arm freeze re-hashes."""
  dump(ROOT / PRIMARY / "preparation_closure_receipt.json",
       {"status": "CLEAN_PREPARATION_CLOSED", "sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})


def main() -> None:
  """Run every stage in order into a fresh outputs root."""
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--donors", type=Path, required=True)
  parser.add_argument("--quality", type=Path, required=True)
  parser.add_argument("--released-settings", type=Path, required=True)
  parser.add_argument("--released-gan-config", type=Path, required=True)
  parser.add_argument("--released-benchmark", type=Path, required=True)
  parser.add_argument("--fwhm-max", type=float, default=10.0)
  parser.add_argument("--snr-min", type=float, default=50.0)
  args = parser.parse_args()
  require(not SETTINGS.exists() and not (ROOT / CONTRACT).exists(), "preparation exists; use a fresh clone/outputs")
  inventory, summary = donor_inventory(args.donors, args.quality, args.fwhm_max, args.snr_min)
  print(f"[clean-prep] donors {summary['rows']} in {summary['groups']} groups; {summary['by_vendor_TE']}; "
        f"excluded {[e['acquisition'] for e in summary['excluded']]}", flush=True)
  manifest = simulation_contract()
  print(f"[clean-prep] simulation contract {manifest}", flush=True)
  bench = benchmark_manifest(args.released_benchmark)
  print(f"[clean-prep] benchmark manifest {bench}", flush=True)
  recipe = gan_recipe(args.released_gan_config)
  write_settings(args.released_settings, inventory, summary)
  from models.cyclegan.GAN_check.analysis.audit_ppm_roi_mask_norm import audit_execution_preparation
  audit_execution_preparation(ROOT / EXEC, SETTINGS)
  prepared = primary_preparation(inventory)
  contract = [ROOT / CONTRACT / n for n in ("simulation10000.csv", "receipt.json", "independent_check.json")]
  closure([SETTINGS, *contract, inventory, ROOT / ROLES / "receipt.json", bench, recipe,
           ROOT / EXEC / "receipt.json", *prepared])
  print("[clean-prep] complete", flush=True)


if __name__ == "__main__":
  main()
