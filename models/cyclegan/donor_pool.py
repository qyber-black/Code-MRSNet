# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One place for the Big GABA donor selection and per-block donor partitions.

The donor inventory lists every processed Big GABA OFF file with its site and
subject group. Two selections are defined:

* legacy636 - every inventory row, as used by the released runs. Its paired
  MEGA-PRESS subset has 420 rows, because a local copy folder
  megapress_csv/S1_gaba68/ repeats ten S1 TE 68 ms exports of megapress_csv/Sfile/.
* vendor626 - only the pipeline's vendor folders megapress_csv/{Gfile,Pfile,Sfile}
  for MEGA-PRESS (and the PRESS rows unchanged). Its paired subset has 410 rows
  and no two rows share an OFF or ON file hash.
* megapress - any inventory of MEGA-PRESS rows only (the clean rerun on our own
  Big GABA export). The mixed pool and the paired pool are then the same rows, of
  whatever count the quality rule leaves; no two rows may share an OFF or ON hash.

The partition rule is the one of audit_ppm_roi_mask_norm.audit_execution_preparation
and probe_matched_fidelity.primary_preparation: shuffle the sorted unique site and
subject groups with default_rng(donor_assignment_seed), put the first
round(0.8 * groups) into DONOR_TRAIN, and draw one training donor per simulated
row with default_rng(donor_assignment_seed).choice(train, size=rows). The paired
runners then keep the MEGA-PRESS rows, their roles, and draw
default_rng(donor_assignment_seed).choice(paired_train, size=rows).
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

MEGAPRESS_FOLDER = "megapress_csv"
VENDOR_FOLDERS = ("Gfile", "Pfile", "Sfile")
GROUP = "named_site_subject_group_candidate"
SELECTIONS = ("legacy636", "vendor626", "megapress")
POOL_SIZES = {636: "legacy636", 626: "vendor626"}
PAIRED_SIZES = {420: "legacy636", 410: "vendor626"}


def sha(path) -> str:
  """SHA-256 hex digest of a file."""
  digest = hashlib.sha256()
  with open(path, "rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def is_megapress(row: dict) -> bool:
  """Return whether a row lies in the MEGA-PRESS export folder."""
  return f"/{MEGAPRESS_FOLDER}/" in row["source_path"]


def vendor_folder(row: dict) -> str | None:
  """Vendor folder (Gfile, Pfile, Sfile) of a MEGA-PRESS row, else None."""
  parts = Path(row["source_path"]).parts
  if MEGAPRESS_FOLDER not in parts:
    return None
  return parts[parts.index(MEGAPRESS_FOLDER) + 1]


def read_inventory(path) -> list[dict]:
  """Inventory rows; every row needs a site/subject group."""
  with Path(path).open(newline="") as stream:
    rows = list(csv.DictReader(stream))
  if not rows or any(not row.get(GROUP) for row in rows):
    raise ValueError("donor inventory without site/subject groups")
  return rows


def select(rows: list[dict], selection: str) -> list[dict]:
  """Rows of the chosen selection in inventory order; never reorders or rescales."""
  if selection not in SELECTIONS:
    raise ValueError(f"unknown donor selection {selection!r}")
  if selection == "legacy636":
    return list(rows)
  if selection == "megapress":
    kept = [row for row in rows if is_megapress(row)]
    check_unique(kept)
    return kept
  kept = [row for row in rows if not is_megapress(row) or vendor_folder(row) in VENDOR_FOLDERS]
  check_unique(kept)
  return kept


def selection_of(rows: list[dict]) -> str:
  """Name of the selection a mixed inventory represents; vendor and MEGA-only ones are checked."""
  if rows and all(is_megapress(row) for row in rows) and all(row.get(GROUP) for row in rows):
    check_unique(rows)
    return "megapress"
  if len(rows) not in POOL_SIZES or any(not row.get(GROUP) for row in rows):
    raise ValueError(f"donor inventory has {len(rows)} rows, expected one of {sorted(POOL_SIZES)}")
  name = POOL_SIZES[len(rows)]
  if name == "vendor626":
    if any(is_megapress(row) and vendor_folder(row) not in VENDOR_FOLDERS for row in rows):
      raise ValueError("vendor donor selection holds a MEGA-PRESS row outside the vendor folders")
    check_unique(rows)
  return name


def check_paired(rows: list[dict]) -> str:
  """Name of the selection a paired MEGA-PRESS subset belongs to, checked."""
  if rows and len(rows) not in PAIRED_SIZES:
    check_unique(rows)
    return "megapress"
  if len(rows) not in PAIRED_SIZES:
    raise ValueError(f"expected {sorted(PAIRED_SIZES)} paired MEGA-PRESS donors, found {len(rows)}")
  name = PAIRED_SIZES[len(rows)]
  if name == "vendor626":
    check_unique(rows)
  return name


def write_inventory(path, rows: list[dict]) -> None:
  """Write an inventory CSV; never overwrites."""
  with Path(path).open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def check_unique(rows: list[dict]) -> None:
  """No two kept MEGA-PRESS donors may be byte-identical in OFF or ON."""
  for field in ("OFF_file_sha256", "ON_file_sha256"):
    values = [row[field] for row in rows if is_megapress(row) and row.get(field)]
    if len(values) != len(set(values)):
      raise ValueError(f"duplicate donor {field} in selection")


def duplicate_report(rows: list[dict]) -> dict:
  """Which MEGA-PRESS rows outside the vendor folders duplicate a vendor-folder row."""
  vendor = {row["OFF_file_sha256"]: row["source_path"] for row in rows
            if is_megapress(row) and vendor_folder(row) in VENDOR_FOLDERS}
  extra = [row for row in rows if is_megapress(row) and vendor_folder(row) not in VENDOR_FOLDERS]
  return {"outside_vendor_folders": len(extra),
          "byte_identical_to_vendor_row": sum(row["OFF_file_sha256"] in vendor for row in extra),
          "folders": sorted({vendor_folder(row) for row in extra})}


def partition(rows: list[dict], seed: int, train_fraction: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
  """DONOR_TRAIN and DONOR_VALIDATION positions within rows, split by whole groups."""
  names = np.array([row[GROUP] for row in rows])
  groups = np.unique(names)
  np.random.default_rng(seed).shuffle(groups)
  train = np.isin(names, groups[:round(train_fraction * len(groups))])
  return np.flatnonzero(train), np.flatnonzero(~train)


def assignment(train: np.ndarray, seed: int, size: int) -> np.ndarray:
  """One training donor per simulated row."""
  return np.random.default_rng(seed).choice(train, size=size)


def paired(rows: list[dict], train: np.ndarray, seed: int, size: int) -> dict:
  """Paired MEGA-PRESS subset, its roles and the per-row paired donor draw."""
  roles = np.zeros(len(rows), dtype=bool)
  roles[train] = True
  positions = np.array([i for i, row in enumerate(rows) if is_megapress(row)], dtype=np.int64)
  paired_train = np.flatnonzero(roles[positions])
  paired_validation = np.flatnonzero(~roles[positions])
  return {"inventory_positions": positions, "train_indices": paired_train,
          "validation_indices": paired_validation,
          "assignment": assignment(paired_train, seed, size)}


def block_partitions(rows: list[dict], blocks: list[dict], size: int = 10000) -> dict:
  """Mixed-pool and paired partitions of every block, as plain arrays."""
  result = {}
  for block in blocks:
    seed = int(block["donor_assignment_seed"])
    train, validation = partition(rows, seed)
    names = np.array([row[GROUP] for row in rows])
    if set(names[train]) & set(names[validation]):
      raise ValueError(f"{block['id']}: a donor group crosses train and validation")
    result[block["id"]] = {"train_indices": train, "validation_indices": validation,
                           "assignment": assignment(train, seed, size),
                           "paired": paired(rows, train, seed, size)}
  return result


def write_split(path, rows: list[dict], train: np.ndarray) -> None:
  """donor_split.csv in the layout of probe_matched_fidelity.primary_preparation."""
  roles = {int(i): "DONOR_TRAIN" for i in train}
  with Path(path).open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["inventory_index", "source_path", "OFF_file_sha256", GROUP, "role"])
    writer.writeheader()
    for i, row in enumerate(rows):
      writer.writerow({"inventory_index": i, "role": roles.get(i, "DONOR_VALIDATION"),
                       **{k: row[k] for k in ("source_path", "OFF_file_sha256", GROUP)}})
