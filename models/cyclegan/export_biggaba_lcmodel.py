#!/usr/bin/env python3
#
# export_biggaba_lcmodel.py - MRSNet - Big GABA MEGA-PRESS donors from the LCModel pipeline
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Export processed Big GABA MEGA-PRESS spectra as donor CSVs, using code-mrs-megapress-lcmodel.

Each acquisition is reconstructed from the raw Big GABA files by
``mrs_megapress_lcmodel.biggaba`` (Osprey's MEGA order in Python: coil combination,
robust frequency and phase alignment, Klose eddy-current correction for every vendor,
NAA-based OFF/ON classification, sub-spectrum alignment, Cr referencing, HLSVD water
removal), so the donors are processed exactly as the LCModel quantification is. The
output has the layout and file format of the Osprey export the donor code reads:

  <output>/megapress_csv/{Gfile,Pfile,Sfile}/<site>_<subject>_GABA_<TE>/
      MP_EDIT_OFF.csv  MP_EDIT_ON.csv  MP_EDIT_DIFF.csv  metadata.csv
  <output>/megapress_csv/export_manifest.csv

``--conditions`` selects the TE 68 ms GABA+ acquisitions, the TE 80 ms MM-suppressed
ones, or both (default). ON is OFF + DIFF and DIFF is ON - OFF, as in the Osprey
export. FIDs are written in the Osprey file convention (the complex conjugate of the
LCModel convention) on an axis centred at 4.7 ppm. MRSNet's CSV reader
(generative_data.preprocess_csv_to_2ch) conjugates the spectrum of such files, which
puts the donors in the convention of the simulations and the phantom benchmark
(checked by the NAA dispersion sign in donor_convention.py). GE data come out resampled to
2000 Hz and 2048 points, the LCModel basis grid; Siemens and Philips keep their
acquisition grid.

Needs the package, from a revision with the ``condition`` argument:

  pip install "mrs-megapress-lcmodel @ git+https://qyber.black/mrs/code-mrs-megapress-lcmodel.git@<rev>"

  OMP_NUM_THREADS=1 python models/cyclegan/export_biggaba_lcmodel.py --biggaba-root data/data-biggaba \
      --output data/processed_big_gaba_lcmodel --jobs 16

Set ``OMP_NUM_THREADS=1``. With ``--jobs`` each worker otherwise starts a full BLAS
thread pool and oversubscribes the machine, and the BLAS thread count changes the
results at about 1e-12 relative, so only a fixed thread setting reproduces the
manifest hashes byte for byte.
"""

import argparse
import csv
import hashlib
import inspect
import os
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

VENDOR_FOLDER = {"GE": "Gfile", "Philips": "Pfile", "Siemens": "Sfile"}
FILES = ("MP_EDIT_OFF.csv", "MP_EDIT_ON.csv", "MP_EDIT_DIFF.csv")
META_FIELDS = (
    "sample_name", "vendor", "sequence_type", "sampling_frequency", "center_ppm", "transmitter_frequency", "TE",
    "samples", "num_fid_columns", "pipeline", "pipeline_version", "condition", "edit_orientation",
    "klose_ecc_applied", "off_reference_shift_hz", "subspec_shift_hz", "subspec_phase_deg", "resampled_from_dwell",
    "raw_scale_effective", "transients", "transients_kept", "water_reference", "water_reference_substituted",
    "source_file",
)
MANIFEST_FIELDS = ("sample_name", "folder", "condition", "status", "OFF_sha256", "ON_sha256", "DIFF_sha256", "error")


def _lcmodel():
  try:
    from mrs_megapress_lcmodel import biggaba, preprocess
  except ImportError as exc:
    raise SystemExit(
        "mrs_megapress_lcmodel is not installed; see the docstring of this script for the pip command"
    ) from exc
  if "condition" not in inspect.signature(biggaba.reconstruct_siemens_subject).parameters:
    raise SystemExit("mrs_megapress_lcmodel is too old: its Big GABA reconstruction has no condition argument")
  return biggaba, preprocess


def _pipeline_version():
  try:
    from importlib.metadata import version

    return version("mrs-megapress-lcmodel")
  except Exception:  # source checkout on sys.path, not installed
    import mrs_megapress_lcmodel

    return "source:" + str(Path(mrs_megapress_lcmodel.__file__).resolve().parent)


def _row(name, values):
  return name + "".join("," + format(float(v), ".12g") for v in values) + "\n"


def write_fid_csv(path, fid, dwell, hzpppm, centre_ppm, te):
  """Write one FID in the WriteSpec2asc-v2 layout of the Osprey export."""
  n = len(fid)
  with open(path, "w", newline="") as f:
    f.write("WriteSpec2asc-v2\n")
    f.write("Sampling_frequency," + format(1.0 / dwell, ".12g") + "\n")
    f.write("Center_ppm," + format(centre_ppm, ".12g") + "\n")
    f.write("Transmitter_frequency," + format(hzpppm * 1e6, ".12g") + "\n")
    f.write("TE," + format(te, "g") + "\n")
    f.write("Samples," + str(n) + "\n")
    f.write(_row("t", np.arange(n) * dwell))
    f.write(_row("FID_real", fid.real))
    f.write(_row("FID_imag", fid.imag))


def _sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_one(task):
  """Reconstruct one acquisition and write its CSVs; returns its manifest row."""
  subject, condition, out_root, overwrite, version = task
  biggaba, preprocess = _lcmodel()
  name = f"{subject.site}_{subject.subject}_GABA_{condition}"
  folder = VENDOR_FOLDER[subject.vendor]
  out = Path(out_root) / folder / name
  row = {"sample_name": name, "folder": folder, "condition": condition}
  if (out / FILES[0]).exists() and not overwrite:
    return {**row, "status": "exists", **{k: _sha256(out / f) for k, f in zip(MANIFEST_FIELDS[4:7], FILES, strict=True)}}
  reconstruct = {
      "Siemens": biggaba.reconstruct_siemens_subject,
      "Philips": biggaba.reconstruct_philips_subject,
      "GE": biggaba.reconstruct_ge_subject,
  }[subject.vendor]
  try:
    rec = reconstruct(subject, condition=condition, ecc=True)
  except Exception as exc:  # missing or unreadable acquisition, recorded in the manifest
    return {**row, "status": "failed", "error": f"{type(exc).__name__}: {exc}".splitlines()[0][:300]}
  meta = rec.meta
  dwell, hzpppm = float(meta["deltat"]), float(meta["hzpppm"])
  # LCModel convention -> Osprey file convention (complex conjugate).
  off = np.conj(rec.spectra["off"])
  diff = np.conj(rec.spectra["diff"])
  centre = float(preprocess.WATER_REFERENCE_PPM)
  out.mkdir(parents=True, exist_ok=True)
  for fname, fid in zip(FILES, (off, off + diff, diff), strict=True):
    write_fid_csv(out / fname, fid, dwell, hzpppm, centre, int(condition))
  values = {
      "sample_name": name, "vendor": subject.vendor, "sequence_type": "MEGA", "sampling_frequency": 1.0 / dwell,
      "center_ppm": centre, "transmitter_frequency": hzpppm * 1e6, "TE": int(condition), "samples": len(off),
      "num_fid_columns": 3, "pipeline": "code-mrs-megapress-lcmodel", "pipeline_version": version,
      "source_file": os.path.relpath(meta.get("edit_dat_off", ""), subject.directory.parent.parent.parent),
  }
  for key in META_FIELDS:
    if key not in values:
      values[key] = meta.get(key, "")
  with open(out / "metadata.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=META_FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerow(values)
  return {**row, "status": "ok", **{k: _sha256(out / f) for k, f in zip(MANIFEST_FIELDS[4:7], FILES, strict=True)}}


def main(argv=None):
  """Command line entry point."""
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--biggaba-root", type=Path, default=Path("data/data-biggaba"),
                  help="Big GABA root holding megapress/ (default: data/data-biggaba)")
  ap.add_argument("--output", type=Path, required=True, help="writes <output>/megapress_csv/")
  ap.add_argument("--conditions", nargs="+", default=["68", "80"], choices=["68", "80"])
  ap.add_argument("--vendors", nargs="+", default=list(VENDOR_FOLDER), choices=list(VENDOR_FOLDER))
  ap.add_argument("--sites", nargs="*", default=None, help="only these site folders, e.g. S1_MP G4_MP")
  ap.add_argument("--jobs", type=int, default=1)
  ap.add_argument("--overwrite", action="store_true")
  args = ap.parse_args(argv)

  biggaba, _ = _lcmodel()
  version = _pipeline_version()
  out_root = args.output / "megapress_csv"
  subjects = biggaba.discover_biggaba_subjects(args.biggaba_root, "megapress", tuple(args.vendors))
  if args.sites:
    subjects = [s for s in subjects if s.site in set(args.sites)]
  tasks = [(s, c, str(out_root), args.overwrite, version) for s in subjects for c in args.conditions]
  print(f"{len(subjects)} subjects, {len(tasks)} acquisitions, pipeline {version}", flush=True)
  rows = []
  with Pool(args.jobs) if args.jobs > 1 else _Serial() as pool:
    for row in pool.imap_unordered(export_one, tasks):
      rows.append(row)
      print(f"{row['sample_name']}: {row['status']} {row.get('error', '')}".rstrip(), flush=True)
  rows.sort(key=lambda r: (r["folder"], r["sample_name"]))
  out_root.mkdir(parents=True, exist_ok=True)
  with open(out_root / "export_manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, lineterminator="\n", restval="")
    w.writeheader()
    w.writerows(rows)
  counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "exists", "failed")}
  print("done:", counts, flush=True)
  return 0 if counts["ok"] + counts["exists"] else 1


class _Serial:
  def __enter__(self):
    return self

  def __exit__(self, *exc):
    return False

  def imap_unordered(self, fn, items):
    return map(fn, items)


if __name__ == "__main__":
  try:
    sys.exit(main())
  except KeyboardInterrupt:
    traceback.print_exc()
    sys.exit(130)
