#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reproduce the CSV -> MRSNet-style spectrum inspection figure.

Three stacked panels for a single MEGA-PRESS acquisition folder (OFF/ON/DIFF):
  1. Raw CSV FID -> fftshift(fft(fid)); real part
  2. Raw CSV FID -> fftshift(fft(fid)); imaginary part
  3. MRSNet Spectrum.load_csv() output (filter_dicom=None, phase_correct=None,
     remove_water_peak=True -- the load_csv default path)

The displayed ppm axis is the negative of MRSNet's internal ppm axis so that the
NMR convention (chemical shift decreasing left->right, water at 4.7) is recovered.

Usage:
    python models/cyclegan/GAN_check/inspect_csv_spectrum.py [SFILE_DIR] [-o OUT.png]

Default SFILE_DIR is the S1_MP_S02_GABA_68 example.
"""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
import argparse
import csv
import os
import sys

import numpy as np
import numpy.fft as npfft
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Make the mrsnet package importable when run from anywhere.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
  sys.path.insert(0, REPO_ROOT)

from mrsnet.spectrum import Spectrum  # noqa: E402

DEFAULT_DIR = (
    _REPO + "/data/data-biggaba/processed_big_gaba/megapress_csv/"
    "Sfile/S1_MP_S02_GABA_68"
)

# OFF/ON/DIFF -> (csv filename substring, colour, label)
LANES = [
    ("MP_EDIT_OFF.csv", "black", "OFF"),
    ("MP_EDIT_ON.csv", "#4292c6", "ON"),
    ("MP_EDIT_DIFF.csv", "#cb181d", "DIFF"),
]

PPM_LO, PPM_HI = 0.0, 5.0  # display window


def parse_csv(path):
  """Parse a WriteSpec2asc CSV exactly as MRSNet load_csv does (v1/v2)."""
  ver = 0
  meta = {}
  data = data_re = data_im = None
  with open(path) as f:
    for row in csv.reader(f):
      key = row[0]
      if key[:15] == "WriteSpec2asc-v":
        ver = int(key[15:])
      elif key == "Sampling_frequency":
        meta["fs"] = float(row[1])
      elif key == "Center_ppm":
        meta["center_ppm_csv"] = float(row[1])
      elif key == "Transmitter_frequency":
        meta["transmitter"] = float(row[1])
        meta["omega"] = float(row[1]) / 1e6  # MHz, as in load_csv
      elif key == "TE":
        meta["TE"] = row[1]
      elif key == "Samples":
        meta["samples"] = int(row[1])
      elif key == "ID":
        meta["ID"] = row[1]
      elif key == "FID":
        data = np.array(row[1:], dtype=np.float64)
      elif key == "FID_real":
        data_re = np.array(row[1:], dtype=np.float64)
      elif key == "FID_imag":
        data_im = np.array(row[1:], dtype=np.float64)

  if ver == 2:
    # MRSNet convention: complex FID = real - imag*1j
    fid = data_re - data_im * 1j
  elif ver == 1:
    fid = data
  else:
    raise RuntimeError(f"Unknown CSV version {ver} in {path}")
  return fid, meta


def raw_fft_and_ppm(fid, meta):
  """Raw fftshift(fft(fid)) plus the displayed (negated internal) ppm axis."""
  fft = npfft.fftshift(npfft.fft(fid))
  n = len(fft)
  # MRSNet get_f() internal ppm; load_csv sets center_ppm = -Center_ppm_csv.
  internal_center = -meta["center_ppm_csv"]
  internal_ppm = (
      np.linspace(-1, 1, n) * meta["fs"] / 2.0 / meta["omega"] + internal_center
  )
  return fft, -internal_ppm  # displayed ppm = -internal ppm


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("sfile_dir", nargs="?", default=DEFAULT_DIR)
  ap.add_argument("-o", "--out", default=None, help="output PNG path")
  ap.add_argument(
      "--keep-water",
      action="store_true",
      help="panel 3: do NOT remove the water peak (remove_water_peak=False)",
  )
  args = ap.parse_args()
  remove_water = not args.keep_water

  sfile_dir = os.path.abspath(args.sfile_dir)
  name = os.path.basename(sfile_dir.rstrip("/"))
  suffix = "" if remove_water else "_keepwater"
  out = args.out or os.path.join(
      os.path.dirname(os.path.abspath(__file__)),
      "figures",
      f"csv_inspect_{name}{suffix}.png",
  )
  os.makedirs(os.path.dirname(out), exist_ok=True)

  fig, axs = plt.subplots(3, 1, figsize=(12, 13), sharex=True)
  meta_ref = None

  for fname, colour, label in LANES:
    path = os.path.join(sfile_dir, fname)
    if not os.path.exists(path):
      print(f"  WARNING: missing {path}, skipping {label}")
      continue

    # --- Panels 1 & 2: raw fftshift(fft(fid)) ---
    fid, meta = parse_csv(path)
    meta_ref = meta_ref or meta
    raw_fft, ppm = raw_fft_and_ppm(fid, meta)
    axs[0].plot(ppm, np.real(raw_fft), color=colour, lw=0.9, label=label)
    axs[1].plot(ppm, np.imag(raw_fft), color=colour, lw=0.9, label=label)

    # --- Panel 3: MRSNet Spectrum.load_csv() output ---
    # These CSVs omit the Pulse_sequence/ID fields that Spectrum.load_csv()
    # requires, so reproduce its internal processing path directly: same
    # complex FID, center_ppm = -Center_ppm_csv, and the load_csv defaults
    # (filter_dicom=None, phase_correct=None -> no-op, remove_water_peak=True).
    spec = Spectrum(
        id=name,
        pulse_sequence="megapress",
        acquisition=label.lower(),
        omega=meta["omega"],
        source="dicom",
        metabolites=[],
        linewidth=None,
    )
    spec.set_t(
        fid,
        meta["fs"],
        center_ppm=-meta["center_ppm_csv"],
        remove_water_peak=remove_water,
        phase_correct=True,
    )
    s_fft, s_nu = spec.get_f()  # internal ppm
    axs[2].plot(-s_nu, np.real(s_fft), color=colour, lw=0.9, label=label)

  axs[0].set_title("Raw CSV FID -> fftshift(fft(fid)); real part")
  axs[1].set_title("Raw CSV FID -> fftshift(fft(fid)); imaginary part")
  axs[2].set_title(
      "MRSNet Spectrum.load_csv() output; "
      f"filter_dicom=None, phase_correct=None, remove_water_peak={remove_water}"
  )
  for ax in axs:
    ax.set_ylabel("amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    ax.set_xlim(PPM_HI, PPM_LO)  # NMR convention: decreasing left->right
  axs[2].set_xlabel("ppm")

  fig.suptitle(
      f"{name}_unscaled\nCSV -> MRSNet-style spectrum inspection | normalise=none",
      fontsize=13,
  )

  m = meta_ref
  footer = (
      f"ID={m.get('ID', name)}; TE={m.get('TE')} ms; samples={m.get('samples')}; "
      f"fs={m.get('fs'):.0f} Hz; transmitter={m.get('transmitter'):.0f} Hz; "
      f"Center_ppm CSV={m.get('center_ppm_csv')}; "
      f"displayed ppm=-MRSNet internal ppm; amplitude_scale=1"
  )
  fig.text(0.01, 0.005, footer, fontsize=8)

  fig.tight_layout(rect=[0, 0.02, 1, 0.96])
  fig.savefig(out, dpi=130)
  print(f"Saved figure -> {out}")


if __name__ == "__main__":
  main()
