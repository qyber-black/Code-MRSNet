#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Metabolites missing from the 5-metabolite simulations, added as label-free components (clean 10K core).

The MRSNet simulations hold Cr, GABA, Gln, Glu and NAA only. In vivo MEGA-PRESS at TE 68 ms also carries
choline (GPC, PCh), myo-inositol, taurine, glutathione, NAAG, aspartate, scyllo-inositol and lactate; the
digital-twin diagnostic of the Big GABA donors found the largest unmodelled signal at 3.2 ppm (choline) and
3.9 ppm, and a 5-metabolite model has to put such signal somewhere. This run adds these metabolites to the
training rows while keeping the 5-metabolite labels, so the networks learn to ignore them.

Component spectra: the Osprey Siemens MEGA-PRESS TE 68 ms basis (basis_siemens_megapress_gaba68.mat; per-
molecule FIDs of the OFF and ON sub-spectra, 2 Hz lines). Each FID is zero-filled 4x, Fourier transformed,
placed on the 4.5-1.0 ppm grid (orientation chosen so the NAA OFF peak is at 2.01 ppm) and mapped to the
bank convention of the label-preservation diagnostic basis (the FID-A simulation basis): one complex scale
and the conjugation choice are fitted on Cr OFF (2.8-4.1 ppm) and applied to every component, so the
Osprey per-molecule scaling carries over; checks: the Cr fit residual, the NAA scale ratio, the NAA
dispersion sign (donor_convention) and the GABA ON - OFF correlation against the diagnostic basis.
Components: Cho = (GPC + PCh) / 2 (LCModel's GPC term absorbs total choline), mI, Tau, GSH, NAAG, Asp,
Scyllo (Osprey name sI), Lac; both sub-spectra, so edited GSH and NAAG and the unedited singlets enter OFF,
ON and ON - OFF consistently.

Amplitudes: ratio to the row's Cr label, drawn per row and metabolite from a lognormal with the median and
10th-90th percentile of our LCModel mm3co OFF fits of the 228 Big GABA subjects (RATIOS; read as molar
ratios like the labels); none in 25% of rows (and in rows the diagnostic model does not fit). Per row the
component takes the row's fitted frequency shift, zero-order phase, gain and bank scale (label-preservation
row fits, as in run_clean_core_mmn), so it is added at the row's native scale before the unchanged divisor.

Arms (CAEQ letters in this run's folder): Simulation_X (A) and GAN_e_X (C) = core Simulation / GAN_e bank
+ components; Simulation_XMIX (D) and GAN_e_XMIX (F) = a seeded 50/50 per-row choice between the original
core row and the _X row (same draw for both bases). FCNN and CAEQ, 3 blocks x 5 seeds, core splits, labels,
clean CAEQ targets, seeds, initial weights and phantom inputs. Analysis: core bootstrap and exact
Wilcoxon/Holm, per quantifier two families of three: {Simulation_X - Simulation, GAN_e_X - GAN_e,
GAN_e_X - Simulation_X} and {Simulation_XMIX - Simulation, GAN_e_XMIX - GAN_e, GAN_e_XMIX - Simulation_XMIX};
GABA slopes; descriptive in vivo GABA/Cr and GABA/Glu of the TE 68 ms validation donors. The label-
preservation projection of each bank is recorded, not gated (NAAG overlaps NAA and GSH the Glx/GABA regions,
so part of the added signal projects onto the 5-metabolite span: what the networks must learn to ignore).

  freeze | fcnn --block B --arm A --repeat Q | caeq --block B --arm L --repeat Q | analyse | slopes | invivo
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_mmn as mmn
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
EXTRA = ROOT / "outputs/cycle_gan_run/clean_core_extra_20261204_v1"
BASIS_FILE = next((p for p in (ROOT.parent / "inputs/basis-osprey/basis_siemens_megapress_gaba68.mat",
                               ROOT / "data/basis-dist/osprey/3T/siemens/mega/press/gaba68/basis_siemens_megapress_gaba68.mat")
                   if p.is_file()), ROOT / "data/basis-dist/osprey/3T/siemens/mega/press/gaba68/basis_siemens_megapress_gaba68.mat")
GAMMA_MHZ_PER_T = 42.577478518
ZERO_FILL = 4
# ratio to Cr: median, 10th and 90th percentile of our LCModel mm3co OFF fits (228 Big GABA subjects, TE 68 and 80 ms)
RATIOS = {"Cho": (0.197, 0.172, 0.224), "mI": (0.658, 0.542, 0.843), "Tau": (0.104, 0.023, 0.163),
          "GSH": (0.135, 0.107, 0.204), "NAAG": (0.125, 0.060, 0.185), "Asp": (0.205, 0.126, 0.295),
          "Scyllo": (0.030, 0.017, 0.053), "Lac": (0.033, 0.013, 0.052)}
OSPREY_NAMES = {"Cho": ("GPC", "PCh"), "mI": ("mI",), "Tau": ("Tau",), "GSH": ("GSH",), "NAAG": ("NAAG",),
                "Asp": ("Asp",), "Scyllo": ("sI",), "Lac": ("Lac",)}
PARAMS = {"present_share": 0.75, "mix_share": 0.5, "ratios_median_p10_p90": RATIOS, "osprey_names": OSPREY_NAMES,
          "zero_fill": ZERO_FILL, "scale_fit_ppm": [2.8, 4.1]}
ASSUMPTIONS = ("Osprey Siemens TE 68 ms per-molecule scaling carried over through one complex scale fitted on Cr OFF; "
               "LCModel mm3co /Cr ratios read as molar ratios (GPC term = total choline); lognormal ratios, independent "
               "per metabolite; 25% of rows without components; Cho = (GPC + PCh) / 2.")
ARMS = {"Simulation_X": ("S", "A"), "GAN_e_X": ("G", "C"), "Simulation_XMIX": ("S", "D"), "GAN_e_XMIX": ("G", "F")}
LETTER = {arm: v[1] for arm, v in ARMS.items()}
CORE_LETTER = {"Simulation": "S", "GAN_e": "G"}
FAMILIES = {"X": (("Simulation_X", "Simulation"), ("GAN_e_X", "GAN_e"), ("GAN_e_X", "Simulation_X")),
            "XMIX": (("Simulation_XMIX", "Simulation"), ("GAN_e_XMIX", "GAN_e"), ("GAN_e_XMIX", "Simulation_XMIX"))}
F = mmn.F
PPM = mmn.PPM
S2R_LCMODEL = mmn.S2R_LCMODEL
LCMODEL_INPUTS = mmn.LCMODEL_INPUTS

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_mmn.py", "diagnose_label_preservation.py", "run_matched_five_arm.py", "run_roi_second_quantifier.py",
      "analyse_clean_gaba_slopes.py")), ROOT / "models/cyclegan/donor_convention.py"]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def osprey_spectra() -> tuple[dict, dict]:
  """Osprey OFF/ON spectra [2, F] (complex, true orientation on the 4.5-1.0 ppm grid) per needed molecule."""
  import scipy.io as sio
  b = sio.loadmat(str(BASIS_FILE), squeeze_me=True, struct_as_record=False)["BASIS"]
  names = list(b.name)
  require(int(b.te) == 68 and str(b.seq).lower() == "megapress", f"{BASIS_FILE}: not a MEGA-PRESS TE 68 basis")
  f0 = float(b.Bo) * GAMMA_MHZ_PER_T
  n = int(b.n) * ZERO_FILL
  hz = np.fft.fftshift(np.fft.fftfreq(n, d=float(b.dwelltime)))
  want = sorted({x for v in OSPREY_NAMES.values() for x in v} | {"Cr", "NAA", "GABA"})
  raw = {}
  for m in want:
    require(m in names, f"{BASIS_FILE}: no {m}")
    fid = np.asarray(b.fids[:, names.index(m), :2], dtype=complex)  # sub-spectra 0 OFF, 1 ON
    pad = np.zeros((n, 2), complex)
    pad[:fid.shape[0]] = fid
    raw[m] = np.fft.fftshift(np.fft.fft(pad, axis=0), axes=0)
  # orientation: the NAA OFF peak must land at 2.01 ppm
  best = None
  for sgn in (1, -1):
    ppm = float(b.centerFreq) + sgn * hz / f0
    order = np.argsort(ppm)
    spec = np.interp(PPM, ppm[order], np.abs(raw["NAA"][order, 0]))
    peak = PPM[int(np.argmax(spec * ((PPM > 1.8) & (PPM < 2.3))))]
    if best is None or abs(peak - 2.01) < best[0]:
      best = (abs(peak - 2.01), sgn, ppm, order)
  err, sgn, ppm, order = best
  require(err < 0.03, f"Osprey NAA peak not at 2.01 ppm in either orientation ({err})")
  out = {}
  for m, s in raw.items():
    out[m] = np.stack([np.interp(PPM, ppm[order], s[order, k].real) + 1j * np.interp(PPM, ppm[order], s[order, k].imag)
                       for k in range(2)])
  return out, {"orientation_sign": int(sgn), "naa_peak_error_ppm": float(err), "f0_mhz": f0, "zero_fill": ZERO_FILL,
               "basis_linewidth_hz": float(b.linewidth), "basis_file_sha256": sha(BASIS_FILE)}


def component_basis(bid: str) -> tuple[np.ndarray, dict]:
  """Components [X, 2, F] in the units and bank convention of the diagnostic basis (per unit label), and checks."""
  from models.cyclegan import donor_convention as dc
  from models.cyclegan import matched_inputs as mi
  const = mmn.basis_constants(bid)
  B = const["basis"]
  mets = list(mi.METABOLITES)
  osp, info = osprey_spectra()
  reg = (PPM >= PARAMS["scale_fit_ppm"][0]) & (PPM <= PARAMS["scale_fit_ppm"][1])
  target = B[mets.index("Cr"), 0][reg]
  fits = {}
  for conj in (False, True):
    o = np.conj(osp["Cr"][0]) if conj else osp["Cr"][0]
    a = np.vdot(o[reg], target) / np.vdot(o[reg], o[reg])
    fits[conj] = (float(np.linalg.norm(target - a * o[reg]) / np.linalg.norm(target)), a)
  conj = min(fits, key=lambda k: fits[k][0])
  resid, a = fits[conj]

  def mapped(m):
    s = np.conj(osp[m]) if conj else osp[m]
    return a * s

  naa_o = mapped("NAA")
  rn = (PPM >= 1.85) & (PPM <= 2.20)
  a_naa = np.vdot(naa_o[0][rn], B[mets.index("NAA"), 0][rn]) / np.vdot(naa_o[0][rn], naa_o[0][rn])
  # both spectra are bank-convention complex; dispersion_signs reads z = lane0 + 1j lane1
  s_o, _ = dc.dispersion_signs(np.stack([naa_o[0].real, naa_o[0].imag])[None])
  s_b, _ = dc.dispersion_signs(np.stack([B[mets.index("NAA"), 0].real, B[mets.index("NAA"), 0].imag])[None])
  g_o = mapped("GABA")
  dg_o, dg_b = (g_o[1] - g_o[0])[reg], (B[mets.index("GABA"), 1] - B[mets.index("GABA"), 0])[reg]
  corr = float(np.abs(np.vdot(dg_o, dg_b)) / (np.linalg.norm(dg_o) * np.linalg.norm(dg_b)))
  checks = info | {"conjugated": bool(conj), "cr_fit_rel_residual": resid, "cr_fit_rel_residual_other": fits[not conj][0],
                   "naa_scale_ratio": float(abs(a_naa)), "naa_dispersion_sign_osprey": int(s_o[0]),
                   "naa_dispersion_sign_basis": int(s_b[0]), "gaba_diff_correlation": corr}
  # the residual is lineshape (Osprey vs FID-A 2 Hz lines, 0.33 on block01 with the superseded but donor-independent
  # basis); the conjugated alternative leaves about 1.0, so the bound separates convention, not lineshape quality
  require(resid < 0.40 and fits[not conj][0] > 0.8, f"{bid}: Osprey Cr does not match the diagnostic Cr ({fits})")
  require(checks["naa_dispersion_sign_osprey"] == checks["naa_dispersion_sign_basis"], f"{bid}: NAA dispersion sign differs")
  comps = np.stack([np.mean([mapped(x) for x in OSPREY_NAMES[c]], axis=0) for c in RATIOS])
  return comps, checks


def draws(record: dict, n: int) -> dict:
  """Per-row ratios (lognormal), presence and the 50/50 mix choice, seeded from the block's split seed."""
  rng = np.random.default_rng(core.derived_seed(record["split_seed"], "extra-metabolites"))
  z = 1.2815515655446004
  ratios = np.stack([np.exp(np.log(m) + (np.log(p90) - np.log(p10)) / (2 * z) * rng.standard_normal(n))
                     for m, p10, p90 in RATIOS.values()], axis=1)
  return {"ratios": ratios, "present": rng.random(n) < PARAMS["present_share"], "use_x": rng.random(n) < PARAMS["mix_share"]}


def extra_rows(rows: np.ndarray, comps: np.ndarray, fits: dict, d: dict) -> np.ndarray:
  """Component content [R, 2, F] in bank units for the given rows (shift, phase, gain, scale of the row)."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  cr = fits["labels"][rows][:, list(mi.METABOLITES).index("Cr")]
  amp = d["ratios"][rows] * cr[:, None]
  out = np.einsum("rx,xcf->rcf", amp, comps)
  out = np.stack([lp.shifted(o, float(s)) for o, s in zip(out, fits["shift_bins"][rows])])
  out *= (fits["scale"][rows] * fits["gain"][rows] * np.exp(1j * fits["phi"][rows]))[:, None, None]
  out[~d["present"][rows] | (fits["resid"][rows] > lp.MAX_FIT_RESIDUAL)] = 0.0
  return out


def freeze(root: Path) -> None:
  """Components, per-row draws, the four banks per block, CAEQ folders and FCNN cells; CPU only."""
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  require(root == EXTRA.resolve() and not (root / "launch.json").exists(), "extra-metabolite run already frozen")
  core_launch = read(core.CORE / "launch.json")
  mask = mi.protected_mask(F)
  fcnn_cells, report = {}, {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    const = mmn.basis_constants(bid)
    comps, checks = component_basis(bid)
    fits = mmn.row_fits(bid, const)
    core_caeq = core.CORE / bid / "caeq"
    accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    for name in ("S_input.npy", "G_input.npy", "full_target.npy", "labels_sum.npy"):
      require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
    S = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
    G = np.load(core_caeq / "banks/G_input.npy", mmap_mode="r")
    n = len(S)
    d = draws(record, n)
    caeq = EXTRA / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    out = {arm: np.lib.format.open_memmap(caeq / "banks" / f"{letter}_input.npy", mode="w+", dtype=np.float32,
                                          shape=S.shape) for arm, (_, letter) in ARMS.items()}
    share = []
    for a0 in range(0, n, 200):
      rows = np.arange(a0, min(a0 + 200, n))
      s = mmn.bank_complex(S[rows])
      g = mmn.bank_complex(G[rows])
      x = extra_rows(rows, comps, fits, d)
      share.append(np.abs(x[:, 0]).max(axis=1) / np.abs(s[:, 0, mask]).max(axis=1))
      use = d["use_x"][rows][:, None, None]
      for arm, (base_letter, _) in ARMS.items():
        base = s if base_letter == "S" else g
        row = base + x if arm.endswith("_X") else np.where(use, base + x, base)
        require(np.isfinite(row).all(), f"{bid}/{arm}: nonfinite rows")
        out[arm][rows] = mmn.to_bank(row)
    for arr in out.values():
      arr.flush()
    del out
    chk = np.random.default_rng(1).choice(n, 50, replace=False)
    xc = extra_rows(chk, comps, fits, d)
    for arm, (base_letter, letter) in ARMS.items():
      new = mmn.bank_complex(np.load(caeq / "banks" / f"{letter}_input.npy", mmap_mode="r")[chk])
      base = mmn.bank_complex((S if base_letter == "S" else G)[chk])
      want = base + xc if arm.endswith("_X") else np.where(d["use_x"][chk][:, None, None], base + xc, base)
      err = np.abs(new - want).max() / np.abs(base).max()
      require(err < 1e-5, f"{bid}/{arm}: rows not base + components ({err})")
    for name in ("full_target.npy", "labels_sum.npy"):
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    np.savez(EXTRA / bid / "draws.npz", **d, components=comps, component_names=np.array(list(RATIOS)),
             **{f"fit_{k}": v for k, v in fits.items() if k != "labels"})
    labels_check = mmn.label_check(bid, {
        "Simulation_X vs S": (caeq / "banks/A_input.npy", "S_input.npy"),
        "GAN_e_X vs G": (caeq / "banks/C_input.npy", "G_input.npy"),
        "Simulation_XMIX vs S": (caeq / "banks/D_input.npy", "S_input.npy"),
        "GAN_e_XMIX vs G": (caeq / "banks/F_input.npy", "G_input.npy"),
        "GAN_e (core) vs S": (core_caeq / "banks/G_input.npy", "S_input.npy")}, fits, const)
    sh = np.concatenate(share)
    rep = {"rows": n, "component_checks": checks, "present": int(d["present"].sum()), "mix_rows_with_x": int(d["use_x"].sum()),
           "rows_unfitted_no_components": int((fits["resid"] > lp.MAX_FIT_RESIDUAL).sum()),
           "ratio_medians": {c: float(np.median(d["ratios"][:, j])) for j, c in enumerate(RATIOS)},
           "component_max_over_off_peak_p50_p95_of_present": np.percentile(sh[d["present"]], [50, 95]).round(4).tolist(),
           "label_projection_median_JOINT_full": labels_check}
    report[bid] = rep
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_EXTRA_ACCEPTED", "artifact_sha256": artifacts,
                                                  "core_sha256": {k: accepted_core[k] for k in (
                                                      "S_input.npy", "G_input.npy", "full_target.npy", "labels_sum.npy")},
                                                  "report": rep})
    inputs = {str(caeq / "banks" / k): h for k, h in artifacts.items()}
    inputs |= {str(caeq / k): sha(caeq / k) for k in ("membership_labels.npz", "benchmark_native.npz")}
    phantom = core.CORE / bid / "phantom_full.npy"
    inputs[str(phantom)] = sha(phantom)
    write(caeq / "launch.json", {"status": "CLEAN_CORE_EXTRA_CAEQ_FROZEN", "block": record,
                                 "arms": {letter: arm for arm, (_, letter) in ARMS.items()},
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    for arm, (_, letter) in ARMS.items():
      paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": caeq / "banks" / "labels_sum.npy",
               "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
      fcnn_cells[f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                    "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (EXTRA / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    print(f"[extra-freeze] {bid}: {rep}", flush=True)
  write(EXTRA / "fcnn/launch.json", {"status": "CLEAN_CORE_EXTRA_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                     "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(), "cells": fcnn_cells})
  write(EXTRA / "launch.json", {"status": "CLEAN_CORE_EXTRA_FROZEN", "core_launch_sha256": sha(core.CORE / "launch.json"),
                                "design": __doc__, "parameters": PARAMS, "assumptions": ASSUMPTIONS,
                                "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in FAMILIES.items()},
                                "report": report, "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit; initial weights must match the core block's file."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = EXTRA / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = EXTRA / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(EXTRA / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on this run's folder)."""
  own = EXTRA / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  phantom = EXTRA / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  core.caeq_cell(EXTRA, bid, letter, repeat)


def arm_glob(q: str, arm: str) -> str:
  """Official-file glob (formatted with block and repeat) of an arm of this run or of the core."""
  if arm in CORE_LETTER:
    if q == "FCNN":
      return str(core.CORE / "fcnn/{block}" / arm / "Q{repeat}/attempt*" / core.OFFICIAL)
    return str(core.CORE / "{block}/caeq/CAEQ/Q{repeat}" / CORE_LETTER[arm] / core.OFFICIAL)
  if q == "FCNN":
    return str(EXTRA / "fcnn/{block}" / arm / "Q{repeat}/attempt*" / core.OFFICIAL)
  return str(EXTRA / "{block}/caeq/CAEQ/Q{repeat}" / LETTER[arm] / core.OFFICIAL)


def fit_folders(q: str, arm: str) -> list:
  """3 x 5 official-output folders of an arm (FCNN: the attempt its evaluation_completion.json names)."""
  out = []
  for b in core.BLOCKS:
    row = []
    for r in core.REPEATS:
      if q == "FCNN":
        cell = (core.CORE if arm in CORE_LETTER else EXTRA) / "fcnn" / b / arm / f"Q{r}"
        folder = cell / read(cell / "evaluation_completion.json")["attempt"]
      else:
        folder = (core.CORE / b / "caeq/CAEQ" / f"Q{r}" / CORE_LETTER[arm] if arm in CORE_LETTER
                  else EXTRA / b / "caeq/CAEQ" / f"Q{r}" / LETTER[arm])
      require((folder / core.OFFICIAL).is_file(), f"{folder}: no official file")
      row.append(folder)
    out.append(row)
  return out


def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of the component arms against the core arms."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  error_files, by = {}, {}
  for q in ("FCNN", "CAEQ"):
    for arm in (*CORE_LETTER, *ARMS):
      folders = fit_folders(q, arm)
      error_files.update({str(f / core.OFFICIAL): sha(f / core.OFFICIAL) for row in folders for f in row})
      by[f"{q}_{arm}"] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])
  for b in core.BLOCKS:
    for r in core.REPEATS:
      for kind, here, there in (("FCNN", EXTRA / "fcnn" / b, core.CORE / "fcnn" / b),
                                ("CAEQ", EXTRA / b / "caeq", core.CORE / b / "caeq")):
        mine, theirs = here / f"Q{r}_initial_weights.json", there / f"Q{r}_initial_weights.json"
        require(read(mine)["sha256"] == read(theirs)["sha256"], f"{kind} {b} Q{r}: initial weights differ from core")
  families = {f"{q}_{name}": [(f"{q}_{a}", f"{q}_{c}") for a, c in pairs] for q in ("FCNN", "CAEQ")
              for name, pairs in FAMILIES.items()}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = EXTRA / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_EXTRA_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": error_files})
  tests = {}
  for family, pairs in families.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{c}" for a, c in pairs]
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      holm, running = np.empty(len(p)), 0.0
      for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        holm[i] = running
      for n, raw_p, adj in zip(names, p, holm, strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"method": "exact two-sided Wilcoxon on the ten experiment means; Holm within "
                                               "family and endpoint", "tests": tests})
  write(out / "analysis_complete.json", {"status": "CLEAN_CORE_EXTRA_ANALYSIS_COMPLETE"})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def slopes() -> None:
  """GABA slopes of the new arms with the families of the analysis (analyse_clean_gaba_slopes)."""
  args = [sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(EXTRA / "gaba_slopes"), "--s2r", str(S2R_LCMODEL)]
  for q in ("FCNN", "CAEQ"):
    for arm in ARMS:
      args += ["--arm", f"{q}_{arm}:{q}_extra_{'XMIX' if arm.endswith('XMIX') else 'X'}:{arm_glob(q, arm)}"]
    for name, pairs in FAMILIES.items():
      for a, c in pairs:
        args += ["--contrast", f"{q}_extra_{name}:{q}_{a}:{q}_{c}"]
  subprocess.run(args, check=True)


def invivo() -> None:
  """Descriptive GABA/Cr and GABA/Glu of each block's TE 68 ms validation donors with the new and the core models."""
  from models.cyclegan import matched_inputs as mi
  mask = mi.protected_mask(F)
  subjects = {}
  with (LCMODEL_INPUTS / "biggaba_subject_results.csv").open(newline="") as f:
    for r in csv.DictReader(f):
      subjects[(r["site"], r["subject"])] = r
  rows = []
  for bi, bid in enumerate(core.BLOCKS):
    gan = core.CORE / bid / "gan"
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    with np.load(gan / "paired_donors.npz") as z:
      raw_off, raw_on, dvi = z["raw_off"], z["raw_on"], np.asarray(z["validation_indices"])
    with (gan / "paired_donor_manifest.csv").open(newline="") as f:
      manifest = list(csv.DictReader(f))
    take = [i for i in dvi if Path(manifest[i]["OFF_path"]).parent.name.endswith("_GABA_68")]
    require(all(manifest[i]["role"] == "DONOR_VALIDATION" for i in take), f"{bid}: non-validation donor")
    pairs = np.stack([raw_off[take], raw_on[take]], axis=1).astype(np.float32)
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      ratio = d["pair0_ratio"]
    factor = np.random.default_rng(core.derived_seed(record["challenge_seed"], "invivo")).choice(ratio, size=len(take))
    divisor = np.hypot(pairs[:, 0, 0, mask], pairs[:, 0, 1, mask]).max(axis=1).astype(np.float64) * factor
    full = mi._mrsnet_order((pairs.astype(np.float64) / divisor[:, None, None, None]).astype(np.float32))
    preds = {}
    for q in ("FCNN", "CAEQ"):
      for arm in (*CORE_LETTER, *ARMS):
        seeds = []
        for folder in fit_folders(q, arm)[bi]:
          if q == "FCNN":
            from mrsnet.fcnn import FoundationalCNN
            seeds.append(FoundationalCNN.load(str(folder)).predict(full))
          else:
            from mrsnet.ae_quantifier import AutoencoderQuantifier
            seeds.append(AutoencoderQuantifier.load(str(folder)).predict(full, verbose=0))
        preds[f"{q}_{arm}"] = np.mean(seeds, axis=0)
    for k, i in enumerate(take):
      name = Path(manifest[i]["OFF_path"]).parent.name
      site, subject = name.split("_")[0] + "_MP", name.split("_")[2]
      lc = subjects.get((site, subject), {})
      row = {"block": bid, "acquisition": name, "vendor": name[0], "LCModel_gaba_cr": lc.get("gaba_cr", ""),
             "LCModel_glu_cr": lc.get("glu_cr", ""), "LCModel_QC": lc.get("qc_pass", "")}
      for model, p in preds.items():
        cr, gaba, _gln, glu, _naa = p[k]
        row[f"{model}_GABA_over_Cr"] = float(gaba / cr) if cr > 0 else float("nan")
        row[f"{model}_GABA_over_Glu"] = float(gaba / glu) if glu > 0 else float("nan")
      rows.append(row)
  out = EXTRA / "invivo"
  out.mkdir(parents=True, exist_ok=True)
  with (out / "invivo_predictions.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  summary = {}
  for model in [k[: -len("_GABA_over_Cr")] for k in rows[0] if k.endswith("_GABA_over_Cr")]:
    for v in "GPS":
      sel = [r for r in rows if r["vendor"] == v]
      ok = [r for r in sel if r["LCModel_QC"] == "1" and r["LCModel_gaba_cr"] not in ("", "nan")]
      net = np.array([r[f"{model}_GABA_over_Cr"] for r in sel], dtype=float)
      glu = np.array([r[f"{model}_GABA_over_Glu"] for r in sel], dtype=float)
      pn = np.array([r[f"{model}_GABA_over_Cr"] for r in ok], dtype=float)
      pl = np.array([float(r["LCModel_gaba_cr"]) for r in ok])
      summary[f"{model}/{v}"] = {"acquisitions": len(sel), "network_GABA_over_Cr_median": float(np.nanmedian(net)),
                                 "network_GABA_over_Glu_median": float(np.nanmedian(glu)),
                                 "network_GABA_over_Cr_CV": float(np.nanstd(net) / np.nanmean(net)),
                                 "LCModel_QC_pairs": len(ok), "LCModel_GABA_over_Cr_median": float(np.median(pl)) if len(pl) else None,
                                 "pearson_with_LCModel_GABA_Cr": float(np.corrcoef(pn, pl)[0, 1]) if len(ok) > 2 else None}
  write(out / "summary.json", {"status": "CLEAN_CORE_EXTRA_INVIVO_DESCRIPTIVE", "no_ground_truth": True,
                               "biochemical_GABA_over_Glu_reference": "0.07-0.14 (Perry et al. 1971; Lefauconnier et al. 1976)",
                               "donors": "TE 68 ms DONOR_VALIDATION of each block only", "per_model_vendor": summary,
                               "source_sha256": code_hashes()})


def steps():
  """Scheduler steps: fits, then analysis, slopes and in vivo."""
  base = "outputs/cycle_gan_run/clean_core_extra_20261204_v1"
  me = A + "run_clean_core_extra"
  s = [whole("extra-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_extra freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for arm, (_, letter) in ARMS.items():
        s.append(whole(f"extra-fcnn:{b}/{arm}/Q{q}", ("extra-freeze",), py(me, "fcnn", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{base}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
        s.append(whole(f"extra-caeq:{b}/{letter}/Q{q}", ("extra-freeze",), py(me, "caeq", "--block", b, "--arm", letter, "--repeat", q),
                       ((f"{base}/{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json", None),)))
  cells = tuple(st.name for st in s if st.name != "extra-freeze")
  s.append(whole("extra-analyse", cells, py(me, "analyse"), ((f"{base}/analysis/analysis_complete.json", None),), gpu=False))
  s.append(whole("extra-slopes", cells, py(me, "slopes"), ((f"{base}/gaba_slopes/receipt.json", None),), gpu=False))
  s.append(whole("extra-invivo", cells, py(me, "invivo"), ((f"{base}/invivo/summary.json", None),)))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "caeq", "analyse", "slopes", "invivo", "components"))
  parser.add_argument("--block", choices=core.BLOCKS, default="block01")
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(EXTRA.resolve())
  elif args.stage == "components":  # dry check of the Osprey conversion on one block (needs the core diagnostic)
    print(component_basis(args.block)[1])
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  elif args.stage == "analyse":
    analyse()
  elif args.stage == "slopes":
    slopes()
  else:
    invivo()
