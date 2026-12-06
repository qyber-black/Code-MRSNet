#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Known-parameter recovery on native A1 FIDs and the actual ROI observation.

This synthetic audit deliberately reads no BigGABA spectra. A1 component
templates are reproduced from its frozen exporter recipe, rather than by
IFFT of a cropped export. Concentrations are unknown during fitting. The
known component widths make this an optimistic necessary gate for real-data
fitting, not a validation of acquisition-parameter identifiability in vivo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, nnls

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan.peakshape_sim import (  # noqa: E402
    FWHM_TO_SIGMA,
    _rescale_adc,
    load_fida_basis_time_domain,
    peakshape_decay,
    physical_acquisition_envelope,
    sample_peakshape_parameters,
)
from models.cyclegan.peakshape_source_io import load_peakshape_source, sha256  # noqa: E402
from models.cyclegan.GAN_check.analysis.export_peakshape_sim_source import (  # noqa: E402
    COMPONENT_SCALES,
    METABOLITES,
)
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    load_truth,
    sample_empirical_params,
)

NAMES = ["extra_lorentz_hz", "extra_gaussian_hz", "phase_rad", "shift_hz",
         "eddy_amplitude_rad", "eddy_tau_s"]
LOWER = np.array([0.0, 0.0, -np.pi / 2, -10.0, -1.0, np.log(0.003)])
UPPER = np.array([8.0, 8.0, np.pi / 2, 10.0, 1.0, np.log(0.5)])
STARTS = [np.array([1.0, 1.0, 0.0, 0.0, a, np.log(tau)])
          for a, tau in [(0.15, 0.02), (-0.15, 0.06), (0.15, 0.15)]]
NOISE_TOLERANCE = np.array([0.5, 0.5, np.deg2rad(1.0), 0.2, 0.05, 0.25])
CLEAN_TOLERANCE = np.array([0.01, 0.01, 1e-4, 0.001, 1e-4, 0.001])


def phase_function_modes(t):
  """Two fixed synthetic-prior modes; no spectral/water-dependent learning."""
  early = t < 0.2
  design = np.column_stack([np.ones(len(t)), t])
  tau_grid = np.geomspace(0.01, 0.12, 64)
  bank = -np.expm1(-t[None, :] / tau_grid[:, None])
  affine = np.linalg.lstsq(design[early], bank[:, early].T, rcond=None)[0]
  residual = bank - (design @ affine).T
  u, singular, _ = np.linalg.svd(residual[:, early], full_matrices=False)
  modes = (u[:, :2].T @ residual) / singular[:2, None] * np.sqrt(early.sum())
  for mode in modes:
    if mode[np.argmax(np.abs(mode[early]))] < 0:
      mode *= -1
  return modes, {"tau_grid_s": tau_grid.tolist(), "rank_fixed_before_outcomes": 2,
                 "singular_values": singular.tolist(),
                 "top2_dictionary_energy_fraction": float(np.sum(singular[:2] ** 2) / np.sum(singular ** 2))}


def quotient_phase(phase, t):
  early_t = t[t < 0.2]
  phase = np.asarray(phase)[..., :len(early_t)]
  design = np.column_stack([np.ones(len(early_t)), early_t])
  return phase - design @ np.linalg.lstsq(design, phase, rcond=None)[0]


def phase_observable_envelope(t, p, modes):
  damping = physical_acquisition_envelope(t, lorentz_hz=p[0], gaussian_hz=p[1])
  return damping * np.exp(1j * (p[2] + 2 * np.pi * p[3] * t + p[4:] @ modes))


def decode(p: np.ndarray) -> np.ndarray:
  out = np.array(p, copy=True)
  out[-1] = np.exp(out[-1])
  return out


def envelope(t: np.ndarray, p: np.ndarray) -> np.ndarray:
  q = decode(p)
  return physical_acquisition_envelope(
      t, lorentz_hz=q[0], gaussian_hz=q[1], phase_rad=q[2],
      shift_hz=q[3], eddy_amplitude_rad=q[4], eddy_tau_s=q[5],
  )


def stacked_real(z: np.ndarray) -> np.ndarray:
  return np.concatenate([z.real.reshape(-1), z.imag.reshape(-1)])


def observation(fid: np.ndarray, basis, kind: str, keep: np.ndarray) -> np.ndarray:
  """Observe a native (acquisition, component, time) array."""
  if kind == "native_200ms":
    return fid[..., :int(round(0.2 * basis.sample_rate))]
  rows = [
      [_rescale_adc(column, basis, 2048, -4.5, -1.0)[keep] for column in lane]
      for lane in fid
  ]
  return np.asarray(rows)


def fit_one(templates, t, target, basis, kind, keep, max_nfev, *, modes=None):
  y = stacked_real(target)
  norm = np.linalg.norm(y)
  if not np.isfinite(norm) or norm <= 0:
    raise ValueError("invalid synthetic target")

  apply_envelope = (lambda p: envelope(t, p)) if modes is None else (
      lambda p: phase_observable_envelope(t, p, modes))
  lower = LOWER if modes is None else np.array([0, 0, -np.pi / 2, -10, -.35, -.35])
  upper = UPPER if modes is None else np.array([8, 8, np.pi / 2, 10, .35, .35])
  starts = STARTS if modes is None else [np.array([1, 1, 0, 0, a, 0.0]) for a in (-.08, 0, .08)]
  scale = np.array([2.0, 2.0, 0.35, 3.0, 0.3, 1.0]) if modes is None else np.array([2, 2, .35, 3, .1, .1])
  decode_fit = decode if modes is None else lambda p: np.array(p, copy=True)

  def solve_at(p):
    columns = observation(templates * apply_envelope(p)[None, None], basis, kind, keep)
    matrix = np.column_stack([stacked_real(columns[:, j]) for j in range(len(METABOLITES))])
    column_norms = np.linalg.norm(matrix, axis=0)
    scaled = matrix / column_norms
    coeff, _ = nnls(scaled, y / norm)
    physical_coeff = coeff * norm / column_norms
    return (matrix @ physical_coeff - y) / norm, physical_coeff, matrix

  fits = []
  for initial in starts:
    fit = least_squares(
        lambda p: solve_at(p)[0], initial, bounds=(lower, upper),
        x_scale=scale,
        max_nfev=max_nfev, ftol=1e-10, xtol=1e-10, gtol=1e-10,
    )
    residual, coeff, matrix = solve_at(fit.x)
    fits.append((float(np.dot(residual, residual)), fit, coeff, matrix))
  fits.sort(key=lambda row: row[0])
  cost, fit, coeff, matrix = fits[0]
  # Include concentration columns when checking local rank. The derivative
  # uses the forward model at fixed coefficients, not the profiled residual.
  def predict(p):
    cols = observation(templates * apply_envelope(p)[None, None], basis, kind, keep)
    return stacked_real(np.einsum("amt,m->at", cols, coeff))

  derivatives = []
  for j in range(len(NAMES)):
    step = 1e-4 * max(abs(fit.x[j]), 1.0)
    delta = np.zeros(6)
    delta[j] = step
    # Avoid stepping into negative damping near the lower boundary.
    if fit.x[j] - step < lower[j]:
      derivatives.append((predict(fit.x + delta) - predict(fit.x)) / step)
    else:
      derivatives.append((predict(fit.x + delta) - predict(fit.x - delta)) / (2 * step))
  full_jacobian = np.column_stack([matrix, np.column_stack(derivatives)])
  column_norms = np.linalg.norm(full_jacobian, axis=0)
  unit_jacobian = full_jacobian / np.maximum(column_norms, 1e-20)
  singular = np.linalg.svd(unit_jacobian, compute_uv=False)
  result = {
      "parameters": decode_fit(fit.x).tolist(),
      "fractions": (coeff / (coeff.sum() + 1e-20)).tolist(),
      "relative_residual_norm": float(np.sqrt(cost)),
      "optimizer_success": bool(fit.success),
      "nfev": int(fit.nfev),
      "multistart_parameters": [decode_fit(row[1].x).tolist() for row in fits],
      "multistart_relative_residual_norms": [float(np.sqrt(row[0])) for row in fits],
      "normalised_joint_jacobian_singular_values": singular.tolist(),
      "normalised_joint_jacobian_condition": float(singular[0] / max(singular[-1], 1e-20)),
      "near_bound_parameters": [(NAMES if modes is None else NAMES[:4] + ["shape_mode1_rad", "shape_mode2_rad"])[j] for j in range(6) if
          min(fit.x[j] - lower[j], upper[j] - fit.x[j]) < 1e-4],
  }
  if modes is not None:
    result["nonlinear_phase_curve_rad"] = quotient_phase(fit.x[4:] @ modes, t).tolist()
    curves = np.array([quotient_phase(row[1].x[4:] @ modes, t) for row in fits])
    result["multistart_curve_rms_spread_rad"] = float(np.max([
        np.sqrt(np.mean((a - b) ** 2)) for a in curves for b in curves]))
    predicted_fid = np.einsum("amt,m->at", templates, coeff) * apply_envelope(fit.x)[None]
    pred_export = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in predicted_fid])
    pred_export /= np.abs(pred_export[0]).max()
    result["predicted_clean_roi"] = pred_export[:, keep]
  return result


def summarise_phase(rows, clean_in_family):
  metrics = {key: float(np.quantile([r[key] for r in rows], .9)) for key in (
      "phase_curve_rms_error_rad", "phase_curve_max_error_rad", "fraction_rmse",
      "clean_roi_prediction_relative_l2", "extra_L_error_hz", "extra_G_error_hz")}
  spread = float(np.quantile([r["fit"]["multistart_curve_rms_spread_rad"] for r in rows], .9))
  tolerances = [1e-4, 1e-3, .0005, 1e-4, .01, .01] if clean_in_family else [.01, .05, .01, .02, .5, .5]
  gate = {key: metrics[key] <= limit for key, limit in zip(metrics, tolerances)}
  gate["multistart_curve_spread"] = spread <= (1e-4 if clean_in_family else .01)
  success = float(np.mean([r["fit"]["optimizer_success"] for r in rows]))
  gate["optimizer_success_ge_95pct"] = success >= .95
  return {"n": len(rows), "p90": metrics, "tolerances": dict(zip(metrics, tolerances)),
          "multistart_curve_rms_spread_p90": spread, "optimizer_success_fraction": success,
          "gate": gate, "passes": bool(all(gate.values()))}


def summarise(rows, clean):
  error = np.abs(np.asarray([r["fit"]["parameters"] for r in rows])
                 - np.asarray([r["truth_parameters"] for r in rows]))
  # Tau is scored relatively; its raw value is meaningless when A is zero.
  error[:, -1] /= np.asarray([r["truth_parameters"][-1] for r in rows])
  frac_error = np.asarray([np.sqrt(np.mean(np.square(
      np.asarray(r["fit"]["fractions"]) - r["truth_fractions"]))) for r in rows])
  threshold = CLEAN_TOLERANCE if clean else NOISE_TOLERANCE
  q = np.quantile(error, 0.9, axis=0)
  good = {name: bool(q[j] <= threshold[j]) for j, name in enumerate(NAMES)}
  good["fraction_rmse_p90"] = bool(np.quantile(frac_error, 0.9) <= (0.0005 if clean else 0.01))
  good["optimizer_success_ge_95pct"] = bool(np.mean([r["fit"]["optimizer_success"] for r in rows]) >= 0.95)
  spread = []
  for r in rows:
    estimates = np.asarray(r["fit"]["multistart_parameters"])
    e = np.ptp(estimates, axis=0)
    e[-1] /= r["truth_parameters"][-1]
    spread.append(e)
  spread_p90 = np.quantile(spread, 0.9, axis=0)
  good["multistart_spread_p90_within_tolerance"] = bool(np.all(spread_p90 <= threshold))
  return {
      "n": len(rows), "p90_absolute_error_tau_relative": dict(zip(NAMES, q.tolist())),
      "tolerance": dict(zip(NAMES, threshold.tolist())),
      "fraction_rmse_median": float(np.median(frac_error)),
      "fraction_rmse_p90": float(np.quantile(frac_error, 0.9)),
      "multistart_spread_p90_tau_relative": dict(zip(NAMES, spread_p90.tolist())),
      "median_relative_residual_norm": float(np.median([r["fit"]["relative_residual_norm"] for r in rows])),
      "jacobian_condition_median": float(np.median([r["fit"]["normalised_joint_jacobian_condition"] for r in rows])),
      "gate": good, "passes": bool(all(good.values())),
  }


def transfer_group_summary(source_q, recipient_truth, source_widths, candidate_q, candidate_widths, selection):
  """Unchanged frozen protection endpoints shared by safety and attribution."""
  from models.cyclegan.GAN_check.analysis.probe_roi_quantifier_surrogate import agreement_summary

  truth = recipient_truth[selection] / recipient_truth[selection].sum(axis=1, keepdims=True)
  source_stats = agreement_summary(source_q[selection], truth)
  candidate_stats = agreement_summary(candidate_q[selection], truth)
  out = {"n": len(source_q[selection]),
         "q_change_rmse": float(np.sqrt(np.mean((candidate_q[selection] - source_q[selection]) ** 2))),
         "mean4_r_drop": source_stats["mean4_r"] - candidate_stats["mean4_r"],
         "gaba_r_drop": source_stats["gaba_r"] - candidate_stats["gaba_r"],
         "source_agreement": source_stats, "candidate_agreement": candidate_stats, "widths": {}}
  for met in ("Cr", "NAA"):
    a, b = source_widths[met][selection], candidate_widths[met][selection]
    valid_a, valid_b = a[np.isfinite(a)], b[np.isfinite(b)]
    am = float(np.median(valid_a)) if len(valid_a) else None
    bm = float(np.median(valid_b)) if len(valid_b) else None
    relative = abs(bm - am) / am if am is not None and bm is not None and am > 0 else None
    out["widths"][met] = {"source_valid": len(valid_a), "candidate_valid": len(valid_b),
        "source_median_ppm": am, "candidate_median_ppm": bm, "relative_median_change": relative}
  gate = {"q_change_le_0p005": out["q_change_rmse"] <= .005,
          "mean4_r_drop_le_0p02": out["mean4_r_drop"] <= .02,
          "gaba_r_drop_le_0p03": out["gaba_r_drop"] <= .03}
  for met in ("Cr", "NAA"):
    w = out["widths"][met]
    gate[met + "_valid_widths"] = w["source_valid"] == w["candidate_valid"] == out["n"]
    gate[met + "_median_width_change_le_10pct"] = w["relative_median_change"] is not None and w["relative_median_change"] <= .10
  out["gate"] = gate
  return out


def phase_gauge_attribution(args, source, source_receipt, recipe, truth_all,
                            parameters, basis, t, output_path, start_time):
  """Counterfactual gauge decomposition of all saved fields, without refitting."""
  from models.cyclegan.GAN_check.analysis.probe_roi_paired_acquisition_subspace import build_frozen_quantifier, quantify
  from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import measure_fwhm_ppm

  prior_path = ROOT / "outputs/roi_design/roi_native_export_safety_seed20261005.json"
  if sha256(prior_path) != "b471f91a60c81a7777b59ec3edd76090e954a85f014fdeb5024bf6dde3a7ca62":
    raise ValueError("changed prior safety receipt")
  prior = json.loads(prior_path.read_text())
  if not output_path.resolve().is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("gauge artifacts must remain under outputs")
  plan_path = ROOT / "experiments/2026-10-roi-physical-identifiability/phase_gauge_attribution_plan.md"
  if sha256(plan_path) != "f3a87607e367e84a10ef07bc0f1a39b6336410cc8e297aed130646be53f21945":
    raise ValueError("changed frozen attribution plan")
  code_paths = {"renderer": ROOT / "models/cyclegan/peakshape_sim.py", "spectrum": ROOT / "mrsnet/spectrum.py",
      "quantifier": ROOT / "models/cyclegan/GAN_check/analysis/probe_roi_quantifier_surrogate.py",
      "quantifier_driver": ROOT / "models/cyclegan/GAN_check/analysis/probe_roi_paired_acquisition_subspace.py",
      "widths": ROOT / "models/cyclegan/GAN_check/analysis/probe_roi_linewidth_fwhm.py",
      "Q_basis_loader": ROOT / "realism/lcm_probe.py"}
  for key, path in code_paths.items():
    if sha256(path) != prior["implementation_hashes"][key]:
      raise ValueError(f"changed prior implementation: {key}")
  input_paths = {"source_summary": Path(source_receipt["path"]).with_suffix(".summary.json"),
      "info_joblib": ROOT / recipe["sim_dir"] / "info.joblib", "donor_summary": ROOT / recipe["donor_params"]}
  for key, path in input_paths.items():
    if sha256(path) != prior["input_hashes"][key]:
      raise ValueError(f"changed prior input: {key}")
  if source_receipt["sha256"] != prior["source"]["sha256"]:
    raise ValueError("changed source payload")
  for artifact in [prior["source_artifact"], *[a["artifact"] for a in prior["arms"]]]:
    if sha256(Path(artifact["path"])) != artifact["sha256"]:
      raise ValueError("changed prior arrays")
  bank = np.load(prior["source_artifact"]["path"])
  recipients = bank["recipient_identities"]
  mapping = bank["recipient_donor_rank"]
  labels = bank["labels"]
  if not np.array_equal(labels, truth_all[recipients]):
    raise ValueError("changed recipient labels")
  assert np.array_equal(recipients, prior["recipient_identities"])
  assert np.array_equal(mapping, prior["recipient_donor_rank"])
  assert basis.sample_rate == 2000 and len(t) == 4096
  n_nonnull = prior["args"]["n_recipients"]
  n_donors = len(prior["donor_identities"])
  source_pairs, source_q = bank["pairs"], bank["q"]
  source_widths = {met: bank[met + "_fwhm_ppm"] for met in ("Cr", "NAA")}

  def export_pair(fid):
    export = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in fid])
    export /= np.abs(export[0]).max()
    return np.stack([export.real, export.imag], axis=1).astype(np.float32)

  fids = []
  for identity in recipients:
    decays = np.array([peakshape_decay(t, parameters["target_fwhm_hz"][identity, j],
        parameters["gaussian_share"][identity, j], base_lorentz_fwhm_hz=basis.base_lorentz_fwhm_hz) for j in range(5)])
    templates = np.stack([basis.acquisitions[lane] * decays for lane in ("edit_off", "edit_on")])
    fids.append(np.einsum("amt,m->at", templates, truth_all[identity]))
  replay = np.array([export_pair(fid) for fid in fids])
  if not np.array_equal(replay, source_pairs):
    raise ValueError("source replay is not exact float32")
  q_model, q_device = build_frozen_quantifier(ROOT / recipe["donor_params"], 2048, "cpu")
  if not np.allclose(quantify(q_model, source_pairs[:, 0], q_device, 32), source_q, atol=1e-6, rtol=1e-5):
    raise ValueError("changed source Q")
  array_dir = output_path.parent / (output_path.stem + "_arrays")
  array_dir.mkdir(exist_ok=False)
  if args.profiled_q_audit:
    profiled_q_audit(args, prior, bank, recipe, parameters, basis, t,
                     code_paths, output_path, array_dir, start_time)
    return
  if args.q_nuisance_calibration:
    q_nuisance_calibration(args, prior, bank, fids, t, export_pair, q_model, q_device,
                          code_paths, output_path, array_dir, start_time)
    return
  tail = t[-100:] - np.mean(t[-100:])
  arms, decompositions = [], []
  replay_q_error = []
  for original in prior["arms"]:
    old = np.load(original["artifact"]["path"])
    if original["label"] == "zero":
      variants = {"zero": np.zeros((n_donors, len(t)))}
    else:
      field = old["donor_phase_field"]
      slope = field[:, -100:] @ tail / np.dot(tail, tail)
      constant = np.broadcast_to(field[:, :1], field.shape)
      frequency = slope[:, None] * t
      affine = constant + frequency
      curvature = field - affine
      curve_error = max(float(np.max(np.abs(quotient_phase(k - f, t)))) for k, f in zip(curvature, field))
      algebra_error = float(np.max(np.abs(field - curvature - affine)))
      if curve_error > 1e-10 or algebra_error > 1e-10:
        raise ValueError("gauge does not preserve early quotient or full-field decomposition")
      decompositions.append({"original_arm": original["label"], "constant_rad": field[:, 0].tolist(),
          "tail_frequency_hz": (slope / (2 * np.pi)).tolist(), "quotient_max_error_rad": curve_error,
          "decomposition_max_error_rad": algebra_error, "prior_donor_fit_unchanged": original["donor_fit"]})
      variants = {"full": field, "curvature": curvature, "affine": affine, "constant": constant, "frequency": frequency}
    for variant, new_field in variants.items():
      label = original["label"] + "__" + variant
      pairs = np.array([export_pair(fid * np.exp(1j * new_field[mapping[i]])[None]) for i, fid in enumerate(fids)])
      q = quantify(q_model, pairs[:, 0], q_device, 32)
      if variant in ("zero", "full"):
        if not np.array_equal(pairs, old["pairs"]) or not np.allclose(q, old["q"], atol=1e-6, rtol=1e-5):
          raise ValueError(f"full control fails prior replay: {label}")
        replay_q_error.append(float(np.max(abs(q - old["q"]))))
      mag = np.sqrt(np.sum(pairs[:, 0].astype(np.float64) ** 2, axis=1))
      w = {met: np.array([measure_fwhm_ppm(z, np.linspace(-4.5, -1.0, 2048), peak, .12) for z in mag])
          for met, peak in (("Cr", 3.03), ("NAA", 2.01))}
      groups = {name: transfer_group_summary(source_q, labels, source_widths, q, w, selection)
          for name, selection in (("nonnull", slice(0, n_nonnull)), ("null", slice(n_nonnull, None)))}
      groups["null"]["gate"].pop("mean4_r_drop_le_0p02")
      groups["null"]["gate"].pop("gaba_r_drop_le_0p03")
      q_gates = {name: bool(all(value for key, value in group["gate"].items()
          if key in ("q_change_le_0p005", "mean4_r_drop_le_0p02", "gaba_r_drop_le_0p03"))) for name, group in groups.items()}
      off_error = float(np.max(abs(mag.max(axis=1) - 1)))
      finite = bool(np.isfinite(pairs).all())
      if not finite or off_error > 2e-6:
        raise ValueError("invalid candidate export")
      artifact = array_dir / (label + ".npz")
      np.savez_compressed(artifact, pairs=pairs, q=q, donor_phase_field=new_field,
          **{met + "_fwhm_ppm": values for met, values in w.items()})
      arms.append({"label": label, "original_arm": original["label"], "variant": variant, **groups,
          "Q_gates": q_gates, "finite_export": finite, "OFF_max_abs_error": off_error,
          "unchanged_Q_FWHM_composite": bool(all(all(g["gate"].values()) for g in groups.values())),
          "artifact": {"path": str(artifact), "sha256": sha256(artifact)}})
      print(f"[phase-gauge] {label} Q={groups['nonnull']['q_change_rmse']:.7g} nullQ={groups['null']['q_change_rmse']:.7g}", flush=True)
  assert len(arms) == 71
  result = {"run_id": output_path.stem, "status": "completed_same_bank_phase_gauge_attribution_diagnostic",
      "decision": "DIAGNOSTIC_ONLY_NO_SOURCE_ACCEPTANCE", "args": vars(args),
      "prior": {"path": str(prior_path), "sha256": sha256(prior_path), "decision_unchanged": prior["decision"]},
      "source_artifact_unchanged": prior["source_artifact"], "donor_identities": prior["donor_identities"],
      "recipient_identities": recipients.tolist(), "recipient_donor_rank": mapping.tolist(),
      "tail_window_samples": 100, "donor_refits": 0, "new_random_draws": 0,
      "source_float32_replay_exact": True, "full_float32_replay_exact": True,
      "full_Q_replay_max_abs_error": max(replay_q_error), "decompositions": decompositions, "arms": arms,
      "implementation_hashes": {**{key: sha256(path) for key, path in code_paths.items()},
          "probe": sha256(Path(__file__)), "plan": sha256(plan_path)}, "input_hashes": prior["input_hashes"],
      "elapsed_seconds": time.monotonic() - start_time,
      "boundaries": ["same-bank paired synthetic counterfactuals; no real ROI realism or novelty claim",
          "unchanged prior Q/width gates; NAA endpoint and donor null/template findings remain open",
          "nonlinear Q contrasts are not additive causal percentages",
          "no donor refit, dose/rank sweep, real/water/phantom data or neural training"]}
  output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(f"[phase-gauge] wrote={output_path} sha256={sha256(output_path)}", flush=True)


def q_nuisance_calibration(args, prior, bank, fids, t, export_pair, q_model, q_device,
                          code_paths, output_path, array_dir, start_time):
  """Known global nuisance controls on the frozen bank; original Q unchanged."""
  from models.cyclegan.GAN_check.analysis.probe_roi_paired_acquisition_subspace import quantify
  from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import measure_fwhm_ppm

  source_pairs, source_q, labels = bank["pairs"], bank["q"], bank["labels"]
  source_widths = {met: bank[met + "_fwhm_ppm"] for met in ("Cr", "NAA")}
  n_nonnull = prior["args"]["n_recipients"]
  angles, frequencies = [-20, -10, -5, 0, 5, 10, 20], [-.5, -.25, 0., .25, .5]
  source_mag = np.sqrt(np.sum(source_pairs.astype(np.float64) ** 2, axis=2))
  arms = []
  for angle in angles:
    for frequency in frequencies:
      phase = np.deg2rad(angle) + 2 * np.pi * frequency * t
      g = np.exp(1j * phase)
      transformed = [fid * g for fid in fids]
      for variant, signals in (("direct", transformed), ("native_inverse", [fid * g.conj() for fid in transformed])):
        label = f"phase{angle:+d}_freq{frequency:+g}__{variant}"
        pairs = np.array([export_pair(fid) for fid in signals])
        q = quantify(q_model, pairs[:, 0], q_device, 32)
        mag = np.sqrt(np.sum(pairs.astype(np.float64) ** 2, axis=2))
        w = {met: np.array([measure_fwhm_ppm(z, np.linspace(-4.5, -1.0, 2048), peak, .12) for z in mag[:, 0]])
            for met, peak in (("Cr", 3.03), ("NAA", 2.01))}
        groups = {name: transfer_group_summary(source_q, labels, source_widths, q, w, selection)
            for name, selection in (("nonnull", slice(0, n_nonnull)), ("null", slice(n_nonnull, None)))}
        groups["null"]["gate"].pop("mean4_r_drop_le_0p02")
        groups["null"]["gate"].pop("gaba_r_drop_le_0p03")
        q_gates = {name: bool(all(value for key, value in group["gate"].items()
            if key in ("q_change_le_0p005", "mean4_r_drop_le_0p02", "gaba_r_drop_le_0p03"))) for name, group in groups.items()}
        pair_error = float(np.max(abs(pairs - source_pairs)))
        q_error = float(np.max(abs(q - source_q)))
        magnitude_error = float(np.max(abs(mag - source_mag)))
        post_export_inverse_error = None
        if frequency == 0 and variant == "direct":
          z = pairs[:, :, 0].astype(float) + 1j * pairs[:, :, 1].astype(float)
          inverse = z * np.exp(-1j * np.deg2rad(angle))
          ref = source_pairs[:, :, 0].astype(float) + 1j * source_pairs[:, :, 1].astype(float)
          post_export_inverse_error = float(np.max(abs(inverse - ref)))
          if magnitude_error > 2e-6 or post_export_inverse_error > 2e-6:
            raise ValueError("constant rotation violates magnitude/export inverse control")
        if variant == "native_inverse" and (pair_error > 2e-6 or q_error > 1e-6):
          raise ValueError("known native inverse does not recover original input/Q")
        if angle == frequency == 0 and not np.array_equal(pairs, source_pairs):
          raise ValueError("zero calibration cell fails exact replay")
        off_error = float(np.max(abs(mag[:, 0].max(axis=1) - 1)))
        if not np.isfinite(pairs).all() or off_error > 2e-6:
          raise ValueError("invalid calibration export")
        artifact = array_dir / (label + ".npz")
        np.savez_compressed(artifact, pairs=pairs, q=q, injected_phase_field=phase,
            **{met + "_fwhm_ppm": values for met, values in w.items()})
        arms.append({"label": label, "phase_deg": angle, "frequency_hz": frequency, "variant": variant,
            **groups, "Q_gates": q_gates,
            "unchanged_Q_FWHM_composite": bool(all(all(group["gate"].values()) for group in groups.values())),
            "pair_max_abs_change": pair_error, "q_max_abs_change": q_error,
            "paired_magnitude_max_abs_change": magnitude_error,
            "post_export_inverse_max_abs_error": post_export_inverse_error,
            "OFF_max_abs_error": off_error, "artifact": {"path": str(artifact), "sha256": sha256(artifact)}})
        print(f"[Q-calibration] {label} Q={groups['nonnull']['q_change_rmse']:.7g} nullQ={groups['null']['q_change_rmse']:.7g}", flush=True)
  assert len(arms) == 70
  plan_path = ROOT / "experiments/2026-10-roi-physical-identifiability/q_nuisance_calibration_plan.md"
  gauge_path = ROOT / "outputs/roi_design/roi_phase_gauge_attribution_seed20261005.json"
  result = {"run_id": output_path.stem, "status": "completed_fixed_Q_nuisance_calibration_diagnostic",
      "decision": "DIAGNOSTIC_ONLY_NO_Q_REPLACEMENT_OR_SOURCE_ACCEPTANCE", "args": vars(args),
      "effective_bank_seed": prior["args"]["seed"], "new_random_draws": 0, "donor_refits": 0,
      "phase_degrees": angles, "frequencies_hz": frequencies, "known_inverse_controls_pass": True,
      "prior_phase_gauge": {"path": str(gauge_path), "sha256": sha256(gauge_path)},
      "native_safety_decision_unchanged": prior["decision"], "source_artifact_unchanged": prior["source_artifact"],
      "recipient_identities": bank["recipient_identities"].tolist(), "recipient_donor_rank": bank["recipient_donor_rank"].tolist(),
      "inherited_recipient_groups": "128/32 prior recipients; both receive the same known transform, not new null donor fields",
      "arms": arms, "input_hashes": prior["input_hashes"],
      "implementation_hashes": {**{key: sha256(path) for key, path in code_paths.items()},
          "probe": sha256(Path(__file__)), "plan": sha256(plan_path)},
      "elapsed_seconds": time.monotonic() - start_time,
      "boundaries": ["original fixed Q unchanged; diagnostic grid is not a renderer-dose sweep",
          "known native inverse is not an estimator or proof of inverse recovery from cropped ROI",
          "all width gates unchanged, including incomplete baseline NAA coverage",
          "no real/water/phantom arrays, training, ROI realism or novelty claim"]}
  output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(f"[Q-calibration] wrote={output_path} sha256={sha256(output_path)}", flush=True)


class ProfiledQv1:
  """Separate continuous nuisance-profile diagnostic, with no labels/reference input."""

  def __init__(self, complex_bank, sigmas):
    from scipy.interpolate import CubicSpline

    self.CubicSpline = CubicSpline
    self.bank = np.asarray(complex_bank, dtype=np.complex128)
    self.sigmas = np.asarray(sigmas, dtype=float)
    self.width_spline = CubicSpline(self.sigmas, self.bank, axis=0, bc_type="natural")
    self.grid = np.arange(self.bank.shape[1], dtype=float)
    self.bin_hz = 3.5 * 123.23 / 2048
    self.poly = np.column_stack([np.ones(len(self.grid)), np.linspace(-1, 1, len(self.grid))])
    self.projector = np.linalg.qr(self.poly)[0]
    self.cache = {}
    self.unique_fits = 0

  def columns(self, p):
    b = self.width_spline(p[2])
    moved = self.CubicSpline(self.grid, b, axis=0, bc_type="natural")(
        np.clip(self.grid - p[1] / self.bin_hz, 0, self.grid[-1]))
    return moved * np.exp(1j * p[0])

  def solve_at(self, p, y):
    b = self.columns(p)
    projected_b = b - self.projector @ (self.projector.T @ b)
    projected_y = y - self.projector @ (self.projector.T @ y)
    matrix = np.concatenate([projected_b.real, projected_b.imag])
    target = np.r_[projected_y.real, projected_y.imag]
    norms = np.linalg.norm(matrix, axis=0)
    c = nnls(matrix / norms, target)[0] / norms
    residual = matrix @ c - target
    baseline = np.linalg.lstsq(self.poly, y - b @ c, rcond=None)[0]
    return residual, c, baseline

  def fit(self, spectrum):
    key = hashlib.sha256(np.ascontiguousarray(spectrum).tobytes()).hexdigest()
    if key in self.cache:
      return self.cache[key]
    y = spectrum[0].astype(float) + 1j * spectrum[1].astype(float)
    y /= np.linalg.norm(y)
    fits = []
    for initial in [(-np.deg2rad(20), -.5, 6), (0, 0, 12), (np.deg2rad(20), .5, 20)]:
      sol = least_squares(lambda p: self.solve_at(p, y)[0], initial,
          bounds=([-np.pi / 2, -2, 0], [np.pi / 2, 2, 28]),
          x_scale=[.35, .5, 4], max_nfev=60, ftol=1e-8, xtol=1e-8, gtol=1e-8)
      residual, c, baseline = self.solve_at(sol.x, y)
      if c.sum() <= 0:
        raise ValueError("profile Q has no positive component")
      fits.append({"parameters": sol.x.tolist(), "coefficients": c.tolist(),
          "fractions": (c / c.sum()).tolist(), "baseline_complex": np.stack([baseline.real, baseline.imag], axis=1).tolist(),
          "cost": float(residual @ residual), "success": bool(sol.success), "nfev": sol.nfev})
    fits.sort(key=lambda row: row["cost"])
    result = {"input_sha256": key, "best": fits[0], "multistart": fits,
        "fraction_rms_spread": float(max(np.sqrt(np.mean((np.asarray(a["fractions"]) - b["fractions"]) ** 2))
            for a in fits for b in fits))}
    self.cache[key] = result
    self.unique_fits += 1
    return result


def _profile_q_worker_init(complex_bank, sigmas):
  global PROFILE_Q_WORKER
  PROFILE_Q_WORKER = ProfiledQv1(complex_bank, sigmas)


def _profile_q_worker_fit(spectrum):
  return PROFILE_Q_WORKER.fit(spectrum)


def profiled_q_audit(args, prior, bank, recipe, parameters, basis, t,
                     code_paths, output_path, array_dir, start_time):
  """Calibrate separate Q; only then reassess saved full/curvature exports."""
  from models.cyclegan.GAN_check.analysis.probe_roi_quantifier_surrogate import build_component_design_array
  from realism.lcm_probe import load_basis_matrix
  from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import measure_fwhm_ppm

  calibration_path = ROOT / "outputs/roi_design/roi_q_nuisance_calibration_seed20261005.json"
  calibration = json.loads(calibration_path.read_text())
  gauge_path = ROOT / calibration["prior_phase_gauge"]["path"]
  gauge = json.loads(gauge_path.read_text())
  if sha256(gauge_path) != calibration["prior_phase_gauge"]["sha256"]:
    raise ValueError("changed original gauge receipt")
  sigmas = np.load(ROOT / recipe["donor_params"])["sigma_grid"]
  raw_basis = load_basis_matrix(METABOLITES, 2048)
  designs = build_component_design_array(raw_basis, sigmas, 4.0, COMPONENT_SCALES, n_phase=1)
  complex_bank = designs[:, :2048, :5].astype(float) + 1j * designs[:, 2048:, :5].astype(float)
  checker = ProfiledQv1(complex_bank, sigmas)
  executor = None
  if args.profiled_q_workers > 1:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    executor = ProcessPoolExecutor(max_workers=args.profiled_q_workers,
        mp_context=multiprocessing.get_context("spawn"), initializer=_profile_q_worker_init,
        initargs=(complex_bank, sigmas))
  basis_path = array_dir / "basis_inputs.npz"
  np.savez_compressed(basis_path, raw_basis=raw_basis, complex_bank=complex_bank, sigmas=sigmas)
  source_q = None
  labels = bank["labels"]
  sw = {met: bank[met + "_fwhm_ppm"] for met in ("Cr", "NAA")}
  n_nonnull = prior["args"]["n_recipients"]

  def evaluate(label, pairs, input_binding, widths, stage, known=None, truth_override=None):
    nonlocal source_q
    if executor is not None:
      missing = {}
      for spectrum in pairs[:, 0]:
        key = hashlib.sha256(np.ascontiguousarray(spectrum).tobytes()).hexdigest()
        if key not in checker.cache:
          missing[key] = spectrum
      if missing:
        for key, fit in zip(missing, executor.map(_profile_q_worker_fit, missing.values())):
          checker.cache[key] = fit
          checker.unique_fits += 1
    fits = []
    for i, spectrum in enumerate(pairs[:, 0]):
      fits.append(checker.fit(spectrum))
      if (i + 1) % 32 == 0:
        print(f"[profile-Q] {stage}/{label} row={i + 1}/160 unique={checker.unique_fits}", flush=True)
    q = np.array([fit["best"]["fractions"] for fit in fits])
    if source_q is None:
      source_q = q
    truth_for_metrics = labels if truth_override is None else truth_override
    groups = {name: transfer_group_summary(source_q, truth_for_metrics, sw, q, widths, sl)
        for name, sl in (("nonnull", slice(0, n_nonnull)), ("null", slice(n_nonnull, None)))}
    groups["null"]["gate"].pop("mean4_r_drop_le_0p02")
    groups["null"]["gate"].pop("gaba_r_drop_le_0p03")
    gates = {name + "_Q": bool(all(v for k, v in group["gate"].items() if k in
        ("q_change_le_0p005", "mean4_r_drop_le_0p02", "gaba_r_drop_le_0p03"))) for name, group in groups.items()}
    success = float(np.mean([f["best"]["success"] for f in fits]))
    spread = float(np.quantile([f["fraction_rms_spread"] for f in fits], .9))
    gates.update(optimizer_success_ge_95pct=success >= .95, multistart_fraction_spread_le_0p005=spread <= .005)
    recovery = None
    if known is not None:
      source_parameters = np.array([f["best"]["parameters"] for f in source_fits])
      params = np.array([f["best"]["parameters"] for f in fits])
      delta = params - source_parameters
      pe = float(np.quantile(abs(delta[:, 0] - np.deg2rad(known[0])), .9))
      fe = float(np.quantile(abs(delta[:, 1] - known[1]), .9))
      recovery = {"phase_delta_error_p90_rad": pe, "frequency_delta_error_p90_hz": fe}
      gates.update(phase_delta_error_le_0p5deg=bool(pe <= np.deg2rad(.5)), frequency_delta_error_le_0p02Hz=fe <= .02)
    artifact = array_dir / (label + ".npz")
    np.savez_compressed(artifact, q=q, parameters=np.array([f["best"]["parameters"] for f in fits]),
        **{met + "_fwhm_ppm": value for met, value in widths.items()})
    out = {"label": label, "stage": stage, "input": input_binding, "fits": fits, **groups,
        "success_fraction": success, "fraction_spread_p90": spread, "relative_nuisance_recovery": recovery,
        "gate": gates, "passes": bool(all(gates.values())),
        "artifact": {"path": str(artifact), "sha256": sha256(artifact)}}
    print(f"[profile-Q] {label} pass={out['passes']} Q={groups['nonnull']['q_change_rmse']:.7g} failed={[k for k,v in gates.items() if not v]}", flush=True)
    return out

  source_result = evaluate("source", bank["pairs"], prior["source_artifact"], sw, "source")
  source_fits = source_result["fits"]
  calibration_results = []
  for arm in calibration["arms"]:
    if sha256(Path(arm["artifact"]["path"])) != arm["artifact"]["sha256"]:
      raise ValueError("changed saved calibration arm")
    z = np.load(arm["artifact"]["path"])
    widths = {met: z[met + "_fwhm_ppm"] for met in ("Cr", "NAA")}
    result = evaluate(arm["label"], z["pairs"], arm["artifact"], widths, "calibration",
        (arm["phase_deg"], arm["frequency_hz"]) if arm["variant"] == "direct" else None)
    result["phase_deg"], result["frequency_hz"], result["variant"] = arm["phase_deg"], arm["frequency_hz"], arm["variant"]
    if arm["variant"] == "native_inverse":
      result["gate"]["inverse_Q_exact"] = bool(np.array_equal(np.load(result["artifact"]["path"])["q"], source_q))
      result["passes"] = bool(all(result["gate"].values()))
    calibration_results.append(result)
  sensitivity = []
  for metabolite in ("GABA", "Cr"):
    j = METABOLITES.index(metabolite)
    control_labels = np.array(labels, copy=True)
    control_labels[:, j] *= 1.25
    pairs = []
    for i, identity in enumerate(bank["recipient_identities"]):
      decays = np.array([peakshape_decay(t, parameters["target_fwhm_hz"][identity, k],
          parameters["gaussian_share"][identity, k], base_lorentz_fwhm_hz=basis.base_lorentz_fwhm_hz) for k in range(5)])
      fid = np.array([(basis.acquisitions[lane] * decays * control_labels[i, :, None]).sum(axis=0)
          for lane in ("edit_off", "edit_on")])
      z = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in fid])
      z /= abs(z[0]).max()
      pairs.append(np.stack([z.real, z.imag], axis=1).astype(np.float32))
    pairs = np.array(pairs)
    mag = np.linalg.norm(pairs[:, 0].astype(float), axis=1)
    widths = {met: np.array([measure_fwhm_ppm(row, np.linspace(-4.5, -1, 2048), peak, .12) for row in mag])
        for met, peak in (("Cr", 3.03), ("NAA", 2.01))}
    input_path = array_dir / ("sensitivity_" + metabolite + "_input.npz")
    np.savez_compressed(input_path, pairs=pairs, labels=control_labels)
    out = evaluate("sensitivity_" + metabolite, pairs, {"path": str(input_path), "sha256": sha256(input_path)},
        widths, "sensitivity", truth_override=control_labels)
    q = np.load(out["artifact"]["path"])["q"]
    detected = float(np.mean(q[:, j] > source_q[:, j]))
    changed = float(np.sqrt(np.mean((q - source_q) ** 2)))
    out.update(target_metabolite=metabolite, targeted_increase_fraction=detected, q_change_rmse_all=changed)
    out["gate"] = {"target_increase_ge_95pct": detected >= .95, "Q_change_gt_0p005": changed > .005,
        "optimizer_success_ge_95pct": out["success_fraction"] >= .95, "multistart_fraction_spread_le_0p005": out["fraction_spread_p90"] <= .005}
    out["passes"] = bool(all(out["gate"].values()))
    sensitivity.append(out)
  calibration_pass = all(a["passes"] for a in [source_result, *calibration_results, *sensitivity])
  roi = []
  if calibration_pass:
    for arm in gauge["arms"]:
      if arm["variant"] not in ("full", "curvature", "zero"):
        continue
      if sha256(Path(arm["artifact"]["path"])) != arm["artifact"]["sha256"]:
        raise ValueError("changed original ROI field export")
      z = np.load(arm["artifact"]["path"])
      out = evaluate(arm["label"], z["pairs"], arm["artifact"],
          {met: z[met + "_fwhm_ppm"] for met in ("Cr", "NAA")}, "ROI")
      out["original_width_gates_unchanged"] = {name: {k: v for k, v in arm[name]["gate"].items() if "width" in k} for name in ("nonnull", "null")}
      roi.append(out)
    assert len(roi) == 29
  if executor is not None:
    executor.shutdown()
  result = {"run_id": output_path.stem, "status": "completed_separate_profiled_Q_calibration_and_conditional_ROI_audit",
      "decision": "CALIBRATED_PROFILE_Q_DIAGNOSTIC_ONLY" if calibration_pass else "FAIL_PROFILE_Q_CALIBRATION_ROI_NOT_EXECUTED",
      "calibration_pass": calibration_pass, "args": vars(args), "checker": "ProfiledQv1_independent_continuous_width_phase_frequency",
      "source": source_result, "calibration": calibration_results, "sensitivity": sensitivity, "roi": roi,
      "unique_input_fits": checker.unique_fits, "recipient_identities": bank["recipient_identities"].tolist(),
      "prior_calibration": {"path": str(calibration_path), "sha256": sha256(calibration_path)},
      "prior_gauge": {"path": str(gauge_path), "sha256": sha256(gauge_path)}, "source_artifact_unchanged": prior["source_artifact"],
      "basis_artifact": {"path": str(basis_path), "sha256": sha256(basis_path)},
      "implementation_hashes": {**{key: sha256(path) for key, path in code_paths.items()},
          "probe": sha256(Path(__file__)), "plan": sha256(ROOT / "experiments/2026-10-roi-physical-identifiability/profiled_q_plan.md")},
      "input_hashes": prior["input_hashes"], "elapsed_seconds": time.monotonic() - start_time,
      "boundaries": ["new diagnostic Q; historical Q and FAILs are unchanged", "continuous width and interpolation model differ from old Q",
          "no labels or known nuisance supplied to checker", "no source acceptance, physical novelty, real realism or downstream validation"]}
  output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(f"[profile-Q] decision={result['decision']} wrote={output_path} sha256={sha256(output_path)}", flush=True)


def native_export_safety(args, source, source_receipt, recipe, truth_all,
                         parameters, basis, t, modes, mode_receipt, output_path, start_time):
  """Estimate on disjoint donors; phase-only transfer to original SIM labels."""
  from models.cyclegan.GAN_check.analysis.probe_roi_paired_acquisition_subspace import (
      build_frozen_quantifier, quantify,
  )
  from models.cyclegan.GAN_check.analysis.probe_roi_quantifier_surrogate import agreement_summary
  from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import measure_fwhm_ppm

  if not output_path.resolve().is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("safety artifacts must remain under outputs")
  prior_path = ROOT / "outputs/roi_design/roi_phase_observable_seed20261004.json"
  if sha256(prior_path) != "b65fe3376798e7c70ec4ebd1649c8f52c31b49018a530e1e76c370760dfe986d":
    raise ValueError("prior phase identity receipt changed")
  prior = json.loads(prior_path.read_text())
  rng = np.random.default_rng(args.seed)
  old = set(prior["identities"])
  order = [int(i) for i in rng.permutation(len(truth_all)) if int(i) not in old]
  n_donor = args.n_samples + args.n_null
  n_recipient = args.n_recipients + args.n_null_recipients
  if n_donor + n_recipient > len(order):
    raise ValueError("independent bank exceeds available SIM identities")
  donors = np.array(order[:n_donor])
  recipients = np.array(order[n_donor:n_donor + n_recipient])
  mapping = np.r_[np.arange(args.n_recipients) % args.n_samples,
                  args.n_samples + np.arange(args.n_null_recipients) % args.n_null]
  assert not set(donors) & set(recipients) and not old & set(donors) and not old & set(recipients)
  if hashlib.sha256(np.ascontiguousarray(modes).tobytes()).hexdigest() != prior["mode_array_sha256"]:
    raise ValueError("fixed phase modes differ from prior contract")
  array_dir = output_path.parent / (output_path.stem + "_arrays")
  array_dir.mkdir(exist_ok=False)
  snrs = [float(x) for x in args.snrs.split(",")]
  families = ("in_family", "exponential_stress")
  templates_kinds = ("matched", "mismatch")
  fields = {(kind, family, snr): np.zeros((n_donor, len(t)))
            for kind in templates_kinds for family in families for snr in snrs}
  oracle = {family: np.zeros((n_donor, len(t))) for family in families}
  donor_rows = []
  replay_errors = []
  ppm = np.linspace(4.5, 1.0, 2048)
  keep = ((ppm >= 3.65) & (ppm <= 3.95)) | ((ppm >= 2.85) & (ppm <= 3.35)) | ((ppm >= 1.80) & (ppm <= 2.55))

  def make_templates(identity, mismatch=False):
    widths = parameters["target_fwhm_hz"][identity]
    shares = parameters["gaussian_share"][identity]
    if mismatch:
      widths = np.maximum(2.0, widths * np.array([1.15, .90, 1.10, .85, 1.05]))
      shares = np.full(5, .65)
    decays = np.array([peakshape_decay(t, widths[k], shares[k],
                      base_lorentz_fwhm_hz=basis.base_lorentz_fwhm_hz) for k in range(5)])
    return np.stack([basis.acquisitions[lane] * decays for lane in ("edit_off", "edit_on")])

  def export_pair(fid):
    export = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in fid])
    export /= np.abs(export[0]).max()
    return np.stack([export.real, export.imag], axis=1).astype(np.float32)

  def check_replay(identity, pair):
    expected = np.stack([source[lane][identity] for lane in ("edit_off", "edit_on")])
    error = float(np.max(np.abs(pair - expected)))
    replay_errors.append(error)
    if error > 2e-6:
      raise ValueError(f"changed A1 source recipe at identity {identity}: {error}")

  for donor_rank, identity in enumerate(donors):
    true_templates = make_templates(identity)
    fit_templates = {"matched": true_templates, "mismatch": make_templates(identity, True)}
    c = truth_all[identity]
    base_fid = np.einsum("amt,m->at", true_templates, c)
    check_replay(identity, export_pair(base_fid))
    null = donor_rank >= args.n_samples
    truth_p = np.array([rng.uniform(.25, 2), rng.uniform(.5, 2.5), rng.uniform(-.35, .35),
                        rng.uniform(-3, 3), 0.0 if null else rng.choice([-1, 1]) * rng.uniform(.08, .35),
                        rng.uniform(.01, .12)])
    b = np.zeros(2) if null else rng.uniform(-.05, .05, 2)
    phases = {"null": np.zeros(len(t))} if null else {
        "in_family": b @ modes, "exponential_stress": truth_p[4] * -np.expm1(-t / truth_p[5])}
    for family, phase in phases.items():
      affine = np.linalg.lstsq(np.column_stack([np.ones(sum(t < .2)), t[t < .2]]), phase[t < .2], rcond=None)[0]
      transferable = phase - affine[0] - affine[1] * t
      for name in families if null else (family,):
        oracle[name][donor_rank] = transferable
    damping_affine = physical_acquisition_envelope(t, lorentz_hz=truth_p[0], gaussian_hz=truth_p[1],
                                                   phase_rad=truth_p[2], shift_hz=truth_p[3])
    reference_signal = base_fid * damping_affine[None]
    rms = np.sqrt(np.mean(np.abs(reference_signal[:, t < .2]) ** 2))
    for snr in snrs:
      noise_sigma = 0 if np.isinf(snr) else rms / snr / np.sqrt(2)
      noise = noise_sigma * (rng.normal(size=base_fid.shape) + 1j * rng.normal(size=base_fid.shape))
      noise_sha = hashlib.sha256(np.ascontiguousarray(noise).tobytes()).hexdigest()
      for family, phase in phases.items():
        noisy = reference_signal * np.exp(1j * phase)[None] + noise
        exported = export_pair(noisy)
        # Gain does not carry label information; all five NNLS coefficients remain unknown.
        noisy_denom = np.max(np.abs(np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in noisy])[0]))
        target = noisy[:, t < .2] / noisy_denom
        for kind in templates_kinds:
          fit = fit_one(fit_templates[kind], t, target, basis, "native_200ms", keep, args.max_nfev, modes=modes)
          fit.pop("predicted_clean_roi")
          estimated_phase = np.asarray(fit["parameters"])[4:] @ modes
          for name in families if null else (family,):
            fields[kind, name, snr][donor_rank] = estimated_phase
          curve_error = quotient_phase(estimated_phase - phase, t)
          donor_rows.append({"identity": int(identity), "donor_rank": donor_rank, "null": null,
              "family": family, "template": kind, "native_rms_snr": None if np.isinf(snr) else snr,
              "truth_parameters": truth_p.tolist(), "truth_shape_coefficients": b.tolist() if family != "exponential_stress" else None,
              "phase_curve_rms_error_rad": float(np.sqrt(np.mean(curve_error ** 2))),
              "noise_sha256": noise_sha, "fit": fit})
      print(f"[native-export] donor={donor_rank + 1}/{n_donor} snr={snr} null={null}", flush=True)

  original_fids = []
  source_pairs = []
  for identity in recipients:
    fid = np.einsum("amt,m->at", make_templates(identity), truth_all[identity])
    pair = export_pair(fid)
    check_replay(identity, pair)
    original_fids.append(fid)
    source_pairs.append(pair)
  source_pairs = np.array(source_pairs)
  recipient_truth = truth_all[recipients]
  q_model, q_device = build_frozen_quantifier(ROOT / recipe["donor_params"], 2048, "cpu")
  source_q = quantify(q_model, source_pairs[:, 0], q_device, 32)
  ppm_neg = np.linspace(-4.5, -1.0, 2048)

  def widths(pair):
    mag = np.sqrt(np.sum(pair[:, 0].astype(np.float64) ** 2, axis=1))
    return {met: np.array([measure_fwhm_ppm(z, ppm_neg, peak, .12) for z in mag])
            for met, peak in (("Cr", 3.03), ("NAA", 2.01))}

  source_widths = widths(source_pairs)
  source_artifact = array_dir / "source_inputs.npz"
  np.savez_compressed(source_artifact, pairs=source_pairs, q=source_q, labels=recipient_truth,
      recipient_identities=recipients, donor_identities=donors, recipient_donor_rank=mapping,
      phase_modes=modes, **{met + "_fwhm_ppm": value for met, value in source_widths.items()})

  def audit_group(candidate_q, candidate_widths, selection):
    return transfer_group_summary(source_q, recipient_truth, source_widths,
                                  candidate_q, candidate_widths, selection)

  arms = []
  field_items = [("zero", np.zeros((n_donor, len(t))), None),
                 *[("oracle_" + family, oracle[family], None) for family in families],
                 *[(kind + "_" + family + "_" + ("clean" if np.isinf(snr) else f"snr{snr:g}"), field,
                    (kind, family, snr)) for (kind, family, snr), field in fields.items()]]
  for label, field, fit_key in field_items:
    pairs = np.array([export_pair(fid * np.exp(1j * field[mapping[i]])[None]) for i, fid in enumerate(original_fids)])
    q = quantify(q_model, pairs[:, 0], q_device, 32)
    w = widths(pairs)
    nonnull = audit_group(q, w, slice(0, args.n_recipients))
    null_group = audit_group(q, w, slice(args.n_recipients, None))
    # Null correlations are reported, but only Q/width protection gates are prespecified.
    null_group["gate"].pop("mean4_r_drop_le_0p02")
    null_group["gate"].pop("gaba_r_drop_le_0p03")
    off_max = np.sqrt(np.sum(pairs[:, 0].astype(np.float64) ** 2, axis=1)).max(axis=1)
    gate = {"finite_export": bool(np.isfinite(pairs).all()), "OFF_max_error_le_2e_6": bool(np.max(abs(off_max - 1)) <= 2e-6),
            "nonnull_Q_FWHM": bool(all(nonnull["gate"].values())), "null_Q_FWHM": bool(all(null_group["gate"].values()))}
    fit_summary = None
    if fit_key is not None:
      kind, family, snr = fit_key
      selected = [r for r in donor_rows if r["template"] == kind and r["family"] == family and
                  r["native_rms_snr"] == (None if np.isinf(snr) else snr)]
      null_rows = [r for r in donor_rows if r["template"] == kind and r["null"] and
                   r["native_rms_snr"] == (None if np.isinf(snr) else snr)]
      fit_summary = {"nonnull_n": len(selected), "null_n": len(null_rows),
          "nonnull_curve_rms_p90": float(np.quantile([r["phase_curve_rms_error_rad"] for r in selected], .9)),
          "null_curve_rms_p90": float(np.quantile([r["phase_curve_rms_error_rad"] for r in null_rows], .9)),
          "success_fraction": float(np.mean([r["fit"]["optimizer_success"] for r in selected + null_rows])),
          "multistart_curve_rms_spread_p90": float(np.quantile([r["fit"]["multistart_curve_rms_spread_rad"] for r in selected + null_rows], .9))}
      gate.update({"donor_curve_rms_le_0p01": fit_summary["nonnull_curve_rms_p90"] <= .01,
                   "null_curve_rms_le_0p01": fit_summary["null_curve_rms_p90"] <= .01,
                   "optimizer_success_ge_95pct": fit_summary["success_fraction"] >= .95,
                   "multistart_curve_spread_le_0p01": fit_summary["multistart_curve_rms_spread_p90"] <= .01})
    artifact = array_dir / (label + ".npz")
    np.savez_compressed(artifact, pairs=pairs, q=q, donor_phase_field=field,
                        **{met + "_fwhm_ppm": value for met, value in w.items()})
    arm = {"label": label, "nonnull": nonnull, "null": null_group, "donor_fit": fit_summary,
           "OFF_max_abs_error": float(np.max(abs(off_max - 1))), "gate": gate, "passes": bool(all(gate.values())),
           "artifact": {"path": str(artifact), "sha256": sha256(artifact)}}
    if label == "zero":
      gate["zero_effect_replay_le_2e_6"] = bool(np.max(abs(pairs - source_pairs)) <= 2e-6)
      arm["passes"] = bool(all(gate.values()))
    arms.append(arm)
    print(f"[native-export] arm={label} pass={arm['passes']} Q={nonnull['q_change_rmse']:.6g} failed={[k for k,v in gate.items() if not v]}", flush=True)
  result = {"run_id": output_path.stem, "status": "independent_native_FID_phase_transfer_SIM_safety", "args": vars(args),
      "decision": "PASS_NATIVE_EXPORT_SYNTHETIC_SAFETY_ONLY" if all(a["passes"] for a in arms) else "FAIL_NATIVE_EXPORT_SAFETY",
      "source": source_receipt, "prior_sha256": sha256(prior_path), "prior_decision_unchanged": prior["decision"],
      "modes": mode_receipt, "donor_identities": donors.tolist(), "recipient_identities": recipients.tolist(),
      "recipient_donor_rank": mapping.tolist(), "old_identity_overlap": 0, "donor_recipient_overlap": 0,
      "source_replay_max_error": max(replay_errors), "donor_rows": donor_rows, "arms": arms,
      "source_artifact": {"path": str(source_artifact), "sha256": sha256(source_artifact)},
      "input_hashes": {"source_summary": sha256(Path(source_receipt["path"]).with_suffix(".summary.json")),
                       "info_joblib": sha256(ROOT / recipe["sim_dir"] / "info.joblib"), "donor_summary": sha256(ROOT / recipe["donor_params"])},
      "implementation_hashes": {"probe": sha256(Path(__file__)), "renderer": sha256(ROOT / "models/cyclegan/peakshape_sim.py"),
          "spectrum": sha256(ROOT / "mrsnet/spectrum.py"), "plan": sha256(ROOT / "experiments/2026-10-roi-physical-identifiability/native_export_safety_plan.md"),
          "quantifier": sha256(ROOT / "models/cyclegan/GAN_check/analysis/probe_roi_quantifier_surrogate.py"),
          "quantifier_driver": sha256(ROOT / "models/cyclegan/GAN_check/analysis/probe_roi_paired_acquisition_subspace.py"),
          "widths": sha256(ROOT / "models/cyclegan/GAN_check/analysis/probe_roi_linewidth_fwhm.py"),
          "Q_basis_loader": sha256(ROOT / "realism/lcm_probe.py")},
      "elapsed_seconds": time.monotonic() - start_time,
      "boundaries": ["independent synthetic identities, not real holdout or clinically independent basis",
          "only estimated nonlinear phase transferred; recipient labels/component widths untouched",
          "fixed Q is upstream protection diagnostic, not trained MRSNet or real quantification validation",
          "no BigGABA/water/phantom spectra, whole reprocessing, REG proxy or neural training",
          "no claim of real ROI realism, method novelty or identified eddy mechanism"]}
  output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(f"[native-export] decision={result['decision']} wrote={output_path} sha256={sha256(output_path)}", flush=True)


def phase_consistency_cells(rows, modes, t):
  """Truth-blind screen; truth only scores all and accepted estimates."""
  groups = {}
  for row in rows:
    key = (row["donor_rank"], row["family"], row["native_rms_snr"])
    groups.setdefault(key, []).append(row)
  cells = []
  rms = lambda z: float(np.sqrt(np.mean(np.asarray(z) ** 2)))
  for (rank, family, snr), selected in groups.items():
    by_template = {name: sorted([r for r in selected if r["template"] == name],
                               key=lambda r: r["repetition"])
                   for name in ("matched", "mismatch")}
    curves = {name: np.array([quotient_phase(np.array(r["fit"]["parameters"])[4:] @ modes, t)
                             for r in records]) for name, records in by_template.items()}
    assert [r["repetition"] for r in by_template["matched"]] == list(range(1 if snr is None else 4))
    assert [r["repetition"] for r in by_template["mismatch"]] == list(range(1 if snr is None else 4))
    repeat = {name: max(rms(a - b) for a in z for b in z) for name, z in curves.items()}
    cross = max(rms(a - b) for a, b in zip(curves["matched"], curves["mismatch"]))
    consensus = np.concatenate(list(curves.values())).mean(axis=0)
    truth = np.asarray(selected[0]["truth_curve_rad"])
    spread = max(r["fit"]["multistart_curve_rms_spread_rad"] for r in selected)
    gates = {"all_best_optimizers_success": all(r["fit"]["optimizer_success"] for r in selected),
             "multistart_spread_le_0p01": spread <= .01,
             "repeat_spread_le_0p01": max(repeat.values()) <= .01,
             "cross_template_spread_le_0p01": cross <= .01}
    accepted = all(gates.values())
    null = selected[0]["null"]
    cells.append({"donor_rank": rank, "identity": selected[0]["identity"], "family": family,
        "null": null, "native_rms_snr": snr, "n_repetitions": len(curves["matched"]),
        "repeat_comparison_applicable": snr is not None, "repeat_max_curve_rms_rad": repeat,
        "cross_template_max_curve_rms_rad": cross, "multistart_max_curve_spread_rad": spread,
        "template_mean_curve_error_rad": {name: rms(z.mean(axis=0) - truth) for name, z in curves.items()},
        "individual_max_curve_error_rad": max(r["phase_curve_rms_error_rad"] for r in selected),
        "consensus_curve_rad": consensus.tolist(), "consensus_curve_error_rad": rms(consensus - truth),
        "consensus_curve_rms_rad": rms(consensus), "truth_curve_rms_rad": rms(truth),
        "informative_positive": not null and rms(truth) > .01,
        "screen_gate": gates, "screen_accepted": accepted,
        "null_false_support": bool(null and accepted and rms(consensus) > .01)})
  return cells


def phase_consistency_summary(rows, cells):
  summaries = {}
  for family in ("in_family", "exponential_stress", "null"):
    for snr in (None, 50.0, 20.0):
      selected = [c for c in cells if c["family"] == family and c["native_rms_snr"] == snr]
      fits = [r for r in rows if r["family"] == family and r["native_rms_snr"] == snr]
      accepted = [c for c in selected if c["screen_accepted"]]
      informative = [c for c in selected if c["informative_positive"]]
      kept = [c for c in informative if c["screen_accepted"]]
      p90 = lambda values: float(np.quantile(values, .9)) if len(values) else None
      retention = len(kept) / len(informative) if informative else None
      error = p90([c["consensus_curve_error_rad"] for c in kept])
      all_error = p90([c["consensus_curve_error_rad"] for c in selected])
      false_support = sum(c["null_false_support"] for c in selected)
      gates = ({"no_null_false_support": false_support == 0, "all_null_consensus_p90_le_0p01": all_error <= .01}
               if family == "null" else {"informative_retention_ge_0p75": retention is not None and retention >= .75,
                   "accepted_informative_error_p90_le_0p01": error is not None and error <= .01})
      key = family + "_" + ("clean" if snr is None else f"snr{snr:g}")
      summaries[key] = {"n_donors": len(selected), "n_fits": len(fits),
          "accepted": len(accepted), "acceptance_fraction": len(accepted) / len(selected),
          "informative_positive_n": len(informative), "informative_positive_accepted": len(kept),
          "informative_retention": retention, "null_false_support": false_support,
          "p90": {"individual_curve_error_rad": p90([r["phase_curve_rms_error_rad"] for r in fits]),
              "consensus_curve_error_rad": all_error,
              "accepted_consensus_curve_error_rad": p90([c["consensus_curve_error_rad"] for c in accepted]),
              "accepted_informative_curve_error_rad": error,
              "cross_template_max_curve_rms_rad": p90([c["cross_template_max_curve_rms_rad"] for c in selected]),
              **{name + "_repeat_max_rad": p90([c["repeat_max_curve_rms_rad"][name] for c in selected])
                 for name in ("matched", "mismatch")},
              **{name + "_mean_curve_error_rad": p90([c["template_mean_curve_error_rad"][name] for c in selected])
                 for name in ("matched", "mismatch")}}, "gate": gates, "passes": all(gates.values())}
  return summaries


def phase_consistency_audit(args, source, source_receipt, recipe, truth_all,
                            parameters, basis, t, modes, output_path, start_time):
  """Same saved controls; repeated observations, no new checker/export."""
  prior_path = ROOT / "outputs/roi_design/roi_native_export_safety_seed20261005.json"
  prior = json.loads(prior_path.read_text())
  if sha256(ROOT / "models/cyclegan/peakshape_sim.py") != prior["implementation_hashes"]["renderer"]:
    raise ValueError("changed native renderer")
  if sha256(ROOT / "mrsnet/spectrum.py") != prior["implementation_hashes"]["spectrum"]:
    raise ValueError("changed native export")
  if source_receipt["sha256"] != prior["source"]["sha256"]:
    raise ValueError("changed original source")
  for key, path in {"source_summary": (ROOT / args.source).with_suffix(".summary.json"),
                    "info_joblib": ROOT / recipe["sim_dir"] / "info.joblib",
                    "donor_summary": ROOT / recipe["donor_params"]}.items():
    if sha256(path) != prior["input_hashes"][key]:
      raise ValueError(f"changed native input {key}")
  assert sha256(Path(prior["source_artifact"]["path"])) == prior["source_artifact"]["sha256"]
  with np.load(prior["source_artifact"]["path"]) as bank:
    assert np.array_equal(bank["phase_modes"], modes)
    assert np.array_equal(bank["donor_identities"], prior["donor_identities"])
  old = json.loads((ROOT / "outputs/roi_design/roi_phase_observable_seed20261004.json").read_text())
  original_rng = np.random.default_rng(prior["args"]["seed"])
  order = [int(i) for i in original_rng.permutation(len(truth_all)) if int(i) not in set(old["identities"])]
  donors = np.array(prior["donor_identities"])
  assert np.array_equal(donors, order[:28])
  noise_rng = np.random.default_rng(args.seed)
  array_dir = output_path.parent / (output_path.stem + "_arrays")
  array_dir.mkdir(exist_ok=False)
  keep = np.ones(2048, dtype=bool)  # native fit ignores keep; prediction removed
  rows, targets, target_info, noises, noise_info, replay_errors = [], [], [], [], [], []
  basis_array = np.stack([basis.acquisitions[lane] for lane in ("edit_off", "edit_on")])
  widths = np.stack([parameters["target_fwhm_hz"][donors],
      np.maximum(2.0, parameters["target_fwhm_hz"][donors] * np.array([1.15, .90, 1.10, .85, 1.05]))], axis=1)
  shares = np.stack([parameters["gaussian_share"][donors], np.full((28, 5), .65)], axis=1)
  for rank, identity in enumerate(donors):
    templates = {name: basis_array * np.array([peakshape_decay(t, widths[rank, k, j], shares[rank, k, j],
        base_lorentz_fwhm_hz=basis.base_lorentz_fwhm_hz) for j in range(5)])[None]
        for k, name in enumerate(("matched", "mismatch"))}
    base_fid = np.einsum("amt,m->at", templates["matched"], truth_all[identity])
    base_export = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in base_fid])
    base_export /= np.abs(base_export[0]).max()
    expected = np.array([source[lane][identity, 0] + 1j * source[lane][identity, 1] for lane in ("edit_off", "edit_on")])
    replay_errors.append(float(np.abs(base_export - expected).max()))
    assert replay_errors[-1] <= 2e-6
    null = rank >= 24
    p = np.array([original_rng.uniform(.25, 2), original_rng.uniform(.5, 2.5), original_rng.uniform(-.35, .35),
                  original_rng.uniform(-3, 3), 0.0 if null else original_rng.choice([-1, 1]) * original_rng.uniform(.08, .35),
                  original_rng.uniform(.01, .12)])
    b = np.zeros(2) if null else original_rng.uniform(-.05, .05, 2)
    phases = {"null": np.zeros(len(t))} if null else {"in_family": b @ modes,
                "exponential_stress": p[4] * -np.expm1(-t / p[5])}
    reference = base_fid * physical_acquisition_envelope(t, lorentz_hz=p[0], gaussian_hz=p[1],
        phase_rad=p[2], shift_hz=p[3])[None]
    reference_rms = np.sqrt(np.mean(np.abs(reference[:, t < .2]) ** 2))
    for snr in (None, 50.0, 20.0):
      sigma = 0 if snr is None else reference_rms / snr / np.sqrt(2)
      original_noise = sigma * (original_rng.normal(size=base_fid.shape) + 1j * original_rng.normal(size=base_fid.shape))
      for repetition in range(1 if snr is None else 4):
        noise = original_noise if repetition == 0 else sigma * (
            noise_rng.normal(size=base_fid.shape) + 1j * noise_rng.normal(size=base_fid.shape))
        noise_sha = hashlib.sha256(np.ascontiguousarray(noise).tobytes()).hexdigest()
        noise_index = len(noises)
        noises.append(noise)
        noise_info.append({"donor_rank": rank, "native_rms_snr": snr, "repetition": repetition,
                           "noise_sigma": float(sigma), "noise_sha256": noise_sha})
        for family, phase in phases.items():
          noisy = reference * np.exp(1j * phase)[None] + noise
          denominator = np.abs(_rescale_adc(noisy[0], basis, 2048, -4.5, -1.0)).max()
          target = noisy[:, t < .2] / denominator
          target_index = len(targets)
          targets.append(target)
          target_info.append({"donor_rank": rank, "family": family, "native_rms_snr": snr,
              "repetition": repetition, "noise_index": noise_index, "denominator": float(denominator)})
          for name in ("matched", "mismatch"):
            if repetition == 0:
              previous = [r for r in prior["donor_rows"] if r["donor_rank"] == rank and r["family"] == family
                          and r["native_rms_snr"] == snr and r["template"] == name]
              assert len(previous) == 1
              previous = previous[0]
              assert np.array_equal(previous["truth_parameters"], p)
              assert previous["noise_sha256"] == noise_sha
              fit = previous["fit"]
            else:
              fit = fit_one(templates[name], t, target, basis, "native_200ms", keep, 160, modes=modes)
              fit.pop("predicted_clean_roi")
            curve = quotient_phase(np.array(fit["parameters"])[4:] @ modes, t)
            truth_curve = quotient_phase(phase, t)
            rows.append({"identity": int(identity), "donor_rank": rank, "null": null, "family": family,
                "template": name, "native_rms_snr": snr, "repetition": repetition, "reused_old_fit": repetition == 0,
                "noise_sha256": noise_sha, "target_index": target_index, "truth_parameters": p.tolist(),
                "truth_shape_coefficients": b.tolist() if family != "exponential_stress" else None,
                "truth_curve_rad": truth_curve.tolist(),
                "phase_curve_rms_error_rad": float(np.sqrt(np.mean((curve - truth_curve) ** 2))), "fit": fit})
    print(f"[phase-consistency] donor={rank + 1}/28 saved_records={len(rows)}", flush=True)
  assert len(rows) == 936 and sum(r["reused_old_fit"] for r in rows) == 312 and len(targets) == 468
  artifact = array_dir / "native_inputs.npz"
  np.savez_compressed(artifact, targets=np.array(targets), noises=np.array(noises), basis=basis_array,
      t=t, modes=modes, widths=widths, shares=shares, donor_identities=donors, donor_labels=truth_all[donors])
  cells = phase_consistency_cells(rows, modes, t)
  summaries = phase_consistency_summary(rows, cells)
  passed = all(s["passes"] for s in summaries.values())
  result = {"run_id": output_path.stem, "status": "completed_synthetic_phase_consistency_diagnostic",
      "decision": "PASS_BOUNDED_CONSISTENCY_DIAGNOSTIC_ONLY" if passed else "FAIL_CONSISTENCY_ONLY_RESCUE",
      "args": vars(args), "source": source_receipt, "donor_identities": donors.tolist(), "rows": rows,
      "cells": cells, "summaries": summaries, "target_info": target_info, "noise_info": noise_info,
      "new_fit_count": 624, "reused_fit_count": 312, "source_replay_max_error": max(replay_errors),
      "artifact": {"path": str(artifact), "sha256": sha256(artifact)},
      "basis_metadata": {"sample_rate": basis.sample_rate, "samples": len(t), "omega": basis.omega,
          "center_ppm": basis.center_ppm, "b0_shift_ppm": basis.b0_shift_ppm,
          "base_lorentz_fwhm_hz": basis.base_lorentz_fwhm_hz},
      "input_hashes": {"prior_native": sha256(prior_path), "profile_q": sha256(ROOT / "outputs/roi_design/roi_profiled_q_seed20261005_v2.json"),
          "profile_q_verification": sha256(ROOT / "outputs/roi_design/roi_profiled_q_seed20261005_v2_verification_full.json"),
          **prior["input_hashes"]},
      "implementation_hashes": {"probe": sha256(Path(__file__)), "renderer": prior["implementation_hashes"]["renderer"],
          "spectrum": prior["implementation_hashes"]["spectrum"],
          "plan": sha256(ROOT / "experiments/2026-10-roi-physical-identifiability/phase_consistency_plan.md")},
      "elapsed_seconds": time.monotonic() - start_time,
      "boundaries": ["known-width synthetic native FIDs only; two prescribed engineering templates",
          "four null donors, not a calibrated false-positive population estimate",
          "rejection is not a zero-phase estimate; repeated fields are not independent donor n",
          "no new quantifier/ROI export/FWHM endpoint; previous source gate failures preserved",
          "no real/water/phantom data, neural training, benchmark, global-optimum or novelty claim"]}
  output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(f"[phase-consistency] decision={result['decision']} elapsed={result['elapsed_seconds']:.3f}s", flush=True)


class ComponentShapePhaseV1:
  """Unknown component damping, common phase; no true donor templates."""

  def __init__(self, generic_basis, t, modes):
    early = t < .2
    self.basis = generic_basis[..., early]
    self.t = t[early]
    self.modes = modes[:, early]
    self.lower = np.r_[np.zeros(10), -np.pi / 2, -10, -.35, -.35]
    self.upper = np.r_[np.full(10, 60.), np.pi / 2, 10, .35, .35]
    self.scale = np.r_[np.full(10, 10.), .35, 3., .1, .1]
    self.starts = [np.r_[np.full(5, l), np.full(5, g), 0., 0., b, 0.]
                   for l, g, b in ((2., 3., -.08), (5., 8., 0.), (10., 14., .08))]

  def columns(self, p):
    decay = np.exp(-np.pi * p[:5, None] * self.t[None] -
                   2 * (np.pi * p[5:10, None] * FWHM_TO_SIGMA * self.t[None]) ** 2)
    phase = np.exp(1j * (p[10] + 2 * np.pi * p[11] * self.t + p[12:] @ self.modes))
    return self.basis * decay[None] * phase[None, None]

  def fit(self, target):
    y = stacked_real(target)
    norm = np.linalg.norm(y)
    if not np.isfinite(norm) or norm <= 0:
      raise ValueError("invalid component-phase target")
    y = y / norm

    def solve(p):
      columns = self.columns(p)
      matrix = np.column_stack([stacked_real(columns[:, j]) for j in range(5)])
      scale = np.linalg.norm(matrix, axis=0)
      matrix = matrix / scale
      coeff, _ = nnls(matrix, y)
      return matrix @ coeff - y, coeff / scale

    fits = []
    for initial in self.starts:
      sol = least_squares(lambda p: solve(p)[0], initial, bounds=(self.lower, self.upper),
          x_scale=self.scale, max_nfev=160, ftol=1e-10, xtol=1e-10, gtol=1e-10)
      residual, coeff = solve(sol.x)
      fits.append({"parameters": sol.x.tolist(), "coefficients_target_l2_normalized": coeff.tolist(),
          "fractions": (coeff / coeff.sum()).tolist(), "relative_residual_norm": float(np.linalg.norm(residual)),
          "optimizer_success": bool(sol.success), "nfev": int(sol.nfev),
          "near_bound_parameter_indices": [j for j in range(14) if
              min(sol.x[j] - self.lower[j], self.upper[j] - sol.x[j]) < 1e-4]})
    fits.sort(key=lambda f: f["relative_residual_norm"])
    curves = np.array([np.array(f["parameters"])[12:] @ self.modes for f in fits])
    # Existing modes are already affine-quotiented; use explicit quotient for scoring.
    affine = np.column_stack([np.ones(len(self.t)), self.t])
    curves -= (affine @ np.linalg.lstsq(affine, curves.T, rcond=None)[0]).T
    spread = float(max(np.sqrt(np.mean((a - b) ** 2)) for a in curves for b in curves))
    return {"best": fits[0], "multistart": fits, "curve_rad": curves[0].tolist(),
            "multistart_curve_rms_spread_rad": spread}


def component_shape_phase_audit(args, output_path, start_time):
  prior_path = ROOT / "outputs/roi_design/roi_phase_consistency_seed20261006.json"
  prior = json.loads(prior_path.read_text())
  if sha256(Path(prior["artifact"]["path"])) != prior["artifact"]["sha256"]:
    raise ValueError("changed saved native consistency targets")
  for key, path in {"renderer": ROOT / "models/cyclegan/peakshape_sim.py",
                    "spectrum": ROOT / "mrsnet/spectrum.py"}.items():
    if sha256(path) != prior["implementation_hashes"][key]:
      raise ValueError(f"changed native dependency {key}")
  with np.load(prior["artifact"]["path"]) as inputs:
    bank = {k: inputs[k] for k in ("basis", "t", "modes", "targets", "donor_identities", "donor_labels")}
  native_basis = load_fida_basis_time_domain(METABOLITES)
  assert np.array_equal(bank["basis"], np.stack([native_basis.acquisitions[lane] for lane in ("edit_off", "edit_on")]))
  fitter = ComponentShapePhaseV1(bank["basis"], bank["t"], bank["modes"])
  selected = [r for r in prior["rows"] if r["repetition"] == 0 and r["template"] == "matched"]
  assert len(selected) == 156 and len({r["target_index"] for r in selected}) == 156
  array_dir = output_path.parent / (output_path.stem + "_arrays")
  array_dir.mkdir(exist_ok=False)
  rows = []
  for i, old in enumerate(selected):
    fit = fitter.fit(bank["targets"][old["target_index"]])
    curve = np.array(fit["curve_rad"])
    truth_curve = np.array(old["truth_curve_rad"])
    labels = bank["donor_labels"][old["donor_rank"]]
    truth_fractions = labels / labels.sum()
    rows.append({"identity": old["identity"], "donor_rank": old["donor_rank"], "family": old["family"],
        "null": old["null"], "native_rms_snr": old["native_rms_snr"], "target_index": old["target_index"],
        "noise_sha256": old["noise_sha256"], "truth_curve_rad": truth_curve.tolist(),
        "truth_fractions": truth_fractions.tolist(),
        "phase_curve_rms_error_rad": float(np.sqrt(np.mean((curve - truth_curve) ** 2))),
        "fraction_rmse": float(np.sqrt(np.mean((np.array(fit["best"]["fractions"]) - truth_fractions) ** 2))),
        "fit": fit})
    print(f"[component-phase] target={i + 1}/156 family={old['family']} snr={old['native_rms_snr']}", flush=True)
  summaries = {}
  for family in ("in_family", "exponential_stress", "null"):
    for snr in (None, 50., 20.):
      group = [r for r in rows if r["family"] == family and r["native_rms_snr"] == snr]
      strict = family == "in_family" and snr is None
      phase90 = float(np.quantile([r["phase_curve_rms_error_rad"] for r in group], .9))
      fraction90 = float(np.quantile([r["fraction_rmse"] for r in group], .9))
      spread90 = float(np.quantile([r["fit"]["multistart_curve_rms_spread_rad"] for r in group], .9))
      success = float(np.mean([r["fit"]["best"]["optimizer_success"] for r in group]))
      gates = {"phase_error_p90": phase90 <= (1e-4 if strict else .01),
               "fraction_rmse_p90": fraction90 <= (.0005 if strict else .01),
               "multistart_phase_spread_p90": spread90 <= (1e-4 if strict else .01),
               "optimizer_success_ge_95pct": success >= .95}
      name = family + "_" + ("clean" if snr is None else f"snr{snr:g}")
      summaries[name] = {"n": len(group), "phase_error_p90_rad": phase90,
          "fraction_rmse_p90": fraction90, "multistart_spread_p90_rad": spread90,
          "optimizer_success_fraction": success, "gate": gates, "passes": all(gates.values())}
  artifact = array_dir / "fitted_observables.npz"
  np.savez_compressed(artifact, parameters=np.array([r["fit"]["best"]["parameters"] for r in rows]),
      fractions=np.array([r["fit"]["best"]["fractions"] for r in rows]),
      curves=np.array([r["fit"]["curve_rad"] for r in rows]), target_indices=np.array([r["target_index"] for r in rows]))
  passed = all(s["passes"] for s in summaries.values())
  result = {"run_id": output_path.stem, "status": "completed_unknown_component_shape_shared_phase_diagnostic",
      "decision": "PASS_UNKNOWN_SHAPE_PHASE_SYNTHETIC_ONLY" if passed else "FAIL_UNKNOWN_SHAPE_PHASE_GATE",
      "args": vars(args), "rows": rows, "summaries": summaries,
      "parameter_order": [f"extra_lorentz_{m}_hz" for m in METABOLITES] + [f"gaussian_{m}_hz" for m in METABOLITES] +
          ["phase_rad", "shift_hz", "shape_mode1_rad", "shape_mode2_rad"],
      "fitter_input_contract": ["generic native component basis", "fixed time/phase modes", "paired native target only"],
      "prior": {"path": str(prior_path), "sha256": sha256(prior_path)}, "native_input_artifact": prior["artifact"],
      "artifact": {"path": str(artifact), "sha256": sha256(artifact)},
      "implementation_hashes": {"probe": sha256(Path(__file__)), "renderer": prior["implementation_hashes"]["renderer"],
          "spectrum": prior["implementation_hashes"]["spectrum"],
          "plan": sha256(ROOT / "experiments/2026-10-roi-physical-identifiability/component_shape_phase_plan.md")},
      "elapsed_seconds": time.monotonic() - start_time,
      "boundaries": ["single repetition0 only; all156 targets, no outcome selection or zero imputation",
          "component/shared damping absorbed in total effective widths; no mechanistic width decomposition",
          "known-width assumption removed, but generic basis and true functional family remain optimistic",
          "no new Q/export/real data/neural training; original NAA/source gates unchanged",
          "synthetic pass permits TRAIN-only model-expression planning, not source/benchmark acceptance"]}
  output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(f"[component-phase] decision={result['decision']} elapsed={result['elapsed_seconds']:.3f}s", flush=True)


def linewidth_cache_probe(output_path):
  """One frozen clean-source necessary gate; no A1 donors or true widths to Q."""
  from dataclasses import replace
  from mrsnet.basis import Basis
  from mrsnet.cfg import Cfg
  from mrsnet.dataset import Dataset
  from models.cyclegan.peakshape_sim import identity_peakshape_parameters, render_megapress_batch
  from models.cyclegan.GAN_check.analysis.audit_ppm_roi_mask_norm import (
      difference, pack, _build_roi_mask,
  )
  from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import measure_fwhm_ppm

  plan = ROOT / "experiments/2026-10-roi-learned-perturbation-design/nonzero_probe_plan.md"
  prior_path = ROOT / "outputs/roi_design/roi_randomization_identity_20261004_v1/summary.json"
  if sha256(prior_path) != "b8d545f90cbee728872974ba688af1e82a6f527efd8fe555e92d2645cad7863d":
    raise ValueError("changed original cache-replay receipt")
  prior = json.loads(prior_path.read_text())
  for path, digest in prior["input_sha256"].items():
    if sha256(Path(path)) != digest:
      raise ValueError(f"changed production input: {path}")
  if output_path.exists() or output_path.with_suffix(".npz").exists():
    raise FileExistsError("refuse to overwrite nonzero probe products")
  if not output_path.resolve().is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("probe products belong under outputs/")
  manifest_path = ROOT / "outputs/nuisance_invariance/view_bank_k2_seed20260929.json"
  manifest = json.loads(manifest_path.read_text())
  Cfg.init(str(ROOT / "mrsnet.py"))
  ds = Dataset.load(manifest["sim_path"], force_clean=True)
  n = len(ds.spectra)
  # Original shuffled round-robin fold assignment, without importing a route.
  assignments = np.empty(n, np.int16)
  assignments[np.random.default_rng(20260929).permutation(n)] = np.arange(n) % 5
  eligible = np.flatnonzero((assignments != 0) & (np.arange(n) >= 32))
  ids = np.random.default_rng(20261005).permutation(eligible)[:12]
  truth = np.array([[ds.concentrations[i][m] for m in METABOLITES] for i in ids])
  ds.spectra = [ds.spectra[i] for i in ids]
  ds.concentrations = [ds.concentrations[i] for i in ids]
  raw, _ = ds.export(metabolites=METABOLITES, acquisitions=["edit_off", "edit_on"],
                    datatype=["imaginary", "real"], n_fft_pts=2048, norm="sum", normalise=False)
  clean, labels = ds.export(metabolites=METABOLITES, acquisitions=["edit_off", "edit_on"],
                      datatype=["imaginary", "real"], n_fft_pts=2048, norm="sum", normalise=True)
  raw, clean = np.asarray(raw, np.float32), np.asarray(clean, np.float32)
  base = load_fida_basis_time_domain(METABOLITES)
  obj = Basis(metabolites=METABOLITES, source="fid-a-2d", manufacturer="siemens", omega=123.23,
              linewidth=2.0, pulse_sequence="megapress", sample_rate=2000, samples=4096).setup(
                  Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])
  acqs = ["edit_off", "edit_on"]
  base = replace(base, acquisitions={a: np.array([obj.spectra[m][a].get_t()[0] for m in METABOLITES]) for a in acqs})
  templates = np.stack([base.acquisitions[a] for a in acqs])
  t = np.arange(templates.shape[-1]) / base.sample_rate
  modes, _ = phase_function_modes(t)
  checker = ComponentShapePhaseV1(templates, t, modes)
  params = identity_peakshape_parameters(1, 5)
  params["target_fwhm_hz"][0] = 2 + 2 * COMPONENT_SCALES
  decays = np.array([peakshape_decay(t, params["target_fwhm_hz"][0, j], .65) for j in range(5)])
  shaped = templates * decays[None]
  widths_true = params["target_fwhm_hz"][0].tolist()
  roi = _build_roi_mask(2048, "3.95:3.65,3.35:2.85,2.55:1.80")
  ppm = np.linspace(-4.5, -1, 2048)
  rows, exports, targets, coordinates = [], [], [], []
  replay_checks = []
  start = time.monotonic()

  def add_fit(i, arm, target, expected):
    fitted = checker.fit(target[:, :400])
    best = np.array(fitted["best"]["fractions"])
    all_fractions = np.array([f["fractions"] for f in fitted["multistart"]])
    spread = float(np.max(np.sqrt(np.mean((all_fractions[:, None] - all_fractions[None]) ** 2, axis=-1))))
    rows.append({"identity": int(ids[i]), "group": "calibration" if i < 4 else "evaluation", "arm": arm,
                 "truth_fractions": expected.tolist(), "fraction_error": (best - expected).tolist(),
                 "spread_rmse": spread, "fit": fitted, "target_index": len(targets)})
    targets.append(target[:, :400])
    print(f"[linewidth-cache] id={ids[i]} arm={arm} max_fraction_error={np.max(np.abs(best-expected)):.3g}", flush=True)

  for i, row in enumerate(ds.spectra):
    off, on = row["edit_off"], row["edit_on"]
    coords = {key: float(getattr(off, key)) for key in ("sample_rate", "omega", "center_ppm", "b0_shift_ppm")}
    if any(getattr(off, k) != getattr(on, k) for k in coords):
      raise ValueError("unpaired source metadata")
    coordinates.append(coords)
    local = replace(base, **coords)
    native = np.einsum("amt,m->at", templates, truth[i])
    native_shaped = np.einsum("amt,m->at", shaped, truth[i])
    ident = identity_peakshape_parameters(1, 5)
    rendered_raw = pack(render_megapress_batch(truth[[i]], local, ident, normalise=False), acqs)[0]
    rendered_clean = pack(render_megapress_batch(truth[[i]], local, ident, normalise=True), acqs)[0]
    replay_checks.append({"raw": difference(rendered_raw, raw[i]), "clean": difference(rendered_clean, clean[i])})
    expected = truth[i] / truth[i].sum()
    add_fit(i, "original", native, expected)
    if i < 4:
      add_fit(i, "known_nuisance_null", .4 * native * np.exp(1j*(np.deg2rad(20) + 2*np.pi*.5*t)), expected)
      for j, name in ((1, "GABA"), (4, "NAA")):
        c = truth[i].copy(); c[j] *= 1.2
        add_fit(i, name + "_amplitude_positive", np.einsum("amt,m->at", templates, c), c/c.sum())
    else:
      add_fit(i, "nonzero_linewidth", native_shaped, expected)
      exported = pack(render_megapress_batch(truth[[i]], local, params, normalise=True), acqs)[0]
      exported_raw = pack(render_megapress_batch(truth[[i]], local, params, normalise=False), acqs)[0]
      # Separate optimistic linear check on actual normalized full/ROI exports.
      # Known-shape columns are explicit; never call this blind recovery.
      component_columns = np.array([[ _rescale_adc(shaped[a,j], local, 2048, -4.5, -1)
                                      for j in range(5)] for a in range(2)])
      target = exported[:,1] + 1j * exported[:,0]
      oracle = {}
      for name, mask in (("full", np.ones(2048, bool)), ("roi", roi)):
        matrix = np.column_stack([stacked_real(component_columns[:,j,mask]) for j in range(5)])
        norms = np.linalg.norm(matrix, axis=0)
        coeff = nnls(matrix/norms, stacked_real(target[:,mask]))[0] / norms
        oracle[name] = (coeff/coeff.sum()).tolist()
      mag_before = np.sqrt(np.sum(clean[i,0]**2, axis=0))
      mag_after = np.sqrt(np.sum(exported[0]**2, axis=0))
      fwhm = {m: {"before": measure_fwhm_ppm(mag_before, ppm, p, .10),
                   "after": measure_fwhm_ppm(mag_after, ppm, p, .10)} for m,p in (("Cr",3.03),("NAA",2.01))}
      for item in fwhm.values():
        for key,v in item.items():
          if not np.isfinite(v): item[key] = None
      exports.append({"identity": int(ids[i]), "truth_fractions": expected.tolist(), "oracle_fractions": oracle,
                      "nonroi_normalized_rms_change": float(np.sqrt(np.mean((exported[...,~roi]-clean[i][...,~roi])**2))),
                      "nonroi_raw_relative_rms_change": float(np.linalg.norm(exported_raw[...,~roi]-raw[i][...,~roi])/np.linalg.norm(raw[i][...,~roi])),
                      "off_max_after_over_before": float(np.max(np.linalg.norm(exported_raw[0],axis=0))/np.max(np.linalg.norm(raw[i,0],axis=0))),
                      "fwhm_ppm": fwhm})
  by_arm = {}
  for arm in sorted({r["arm"] for r in rows}):
    group = [r for r in rows if r["arm"]==arm]
    errors = np.abs(np.array([r["fraction_error"] for r in group]))
    by_arm[arm] = {"n": len(group), "max_abs_by_metabolite": dict(zip(METABOLITES, errors.max(axis=0).tolist())),
                   "mae_by_metabolite": dict(zip(METABOLITES, errors.mean(axis=0).tolist())),
                   "max_multistart_spread": max(r["spread_rmse"] for r in group),
                   "all_optimizer_success": all(r["fit"]["best"]["optimizer_success"] for r in group)}
    by_arm[arm]["passes"] = bool(errors.max() <= .005 and by_arm[arm]["max_multistart_spread"] <= .005 and by_arm[arm]["all_optimizer_success"])
  positive = {}
  for name in ("GABA", "NAA"):
    checks = []
    for i in range(4):
      original = next(r for r in rows if r["identity"]==int(ids[i]) and r["arm"]=="original")
      changed = next(r for r in rows if r["identity"]==int(ids[i]) and r["arm"]==name+"_amplitude_positive")
      measured = np.array(changed["fit"]["best"]["fractions"]) - original["fit"]["best"]["fractions"]
      reference = np.array(changed["truth_fractions"]) - original["truth_fractions"]
      checks.append({"identity": int(ids[i]), "measured_change": measured.tolist(), "expected_change": reference.tolist(),
                     "passes": bool(np.max(np.abs(measured-reference))<=.005 and measured[METABOLITES.index(name)]>0)})
    positive[name] = checks
  calibration_pass = all(by_arm[a]["passes"] for a in by_arm if a != "nonzero_linewidth") and all(r["passes"] for values in positive.values() for r in values)
  oracle_pass = all(np.max(np.abs(np.array(values)-r["truth_fractions"]))<=.005 for r in exports for values in r["oracle_fractions"].values())
  replay_pass = all(r["raw"]["relative_rms"]<=1e-6 and r["clean"]["max_abs"]<=1e-6 for r in replay_checks)
  passed = bool(calibration_pass and oracle_pass and replay_pass and by_arm["nonzero_linewidth"]["passes"])
  result = {"run_id": output_path.stem, "decision": "PASS_CLEAN_SYNTHETIC_NECESSARY_ONLY" if passed else "HOLD_NONZERO_SOURCE",
            "cohort": {"source_rows": n, "ids": ids.tolist(), "calibration_ids": ids[:4].tolist(), "evaluation_ids": ids[4:].tolist(), "fold":0,"TRAIN_only":True},
            "recipe": {"target_fwhm_hz": widths_true, "gaussian_share":.65, "one_dose_no_search":True},
            "gate": {"calibration": bool(calibration_pass), "oracle_full_roi": bool(oracle_pass), "identity_replay": bool(replay_pass), "nonzero_blind_native":by_arm["nonzero_linewidth"]["passes"]},
            "rows": rows, "by_arm": by_arm, "positive_controls": positive, "export_checks": exports,
            "source_coordinates": coordinates, "replay_checks": replay_checks, "threshold": .005,
            "prior": {"path":str(prior_path),"sha256":sha256(prior_path)}, "input_sha256":prior["input_sha256"],
            "implementation_sha256": {str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__), plan, ROOT/"models/cyclegan/peakshape_sim.py", ROOT/"mrsnet/spectrum.py")},
            "basis_array_sha256":hashlib.sha256(templates.tobytes()).hexdigest(), "elapsed_seconds":time.monotonic()-start,
            "boundaries":["blind native200ms fit, known functional family; no true widths/concentrations supplied",
                          "known-shape full/ROI inverse is oracle necessary check, not blind inverse",
                          "noiseless small TRAIN cohort only; NAA missing FWHM remains missing; prior noisy/Q gates unchanged",
                          "no all10000 certificate, learned generator, MRSNet training/benchmark or efficacy claim"]}
  output_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(output_path.with_suffix(".npz"), targets=np.array(targets), basis=templates, t=t, modes=modes,
                      truth=truth, clean=clean, raw=raw, ids=ids)
  result["array_sha256"] = sha256(output_path.with_suffix(".npz"))
  output_path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
  print(f"[linewidth-cache] {result['decision']} gate={result['gate']}", flush=True)


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--model", choices=("physical", "phase_observable"), default="physical")
  ap.add_argument("--linewidth_cache_probe", action="store_true", help="Frozen clean nonzero linewidth/cache protection check; no A1 or real data")
  ap.add_argument("--native_export_safety", action="store_true", help="Disjoint-donor phase-only SIM export and fixed Q/FWHM safety")
  ap.add_argument("--phase_gauge_attribution", action="store_true", help="Frozen same-bank curvature/affine counterfactuals; no refitting")
  ap.add_argument("--q_nuisance_calibration", action="store_true", help="Known global phase/frequency and inverse controls; frozen Q unchanged")
  ap.add_argument("--profiled_q_audit", action="store_true", help="Separate nuisance-profile Q calibration, then gated original ROI audit")
  ap.add_argument("--profiled_q_workers", type=int, default=1, help="Local CPU workers only; same deterministic profile fits")
  ap.add_argument("--phase_consistency_audit", action="store_true", help="Same-bank phase cross-template/repeat diagnostic; no Q or export")
  ap.add_argument("--component_shape_phase_audit", action="store_true", help="Unknown-component broadening/shared phase; same saved targets")
  ap.add_argument("--n_recipients", type=int, default=128)
  ap.add_argument("--n_null_recipients", type=int, default=32)
  ap.add_argument("--source", default="outputs/roi_design/peakshape_sim_a1_seed3101.joblib")
  ap.add_argument("--n_samples", type=int, default=24)
  ap.add_argument("--n_null", type=int, default=4)
  ap.add_argument("--seed", type=int, default=20261003)
  ap.add_argument("--max_nfev", type=int, default=160)
  ap.add_argument("--snrs", default="inf,50,20")
  ap.add_argument("--output", default="outputs/roi_design/roi_physical_identifiability_seed20261003.json")
  args = ap.parse_args()
  if args.linewidth_cache_probe:
    if any((args.native_export_safety, args.phase_gauge_attribution, args.q_nuisance_calibration,
            args.profiled_q_audit, args.phase_consistency_audit, args.component_shape_phase_audit)):
      ap.error("linewidth cache probe cannot be combined with other audit modes")
    linewidth_cache_probe(ROOT / args.output)
    return
  if args.component_shape_phase_audit:
    if (args.model != "phase_observable" or args.seed != 20261006 or args.max_nfev != 160 or
        args.native_export_safety or args.phase_gauge_attribution or args.q_nuisance_calibration or args.profiled_q_audit or args.phase_consistency_audit or
        "roi_component_shape_phase" not in args.output or not (ROOT / args.output).resolve().is_relative_to((ROOT / "outputs").resolve())):
      raise ValueError("component phase requires frozen settings, distinct output and no competing modes")
    for path, expected in {
        "experiments/2026-10-roi-physical-identifiability/component_shape_phase_plan.md": "40846aa6693cdbc9e973ed95b7fc5f99cb678af608534e1b286720f3f5e3508f",
        "outputs/roi_design/roi_phase_consistency_seed20261006.json": "f10bd08b6ad1cf97e1a09afe889f565abaa39bf341c8b6ab030627599b1b3d6d",
        "outputs/roi_design/roi_phase_consistency_seed20261006_verification.json": "2a046dfe7aea772efb68aacd98564fd243c2ef41dd24e0deb602df93212dd783"}.items():
      if sha256(ROOT / path) != expected:
        raise ValueError(f"changed component-phase checkpoint {path}")
  if args.phase_consistency_audit:
    if (args.model != "phase_observable" or args.seed != 20261006 or args.max_nfev != 160 or
        args.n_samples != 24 or args.n_null != 4 or args.snrs != "inf,50,20" or
        args.native_export_safety or args.phase_gauge_attribution or args.q_nuisance_calibration or args.profiled_q_audit or args.component_shape_phase_audit or
        "roi_phase_consistency" not in args.output or not (ROOT / args.output).resolve().is_relative_to((ROOT / "outputs").resolve())):
      raise ValueError("phase consistency requires its frozen settings, separate output and no other audit mode")
    for path, expected in {
        "experiments/2026-10-roi-physical-identifiability/phase_consistency_plan.md": "8150e99626174478089d9ff59382e28455c03ffb2395d0886335a6241ae733ac",
        "outputs/roi_design/roi_native_export_safety_seed20261005.json": "b471f91a60c81a7777b59ec3edd76090e954a85f014fdeb5024bf6dde3a7ca62",
        "outputs/roi_design/roi_profiled_q_seed20261005_v2.json": "39e771e7d494bb68d0e2d6d3b3a0b3b4c03ed7a30a1e2b6ee40f6a7f997920fa",
        "outputs/roi_design/roi_profiled_q_seed20261005_v2_verification_full.json": "f6d85b3457fb4a28caf1f2ff2332340d90797260e0e1d25d444c1e7f58ab89a7",
        "outputs/roi_design/roi_phase_observable_seed20261004.json": "b65fe3376798e7c70ec4ebd1649c8f52c31b49018a530e1e76c370760dfe986d"}.items():
      if sha256(ROOT / path) != expected:
        raise ValueError(f"changed consistency checkpoint {path}")
  if args.profiled_q_audit:
    if args.profiled_q_workers < 1 or args.profiled_q_workers > 8:
      raise ValueError("profile Q workers must be between1 and8")
    if args.native_export_safety or args.phase_gauge_attribution or args.q_nuisance_calibration or args.model != "phase_observable" or "roi_profiled_q" not in args.output:
      raise ValueError("profile Q audit needs a separate output and no other audit mode")
    for path, expected in {
        "experiments/2026-10-roi-physical-identifiability/profiled_q_plan.md": "a291c5b14f32fa86ca53f38a2a523d1ff81c888e3a3f6b3780ca518c9ddac7db",
        "outputs/roi_design/roi_q_nuisance_calibration_seed20261005.json": "4bca9d4482d84d5d240add4685e04f155e4ff45795f16b53e9e90093d3c3f6c3",
        "outputs/roi_design/roi_q_nuisance_calibration_seed20261005_verification.json": "d8f31054a3c35bfc040125ad9ee8dac757a8bf35ed8ad354b9fcf40f4f8edf03",
        "outputs/roi_design/roi_q_nuisance_calibration_script.py": "d649847c894df62c5382048d585667f7cb5771dd2a613a877260b978b4bb93a2"}.items():
      if sha256(ROOT / path) != expected:
        raise ValueError(f"changed profile Q checkpoint: {path}")
  if args.q_nuisance_calibration:
    if args.native_export_safety or args.phase_gauge_attribution or args.model != "phase_observable" or "roi_q_nuisance_calibration" not in args.output:
      raise ValueError("Q calibration requires phase_observable and a distinct output; no safety/gauge refit")
    frozen_files = {
        "experiments/2026-10-roi-physical-identifiability/q_nuisance_calibration_plan.md": "c24eb819b2d3754dab389a556f827430d2bc1a39a6c1ba8c6b82a19480135436",
        "outputs/roi_design/roi_phase_gauge_attribution_seed20261005.json": "4f2e452e608e9f4fbe026e550fe5f053f86bc01606ef1af2905a408ded59c3bd",
        "outputs/roi_design/roi_phase_gauge_attribution_seed20261005_verification.json": "77c55ea85454ed60bb493c1a20e19dc8a97fd920df47db580dd0e75e99da7adc",
        "outputs/roi_design/roi_phase_gauge_attribution_script.py": "a63ef695f91ac423d7c0b4e590b794f1696297162431bc359cd5a773c35b173a"}
    for path, expected in frozen_files.items():
      if sha256(ROOT / path) != expected:
        raise ValueError(f"changed calibration checkpoint: {path}")
  if args.phase_gauge_attribution:
    if args.native_export_safety or args.model != "phase_observable" or "roi_phase_gauge_attribution" not in args.output:
      raise ValueError("gauge attribution requires phase_observable and a distinct output, not a safety refit")
  if args.n_samples < 2 or args.n_null < 1 or args.max_nfev < 1:
    raise ValueError("invalid audit sizes")
  if args.native_export_safety and (args.model != "phase_observable" or args.n_recipients < 2 or args.n_null_recipients < 2):
    raise ValueError("native export safety requires phase_observable and at least2 recipients per group")
  if args.native_export_safety and "roi_native_export_safety" not in args.output:
    raise ValueError("use a distinct roi_native_export_safety output receipt")
  if args.model == "phase_observable" and "roi_physical_identifiability_seed" in args.output:
    raise ValueError("use a distinct phase-observable output; preserve original physical receipts")
  output_path = ROOT / args.output
  if output_path.exists():
    raise FileExistsError(f"refuse to overwrite {output_path}")
  start_time = time.monotonic()
  if args.component_shape_phase_audit:
    component_shape_phase_audit(args, output_path, start_time)
    return
  source_path = ROOT / args.source
  summary_path = source_path.with_suffix(".summary.json")
  source_summary = json.loads(summary_path.read_text())
  recipe = source_summary["args"]
  truth_all = load_truth(ROOT / recipe["sim_dir"], METABOLITES)
  nuisance, _, _ = sample_empirical_params(
      ROOT / recipe["donor_params"], truth_all, METABOLITES, "stratified",
      recipe["assignment_seed"], 32, 150, 0.357473843547298,
  )
  parameters = sample_peakshape_parameters(
      nuisance[:, 0], COMPONENT_SCALES, seed=recipe["peakshape_seed"],
      bin_hz=3.5 * 123.23 / 2048, component_log_sd=recipe["component_log_sd"],
      gaussian_share_range=(recipe["gaussian_share_lo"], recipe["gaussian_share_hi"]),
      double_voigt=False,
  )
  source, verified_source = load_peakshape_source(source_path, target_len=2048, expected_count=10000)
  if verified_source["sha256"] != source_summary["output_sha256"]:
    raise ValueError("A1 source does not match its export receipt")
  for key, path in [("info_joblib", ROOT / recipe["sim_dir"] / "info.joblib"),
                    ("donor_params", ROOT / recipe["donor_params"])]:
    if sha256(path) != source_summary["input_sha256"][key]:
      raise ValueError(f"changed A1 input: {key}")
  basis = load_fida_basis_time_domain(METABOLITES)
  t = np.arange(basis.acquisitions["edit_off"].shape[1]) / basis.sample_rate
  modes, mode_receipt = phase_function_modes(t) if args.model == "phase_observable" else (None, None)
  if args.phase_consistency_audit:
    phase_consistency_audit(args, source, verified_source, recipe, truth_all,
                            parameters, basis, t, modes, output_path, start_time)
    return
  if args.phase_gauge_attribution or args.q_nuisance_calibration or args.profiled_q_audit:
    phase_gauge_attribution(args, source, verified_source, recipe, truth_all,
                            parameters, basis, t, output_path, start_time)
    return
  if args.native_export_safety:
    native_export_safety(args, source, verified_source, recipe, truth_all,
                         parameters, basis, t, modes, mode_receipt, output_path, start_time)
    return
  ppm = np.linspace(4.5, 1.0, 2048)
  keep = ((ppm >= 3.65) & (ppm <= 3.95)) | ((ppm >= 2.85) & (ppm <= 3.35)) | ((ppm >= 1.80) & (ppm <= 2.55))
  rng = np.random.default_rng(args.seed)
  # One new identity bank for this synthetic audit. It is not a new real holdout.
  identities = rng.permutation(len(truth_all))[:args.n_samples + args.n_null]
  snrs = [float(s) for s in args.snrs.split(",")]
  rows = []
  source_errors = []
  for position, identity in enumerate(identities):
    decays = np.array([peakshape_decay(
        t, parameters["target_fwhm_hz"][identity, j],
        parameters["gaussian_share"][identity, j],
        base_lorentz_fwhm_hz=basis.base_lorentz_fwhm_hz,
    ) for j in range(5)])
    templates = np.stack([basis.acquisitions[lane] * decays for lane in ("edit_off", "edit_on")])
    c = truth_all[identity]
    base_fid = np.einsum("amt,m->at", templates, c)
    base_export = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in base_fid])
    denom = np.abs(base_export[0]).max()
    base_export /= denom
    source_complex = np.array([source[lane][identity, 0] + 1j * source[lane][identity, 1]
                               for lane in ("edit_off", "edit_on")])
    source_errors.append(float(np.abs(base_export - source_complex).max()))
    if source_errors[-1] > 2e-6:
      raise ValueError(f"A1 native replay mismatch: {source_errors[-1]}")
    null = position >= args.n_samples
    truth_p = np.array([
        rng.uniform(0.25, 2.0), rng.uniform(0.5, 2.5),
        rng.uniform(-0.35, 0.35), rng.uniform(-3.0, 3.0),
        0.0 if null else rng.choice([-1, 1]) * rng.uniform(0.08, 0.35),
        rng.uniform(0.01, 0.12),
    ])
    encoded = truth_p.copy()
    encoded[-1] = np.log(encoded[-1])
    if modes is None:
      families = {"physical": (None, base_fid * envelope(t, encoded)[None])}
    elif null:
      shape_p = np.r_[truth_p[:4], 0.0, 0.0]
      families = {"null": (np.zeros(len(t)), base_fid * phase_observable_envelope(t, shape_p, modes)[None])}
    else:
      shape_p = np.r_[truth_p[:4], rng.uniform(-.05, .05, 2)]
      families = {
          "in_family": (shape_p[4:] @ modes, base_fid * phase_observable_envelope(t, shape_p, modes)[None]),
          "exponential_stress": (truth_p[4] * -np.expm1(-t / truth_p[5]), base_fid * envelope(t, encoded)[None]),
      }
    # Both phase families share the same nuisance/identity/noise draw.
    rms = np.sqrt(np.mean(np.abs(next(iter(families.values()))[1][:, :int(0.2 * basis.sample_rate)]) ** 2))
    for snr in snrs:
      noise_sigma = 0.0 if np.isinf(snr) else rms / snr / np.sqrt(2)
      noise = noise_sigma * (rng.normal(size=base_fid.shape) + 1j * rng.normal(size=base_fid.shape))
      for family, (true_curve, signal) in families.items():
        noisy = signal + noise
        # Actual shared noisy OFF denominator, not identity-source max.
        export = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in noisy])
        shared_denom = np.abs(export[0]).max()
        if modes is not None:
          clean_export = np.array([_rescale_adc(lane, basis, 2048, -4.5, -1.0) for lane in signal])
          clean_export /= np.abs(clean_export[0]).max()
        for kind in ("native_200ms", "export_roi"):
          target = (noisy[:, :int(0.2 * basis.sample_rate)] if kind == "native_200ms"
                    else export[:, keep]) / shared_denom
          fit = fit_one(templates, t, target, basis, kind, keep, args.max_nfev, modes=modes)
          row = {
              "identity": int(identity), "null_eddy_control": null,
              "observation": kind, "native_early_complex_rms_snr": None if np.isinf(snr) else snr,
              "truth_parameters": truth_p.tolist(),
              "truth_fractions": (c / c.sum()).tolist(), "fit": fit,
          }
          if modes is not None:
            truth_curve = quotient_phase(true_curve, t)
            difference = np.asarray(fit["nonlinear_phase_curve_rad"]) - truth_curve
            prediction = fit.pop("predicted_clean_roi")
            truth_roi = clean_export[:, keep]
            row.update({"family": family, "truth_nonlinear_phase_curve_rad": truth_curve.tolist(),
                "truth_shape_coefficients": shape_p[4:].tolist() if family != "exponential_stress" else None,
                "phase_curve_rms_error_rad": float(np.sqrt(np.mean(difference ** 2))),
                "phase_curve_max_error_rad": float(np.max(np.abs(difference))),
                "fraction_rmse": float(np.sqrt(np.mean((np.asarray(fit["fractions"]) - c / c.sum()) ** 2))),
                "clean_roi_prediction_relative_l2": float(np.linalg.norm(prediction - truth_roi) / np.linalg.norm(truth_roi)),
                "extra_L_error_hz": abs(fit["parameters"][0] - truth_p[0]),
                "extra_G_error_hz": abs(fit["parameters"][1] - truth_p[1]),
                "clean_roi_prediction_sha256": hashlib.sha256(np.ascontiguousarray(prediction).tobytes()).hexdigest(),
                "noise_array_sha256": hashlib.sha256(np.ascontiguousarray(noise).tobytes()).hexdigest()})
          rows.append(row)
      print(f"[physical-id] identity={position + 1}/{len(identities)} snr={snr} null={null}", flush=True)
  if modes is not None:
    summaries = {}
    for family in ("in_family", "exponential_stress"):
      for kind in ("native_200ms", "export_roi"):
        for snr in snrs:
          label = "clean" if np.isinf(snr) else f"snr{snr:g}"
          selected = [r for r in rows if r["family"] == family and r["observation"] == kind and
                      r["native_early_complex_rms_snr"] == (None if np.isinf(snr) else snr)]
          summaries[f"{family}_{kind}_{label}"] = summarise_phase(selected, family == "in_family" and np.isinf(snr))
    null_summary = {}
    for kind in ("native_200ms", "export_roi"):
      selected = [r for r in rows if r["family"] == "null" and r["observation"] == kind]
      metrics = {key: float(np.quantile([r[key] for r in selected], .9)) for key in (
          "phase_curve_rms_error_rad", "fraction_rmse", "clean_roi_prediction_relative_l2")}
      gates = {key: value <= limit for (key, value), limit in zip(metrics.items(), [.01, .01, .02])}
      null_summary[kind] = {"n": len(selected), "p90": metrics, "gate": gates, "passes": all(gates.values())}
    gate = {key: value["passes"] for key, value in summaries.items()}
    gate.update({key + "_null": value["passes"] for key, value in null_summary.items()})
    result = {
        "run_id": output_path.stem, "status": "synthetic_shared_phase_observable", "args": vars(args),
        "decision": "PASS_SYNTHETIC_PHASE_OBSERVABLE_ONLY" if all(gate.values()) else "FAIL_PHASE_OBSERVABLE_GATE",
        "parameter_order": NAMES[:4] + ["shape_mode1_rad", "shape_mode2_rad"],
        "model": "shared damping * exp(i*(phi+2*pi*f*t+b1*h1(t)+b2*h2(t)))",
        "modes": mode_receipt, "mode_array_sha256": hashlib.sha256(np.ascontiguousarray(modes).tobytes()).hexdigest(),
        "source": verified_source, "source_replay_max_absolute_error": max(source_errors),
        "identities": identities.tolist(), "rows": rows, "summaries": summaries, "null_controls": null_summary, "gate": gate,
        "input_hashes": {"source_summary": sha256(summary_path), "donor_params": sha256(ROOT / recipe["donor_params"]),
                         "info_joblib": sha256(ROOT / recipe["sim_dir"] / "info.joblib")},
        "basis": {"sample_rate": basis.sample_rate, "samples": len(t),
                  "array_sha256": {lane: hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest() for lane, z in basis.acquisitions.items()}},
        "implementation_hashes": {"probe": sha256(Path(__file__)), "renderer": sha256(ROOT / "models/cyclegan/peakshape_sim.py"),
                                  "spectrum": sha256(ROOT / "mrsnet/spectrum.py"),
                                  "plan": sha256(ROOT / "experiments/2026-10-roi-physical-identifiability/phase_observable_plan.md")},
        "elapsed_seconds": time.monotonic() - start_time,
        "boundaries": ["no BigGABA/water/held-out spectral arrays; no neural training or downstream evaluation",
                       "known component widths; optimistic necessary synthetic gate, not real-template validation",
                       "no clinical SNR, calibrated uncertainty intervals or claim of eddy parameter identifiability",
                       "curve/fraction recovery is not independent SIM Q/FWHM safety or real ROI realism"],
        "allowed_next_action": "One bounded TRAIN-only model-expression/fit feasibility test; independent source gates still required."
            if all(gate.values()) else "Inspect failed curve/representation/prediction metrics; do not tune rank/prior/gates or infer all ROI models closed.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"[phase-observable] decision={result['decision']} gate={gate}", flush=True)
    print(f"[phase-observable] wrote {output_path}", flush=True)
    return
  summaries = {}
  for kind in ("native_200ms", "export_roi"):
    for snr in snrs:
      label = "clean" if np.isinf(snr) else f"snr{snr:g}"
      selected = [r for r in rows if r["observation"] == kind
                  and not r["null_eddy_control"] and
                  r["native_early_complex_rms_snr"] == (None if np.isinf(snr) else snr)]
      summaries[f"{kind}_{label}"] = summarise(selected, np.isinf(snr))
  null_rows = [r for r in rows if r["null_eddy_control"]]
  null_summary = {}
  for kind in ("native_200ms", "export_roi"):
    selected = [r for r in null_rows if r["observation"] == kind]
    amplitude = np.abs([r["fit"]["parameters"][4] for r in selected])
    null_summary[kind] = {
        "n": len(selected), "abs_eddy_amplitude_rad_p90": float(np.quantile(amplitude, 0.9)),
        "tau_excluded_from_gate_because_A_is_zero": True,
        "passes_amplitude_le_0p05": bool(np.quantile(amplitude, 0.9) <= 0.05),
    }
  gate = {key: s["passes"] for key, s in summaries.items()}
  gate.update({f"{key}_null_amplitude": s["passes_amplitude_le_0p05"] for key, s in null_summary.items()})
  result = {
      "status": "synthetic_paired_physical_identifiability", "args": vars(args),
      "decision": "PASS_SYNTHETIC_ONLY" if all(gate.values()) else "FAIL_IDENTIFIABILITY",
      "parameter_order": NAMES,
      "model": "shared exp(-pi*L*t-2*(pi*G*FWHM_TO_SIGMA*t)^2) * exp(i*(phi+2*pi*f*t+A*(1-exp(-t/tau))))",
      "measurement_notes": [
          "native FIDs reproduced using A1 component widths; no cropped-spectrum IFFT",
          "unknown shared nonnegative concentration coefficients profiled by NNLS",
          "known A1 component templates: optimistic necessary gate, not real-data validation",
          "white noise injected before export; ROI noise is correlated by zero filling; ordinary least squares used",
          "SNR defined by complex RMS in first 200ms, not clinical peak SNR",
          "zero amplitude makes tau structurally unidentifiable; do not gate or interpret null tau",
      ],
      "source": verified_source,
      "source_replay_max_absolute_error": max(source_errors),
      "basis": {"sample_rate": basis.sample_rate, "samples": len(t),
                "omega": basis.omega, "center_ppm": basis.center_ppm,
                "b0_shift_ppm": basis.b0_shift_ppm,
                "array_sha256": {lane: hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
                                 for lane, z in basis.acquisitions.items()}},
      "input_hashes": {"source_summary": sha256(summary_path),
                       "donor_params": sha256(ROOT / recipe["donor_params"]),
                       "info_joblib": sha256(ROOT / recipe["sim_dir"] / "info.joblib")},
      "implementation_hashes": {"probe": sha256(Path(__file__)),
                                "renderer": sha256(ROOT / "models/cyclegan/peakshape_sim.py"),
                                "spectrum": sha256(ROOT / "mrsnet/spectrum.py")},
      "identities": identities.tolist(), "summaries": summaries,
      "null_controls": null_summary, "rows": rows, "gate": gate,
      "elapsed_seconds": time.monotonic() - start_time,
      "prohibited_evidence": ["BigGABA spectra", "phantom", "MRSNet"],
      "allowed_next_action": "Audit real training-pair input identity before a bounded real fit."
          if all(gate.values()) else "Stop the free six-parameter fit; inspect confounded terms before real-data fitting.",
  }
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(json.dumps(result, indent=2) + "\n")
  print(f"[physical-id] decision={result['decision']} gate={gate}", flush=True)
  print(f"[physical-id] wrote {output_path}", flush=True)


if __name__ == "__main__":
  main()
