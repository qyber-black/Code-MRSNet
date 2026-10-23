#!/usr/bin/env python3
"""Global ppm-mask selection utilities for noise estimation.

This module implements a standalone global ppm-range selection workflow that:
1. builds one conservative reference spectrum using equal metabolite concentrations
2. finds near-zero ppm intervals
3. subtracts known exclusion regions
4. saves the final mask as JSON
5. provides lightweight diagnostics, extraction, and comparison helpers

The default/main workflow uses a single fixed global mask.
Per-series/per-spectrum helpers are included only as optional comparison tools.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import mrsnet.molecules as molecules
from mrsnet.basis import Basis
from mrsnet.cfg import Cfg

DEFAULT_EXCLUSIONS: dict[str, tuple[float, float]] = {
    "formate": (-8.6, -8.2),
    "DSS": (-0.2, 0.2),
}
DEFAULT_BENCHMARK_VARIANTS: tuple[str, ...] = ("MEGA_Combi_WS_ON", "MEGA_RAW_Combi_WS_ON")


@dataclass(frozen=True)
class PpmMaskResult:
    """Container for a final ppm mask and its metadata."""

    epsilon: float
    min_interval_length: float
    intervals: list[list[float]]

    def to_json_dict(self) -> dict[str, Any]:
        """Convert result to a JSON-serializable dictionary."""
        return {
            "epsilon": self.epsilon,
            "min_interval_length": self.min_interval_length,
            "intervals": self.intervals,
        }


def _to_display_interval(interval: tuple[float, float] | list[float]) -> list[float]:
    """Convert one internal ppm interval to the displayed MRS ppm convention."""
    start, end = _validate_interval(interval)
    return [float(max(-start, -end)), float(min(-start, -end))]


def _to_display_intervals(intervals: Iterable[tuple[float, float] | list[float]]) -> list[list[float]]:
    """Convert internal ppm intervals to the displayed MRS ppm convention."""
    return [_to_display_interval(interval) for interval in intervals]


def _save_json(payload: dict[str, Any], output_file: str) -> None:
    """Save a JSON-serializable payload."""
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _ppm_span(ppm_axis: np.ndarray) -> float:
    """Return the absolute ppm span covered by one ppm axis."""
    ppm = np.asarray(ppm_axis, dtype=float).ravel()
    if ppm.shape[0] < 2:
        raise ValueError("ppm_axis must contain at least two points")
    return float(np.max(ppm) - np.min(ppm))


def _as_ascending_arrays(ppm_axis: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ppm axis and values in ascending ppm order."""
    ppm = np.asarray(ppm_axis, dtype=float).ravel()
    vals = np.asarray(values)
    if ppm.ndim != 1:
        raise ValueError("ppm_axis must be one-dimensional")
    if vals.shape[0] != ppm.shape[0]:
        raise ValueError("values length must match ppm_axis length along axis 0")
    if ppm.shape[0] < 2:
        raise ValueError("ppm_axis must contain at least two points")
    if ppm[0] <= ppm[-1]:
        return ppm, vals
    return ppm[::-1], vals[::-1]


def _validate_interval(interval: tuple[float, float] | list[float]) -> tuple[float, float]:
    """Normalize interval ordering to (start, end) with start <= end."""
    if len(interval) != 2:
        raise ValueError(f"Invalid interval: {interval}")
    start = float(interval[0])
    end = float(interval[1])
    return (start, end) if start <= end else (end, start)


def _merge_intervals(intervals: Iterable[tuple[float, float]], *, touch_eps: float = 1e-9) -> list[list[float]]:
    """Merge overlapping or touching intervals."""
    normalized = sorted((_validate_interval(interval) for interval in intervals), key=lambda item: item[0])
    if len(normalized) == 0:
        return []
    merged: list[list[float]] = [[normalized[0][0], normalized[0][1]]]
    for start, end in normalized[1:]:
        last = merged[-1]
        if start <= last[1] + touch_eps:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return merged


def _intersect_interval_sets(
    left: Iterable[tuple[float, float] | list[float]],
    right: Iterable[tuple[float, float] | list[float]],
) -> list[list[float]]:
    """Return intersections between two interval sets."""
    left_merged = _merge_intervals(_validate_interval(interval) for interval in left)
    right_merged = _merge_intervals(_validate_interval(interval) for interval in right)
    intersections: list[list[float]] = []
    left_idx = 0
    right_idx = 0
    while left_idx < len(left_merged) and right_idx < len(right_merged):
        left_start, left_end = left_merged[left_idx]
        right_start, right_end = right_merged[right_idx]
        start = max(left_start, right_start)
        end = min(left_end, right_end)
        if start <= end:
            intersections.append([start, end])
        if left_end < right_end:
            left_idx += 1
        else:
            right_idx += 1
    return _merge_intervals(tuple(interval) for interval in intersections)


def _intersect_many_interval_sets(interval_sets: list[list[list[float]]]) -> list[list[float]]:
    """Return the shared intersection across multiple interval sets."""
    if len(interval_sets) == 0:
        return []
    intersection = _merge_intervals(tuple(interval) for interval in interval_sets[0])
    for intervals in interval_sets[1:]:
        intersection = _intersect_interval_sets(intersection, intervals)
    return intersection


def detect_near_zero_intervals(
    ppm_axis: np.ndarray,
    amplitude: np.ndarray,
    epsilon: float,
    min_interval_length: float,
) -> list[list[float]]:
    """Find continuous ppm intervals where |amplitude| <= epsilon.

    Args:
        ppm_axis: One-dimensional ppm axis.
        amplitude: Spectrum amplitude values.
        epsilon: Threshold for defining near-zero samples.
        min_interval_length: Minimum ppm interval length to keep.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    if min_interval_length < 0:
        raise ValueError("min_interval_length must be non-negative")

    ppm, amp = _as_ascending_arrays(ppm_axis, np.asarray(amplitude, dtype=float).ravel())
    if amp.shape[0] != ppm.shape[0]:
        raise ValueError("amplitude length must match ppm_axis length")

    mask = np.abs(amp) <= epsilon
    intervals: list[list[float]] = []
    start_idx: int | None = None

    for idx, is_near_zero in enumerate(mask):
        if is_near_zero and start_idx is None:
            start_idx = idx
        elif not is_near_zero and start_idx is not None:
            end_idx = idx - 1
            start_ppm = float(ppm[start_idx])
            end_ppm = float(ppm[end_idx])
            if (end_ppm - start_ppm) >= min_interval_length:
                intervals.append([start_ppm, end_ppm])
            start_idx = None

    if start_idx is not None:
        start_ppm = float(ppm[start_idx])
        end_ppm = float(ppm[-1])
        if (end_ppm - start_ppm) >= min_interval_length:
            intervals.append([start_ppm, end_ppm])

    return _merge_intervals(tuple(interval) for interval in intervals)


def subtract_exclusion_intervals(
    candidate_intervals: Iterable[tuple[float, float] | list[float]],
    exclusions: Iterable[tuple[float, float] | list[float]],
    *,
    min_interval_length: float = 0.0,
) -> list[list[float]]:
    """Subtract fixed exclusion intervals from candidate intervals."""
    candidates = _merge_intervals(_validate_interval(interval) for interval in candidate_intervals)
    exclusion_list = _merge_intervals(_validate_interval(interval) for interval in exclusions)
    result: list[list[float]] = []

    for cand_start, cand_end in candidates:
        remaining: list[list[float]] = [[cand_start, cand_end]]
        for exc_start, exc_end in exclusion_list:
            next_remaining: list[list[float]] = []
            for seg_start, seg_end in remaining:
                if exc_end <= seg_start or exc_start >= seg_end:
                    next_remaining.append([seg_start, seg_end])
                    continue
                if exc_start > seg_start:
                    next_remaining.append([seg_start, exc_start])
                if exc_end < seg_end:
                    next_remaining.append([exc_end, seg_end])
            remaining = next_remaining
        for seg_start, seg_end in remaining:
            if (seg_end - seg_start) >= min_interval_length:
                result.append([seg_start, seg_end])

    return _merge_intervals(tuple(interval) for interval in result)


def build_global_mask(
    ppm_axis: np.ndarray,
    amplitude: np.ndarray,
    epsilon: float,
    min_interval_length: float,
    exclusions: dict[str, tuple[float, float]] | None = None,
) -> PpmMaskResult:
    """Build the final global ppm mask from a reference spectrum."""
    exclusion_map = DEFAULT_EXCLUSIONS if exclusions is None else exclusions
    candidate_intervals = detect_near_zero_intervals(ppm_axis, amplitude, epsilon, min_interval_length)
    final_intervals = subtract_exclusion_intervals(
        candidate_intervals,
        exclusion_map.values(),
        min_interval_length=min_interval_length,
    )
    return PpmMaskResult(
        epsilon=float(epsilon),
        min_interval_length=float(min_interval_length),
        intervals=final_intervals,
    )


def estimate_baseline_offset_from_mask(
    ppm_axis: np.ndarray,
    values: np.ndarray,
    mask_result: PpmMaskResult,
) -> float:
    """Estimate one constant baseline offset from currently selected mask intervals."""
    selected_values, _ = extract_masked_samples(ppm_axis, values, mask_result.intervals)
    if selected_values.size == 0:
        return 0.0
    return float(np.median(np.asarray(selected_values, dtype=float)))


def estimate_baseline_offset_from_candidates(
    ppm_axis: np.ndarray,
    values: np.ndarray,
    exclusions: dict[str, tuple[float, float]] | None = None,
    *,
    low_abs_fraction: float = 0.2,
) -> dict[str, Any]:
    """Estimate a constant baseline offset from low-amplitude candidate points.

    Excludes fixed metabolite regions first, then uses the lowest-|value| fraction
    of the remaining samples to estimate a robust median offset.
    """
    exclusion_map = DEFAULT_EXCLUSIONS if exclusions is None else exclusions
    ppm = np.asarray(ppm_axis, dtype=float).ravel()
    vals = np.asarray(values, dtype=float).ravel()
    if ppm.shape[0] != vals.shape[0]:
        raise ValueError("ppm_axis and values must have the same length")

    candidate_mask = np.ones(ppm.shape[0], dtype=bool)
    for interval in exclusion_map.values():
        start, end = _validate_interval(interval)
        candidate_mask &= ~((ppm >= start) & (ppm <= end))

    candidate_indices = np.where(candidate_mask)[0]
    if candidate_indices.size == 0:
        return {
            "method": "candidate_low_abs_median_offset",
            "offset": 0.0,
            "num_candidate_points": 0,
            "num_selected_points": 0,
            "selected_internal_ppm_interval": None,
        }

    candidate_values = vals[candidate_indices]
    order = np.argsort(np.abs(candidate_values))
    num_selected = max(1, int(np.ceil(candidate_indices.size * low_abs_fraction)))
    selected_indices = np.sort(candidate_indices[order[:num_selected]])
    selected_values = vals[selected_indices]
    selected_ppm = ppm[selected_indices]
    return {
        "method": "candidate_low_abs_median_offset",
        "offset": float(np.median(selected_values)),
        "num_candidate_points": int(candidate_indices.size),
        "num_selected_points": int(num_selected),
        "selected_internal_ppm_interval": [
            float(np.min(selected_ppm)),
            float(np.max(selected_ppm)),
        ],
    }


def save_mask_json(mask_result: PpmMaskResult, output_file: str) -> None:
    """Save a mask result as JSON."""
    _save_json(mask_result.to_json_dict(), output_file)


def load_mask_json(mask_file: str) -> PpmMaskResult:
    """Load a mask result from JSON."""
    with open(mask_file, encoding="utf-8") as handle:
        payload = json.load(handle)
    return PpmMaskResult(
        epsilon=float(payload["epsilon"]),
        min_interval_length=float(payload["min_interval_length"]),
        intervals=[[float(start), float(end)] for start, end in payload["intervals"]],
    )


def mask_to_indices(ppm_axis: np.ndarray, intervals: Iterable[tuple[float, float] | list[float]]) -> np.ndarray:
    """Return indices belonging to the given ppm intervals."""
    ppm = np.asarray(ppm_axis, dtype=float).ravel()
    selection = np.zeros(ppm.shape[0], dtype=bool)
    for interval in intervals:
        start, end = _validate_interval(interval)
        selection |= (ppm >= start) & (ppm <= end)
    return np.where(selection)[0]


def extract_masked_samples(
    ppm_axis: np.ndarray,
    spectrum_values: np.ndarray,
    intervals: Iterable[tuple[float, float] | list[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract spectrum samples inside the selected ppm intervals."""
    values = np.asarray(spectrum_values)
    if values.shape[0] != np.asarray(ppm_axis).shape[0]:
        raise ValueError("spectrum_values length must match ppm_axis length")
    idx = mask_to_indices(ppm_axis, intervals)
    return values[idx], idx


def summarize_masked_samples(values: np.ndarray) -> dict[str, float | int | None]:
    """Return lightweight summary statistics for masked samples."""
    vals = np.asarray(values)
    if vals.size == 0:
        return {
            "num_selected_samples": 0,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
        }
    vals_real = np.asarray(vals, dtype=float)
    return {
        "num_selected_samples": int(vals_real.size),
        "mean": float(np.mean(vals_real)),
        "std": float(np.std(vals_real)),
        "median": float(np.median(vals_real)),
        "min": float(np.min(vals_real)),
        "max": float(np.max(vals_real)),
    }


def summarize_spectrum_with_mask(
    ppm_axis: np.ndarray,
    spectrum: np.ndarray,
    intervals: Iterable[tuple[float, float] | list[float]],
) -> dict[str, Any]:
    """Summarize real and imaginary samples selected by one mask."""
    spec = np.asarray(spectrum)
    if not np.iscomplexobj(spec):
        raise ValueError("spectrum must be a complex-valued array")
    real_vals, real_idx = extract_masked_samples(ppm_axis, spec.real, intervals)
    imag_vals, imag_idx = extract_masked_samples(ppm_axis, spec.imag, intervals)
    return {
        "indices_real": real_idx.tolist(),
        "indices_imag": imag_idx.tolist(),
        "real": summarize_masked_samples(real_vals),
        "imaginary": summarize_masked_samples(imag_vals),
    }


def compare_mask_summaries(
    ppm_axis: np.ndarray,
    spectrum: np.ndarray,
    masks: dict[str, Iterable[tuple[float, float] | list[float]]],
) -> dict[str, dict[str, Any]]:
    """Compare several masks on the same spectrum."""
    return {
        name: summarize_spectrum_with_mask(ppm_axis, spectrum, intervals)
        for name, intervals in masks.items()
    }


def _interpolate_to_axis(source_ppm: np.ndarray, source_amp: np.ndarray, target_ppm: np.ndarray) -> np.ndarray:
    """Interpolate amplitude values from one ppm axis to another."""
    src_ppm, src_amp = _as_ascending_arrays(source_ppm, source_amp)
    tgt_ppm, _ = _as_ascending_arrays(target_ppm, np.zeros_like(target_ppm))
    interp_amp = np.interp(tgt_ppm, src_ppm, np.asarray(src_amp, dtype=float))
    if target_ppm[0] > target_ppm[-1]:
        return interp_amp[::-1]
    return interp_amp


def _find_peak_ppm(ppm_axis: np.ndarray, amplitude: np.ndarray, expected_ppm: float, ppm_range: float) -> float | None:
    """Find the strongest peak location near one expected ppm position."""
    ppm = np.asarray(ppm_axis, dtype=float).ravel()
    amp = np.abs(np.asarray(amplitude).ravel())
    selection = (ppm >= expected_ppm - ppm_range) & (ppm <= expected_ppm + ppm_range)
    if not np.any(selection):
        return None
    local_ppm = ppm[selection]
    local_amp = amp[selection]
    if local_amp.size == 0 or float(np.max(local_amp)) <= 0.0:
        return None
    return float(local_ppm[int(np.argmax(local_amp))])


def _reference_peak_location(ppm_axis: np.ndarray, amplitude: np.ndarray) -> tuple[str | None, float | None]:
    """Find one reference peak from arrays using the repo B0-priority order."""
    ppm_range = float(Cfg.val["b0_correct_ppm_range"])
    for metabolite, expected_ppm in molecules.B0_CORRECTION:
        peak_ppm = _find_peak_ppm(ppm_axis, amplitude, expected_ppm, ppm_range)
        if peak_ppm is not None:
            return metabolite, peak_ppm
    return None, None


def _reference_peak_location_from_spectrum(spectrum: Any) -> tuple[str | None, float | None]:
    """Find one reference peak using Spectrum's own repo peak-location estimator."""
    ppm_range = float(Cfg.val["b0_correct_ppm_range"])
    for metabolite, expected_ppm in molecules.B0_CORRECTION:
        peak_ppm, peak_val = spectrum._fft_peak_location(expected_ppm, ppm_range)
        if peak_ppm is not None and peak_val is not None:
            return metabolite, float(peak_ppm)
    return None, None


def build_reference_spectra_from_basis(
    metabolites: list[str],
    source: str,
    manufacturer: str,
    omega: float,
    pulse_sequence: str,
    sample_rate: int,
    samples: int,
    *,
    linewidth: float = 10.0,
    concentration_value: float = 1.0,
    acquisition: str = "difference",
    return_spectrum: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, Any]:
    """Generate one simulated reference spectrum using cmd-specified args.

    All included metabolites are assigned the same common maximum concentration
    value. The spectra then follow the basis output scale directly so linewidth
    changes do not trigger an extra whole-spectrum rescaling step.
    """
    basis = Basis(
        metabolites=metabolites,
        source=source,
        manufacturer=manufacturer,
        omega=omega,
        linewidth=linewidth,
        pulse_sequence=pulse_sequence,
        sample_rate=sample_rate,
        samples=samples,
    )
    basis.setup(path_basis=Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])

    naa_like_concentration = float(concentration_value)
    equal_concentrations = dict.fromkeys(basis.metabolites, naa_like_concentration)
    spectra, _ = basis.combine(equal_concentrations, id="global-ppm-mask-reference")
    return spectra


def build_reference_spectrum_from_basis(
    metabolites: list[str],
    source: str,
    manufacturer: str,
    omega: float,
    pulse_sequence: str,
    sample_rate: int,
    samples: int,
    *,
    linewidth: float = 10.0,
    concentration_value: float = 1.0,
    acquisition: str = "difference",
    return_spectrum: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, Any]:
    """Generate one simulated reference spectrum using cmd-specified args."""
    spectra = build_reference_spectra_from_basis(
        metabolites=metabolites,
        source=source,
        manufacturer=manufacturer,
        omega=omega,
        pulse_sequence=pulse_sequence,
        sample_rate=sample_rate,
        samples=samples,
        linewidth=linewidth,
        concentration_value=concentration_value,
    )

    if acquisition not in spectra:
        raise ValueError(f"Requested acquisition '{acquisition}' not available; have {sorted(spectra.keys())}")

    fft_vals, ppm_axis = spectra[acquisition].get_f()
    ppm = np.asarray(ppm_axis, dtype=float)
    fft = np.asarray(fft_vals)
    if return_spectrum:
        return ppm, fft, spectra[acquisition]
    return ppm, fft


def crop_spectrum_to_interval(
    ppm_axis: np.ndarray,
    amplitude: np.ndarray,
    interval: tuple[float, float] | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Crop one spectrum to a requested ppm interval."""
    start, end = _validate_interval(interval)
    ppm = np.asarray(ppm_axis, dtype=float).ravel()
    amp = np.asarray(amplitude)
    selection = (ppm >= start) & (ppm <= end)
    if not np.any(selection):
        raise RuntimeError(f"No reference ppm points found inside interval [{start}, {end}]")
    return ppm[selection], amp[selection]


def resample_reference_to_target_axis(
    reference_ppm_axis: np.ndarray,
    reference_amplitude: np.ndarray,
    target_ppm_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a simulated reference spectrum onto a benchmark-derived ppm axis.

    Points outside the simulated native ppm range are filled with zeros so the
    target axis length exactly follows the longest benchmark axis.
    """
    ref_ppm, ref_amp = _as_ascending_arrays(reference_ppm_axis, np.asarray(reference_amplitude).ravel())
    target_ppm = np.asarray(target_ppm_axis, dtype=float).ravel()
    ascending_target = target_ppm if target_ppm[0] <= target_ppm[-1] else target_ppm[::-1]
    if np.iscomplexobj(ref_amp):
        resampled = (
            np.interp(ascending_target, ref_ppm, np.real(ref_amp), left=0.0, right=0.0)
            + 1j * np.interp(ascending_target, ref_ppm, np.imag(ref_amp), left=0.0, right=0.0)
        )
    else:
        resampled = np.interp(ascending_target, ref_ppm, ref_amp, left=0.0, right=0.0)
    if target_ppm[0] > target_ppm[-1]:
        return target_ppm, resampled[::-1]
    return target_ppm, resampled


def compute_internal_reference_alignment(reference_edit_off_spectrum: Any) -> dict[str, Any]:
    """Report the basis-internal B0 reference without adding any extra external shift."""
    ref_peak_metabolite, ref_peak_ppm = _reference_peak_location_from_spectrum(reference_edit_off_spectrum)
    return {
        "reference_peak_metabolite": ref_peak_metabolite,
        "reference_peak_ppm_before_alignment": ref_peak_ppm,
        "applied_ppm_shift": 0.0,
        "alignment_source_acquisition": "basis_internal_only",
    }


def plot_reference_with_mask(
    ppm_axis: np.ndarray,
    values: np.ndarray,
    mask_result: PpmMaskResult,
    output_file: str,
    *,
    experimental_overlay: np.ndarray | None = None,
    title: str = "Global ppm mask reference spectrum",
    component_label: str = "Real",
) -> None:
    """Plot reference spectrum and shade final mask intervals."""
    ppm = np.asarray(ppm_axis, dtype=float).ravel()
    freq = -ppm
    amp = np.asarray(values, dtype=float).ravel()

    fig, ax = plt.subplots(figsize=(18, 5))
    ax.plot(freq, amp, label="Reference spectrum", color="steelblue")
    if experimental_overlay is not None:
        overlay = np.asarray(experimental_overlay)
        if overlay.shape[0] != ppm.shape[0]:
            raise ValueError("experimental_overlay length must match ppm_axis length")
        ax.plot(freq, np.real(overlay), label="Experimental overlay (real)", color="darkorange", alpha=0.7)
    for start, end in mask_result.intervals:
        plot_start = min(-start, -end)
        plot_end = max(-start, -end)
        ax.axvspan(plot_start, plot_end, alpha=0.25, color="green")
    ax.set_title(title)
    ax.set_xlabel("Chemical Shift (ppm)")
    ax.set_ylabel(f"{component_label} Amplitude")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reference_with_exclusions(
    ppm_axis: np.ndarray,
    values: np.ndarray,
    output_file: str,
    exclusions: dict[str, tuple[float, float]] | None = None,
    *,
    title: str = "Reference spectrum with exclusion regions",
    component_label: str = "Real",
) -> None:
    """Plot reference spectrum and highlight known exclusion regions."""
    ppm = np.asarray(ppm_axis, dtype=float).ravel()
    freq = -ppm
    amp = np.asarray(values, dtype=float).ravel()
    exclusion_map = DEFAULT_EXCLUSIONS if exclusions is None else exclusions

    fig, ax = plt.subplots(figsize=(18, 5))
    ax.plot(freq, amp, label="Reference spectrum", color="steelblue")
    for label, (start, end) in exclusion_map.items():
        lo, hi = _validate_interval((start, end))
        plot_start = min(-lo, -hi)
        plot_end = max(-lo, -hi)
        ax.axvspan(plot_start, plot_end, alpha=0.25, label=label)
    ax.set_title(title)
    ax.set_xlabel("Chemical Shift (ppm)")
    ax.set_ylabel(f"{component_label} Amplitude")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_component_acquisition_comparison(
    acquisition_panels: dict[str, tuple[np.ndarray, np.ndarray, PpmMaskResult]],
    output_file: str,
    *,
    title: str,
    component_label: str,
) -> None:
    """Plot one component with acquisitions stacked vertically for interval comparison."""
    preferred_order = [acq for acq in ("edit_on", "edit_off", "difference") if acq in acquisition_panels]
    ordered_acquisitions = preferred_order + [acq for acq in acquisition_panels if acq not in preferred_order]
    if len(ordered_acquisitions) == 0:
        return

    fig, axes = plt.subplots(
        len(ordered_acquisitions),
        1,
        figsize=(18, 3.8 * len(ordered_acquisitions)),
        sharex=True,
    )
    if len(ordered_acquisitions) == 1:
        axes = [axes]

    for ax, acquisition in zip(axes, ordered_acquisitions, strict=True):
        ppm_axis, values, mask_result = acquisition_panels[acquisition]
        ppm = np.asarray(ppm_axis, dtype=float).ravel()
        freq = -ppm
        amp = np.asarray(values, dtype=float).ravel()

        ax.plot(freq, amp, label=f"{acquisition} reference spectrum", color="steelblue")
        for start, end in mask_result.intervals:
            plot_start = min(-start, -end)
            plot_end = max(-start, -end)
            ax.axvspan(plot_start, plot_end, alpha=0.25, color="green")
        ax.set_title(acquisition.replace("_", " ").title())
        ax.set_ylabel(f"{component_label} Amplitude")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Chemical Shift (ppm)")
    axes[-1].invert_xaxis()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_ppm_mask_selection(
    *,
    series: str,
    output_dir: str,
    metabolites: list[str],
    source: str,
    manufacturer: str,
    omega: float,
    pulse_sequence: str,
    sample_rate: int,
    samples: int,
    epsilon: float,
    min_interval_length: float,
    reference_linewidth: float = 10.0,
    reference_concentration: float = 1.0,
    reference_acquisitions: tuple[str, ...] = ("edit_off", "edit_on"),
    plot: bool = True,
) -> dict[str, Any]:
    """End-to-end helper used by the estimate_noise command."""
    reference_spectra = build_reference_spectra_from_basis(
        metabolites=metabolites,
        source=source,
        manufacturer=manufacturer,
        omega=omega,
        pulse_sequence=pulse_sequence,
        sample_rate=sample_rate,
        samples=samples,
        linewidth=reference_linewidth,
        concentration_value=reference_concentration,
    )
    reference_edit_off_spectrum = reference_spectra["edit_off"]
    shared_alignment = compute_internal_reference_alignment(reference_edit_off_spectrum)
    masks_by_acquisition: dict[str, Any] = {}
    components = {
        "real": np.real,
        "imaginary": np.imag,
    }
    for acquisition in reference_acquisitions:
        if acquisition not in reference_spectra:
            raise ValueError(f"Requested acquisition '{acquisition}' not available; have {sorted(reference_spectra.keys())}")
        ref_spectrum = reference_spectra[acquisition]
        ref_native_fft, ref_native_ppm = ref_spectrum.get_f()
        ref_native_ppm = np.asarray(ref_native_ppm, dtype=float)
        ref_native_fft = np.asarray(ref_native_fft)
        aligned_reference_ppm = ref_native_ppm + shared_alignment["applied_ppm_shift"]
        ref_peak_metabolite, ref_peak_ppm = _reference_peak_location_from_spectrum(ref_spectrum)
        alignment_info = dict(shared_alignment)
        alignment_info.update(
            {
                "reference_acquisition_peak_metabolite": ref_peak_metabolite,
                "reference_acquisition_peak_ppm_before_alignment": ref_peak_ppm,
                "reference_acquisition_peak_ppm_after_alignment": (
                    float(ref_peak_ppm + shared_alignment["applied_ppm_shift"])
                    if ref_peak_ppm is not None
                    else None
                ),
                "combine_b0_logic": "Basis.combine() already applies Spectrum.correct_b0_multi using edit_off as anchor",
            }
        )
        sweep_ppm = aligned_reference_ppm
        sweep_amplitude = ref_native_fft
        target_span = _ppm_span(aligned_reference_ppm)
        target_interval = [float(np.min(aligned_reference_ppm)), float(np.max(aligned_reference_ppm))]
        component_results = {}
        for component_name, component_func in components.items():
            raw_values = np.asarray(component_func(sweep_amplitude), dtype=float)
            baseline_info = estimate_baseline_offset_from_candidates(
                sweep_ppm,
                raw_values,
            )
            baseline_offset = float(baseline_info["offset"])
            corrected_values = raw_values - baseline_offset
            mask_result = build_global_mask(
                ppm_axis=sweep_ppm,
                amplitude=corrected_values,
                epsilon=epsilon,
                min_interval_length=min_interval_length,
            )
            component_results[component_name] = {
                "mask_result": mask_result,
                "sweep_values": corrected_values,
                "baseline_correction": {
                    **baseline_info,
                },
            }
        masks_by_acquisition[acquisition] = {
            "reference_sweep": {
                "native_reference_span": _ppm_span(ref_native_ppm),
                "used_target_span": float(target_span),
                "used_target_interval": target_interval,
                "applied_target_interval": [float(np.min(sweep_ppm)), float(np.max(sweep_ppm))],
                "reference_acquisition": acquisition,
                "alignment": alignment_info,
            },
            "sweep_ppm": sweep_ppm,
            "sweep_fft": sweep_amplitude,
            "components": component_results,
        }

    os.makedirs(output_dir, exist_ok=True)
    json_file = os.path.join(output_dir, "global_ppm_mask.json")
    component_intersections = {}
    for component_name in components:
        interval_sets = [
            masks_by_acquisition[acquisition]["components"][component_name]["mask_result"].intervals
            for acquisition in reference_acquisitions
        ]
        intersection = _intersect_many_interval_sets(interval_sets)
        component_intersections[component_name] = {
            "acquisitions": list(reference_acquisitions),
            "intervals_internal_ppm": intersection,
            "intervals_display_ppm": _to_display_intervals(intersection),
        }

    json_payload = {
        "epsilon": float(epsilon),
        "min_interval_length": float(min_interval_length),
        "component_intersections": component_intersections,
        "components": {
            component_name: {
                acquisition: {
                    "reference_sweep": masks_by_acquisition[acquisition]["reference_sweep"],
                    "intervals_internal_ppm": (
                        masks_by_acquisition[acquisition]["components"][component_name]["mask_result"].intervals
                    ),
                    "intervals_display_ppm": _to_display_intervals(
                        masks_by_acquisition[acquisition]["components"][component_name]["mask_result"].intervals
                    ),
                    "baseline_correction": (
                        masks_by_acquisition[acquisition]["components"][component_name]["baseline_correction"]
                    ),
                }
                for acquisition in reference_acquisitions
            }
            for component_name in components
        },
    }
    _save_json(json_payload, json_file)

    if plot:
        for component_name in components:
            component_label = "Real" if component_name == "real" else "Imaginary"
            for acquisition in reference_acquisitions:
                plot_reference_with_mask(
                    masks_by_acquisition[acquisition]["sweep_ppm"],
                    masks_by_acquisition[acquisition]["components"][component_name]["sweep_values"],
                    masks_by_acquisition[acquisition]["components"][component_name]["mask_result"],
                    os.path.join(output_dir, f"global_ppm_mask_reference_{component_name}_{acquisition}.png"),
                    title=f"Global ppm mask reference spectrum ({component_label}, {acquisition})",
                    component_label=component_label,
                )
                plot_reference_with_exclusions(
                    masks_by_acquisition[acquisition]["sweep_ppm"],
                    masks_by_acquisition[acquisition]["components"][component_name]["sweep_values"],
                    os.path.join(output_dir, f"global_ppm_mask_exclusions_{component_name}_{acquisition}.png"),
                    title=f"Reference spectrum with exclusion regions ({component_label}, {acquisition})",
                    component_label=component_label,
                )
            if len(reference_acquisitions) > 1:
                plot_component_acquisition_comparison(
                    {
                        acquisition: (
                            masks_by_acquisition[acquisition]["sweep_ppm"],
                            masks_by_acquisition[acquisition]["components"][component_name]["sweep_values"],
                            masks_by_acquisition[acquisition]["components"][component_name]["mask_result"],
                        )
                        for acquisition in reference_acquisitions
                    },
                    os.path.join(output_dir, f"global_ppm_mask_reference_{component_name}_acquisition_compare.png"),
                    title=f"Global ppm mask acquisition comparison ({component_label})",
                    component_label=component_label,
                )

    return {
        "series": series,
        "output_dir": output_dir,
        "mask_file": json_file,
        "epsilon": epsilon,
        "min_interval_length": min_interval_length,
        "component_intersections": component_intersections,
        "components": {
            component_name: {
                acquisition: {
                    "reference_sweep": masks_by_acquisition[acquisition]["reference_sweep"],
                    "intervals_internal_ppm": (
                        masks_by_acquisition[acquisition]["components"][component_name]["mask_result"].intervals
                    ),
                    "intervals_display_ppm": _to_display_intervals(
                        masks_by_acquisition[acquisition]["components"][component_name]["mask_result"].intervals
                    ),
                    "baseline_correction": (
                        masks_by_acquisition[acquisition]["components"][component_name]["baseline_correction"]
                    ),
                }
                for acquisition in reference_acquisitions
            }
            for component_name in components
        },
    }


def _build_example_spectrum() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a minimal synthetic example spectrum."""
    ppm = np.linspace(10.0, -2.0, 4096)
    peak_1 = 0.8 * np.exp(-((ppm - 2.0) ** 2) / (2 * 0.03**2))
    peak_2 = 0.6 * np.exp(-((ppm - 3.05) ** 2) / (2 * 0.05**2))
    formate = 0.2 * np.exp(-((ppm - 8.4) ** 2) / (2 * 0.02**2))
    dss = 0.25 * np.exp(-((ppm - 0.0) ** 2) / (2 * 0.015**2))
    reference = peak_1 + peak_2 + formate + dss
    experimental = reference + 0.02 * np.random.default_rng(0).normal(size=ppm.shape[0])
    return ppm, reference, experimental


def example_usage(output_dir: str = "data/noise-estimation/example-ppm-mask") -> dict[str, Any]:
    """Run a minimal synthetic example demonstrating the mask workflow."""
    ppm, reference, experimental = _build_example_spectrum()
    mask_result = build_global_mask(ppm, reference, epsilon=0.01, min_interval_length=0.1)
    save_mask_json(mask_result, os.path.join(output_dir, "example_global_ppm_mask.json"))
    selected_values, selected_indices = extract_masked_samples(ppm, experimental, mask_result.intervals)
    summary = summarize_masked_samples(selected_values)
    plot_reference_with_mask(
        ppm,
        reference,
        mask_result,
        os.path.join(output_dir, "example_reference_mask.png"),
        experimental_overlay=experimental,
        title="Synthetic example reference mask",
    )
    plot_reference_with_exclusions(
        ppm,
        reference,
        os.path.join(output_dir, "example_reference_exclusions.png"),
        title="Synthetic example exclusions",
    )
    return {
        "mask": mask_result.to_json_dict(),
        "summary": summary,
        "num_indices": len(selected_indices),
    }


if __name__ == "__main__":
    os.makedirs("data/noise-estimation/example-ppm-mask", exist_ok=True)
    result = example_usage()
    print(json.dumps(result, indent=2))
