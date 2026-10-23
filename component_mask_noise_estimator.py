#!/usr/bin/env python3
"""Component-specific ppm mask noise estimation helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from mrsnet.basis import Basis
from mrsnet.cfg import Cfg
from mrsnet.noise_estimator import GGNoiseEstimator, InvalidNoiseReferenceError
from mrsnet.noise_model_fitter import GGNoiseModelFitter
from noise_ppm_mask_selector import estimate_baseline_offset_from_candidates


def _normalize_interval(interval: Iterable[float]) -> tuple[float, float]:
    values = list(interval)
    if len(values) != 2:
        raise ValueError(f"Invalid ppm interval: {interval}")
    start = float(values[0])
    end = float(values[1])
    if not np.isfinite([start, end]).all():
        raise ValueError("Component filter endpoints must be finite")
    return (start, end) if start <= end else (end, start)


def _merge_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted((_normalize_interval(interval) for interval in intervals), key=lambda item: item[0])
    if len(ordered) == 0:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _display_mask(freq_display: np.ndarray, intervals: Iterable[tuple[float, float]]) -> np.ndarray:
    freq = np.asarray(freq_display, dtype=float)
    mask = np.zeros_like(freq, dtype=bool)
    for start, end in intervals:
        low, high = _normalize_interval((start, end))
        mask |= (low <= freq) & (freq <= high)
    return mask


def _format_ranges(intervals: Iterable[tuple[float, float]]) -> str:
    return ", ".join([f"[{start:.6g}, {end:.6g}]" for start, end in intervals])


def build_component_frequency_ranges(
    real_ranges: Iterable[Iterable[float]] | None = None,
    imaginary_ranges: Iterable[Iterable[float]] | None = None,
) -> dict[str, Any]:
    """Build manual real/imaginary ppm ranges from command-line filters."""
    real_merged = (
        None
        if real_ranges is None
        else _merge_intervals(_normalize_interval(interval) for interval in real_ranges)
    )
    imaginary_merged = (
        None
        if imaginary_ranges is None
        else _merge_intervals(_normalize_interval(interval) for interval in imaginary_ranges)
    )
    return {
        "source": "manual_args",
        "components": {
            "real": {
                "ranges": real_merged,
                "mode": "manual" if real_merged is not None else "skipped_no_filter",
            },
            "imaginary": {
                "ranges": imaginary_merged,
                "mode": "manual" if imaginary_merged is not None else "skipped_no_filter",
            },
        },
    }


class ComponentMaskGGNoiseEstimator(GGNoiseEstimator):
    """Noise estimator that uses separate ppm masks for real and imaginary fitting."""

    def __init__(
        self,
        *args,
        component_frequency_ranges: dict[str, Any],
        component_filter_directory_tag: str | None = None,
        mask_reference_overlay_config: dict[str, Any] | None = None,
        component_fit_target: str = "residual",
        component_min_samples: int = 8,
        **kwargs,
    ):
        if component_fit_target not in ("residual", "experimental"):
            raise ValueError("component_fit_target must be 'residual' or 'experimental'")
        if component_min_samples < 4:
            raise ValueError("component_min_samples must be at least 4")
        self.component_frequency_ranges = component_frequency_ranges
        self.component_fit_target = component_fit_target
        self.component_min_samples = component_min_samples
        super().__init__(*args, **kwargs)
        self.mask_reference_overlay_config = mask_reference_overlay_config
        self.mask_reference_overlay_spectra = self._build_mask_reference_overlay_spectra(
            mask_reference_overlay_config
        )
        original_output_dir = self.output_dir
        suffix_parts = []
        if component_filter_directory_tag:
            suffix_parts.append(component_filter_directory_tag)
        suffix_parts.append("component-filter")
        suffix_parts.append(f"target-{self.component_fit_target}")
        self.run_config = {
            "series": self.series,
            "source": self.basis_source,
            "manufacturer": self.basis_manufacturer,
            "omega_mhz": float(self.basis_omega),
            "linewidth_hz": self.basis_linewidth,
            "sample_rate_hz": self.basis_sample_rate,
            "samples": self.basis_samples,
            "pulse_sequence": self.basis_pulse_sequence,
            "metabolites": sorted(self.metabolites),
            "fitting_method": self.fitting_method,
            "fit_target": self.component_fit_target,
            "component_frequency_ranges": self.component_frequency_ranges,
            "component_min_samples": self.component_min_samples,
            "filter_directory_tag": component_filter_directory_tag,
            "freq_analysis_range": (
                None if self.freq_analysis_range is None else self.freq_analysis_range.tolist()
            ),
            "normalization": "NAA edit_off peak scaled to simulated basis and known NAA concentration",
            "plot_maxnorm": self.plot_maxnorm,
            "maxnorm_plot_linewidth_hz": self.maxnorm_plot_linewidth,
            "mask_reference_overlay": mask_reference_overlay_config,
        }
        encoded_config = json.dumps(self.run_config, sort_keys=True, allow_nan=False).encode("ascii")
        self.config_id = hashlib.sha256(encoded_config).hexdigest()[:12]
        prefix = f"{os.path.basename(original_output_dir)}_{'_'.join(suffix_parts)}_cfg-{self.config_id}_run-"
        self.output_dir = tempfile.mkdtemp(prefix=prefix, dir=self.base_output_dir)
        with open(os.path.join(self.output_dir, "run_config.json"), "w", encoding="utf-8") as handle:
            json.dump(self.run_config, handle, indent=2, allow_nan=False)
        try:
            os.rmdir(original_output_dir)
        except OSError:
            pass

    def _fit_target_label(self) -> str:
        if self.component_fit_target == "experimental":
            return "Scaled experimental signal"
        return "Residual (Experimental - Simulated)"

    def _select_fit_target_data(
        self,
        errors: dict[str, np.ndarray],
        scaled_exp_data: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        if self.component_fit_target == "experimental":
            return scaled_exp_data
        return errors

    def _build_mask_reference_overlay_spectra(
        self,
        config: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if config is None or not config.get("enabled", False):
            return None

        reference_linewidth = config.get("linewidth", self.basis_linewidth)
        reference_concentration = float(config.get("concentration", 1.0))
        reference_sample_rate = int(config.get("sample_rate", self.basis_sample_rate))
        reference_samples = int(config.get("samples", self.basis_samples))
        reference_basis = Basis(
            metabolites=list(self.basis_metabolites),
            source=self.basis_source,
            manufacturer=self.basis_manufacturer,
            omega=self.basis_omega,
            linewidth=reference_linewidth,
            pulse_sequence=self.basis_pulse_sequence,
            sample_rate=reference_sample_rate,
            samples=reference_samples,
        )
        reference_basis.setup(path_basis=Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])
        equal_concentrations = dict.fromkeys(reference_basis.metabolites, reference_concentration)
        spectra, _ = reference_basis.combine(equal_concentrations, id="mask-reference-overlay")
        overlay = {
            "metadata": {
                "source": self.basis_source,
                "manufacturer": self.basis_manufacturer,
                "omega": float(self.basis_omega),
                "linewidth": None if reference_linewidth is None else float(reference_linewidth),
                "pulse_sequence": self.basis_pulse_sequence,
                "sample_rate": reference_sample_rate,
                "samples": reference_samples,
                "concentration": reference_concentration,
                "metabolites": list(reference_basis.metabolites),
                "baseline_correction": "candidate_low_abs_median_offset",
                "alignment": "Basis.combine() with Spectrum.correct_b0_multi; no extra per-phantom shift",
            },
            "acquisitions": {},
        }
        for acquisition, spectrum in spectra.items():
            fft_values, ppm_axis = spectrum.get_f()
            acquisition_entry = {
                "internal_ppm": np.asarray(ppm_axis, dtype=float),
                "display_ppm": -np.asarray(ppm_axis, dtype=float),
            }
            for component_name, values in {
                "real": np.real(fft_values),
                "imaginary": np.imag(fft_values),
            }.items():
                baseline_info = estimate_baseline_offset_from_candidates(
                    ppm_axis,
                    np.asarray(values, dtype=float),
                )
                acquisition_entry[component_name] = (
                    np.asarray(values, dtype=float) - float(baseline_info["offset"])
                )
                acquisition_entry[f"{component_name}_baseline"] = baseline_info
            overlay["acquisitions"][acquisition] = acquisition_entry
        return overlay

    def _component_ranges(self, component_name: str) -> list[tuple[float, float]]:
        ranges = self.component_frequency_ranges["components"][component_name]["ranges"]
        return [] if ranges is None else ranges

    def _component_is_enabled(self, component_name: str) -> bool:
        return self.component_frequency_ranges["components"][component_name]["ranges"] is not None

    def _component_mask(self, internal_freq: np.ndarray, component_name: str) -> np.ndarray:
        if not self._component_is_enabled(component_name):
            return np.zeros_like(np.asarray(internal_freq, dtype=float), dtype=bool)
        return _display_mask(-np.asarray(internal_freq, dtype=float), self._component_ranges(component_name))

    def _fit_errors(self, values: np.ndarray) -> dict[str, Any]:
        fit_func = (
            GGNoiseModelFitter(self.fitting_method).fit_generalized_gaussian_mcmc
            if self.fitting_method == "mcmc"
            else GGNoiseModelFitter(self.fitting_method).fit_generalized_gaussian_curve_fit
        )
        return fit_func(values)

    def _fit_component_result(
        self,
        errors: np.ndarray,
        mask: np.ndarray,
        component_name: str,
    ) -> dict[str, Any]:
        ranges = self._component_ranges(component_name)
        if not self._component_is_enabled(component_name):
            return {
                "status": "skipped",
                "reason": "no_filter_supplied",
                "filter_display_ppm": [],
                "num_selected_points": 0,
            }
        if not np.any(mask):
            return {
                "status": "skipped",
                "reason": "no_points_selected",
                "filter_display_ppm": [[float(start), float(end)] for start, end in ranges],
                "num_selected_points": 0,
            }

        selected_errors = np.asarray(errors, dtype=float)[mask]
        finite_errors = selected_errors[np.isfinite(selected_errors)]
        context = {
            "filter_display_ppm": [[float(start), float(end)] for start, end in ranges],
            "num_selected_points": int(selected_errors.size),
            "num_valid_points": int(finite_errors.size),
            "num_discarded_points": int(selected_errors.size - finite_errors.size),
            "requested_method": self.fitting_method,
        }
        if finite_errors.size < self.component_min_samples:
            return {**context, "status": "skipped", "reason": "insufficient_finite_samples"}
        tolerance = np.finfo(float).eps * max(1.0, float(np.max(np.abs(finite_errors)))) * 16
        if np.ptp(finite_errors) <= tolerance:
            return {**context, "status": "skipped", "reason": "constant_or_near_constant_data"}
        try:
            fit_result = self._fit_errors(finite_errors)
        except Exception as exc:
            return {**context, "status": "failed", "reason": "fit_exception", "error": str(exc)}
        if not isinstance(fit_result, dict):
            return {**context, "status": "failed", "reason": "empty_fit_result"}
        required = ("location", "scale", "shape", "r_squared", "mae_error_dist")
        try:
            valid = all(np.isfinite(float(fit_result[key])) for key in required)
            valid = valid and fit_result["scale"] > 0 and fit_result["shape"] > 0
            valid = valid and all(np.isfinite(float(value)) for value in fit_result.get("uncertainties", {}).values())
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            return {**context, "status": "failed", "reason": "invalid_fit_result"}
        return {**fit_result, **context, "status": "fitted"}

    def _frequency_is_selected(self, internal_ppm):
        return any(self._component_mask(np.array([internal_ppm]), comp)[0] for comp in ("real", "imaginary"))

    def _frequency_component_mask(self, internal_ppm, component):
        return self._component_mask(internal_ppm, "imaginary" if component == "imag" else component)

    def _fit_frequency_errors(self, args):
        index, real, imaginary = args
        ppm = self.frequency_analysis_freqs[index]
        results = []
        for component, values in (("real", real), ("imaginary", imaginary)):
            if not self._component_mask(np.array([ppm]), component)[0]:
                results.append(None)
            else:
                results.append(self._fit_component_result(values, np.ones(len(values), dtype=bool), component))
        return index, *results

    def _frequency_result_metadata(self, results):
        summary = {}
        for acquisition in ("edit_on", "edit_off"):
            summary[acquisition] = {}
            for component, key in (("real", "real"), ("imaginary", "imag")):
                fits = results[acquisition][key]
                counts = {status: sum(fit["status"] == status for fit in fits.values())
                          for status in ("fitted", "skipped", "failed")}
                reason = None
                if not self._component_is_enabled(component):
                    reason = "no_filter_supplied"
                elif not results["freqs"]:
                    reason = "no_valid_spectra"
                elif not fits:
                    reason = "no_points_selected"
                status = "completed"
                if reason or not counts["fitted"]:
                    status = "failed" if counts["failed"] and not reason else "skipped"
                    reason = reason or "no_valid_fits"
                summary[acquisition][key] = {
                    "status": status,
                    "reason": reason,
                    "selected_frequencies": len(fits),
                    **counts,
                }
        return {
            "schema_version": 2,
            "fit_target": self.component_fit_target,
            "fit_target_label": self._fit_target_label(),
            "requested_method": self.fitting_method,
            "component_frequency_ranges": self.component_frequency_ranges,
            "component_min_samples": self.component_min_samples,
            "config_id": self.config_id,
            "run_id": os.path.basename(self.output_dir),
            "run_config": self.run_config,
            "component_summary": summary,
        }

    def _skipped_reference_result(self, spectrum, reason):
        name, result, _, _ = super()._skipped_reference_result(spectrum, reason)
        result.update({"fit_target": self.component_fit_target,
                       "component_frequency_ranges": self.component_frequency_ranges, "config_id": self.config_id})
        return name, result, None, None

    def _interpolate_overlay_reference(
        self,
        acquisition: str,
        component_name: str,
        target_display_ppm: np.ndarray,
    ) -> np.ndarray | None:
        if self.mask_reference_overlay_spectra is None:
            return None
        acquisitions = self.mask_reference_overlay_spectra["acquisitions"]
        if acquisition not in acquisitions:
            return None

        reference = acquisitions[acquisition]
        ref_ppm = np.asarray(reference["display_ppm"], dtype=float)
        ref_values = np.asarray(reference[component_name], dtype=float)
        order = np.argsort(ref_ppm)
        ref_ppm = ref_ppm[order]
        ref_values = ref_values[order]

        target = np.asarray(target_display_ppm, dtype=float)
        valid_target = (target >= ref_ppm[0]) & (target <= ref_ppm[-1])
        interpolated = np.full(target.shape, np.nan, dtype=float)
        if np.any(valid_target):
            interpolated[valid_target] = np.interp(target[valid_target], ref_ppm, ref_values)
        return interpolated

    def _normalise_overlay_reference(self, values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        if not np.any(finite):
            return values
        scale = np.max(np.abs(values[finite]))
        if scale <= 0:
            return values
        return values / scale

    def _scale_overlay_reference_to_axis(
        self,
        reference_values: np.ndarray,
        target_values: np.ndarray,
    ) -> np.ndarray:
        ref = np.asarray(reference_values, dtype=float)
        target = np.asarray(target_values, dtype=float)
        finite = np.isfinite(ref) & np.isfinite(target)
        if np.count_nonzero(finite) < 2:
            return ref

        ref_finite = ref[finite]
        target_finite = target[finite]
        ref_center = float(np.median(ref_finite))
        target_center = float(np.median(target_finite))
        ref_scale = float(np.percentile(np.abs(ref_finite - ref_center), 95))
        target_scale = float(np.percentile(np.abs(target_finite - target_center), 95))
        if ref_scale <= 0 or target_scale <= 0:
            return ref - ref_center + target_center
        return (ref - ref_center) / ref_scale * target_scale + target_center

    def _plot_mask_reference_overlay(
        self,
        spectrum_name,
        series,
        variant,
        sim_data,
        exp_data,
        exp_freqs,
        masks,
        plots_dir,
    ):
        if self.mask_reference_overlay_spectra is None:
            return

        metadata = self.mask_reference_overlay_spectra["metadata"]
        metadata_label = (
            f"reference: {metadata['source']}, lw={metadata['linewidth']} Hz, "
            f"sample_rate={metadata['sample_rate']}, samples={metadata['samples']}, "
            f"equal concentration={metadata['concentration']}"
        )
        for acq in ["edit_on", "edit_off"]:
            freq = -np.asarray(exp_freqs[acq], dtype=float)
            fig, axes = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
            fig.suptitle(
                f"{series}/{variant}/{spectrum_name} - {acq.replace('_', ' ').title()}\n"
                f"Mask reference overlay ({metadata_label})",
                fontsize=14,
            )
            for ax, component_name, component_label, color in [
                (axes[0], "real", "Real", "tab:red"),
                (axes[1], "imaginary", "Imaginary", "tab:green"),
            ]:
                exp_values = getattr(exp_data[acq], component_name if component_name == "real" else "imag")
                sim_values = getattr(sim_data[acq], component_name if component_name == "real" else "imag")
                reference_values = self._interpolate_overlay_reference(acq, component_name, freq)
                reference_values = (
                    None
                    if reference_values is None
                    else self._normalise_overlay_reference(reference_values)
                )

                ax.plot(freq, exp_values, label="Experimental", color="tab:blue", linewidth=1.0)
                ax.plot(freq, sim_values, label="Simulated", color="tab:orange", linewidth=1.0)
                for start, end in self._component_ranges(component_name):
                    ax.axvspan(start, end, alpha=0.18, color="yellow")
                ax.set_ylabel(f"{component_label} amplitude")
                ax.set_title(f"{component_label} component")
                ax.grid(True, alpha=0.3)

                if reference_values is not None and np.any(np.isfinite(reference_values)):
                    scaled_reference = self._scale_overlay_reference_to_axis(
                        reference_values,
                        sim_values,
                    )
                    ax.plot(
                        freq,
                        scaled_reference,
                        color=color,
                        linestyle="--",
                        linewidth=1.1,
                        label="Mask reference (baseline-corrected, visually scaled)",
                    )
                    ax.legend(loc="upper right")
                else:
                    ax.text(
                        0.02,
                        0.95,
                        "Mask reference has no overlap with this ppm axis",
                        transform=ax.transAxes,
                        va="top",
                        fontsize=11,
                    )
                    ax.legend(loc="upper right")

            axes[-1].set_xlabel("Chemical Shift (ppm)")
            axes[-1].invert_xaxis()
            fig.tight_layout()
            fig.savefig(
                os.path.join(plots_dir, f"mask-reference-overlay_cmp_{spectrum_name}_{acq}.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)

    def _plot_mask_reference_separate_scale(
        self,
        spectrum_name,
        series,
        variant,
        sim_data,
        exp_data,
        exp_freqs,
        plots_dir,
    ):
        if self.mask_reference_overlay_spectra is None:
            return

        metadata = self.mask_reference_overlay_spectra["metadata"]
        metadata_label = (
            f"reference: {metadata['source']}, lw={metadata['linewidth']} Hz, "
            f"sample_rate={metadata['sample_rate']}, samples={metadata['samples']}, "
            f"equal concentration={metadata['concentration']}"
        )
        for acq in ["edit_on", "edit_off"]:
            freq = -np.asarray(exp_freqs[acq], dtype=float)
            for component_name, component_label, ref_color in [
                ("real", "Real", "tab:red"),
                ("imaginary", "Imaginary", "tab:green"),
            ]:
                exp_values = getattr(exp_data[acq], component_name if component_name == "real" else "imag")
                sim_values = getattr(sim_data[acq], component_name if component_name == "real" else "imag")
                reference_values = self._interpolate_overlay_reference(acq, component_name, freq)

                fig, axes = plt.subplots(3, 1, figsize=(20, 10), sharex=True)
                fig.suptitle(
                    f"{series}/{variant}/{spectrum_name} - {acq.replace('_', ' ').title()} - {component_label}\n"
                    f"Mask reference separate scales ({metadata_label})",
                    fontsize=14,
                )
                panels = [
                    (axes[0], exp_values, "Experimental", "tab:blue", f"{component_label} experimental amplitude"),
                    (axes[1], sim_values, "Simulated", "tab:orange", f"{component_label} simulated amplitude"),
                    (
                        axes[2],
                        reference_values,
                        "Mask reference (baseline-corrected)",
                        ref_color,
                        f"{component_label} mask reference amplitude",
                    ),
                ]
                for ax, values, label, color, ylabel in panels:
                    if values is None or not np.any(np.isfinite(values)):
                        ax.text(
                            0.02,
                            0.95,
                            "No overlapping mask reference ppm points",
                            transform=ax.transAxes,
                            va="top",
                            fontsize=11,
                        )
                    else:
                        ax.plot(freq, values, color=color, linewidth=1.0, label=label)
                    for start, end in self._component_ranges(component_name):
                        ax.axvspan(start, end, alpha=0.18, color="yellow")
                    ax.set_ylabel(ylabel)
                    ax.grid(True, alpha=0.3)
                    ax.legend(loc="upper right")

                axes[-1].set_xlabel("Chemical Shift (ppm)")
                axes[-1].invert_xaxis()
                fig.tight_layout()
                fig.savefig(
                    os.path.join(
                        plots_dir,
                        f"mask-reference-separate-scale_cmp_{spectrum_name}_{acq}_{component_name}.png",
                    ),
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close(fig)

    def _plot_component_mask_spectrum_noise(
        self,
        spectrum_name,
        series,
        variant,
        sim_data,
        exp_data,
        errors,
        fit_target_data,
        exp_freqs,
        masks,
        results,
        plots_dir,
    ):
        for acq in ["edit_on", "edit_off"]:
            fig = plt.figure(figsize=(20, 15))
            gs = plt.GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 1])
            gs.update(hspace=0.4, wspace=0.3)

            ax_real = fig.add_subplot(gs[0, :])
            ax_imag = fig.add_subplot(gs[1, :])
            ax_diff = fig.add_subplot(gs[2, 0])
            ax_dist = fig.add_subplot(gs[2, 1])

            fig.suptitle(f'{series}/{variant}/{spectrum_name} - {acq.replace("_", " ").title()}', fontsize=14)

            sim = sim_data[acq]
            exp = exp_data[acq]
            err = errors[acq]
            fit_target = fit_target_data[acq]
            freq = -exp_freqs[acq]
            real_mask = masks[acq]["real"]
            imag_mask = masks[acq]["imaginary"]

            ax_real.plot(freq, exp.real, label="Experimental")
            ax_real.plot(freq, sim.real, label="Simulated")
            ax_real.set_title("Real Component", fontsize=14)
            ax_real.set_xlabel("Chemical Shift (ppm)", fontsize=12)
            ax_real.set_ylabel("Amplitude", fontsize=12)
            ax_real.legend(fontsize=12, loc="upper right")
            ax_real.grid(True, alpha=0.3)
            ax_real.invert_xaxis()
            for start, end in self._component_ranges("real"):
                ax_real.axvspan(start, end, alpha=0.2, color="yellow")
            if results[acq]["real"].get("status") != "fitted":
                ax_real.text(
                    0.02,
                    0.95,
                    f'Real {results[acq]["real"]["status"]}: {results[acq]["real"].get("reason", "unknown")}',
                    transform=ax_real.transAxes,
                    va="top",
                    fontsize=11,
                )

            ax_imag.plot(freq, exp.imag, label="Experimental")
            ax_imag.plot(freq, sim.imag, label="Simulated")
            ax_imag.set_title("Imaginary Component", fontsize=14)
            ax_imag.set_xlabel("Chemical Shift (ppm)", fontsize=12)
            ax_imag.set_ylabel("Amplitude", fontsize=12)
            ax_imag.legend(fontsize=12, loc="upper right")
            ax_imag.grid(True, alpha=0.3)
            ax_imag.invert_xaxis()
            for start, end in self._component_ranges("imaginary"):
                ax_imag.axvspan(start, end, alpha=0.2, color="yellow")
            if results[acq]["imaginary"].get("status") != "fitted":
                ax_imag.text(
                    0.02,
                    0.95,
                    f'Imaginary {results[acq]["imaginary"]["status"]}: {results[acq]["imaginary"].get("reason", "unknown")}',
                    transform=ax_imag.transAxes,
                    va="top",
                    fontsize=11,
                )

            ax_diff.plot(freq, err.real, "r-", label="Real")
            ax_diff.plot(freq, err.imag, "g-", label="Imaginary")
            mae_value = results[acq]["mae_spectrum_fit"]
            mae_label = "NA" if mae_value is None else f"{mae_value:.4e}"
            ax_diff.set_title(
                f"Residual; mean absolute fitted target: {mae_label}",
                fontsize=14,
            )
            ax_diff.set_xlabel("Chemical Shift (ppm)", fontsize=12)
            ax_diff.set_ylabel("Amplitude", fontsize=12)
            ax_diff.legend(fontsize=12, loc="upper right")
            ax_diff.grid(True, alpha=0.3)
            ax_diff.invert_xaxis()
            for start, end in self._component_ranges("real"):
                ax_diff.axvspan(start, end, alpha=0.12, color="red")
            for start, end in self._component_ranges("imaginary"):
                ax_diff.axvspan(start, end, alpha=0.12, color="green")

            error_real = fit_target.real[real_mask & np.isfinite(fit_target.real)]
            error_imag = fit_target.imag[imag_mask & np.isfinite(fit_target.imag)]
            params_real = results[acq]["real"]
            params_imag = results[acq]["imaginary"]
            if params_real.get("status") == "fitted":
                ax_dist.hist(
                    error_real.flatten(),
                    bins="auto",
                    density=True,
                    color="red",
                    alpha=0.4,
                    label=f'Re (MAE: {params_real["mae_error_dist"]:.4e})',
                )
                x_real = np.linspace(np.min(error_real), np.max(error_real), 100)
                y_real = GGNoiseModelFitter().gen_gaussian(
                    x_real, params_real["location"], params_real["scale"], params_real["shape"]
                )
                ax_dist.plot(
                    x_real,
                    y_real,
                    "r-",
                    label=(
                        f'ReFit (mu={params_real["location"]:.2f}, '
                        f'sigma={params_real["scale"]:.2f}, beta={params_real["shape"]:.2f})'
                    ),
                )
            else:
                ax_dist.text(
                    0.02,
                    0.95,
                    f'Real {params_real["status"]}: {params_real.get("reason", "unknown")}',
                    transform=ax_dist.transAxes,
                    va="top",
                    fontsize=11,
                )
            if params_imag.get("status") == "fitted":
                ax_dist.hist(
                    error_imag.flatten(),
                    bins="auto",
                    density=True,
                    color="green",
                    alpha=0.4,
                    label=f'Im (MAE: {params_imag["mae_error_dist"]:.4e})',
                )
                x_imag = np.linspace(np.min(error_imag), np.max(error_imag), 100)
                y_imag = GGNoiseModelFitter().gen_gaussian(
                    x_imag, params_imag["location"], params_imag["scale"], params_imag["shape"]
                )
                ax_dist.plot(
                    x_imag,
                    y_imag,
                    "g-",
                    label=(
                        f'ImFit (mu={params_imag["location"]:.2f}, '
                        f'sigma={params_imag["scale"]:.2f}, beta={params_imag["shape"]:.2f})'
                    ),
                )
            else:
                ax_dist.text(
                    0.02,
                    0.86,
                    f'Imaginary {params_imag["status"]}: {params_imag.get("reason", "unknown")}',
                    transform=ax_dist.transAxes,
                    va="top",
                    fontsize=11,
                )

            real_ranges = ", ".join([f"{start:.1f}-{end:.1f}" for start, end in self._component_ranges("real")])
            imag_ranges = ", ".join([f"{start:.1f}-{end:.1f}" for start, end in self._component_ranges("imaginary")])
            ax_dist.set_title(
                f'Fitted Distribution ({results["fitting_method"]} fit)\n'
                f"Fit target: {self._fit_target_label()}\n"
                f"Real mask: {real_ranges or 'skipped'}\nImaginary mask: {imag_ranges or 'skipped'}",
                fontsize=12,
            )
            ax_dist.set_xlabel("Fitted Value", fontsize=12)
            ax_dist.set_ylabel("Density", fontsize=12)
            x_limits = ax_dist.get_xlim()
            legend_position = "upper right" if np.abs(x_limits[0]) < np.abs(x_limits[1]) else "upper left"
            if ax_dist.get_legend_handles_labels()[0]:
                ax_dist.legend(fontsize=12, loc=legend_position)
            ax_dist.grid(True, alpha=0.3)

            plt.subplots_adjust(top=0.9)
            plt.savefig(
                os.path.join(plots_dir, f"gg-noise_component-filter_cmp_{spectrum_name}_{acq}.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()

    def process_spectrum(self, spectrum, concentrations, variant, plots_dir):
        """Fit components independently while retaining the full target for resampling."""
        spectrum_name = "<unknown>"
        try:
            prepared = self._prepare_spectrum_comparison(spectrum, concentrations)
            spectrum_name = prepared["spectrum_name"]
            simulated_data = prepared["simulated_data"]
            scaled_exp_data = prepared["scaled_exp_data"]
            errors = prepared["errors"]
            fit_target_data = self._select_fit_target_data(errors, scaled_exp_data)
            exp_freqs = prepared["exp_freqs"]

            masks = {
                "edit_on": {
                    "real": self._component_mask(exp_freqs["edit_on"], "real"),
                    "imaginary": self._component_mask(exp_freqs["edit_on"], "imaginary"),
                },
                "edit_off": {
                    "real": self._component_mask(exp_freqs["edit_off"], "real"),
                    "imaginary": self._component_mask(exp_freqs["edit_off"], "imaginary"),
                },
            }
            edit_on_real = self._fit_component_result(
                fit_target_data["edit_on"].real,
                masks["edit_on"]["real"],
                "real",
            )
            edit_on_imag = self._fit_component_result(
                fit_target_data["edit_on"].imag,
                masks["edit_on"]["imaginary"],
                "imaginary",
            )
            edit_off_real = self._fit_component_result(
                fit_target_data["edit_off"].real,
                masks["edit_off"]["real"],
                "real",
            )
            edit_off_imag = self._fit_component_result(
                fit_target_data["edit_off"].imag,
                masks["edit_off"]["imaginary"],
                "imaginary",
            )

            def _masked_mae(acq: str) -> float | None:
                selected_values = []
                if np.any(masks[acq]["real"]):
                    selected_values.append(np.abs(fit_target_data[acq].real[masks[acq]["real"] & np.isfinite(fit_target_data[acq].real)]))
                if np.any(masks[acq]["imaginary"]):
                    selected_values.append(np.abs(fit_target_data[acq].imag[masks[acq]["imaginary"] & np.isfinite(fit_target_data[acq].imag)]))
                if not selected_values or not any(values.size for values in selected_values):
                    return None
                return float(np.mean(np.concatenate(selected_values)))

            results = {
                "scaling": prepared["scaling"],
                "fitting_method": self.fitting_method,
                "fit_target": self.component_fit_target,
                "fit_target_label": self._fit_target_label(),
                "frequency_ranges": self.frequency_ranges,
                "component_frequency_ranges": self.component_frequency_ranges,
                "component_min_samples": self.component_min_samples,
                "config_id": self.config_id,
                "edit_off": {
                    "real": edit_off_real,
                    "imaginary": edit_off_imag,
                    "mae_spectrum_fit": _masked_mae("edit_off"),
                },
                "edit_on": {
                    "real": edit_on_real,
                    "imaginary": edit_on_imag,
                    "mae_spectrum_fit": _masked_mae("edit_on"),
                },
            }

            if self.plot_noise:
                self._plot_component_mask_spectrum_noise(
                    spectrum_name,
                    self.series,
                    variant,
                    simulated_data,
                    scaled_exp_data,
                    errors,
                    fit_target_data,
                    exp_freqs,
                    masks,
                    results,
                    plots_dir,
                )
                self._plot_mask_reference_overlay(
                    spectrum_name,
                    self.series,
                    variant,
                    simulated_data,
                    scaled_exp_data,
                    exp_freqs,
                    masks,
                    plots_dir,
                )
                self._plot_mask_reference_separate_scale(
                    spectrum_name,
                    self.series,
                    variant,
                    simulated_data,
                    scaled_exp_data,
                    exp_freqs,
                    plots_dir,
                )

            self._plot_maxnorm_if_requested(prepared, concentrations, variant, plots_dir)

            target_freq_errors = {
                "edit_on": {
                    "real": fit_target_data["edit_on"].real,
                    "imag": fit_target_data["edit_on"].imag,
                    "freq": exp_freqs["edit_on"],
                },
                "edit_off": {
                    "real": fit_target_data["edit_off"].real,
                    "imag": fit_target_data["edit_off"].imag,
                    "freq": exp_freqs["edit_off"],
                },
            }
            return spectrum_name, results, target_freq_errors, prepared["full_concentrations"]
        except InvalidNoiseReferenceError as exc:
            return self._skipped_reference_result(spectrum, exc)
