# mrsnet/noise_estimator.py - Class for estimating noise parameters from MEGAPRESS spectra
#
# This module defines the NoiseEstimator class, which estimates noise parameters by comparing
# experimental and simulated MEGAPRESS spectra. It uses the NoiseModelFitter class to fit
# generalized Gaussian distributions to the differences between experimental and simulated spectra.
#
# The NoiseEstimator class:
# - Loads experimental spectra and their corresponding concentrations
# - Generates simulated spectra using basis sets and known concentrations
# - Scales the spectra using the NAA peak in the edit-off spectrum
# - Calculates differences between experimental and simulated spectra
# - Fits generalized Gaussian distributions to the real and imaginary components
# - Generates diagnostic plots and saves results for each variant
# - Computes errors across the frequency axis for each series
# - Fits generalized Gaussian distributions to the errors per frequency
# - Saves noise models and frequency errors for each variant
#
# SPDX-FileCopyrightText: Copyright (C) 2025 Frank C Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: Copyright (C) 2025 Oktay Karakus
# SPDX-FileCopyrightText: Copyright (C) 2025 Zien Ma
# SPDX-FileCopyrightText: Copyright (C) 2025 S Shermer <lw1660@gmail.com>, Swansea University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Estimate residual noise from experimental MEGAPRESS spectra and known concentrations."""

import json
import multiprocessing as mp
import os
import sys
import traceback
from functools import partial

import matplotlib.pyplot as plt
import numpy as np

import mrsnet.molecules as molecules
from mrsnet.basis import Basis
from mrsnet.cfg import Cfg
from mrsnet.dataset import Dataset
from mrsnet.noise_model_fitter import GGNoiseModelFitter


class InvalidNoiseReferenceError(ValueError):
    """Report a spectrum that cannot be placed on the NAA reference scale."""


# Class to estimate noise parameters from MEGAPRESS spectra
class GGNoiseEstimator:
    """Compare spectra and fit noise distributions using the established reference scale."""

    def __init__(self, series, output_dir="data/noise-estimation", plot=False,
                 metabolites=None, source='fid-a', manufacturer='siemens',
                 omega=123.23, linewidth=2.0, pulse_sequence='megapress',
                 sample_rate=2000, samples=4096, fitting_method='curve_fit',
                 frequency_ranges=None, freq_analysis_range=None,
                 maxnorm_plot_linewidth=10.0, unit_plot_linewidth=None,
                 maxnorm_plot_only=False, plot_maxnorm=False):
        # Initialize parameters and directories
        self.series = series
        self.base_output_dir = output_dir
        self.frequency_ranges = frequency_ranges
        self.freq_analysis_range = freq_analysis_range

        # Set default metabolites if none provided
        if metabolites is None:
            self.basis_metabolites = sorted(['Cr', 'GABA', 'Glu', 'Gln', 'NAA'])
        else:
            self.basis_metabolites = metabolites

        # Initialize basis parameters
        self.basis_source = source[0] if isinstance(source, list) else source
        self.basis_manufacturer = manufacturer[0] if isinstance(manufacturer, list) else manufacturer
        self.basis_omega = omega[0] if isinstance(omega, list) else omega
        self.basis_linewidth = linewidth[0] if isinstance(linewidth, list) else linewidth
        self.basis_pulse_sequence = pulse_sequence[0] if isinstance(pulse_sequence, list) else pulse_sequence
        self.basis_sample_rate = (abs(int(sample_rate))//2)*2
        self.basis_samples = (abs(int(samples))//2)*2
        self.fitting_method = fitting_method
        self.plot = plot
        self.maxnorm_plot_only = maxnorm_plot_only
        self.plot_noise = plot and not maxnorm_plot_only
        self.plot_maxnorm = plot_maxnorm or maxnorm_plot_only
        if unit_plot_linewidth is not None:
            maxnorm_plot_linewidth = unit_plot_linewidth
        self.maxnorm_plot_linewidth = (
            maxnorm_plot_linewidth[0] if isinstance(maxnorm_plot_linewidth, list) else maxnorm_plot_linewidth
        )
        self.maxnorm_plot_basis = None

        self.freq_errors = {}
        self.full_concentrations = {}

        # Generate basis information string
        basis_info = self._generate_basis_info_string()

        # Create output directories
        self.output_dir = os.path.join(output_dir, f"{series}_{basis_info}_{fitting_method}")
        os.makedirs(self.base_output_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        # Load benchmark data
        self.benchmark_path = os.path.join(Cfg.val['path_benchmark'], series)
        if not os.path.exists(self.benchmark_path):
            raise ValueError(f"Benchmark series {series} not found at {self.benchmark_path}")

        self.conc_file = os.path.join(self.benchmark_path, "concentrations.json")
        if not os.path.exists(self.conc_file):
            raise ValueError(f"Concentrations file not found at {self.conc_file}")

        with open(self.conc_file) as f:
            conc_data = json.load(f)

        # Map concentrations to short names
        self.concentrations = {}
        for spectrum_name, concs in conc_data.items():
            self.concentrations[spectrum_name] = {}
            for name, value in concs.items():
                try:
                    short_name = molecules.short_name(name)
                    self.concentrations[spectrum_name][short_name] = value
                except ValueError:
                    print(f"Warning: Unknown metabolite abbreviation {name}", file=sys.stderr)

        self.metabolites = set(self.basis_metabolites)

        # Validate basis path and search basis
        path_basis = Cfg.val.get('path_basis')
        search_basis = Cfg.val.get('search_basis', [])

        if path_basis is None:
            raise ValueError("path_basis is not set in configuration")

        if not isinstance(path_basis, (str, bytes, os.PathLike)):
            raise TypeError("path_basis must be a string or path-like object")

        if not os.path.exists(path_basis):
            raise ValueError(f"path_basis directory does not exist: {path_basis}")

        if not isinstance(search_basis, list):
            raise TypeError("search_basis must be a list")

        su_bases = Cfg.get_su_bases()
        if self.basis_source in su_bases and self.basis_linewidth is not None:
            raise ValueError(f"Cannot supply {self.basis_source} basis set with linewidths argument")

        # Initialize basis
        try:
            self.basis = Basis(
                metabolites=list(self.metabolites),
                source=self.basis_source,
                manufacturer=self.basis_manufacturer,
                omega=self.basis_omega,
                linewidth=self.basis_linewidth,
                pulse_sequence=self.basis_pulse_sequence,
                sample_rate=self.basis_sample_rate,
                samples=self.basis_samples
            )
            self.basis.setup(path_basis=path_basis, search_basis=search_basis)
        except Exception as e:
            print("Error initializing basis collection:", file=sys.stderr)
            print(f"Error type: {type(e).__name__}", file=sys.stderr)
            print(f"Error details: {e!s}", file=sys.stderr)
            print("Configuration values:", file=sys.stderr)
            print(f"  path_basis: {path_basis}", file=sys.stderr)
            print(f"  search_basis: {search_basis}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise

        if self.plot_maxnorm:
            if self.basis_source in su_bases or self.basis_source == "lcmodel":
                print(
                    f"Warning: skipping max-normalized concentration "
                    f"{self.maxnorm_plot_linewidth:g} Hz plot for {self.basis_source} basis "
                    "because this basis source does not support a linewidth argument.",
                    file=sys.stderr
                )
            else:
                try:
                    self.maxnorm_plot_basis = Basis(
                        metabolites=list(self.metabolites),
                        source=self.basis_source,
                        manufacturer=self.basis_manufacturer,
                        omega=self.basis_omega,
                        linewidth=self.maxnorm_plot_linewidth,
                        pulse_sequence=self.basis_pulse_sequence,
                        sample_rate=self.basis_sample_rate,
                        samples=self.basis_samples
                    )
                    self.maxnorm_plot_basis.setup(path_basis=path_basis, search_basis=search_basis)
                except Exception as e:
                    print(
                        f"Error initializing max-normalized concentration "
                        f"{self.maxnorm_plot_linewidth:g} Hz plot basis:",
                        file=sys.stderr
                    )
                    print(f"Error type: {type(e).__name__}", file=sys.stderr)
                    print(f"Error details: {e!s}", file=sys.stderr)
                    print("Traceback:", file=sys.stderr)
                    self.maxnorm_plot_basis = None
                    if self.maxnorm_plot_only:
                        raise
                    print("Warning: optional max-normalized plots disabled; noise estimation will continue.", file=sys.stderr)

    # Generate a string representing the basis information
    def _generate_basis_info_string(self):
        basis_info = (
            f"{self.basis_source}"
            f"_{self.basis_pulse_sequence}"
            f"_{self.basis_linewidth if self.basis_linewidth is not None else 'none'}"
            f"_{self.basis_sample_rate}"
            f"_{self.basis_samples}"
            f"_{self.basis_omega:.2f}"
        )

        return basis_info

    # Find the NAA peak in the spectrum
    def find_naa_peak(self, data, freq):
        """Find a finite edit-off NAA reference in the internal negative-ppm window."""
        naa_range_mask = (freq <= -1.8) & (freq >= -2.2)

        naa_data = np.abs(data[naa_range_mask])
        naa_freq = freq[naa_range_mask]

        valid = np.isfinite(naa_data)
        naa_data = naa_data[valid]
        naa_freq = naa_freq[valid]
        if naa_data.size == 0:
            raise InvalidNoiseReferenceError("no_finite_naa_reference_points")

        max_idx = np.argmax(naa_data)
        max_val = naa_data[max_idx]
        max_ppm = naa_freq[max_idx]

        return {
            'Max': max_val,
            'Index': max_idx,
            'PPM': max_ppm
        }

    def _skipped_reference_result(self, spectrum, reason):
        name = spectrum["edit_on"].id.split("/")[-2]
        return name, {"status": "skipped", "reason": str(reason), "fitting_method": self.fitting_method}, None, None

    def _plot_maxnorm_if_requested(self, prepared, concentrations, variant, plots_dir):
        if not self.plot_maxnorm or self.maxnorm_plot_basis is None:
            return
        open_figures = set(plt.get_fignums())
        try:
            data = self._build_maxnorm_plot_data(prepared, concentrations)
            self.plot_max_normalized_concentration_comparison(
                prepared["spectrum_name"], self.series, variant, data["simulated_data"],
                data["scaled_exp_data"], data["exp_freqs"], plots_dir, data["sim_concentration_label"]
            )
        except Exception as exc:
            for number in set(plt.get_fignums()) - open_figures:
                plt.close(number)
            if self.maxnorm_plot_only:
                raise
            print(f"Warning: optional max-normalized plot failed for {prepared['spectrum_name']}: {exc}", file=sys.stderr)

    # Plot the noise in the spectrum
    def plot_spectrum_noise(self, spectrum_name, series, variant, sim_data, exp_data, errors, exp_freqs, results, plots_dir):
        """Draw the original simulated, experimental, and residual diagnostics."""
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
            freq = -exp_freqs

            ax_real.plot(freq, exp.real, label='Experimental')
            ax_real.plot(freq, sim.real, label='Simulated')
            ax_real.set_title('Real Component', fontsize=14)
            ax_real.set_xlabel('Chemical Shift (ppm)', fontsize=12)
            ax_real.set_ylabel('Amplitude', fontsize=12)
            ax_real.legend(fontsize=12, loc='upper right')
            ax_real.grid(True, alpha=0.3)
            ax_real.invert_xaxis()

            if self.frequency_ranges:
                for start, end in self.frequency_ranges:
                    ax_real.axvspan(start, end, alpha=0.2, color='yellow')

            ax_imag.plot(freq, exp.imag, label='Experimental')
            ax_imag.plot(freq, sim.imag, label='Simulated')
            ax_imag.set_title('Imaginary Component', fontsize=14)
            ax_imag.set_xlabel('Chemical Shift (ppm)', fontsize=12)
            ax_imag.set_ylabel('Amplitude', fontsize=12)
            ax_imag.legend(fontsize=12, loc='upper right')
            ax_imag.grid(True, alpha=0.3)
            ax_imag.invert_xaxis()

            if self.frequency_ranges:
                for start, end in self.frequency_ranges:
                    ax_imag.axvspan(start, end, alpha=0.2, color='yellow')

            ax_diff.plot(freq, err.real, 'r-', label='Real')
            ax_diff.plot(freq, err.imag, 'g-', label='Imaginary')
            ax_diff.set_title(f'Difference (Experimental - Simulated, MAE: {results[acq]["mae_spectrum_fit"]:.4e})', fontsize=14)
            ax_diff.set_xlabel('Chemical Shift (ppm)', fontsize=12)
            ax_diff.set_ylabel('Amplitude', fontsize=12)
            ax_diff.legend(fontsize=12, loc='upper right')
            ax_diff.grid(True, alpha=0.3)
            ax_diff.invert_xaxis()

            if self.frequency_ranges:
                for start, end in self.frequency_ranges:
                    ax_diff.axvspan(start, end, alpha=0.2, color='yellow')

            if self.frequency_ranges:
                mask = np.zeros_like(freq, dtype=bool)
                for start, end in self.frequency_ranges:
                    mask |= (start <= freq) & (freq <= end)
            else:
                mask = np.ones_like(freq, dtype=bool)

            error_real = err.real[mask]
            ax_dist.hist(error_real.flatten(), bins='auto', density=True, color='red',
                        alpha=0.4, label=f'Re (MAE: {results[acq]["real"]["mae_error_dist"]:.4e})')

            error_imag = err.imag[mask]
            ax_dist.hist(error_imag.flatten(), bins='auto', density=True, color='green',
                        alpha=0.4, label=f'Im (MAE: {results[acq]["imaginary"]["mae_error_dist"]:.4e})')

            params_real = results[acq]["real"]
            params_imag = results[acq]["imaginary"]

            x_real = np.linspace(np.min(error_real), np.max(error_real), 100)
            x_imag = np.linspace(np.min(error_imag), np.max(error_imag), 100)

            y_real = GGNoiseModelFitter().gen_gaussian(x_real, params_real["location"], params_real["scale"], params_real["shape"])
            y_imag = GGNoiseModelFitter().gen_gaussian(x_imag, params_imag["location"], params_imag["scale"], params_imag["shape"])

            ax_dist.plot(x_real, y_real, 'r-',
                        label=f'ReFit (μ={params_real["location"]:.2f}, σ={params_real["scale"]:.2f}, β={params_real["shape"]:.2f})')  # noqa: RUF001
            ax_dist.plot(x_imag, y_imag, 'g-',
                        label=f'ImFit (μ={params_imag["location"]:.2f}, σ={params_imag["scale"]:.2f}, β={params_imag["shape"]:.2f})')  # noqa: RUF001

            if self.frequency_ranges:
                ranges_str = ", ".join([f"{start:.1f}-{end:.1f}" for start, end in self.frequency_ranges])
                title = f'Error Distribution ({results["fitting_method"]} fit)\nFrequency ranges (ppm): {ranges_str}'
            else:
                title = f'Error Distribution ({results["fitting_method"]} fit)'

            ax_dist.set_title(title, fontsize=14)
            ax_dist.set_xlabel('Error Amplitude', fontsize=12)
            ax_dist.set_ylabel('Density', fontsize=12)
            x_limits = ax_dist.get_xlim()
            if np.abs(0 - x_limits[0]) < np.abs(0 - x_limits[1]):
                legend_position = 'upper right'
            else:
                legend_position = 'upper left'
            ax_dist.legend(fontsize=12, loc=legend_position)
            ax_dist.grid(True, alpha=0.3)

            plt.subplots_adjust(top=0.9)

            plt.savefig(os.path.join(plots_dir, f'gg-noise_cmp_{spectrum_name}_{acq}.png'), dpi=300, bbox_inches='tight')
            plt.close()

    # Plot experimental spectra against max-normalized simulated spectra with an independent linewidth.
    def _format_concentration_label(self, concentrations):
        active_parts = []
        for metab, value in concentrations.items():
            if float(value) > 0:
                active_parts.append(f"{metab}_{float(value):g}mM")
        if len(active_parts) == 0:
            return "all_zero"
        return "_".join(active_parts)

    def plot_max_normalized_concentration_comparison(
        self, spectrum_name, series, variant, sim_data, exp_data, exp_freqs, plots_dir, sim_concentration_label
    ):
        """Compare a phantom with its equal-maximum-concentration simulation."""
        linewidth_label = f"{self.maxnorm_plot_linewidth:g} Hz"
        linewidth_file_tag = f"{self.maxnorm_plot_linewidth:g}".replace(".", "p")
        for acq in ["edit_on", "edit_off"]:
            fig = plt.figure(figsize=(20, 10))
            gs = plt.GridSpec(2, 1, figure=fig)
            gs.update(hspace=0.35)

            ax_real = fig.add_subplot(gs[0, 0])
            ax_imag = fig.add_subplot(gs[1, 0])

            fig.suptitle(
                f'{series}/{variant}/{spectrum_name}\n'
                f'Simulated: {sim_concentration_label} | {acq.replace("_", " ").title()} | linewidth = {linewidth_label}',
                fontsize=14
            )

            sim = sim_data[acq]
            exp = exp_data[acq]
            freq = -exp_freqs[acq]

            ax_real.plot(freq, exp.real, label='Experimental')
            ax_real.plot(
                freq,
                sim.real,
                label=f'Simulated {linewidth_label}, concentrations = max'
            )
            ax_real.set_title('Real Component', fontsize=14)
            ax_real.set_xlabel('Chemical Shift (ppm)', fontsize=12)
            ax_real.set_ylabel('Amplitude', fontsize=12)
            ax_real.legend(fontsize=12, loc='upper right')
            ax_real.grid(True, alpha=0.3)
            ax_real.invert_xaxis()

            ax_imag.plot(freq, exp.imag, label='Experimental')
            ax_imag.plot(
                freq,
                sim.imag,
                label=f'Simulated {linewidth_label}, concentrations = max'
            )
            ax_imag.set_title('Imaginary Component', fontsize=14)
            ax_imag.set_xlabel('Chemical Shift (ppm)', fontsize=12)
            ax_imag.set_ylabel('Amplitude', fontsize=12)
            ax_imag.legend(fontsize=12, loc='upper right')
            ax_imag.grid(True, alpha=0.3)
            ax_imag.invert_xaxis()

            plt.subplots_adjust(top=0.88)
            plot_name = f'max-conc-lw:{linewidth_file_tag}hz_cmp_{spectrum_name}_{acq}.png'
            plt.savefig(
                os.path.join(plots_dir, plot_name),
                dpi=300,
                bbox_inches='tight'
            )
            plt.close()

    def _prepare_spectrum_comparison(self, spectrum, concentrations):
        spectrum_name = spectrum["edit_on"].id.split("/")[-2]
        try:
            naa_concentration = float(concentrations.get("NAA", 0.0))
        except (TypeError, ValueError) as exc:
            raise InvalidNoiseReferenceError("invalid_naa_concentration") from exc
        if not np.isfinite(naa_concentration) or naa_concentration <= 0:
            raise InvalidNoiseReferenceError("non_positive_or_missing_naa_concentration")
        exp_on, exp_freq_on = spectrum["edit_on"].get_f()
        exp_off, exp_freq_off = spectrum["edit_off"].get_f()

        full_concentrations = dict.fromkeys(self.basis.metabolites, 0.0)
        full_concentrations.update(concentrations)
        spectra, _ = self.basis.combine(full_concentrations, id=f"{spectrum_name}-sim")
        sim_on, sim_freq_on = spectra["edit_on"].get_f()
        sim_off, sim_freq_off = spectra["edit_off"].get_f()

        resampled_on = np.interp(exp_freq_on, sim_freq_on, sim_on.real) + 1j * np.interp(exp_freq_on, sim_freq_on, sim_on.imag)
        resampled_off = np.interp(exp_freq_off, sim_freq_off, sim_off.real) + 1j * np.interp(exp_freq_off, sim_freq_off, sim_off.imag)

        naa_exp = self.find_naa_peak(exp_off, exp_freq_off)
        naa_basis_spectrum = self.basis.spectra['NAA']['edit_off']
        naa_basis_fft, _ = naa_basis_spectrum.get_f()
        naa_basis_max = np.max(np.abs(naa_basis_fft))
        if not np.isfinite(naa_exp['Max']) or naa_exp['Max'] <= 0:
            raise InvalidNoiseReferenceError("invalid_experimental_naa_peak")
        if not np.isfinite(naa_basis_max) or naa_basis_max <= 0:
            raise InvalidNoiseReferenceError("invalid_simulated_naa_peak")
        scaling = naa_basis_max / naa_exp['Max'] * naa_concentration
        if not np.isfinite(scaling) or scaling <= 0:
            raise InvalidNoiseReferenceError("invalid_naa_scaling_factor")

        exp_on = exp_on * scaling
        exp_off = exp_off * scaling

        simulated_data = {
            "edit_on": resampled_on,
            "edit_off": resampled_off
        }
        scaled_exp_data = {
            "edit_on": exp_on,
            "edit_off": exp_off
        }

        errors = {
            "edit_on": scaled_exp_data["edit_on"] - simulated_data["edit_on"],
            "edit_off": scaled_exp_data["edit_off"] - simulated_data["edit_off"]
        }

        freq_errors = {
            "edit_on": {
                "real": errors["edit_on"].real,
                "imag": errors["edit_on"].imag,
                "freq": exp_freq_on
            },
            "edit_off": {
                "real": errors["edit_off"].real,
                "imag": errors["edit_off"].imag,
                "freq": exp_freq_off
            }
        }

        return {
            "spectrum_name": spectrum_name,
            "full_concentrations": full_concentrations,
            "simulated_data": simulated_data,
            "scaled_exp_data": scaled_exp_data,
            "errors": errors,
            "freq_errors": freq_errors,
            "exp_freqs": {
                "edit_on": exp_freq_on,
                "edit_off": exp_freq_off
            },
            "naa_exp": naa_exp,
            "scaling": float(scaling)
        }

    def _build_maxnorm_plot_data(self, prepared, concentrations):
        positive_concentrations = [float(value) for value in concentrations.values() if value > 0]
        max_concentration = max(positive_concentrations) if positive_concentrations else 1.0
        maxnorm_concentrations = dict.fromkeys(self.maxnorm_plot_basis.metabolites, 0.0)
        for metab, value in concentrations.items():
            if metab in maxnorm_concentrations and value > 0:
                maxnorm_concentrations[metab] = max_concentration
        sim_concentration_label = self._format_concentration_label(maxnorm_concentrations)

        spectrum_name = prepared["spectrum_name"]
        maxnorm_spectra, _ = self.maxnorm_plot_basis.combine(
            maxnorm_concentrations,
            id=f"{spectrum_name}-maxnorm-conc-lw{self.maxnorm_plot_linewidth:g}hz-sim"
        )
        maxnorm_sim_on, maxnorm_sim_freq_on = maxnorm_spectra["edit_on"].get_f()
        maxnorm_sim_off, maxnorm_sim_freq_off = maxnorm_spectra["edit_off"].get_f()

        exp_freq_on = prepared["exp_freqs"]["edit_on"]
        exp_freq_off = prepared["exp_freqs"]["edit_off"]
        maxnorm_resampled_on = (
            np.interp(exp_freq_on, maxnorm_sim_freq_on, maxnorm_sim_on.real)
            + 1j * np.interp(exp_freq_on, maxnorm_sim_freq_on, maxnorm_sim_on.imag)
        )
        maxnorm_resampled_off = (
            np.interp(exp_freq_off, maxnorm_sim_freq_off, maxnorm_sim_off.real)
            + 1j * np.interp(exp_freq_off, maxnorm_sim_freq_off, maxnorm_sim_off.imag)
        )

        naa_maxnorm_basis_spectrum = self.maxnorm_plot_basis.spectra['NAA']['edit_off']
        naa_maxnorm_basis_fft, _ = naa_maxnorm_basis_spectrum.get_f()
        naa_maxnorm_basis_max = np.max(np.abs(naa_maxnorm_basis_fft))
        maxnorm_scaling = naa_maxnorm_basis_max / prepared["naa_exp"]['Max'] * concentrations['NAA']
        scaling = prepared["scaling"]

        return {
            "simulated_data": {
                "edit_on": maxnorm_resampled_on,
                "edit_off": maxnorm_resampled_off
            },
            "scaled_exp_data": {
                "edit_on": prepared["scaled_exp_data"]["edit_on"] / scaling * maxnorm_scaling,
                "edit_off": prepared["scaled_exp_data"]["edit_off"] / scaling * maxnorm_scaling
            },
            "exp_freqs": prepared["exp_freqs"],
            "sim_concentration_label": sim_concentration_label
        }

    # Fit frequency errors using generalized Gaussian distributions
    def _fit_frequency_errors(self, args):
        freq_idx, errors_real, errors_imag = args
        fit_func = GGNoiseModelFitter(self.fitting_method).fit_generalized_gaussian_mcmc if self.fitting_method == 'mcmc' else GGNoiseModelFitter(self.fitting_method).fit_generalized_gaussian_curve_fit

        try:
            real_fit = fit_func(errors_real)
            imag_fit = fit_func(errors_imag)
            return freq_idx, real_fit, imag_fit
        except Exception as e:
            print(f"Error fitting frequency {freq_idx}: {e}", file=sys.stderr)
            return freq_idx, None, None

    def _frequency_is_selected(self, internal_ppm):
        return True

    def _frequency_component_mask(self, internal_ppm, component):
        return np.ones(len(internal_ppm), dtype=bool)

    def _frequency_result_metadata(self, results):
        return {"fit_target": "residual", "fitting_method": self.fitting_method}

    # Plot frequency errors
    def plot_frequency_errors(self, in_freqs, errors, results, output_path):
        """Plot selected finite samples and numerically valid frequency fits."""
        freqs = -in_freqs

        fig_hist, axes_hist = plt.subplots(2, 2, figsize=(20, 15))
        fig_hist.suptitle('Error Distributions Across Frequencies', fontsize=16)

        for ax_row, acq in enumerate(['edit_on', 'edit_off']):
            for ax_col, comp in enumerate(['real', 'imag']):
                ax = axes_hist[ax_row, ax_col]

                flat_errors = errors[acq][comp].flatten()
                flat_freqs = np.tile(freqs, errors[acq][comp].shape[0])
                selected = np.tile(
                    self._frequency_component_mask(in_freqs, comp), errors[acq][comp].shape[0]
                ) & np.isfinite(flat_errors)
                if not np.any(selected):
                    ax.set_title(f'{acq} {comp}: no selected finite samples')
                    continue
                hist, xedges, yedges = np.histogram2d(
                    flat_freqs[selected],
                    flat_errors[selected],
                    bins=[errors[acq][comp].shape[1], 100]
                )

                grid_x, grid_y = np.meshgrid((xedges[:-1] + xedges[1:])/2,
                                   (yedges[:-1] + yedges[1:])/2)

                pcm = ax.pcolormesh(grid_x, grid_y, hist.T, cmap='viridis', shading='auto')
                fig_hist.colorbar(pcm, ax=ax, label='Count')

                ax.set_xlabel('Frequency (ppm)', fontsize=12)
                ax.set_ylabel('Error Amplitude', fontsize=12)
                ax.set_title(f'{acq} {comp}', fontsize=14)

                ax.invert_xaxis()

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        fig_fit, axes_fit = plt.subplots(2, 2, figsize=(20, 15))
        fig_fit.suptitle('Fitted Distribution Parameters', fontsize=16)

        for ax_row, acq in enumerate(['edit_on', 'edit_off']):
            for ax_col, comp in enumerate(['real', 'imag']):
                ax = axes_fit[ax_row, ax_col]
                ax2 = ax.twinx()

                valid_freqs = []
                scales = []
                shapes = []
                locs = []

                for freq_idx in sorted(results[acq][comp].keys()):
                    fit = results[acq][comp][freq_idx]
                    if fit is not None and fit.get('status', 'fitted') == 'fitted':
                        valid_freqs.append(freqs[freq_idx])
                        scales.append(fit['scale'])
                        shapes.append(fit['shape'])
                        locs.append(fit['location'])

                if valid_freqs:
                    ax.errorbar(valid_freqs, locs, yerr=scales,
                                fmt='r.', markersize=5,
                                ecolor='blue', capsize=2,
                                label='μ ± α', zorder=2)  # noqa: RUF001

                    ax2.scatter(valid_freqs, shapes, marker='o', c='g',
                                      label='β (shape)', zorder=3)
                    ax2.set_ylabel('Shape Parameter (β)', color='g', fontsize=12)
                    ax2.tick_params(axis='y', labelcolor='g')
                    ax2.grid(True, axis='y', linestyle='--', alpha=0.3, color='g')

                    ax2.set_ylim([0, max(shapes) * 1.2])

                ax.set_xlabel('Frequency (ppm)', fontsize=12)
                ax.set_ylabel('Error Amplitude', fontsize=12)
                ax.set_title(f'{acq} {comp}', fontsize=14)
                ax.grid(True, alpha=0.3)

                lines1, labels1 = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines1 + lines2, labels1 + labels2,
                          loc='upper right', fontsize=12)

                ax.invert_xaxis()

        plt.tight_layout()
        fit_path = output_path.replace('.png', '_gg-noise_models.png')
        plt.savefig(fit_path, dpi=300, bbox_inches='tight')
        plt.close()

    # Analyze frequency errors
    def analyze_frequency_errors(self):
        """Fit each selected frequency across spectra on a common ppm grid."""
        if not self.freq_errors:
            results = {
                "freqs": [], "edit_on": {"real": {}, "imag": {}}, "edit_off": {"real": {}, "imag": {}},
                "status": "skipped", "reason": "no_valid_spectra"
            }
            results.update(self._frequency_result_metadata(results))
            with open(os.path.join(self.output_dir, 'frequency_errors_gg-noise_model.json'), 'w') as handle:
                json.dump(results, handle, indent=2, allow_nan=False)
            np.savez_compressed(
                os.path.join(self.output_dir, 'frequency_errors.npz'), frequencies=np.array([]),
                concentrations=np.array([]), **{f"{acq}_{comp}": np.empty((0, 0))
                    for acq in ['edit_on', 'edit_off'] for comp in ['real', 'imag']}
            )
            return results
        results = {
            'edit_on': {'real': {}, 'imag': {}},
            'edit_off': {'real': {}, 'imag': {}}
        }

        all_freqs = []
        ref_freqs = None
        needs_resample = self.freq_analysis_range is not None
        for freq_errors in self.freq_errors.values():
            for acq in ['edit_on', 'edit_off']:
                curr_freqs = np.asarray(freq_errors[acq]["freq"])
                all_freqs.append(curr_freqs)
                if ref_freqs is None:
                    ref_freqs = curr_freqs
                elif len(curr_freqs) != len(ref_freqs) or not np.allclose(curr_freqs, ref_freqs):
                    needs_resample = True

        if ref_freqs is None:
            raise ValueError("No frequency errors available for analysis")

        if self.freq_analysis_range is not None:
            freqs = -self.freq_analysis_range
        else:
            overlap_min = max(np.min(curr_freqs) for curr_freqs in all_freqs)
            overlap_max = min(np.max(curr_freqs) for curr_freqs in all_freqs)
            if overlap_min >= overlap_max:
                raise ValueError("No overlapping frequency range across spectra")

            candidate_freqs = []
            for curr_freqs in all_freqs:
                mask = (curr_freqs >= overlap_min) & (curr_freqs <= overlap_max)
                if np.count_nonzero(mask) == 0:
                    continue
                candidate_freqs.append(curr_freqs[mask])
            if len(candidate_freqs) == 0:
                raise ValueError("Unable to determine a common frequency grid across spectra")
            freqs = min(candidate_freqs, key=len)

        if needs_resample:
            resampled_errors = {}
            for spectrum_name, freq_errors in self.freq_errors.items():
                resampled_errors[spectrum_name] = {}
                for acq in ['edit_on', 'edit_off']:
                    orig_freqs = np.asarray(freq_errors[acq]["freq"])
                    resampled_errors[spectrum_name][acq] = {
                        "real": np.interp(freqs, orig_freqs, freq_errors[acq]["real"], left=np.nan, right=np.nan),
                        "imag": np.interp(freqs, orig_freqs, freq_errors[acq]["imag"], left=np.nan, right=np.nan),
                        "freq": freqs
                    }
            self.freq_errors = resampled_errors
        else:
            freqs = ref_freqs

        self.frequency_analysis_freqs = freqs

        results = {
            'edit_on': {'real': {}, 'imag': {}},
            'edit_off': {'real': {}, 'imag': {}},
            'freqs': freqs.tolist()
        }

        errors = {
            'edit_on': {
                'real': np.ndarray(shape=(len(self.freq_errors), len(freqs))),
                'imag': np.ndarray(shape=(len(self.freq_errors), len(freqs)))
            },
            'edit_off': {
                'real': np.ndarray(shape=(len(self.freq_errors), len(freqs))),
                'imag': np.ndarray(shape=(len(self.freq_errors), len(freqs)))
            }
        }

        for acq in ['edit_on', 'edit_off']:
            for comp in ['real', 'imag']:
                errors[acq][comp] = np.stack([self.freq_errors[key][acq][comp] for key in sorted(self.freq_errors.keys())])
        concs = np.stack([self.full_concentrations[key] for key in sorted(self.freq_errors.keys())])

        num_cores = max(1, mp.cpu_count() - 2)
        with mp.Pool(num_cores) as pool:
            for acq in ['edit_on', 'edit_off']:
                freq_args = []
                for freq_idx in range(len(freqs)):
                    if not self._frequency_is_selected(freqs[freq_idx]):
                        continue
                    freq_args.append((
                        freq_idx,
                        errors[acq]['real'][:, freq_idx],
                        errors[acq]['imag'][:, freq_idx]
                    ))

                freq_results = pool.map(self._fit_frequency_errors, freq_args)

                for freq_idx, real_fit, imag_fit in freq_results:
                    if real_fit is not None:
                        results[acq]['real'][freq_idx] = real_fit
                    if imag_fit is not None:
                        results[acq]['imag'][freq_idx] = imag_fit

        if self.plot:
            self.plot_frequency_errors(
                freqs,
                errors,
                results,
                os.path.join(self.output_dir, 'frequency_errors.png')
            )

        fit_results = {
            'freqs': freqs.tolist(),
            'edit_on': {
                'real': results['edit_on']['real'],
                'imag': results['edit_on']['imag']
            },
            'edit_off': {
                'real': results['edit_off']['real'],
                'imag': results['edit_off']['imag']
            }
        }
        fit_results.update(self._frequency_result_metadata(fit_results))

        with open(os.path.join(self.output_dir, 'frequency_errors_gg-noise_model.json'), 'w') as f:
            json.dump(fit_results, f, indent=2)

        np.savez_compressed(
            os.path.join(self.output_dir, 'frequency_errors.npz'),
            concentrations=concs,
            frequencies=freqs,
            edit_on_real=errors['edit_on']['real'],
            edit_on_imag=errors['edit_on']['imag'],
            edit_off_real=errors['edit_off']['real'],
            edit_off_imag=errors['edit_off']['imag']
        )

        return results

    # Process a single spectrum
    def process_spectrum(self, spectrum, concentrations, variant, plots_dir):
        """Fit one phantom using the original shared-filter residual path."""
        spectrum_name = "<unknown>"
        try:
            prepared = self._prepare_spectrum_comparison(spectrum, concentrations)
            spectrum_name = prepared["spectrum_name"]
            simulated_data = prepared["simulated_data"]
            scaled_exp_data = prepared["scaled_exp_data"]
            errors = prepared["errors"]
            freq_errors = prepared["freq_errors"]
            exp_freq_on = prepared["exp_freqs"]["edit_on"]
            exp_freq_off = prepared["exp_freqs"]["edit_off"]

            if self.frequency_ranges:
                mask_on = np.zeros_like(exp_freq_on, dtype=bool)
                mask_off = np.zeros_like(exp_freq_off, dtype=bool)
                for start, end in self.frequency_ranges:
                    mask_on |= (-end <= exp_freq_on) & (exp_freq_on <= -start)
                    mask_off |= (-end <= exp_freq_off) & (exp_freq_off <= -start)
            else:
                mask_on = np.ones_like(exp_freq_on, dtype=bool)
                mask_off = np.ones_like(exp_freq_off, dtype=bool)

            mae_on = np.mean(np.abs(errors["edit_on"][mask_on]))
            mae_off = np.mean(np.abs(errors["edit_off"][mask_off]))

            fit_func = GGNoiseModelFitter(self.fitting_method).fit_generalized_gaussian_mcmc if self.fitting_method == 'mcmc' else GGNoiseModelFitter(self.fitting_method).fit_generalized_gaussian_curve_fit
            edit_on_real = fit_func(errors["edit_on"].real[mask_on])
            edit_on_imag = fit_func(errors["edit_on"].imag[mask_on])
            edit_off_real = fit_func(errors["edit_off"].real[mask_off])
            edit_off_imag = fit_func(errors["edit_off"].imag[mask_off])

            results = {
                "scaling": prepared["scaling"],
                "fitting_method": self.fitting_method,
                "frequency_ranges": self.frequency_ranges,
                "edit_off": {
                    "real": edit_off_real,
                    "imaginary": edit_off_imag,
                    "mae_spectrum_fit": float(mae_off)
                },
                "edit_on": {
                    "real": edit_on_real,
                    "imaginary": edit_on_imag,
                    "mae_spectrum_fit": float(mae_on)
                }
            }

            if self.plot_noise:
                self.plot_spectrum_noise(spectrum_name,
                                         self.series,
                                         variant,
                                         simulated_data,
                                         scaled_exp_data,
                                         errors,
                                         exp_freq_off,
                                         results,
                                         plots_dir)

            self._plot_maxnorm_if_requested(prepared, concentrations, variant, plots_dir)

            return spectrum_name, results, freq_errors, prepared["full_concentrations"]

        except InvalidNoiseReferenceError as exc:
            return self._skipped_reference_result(spectrum, exc)
        except Exception as e:
            print(f"Error processing spectrum {spectrum_name} for variant {variant}:", file=sys.stderr)
            print(f"Error type: {type(e).__name__}", file=sys.stderr)
            print(f"Error details: {e!s}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise

    def process_maxnorm_plot_spectrum(self, spectrum, concentrations, variant, plots_dir):
        """Generate an explicitly requested comparison without estimating noise."""
        spectrum_name = "<unknown>"
        try:
            prepared = self._prepare_spectrum_comparison(spectrum, concentrations)
            spectrum_name = prepared["spectrum_name"]
            if self.maxnorm_plot_basis is None:
                return spectrum_name

            self._plot_maxnorm_if_requested(prepared, concentrations, variant, plots_dir)
            return spectrum_name
        except InvalidNoiseReferenceError as exc:
            print(f"Skipping max-normalized plot: {exc}", file=sys.stderr)
            return spectrum["edit_on"].id.split("/")[-2]
        except Exception as e:
            print(f"Error generating max-normalized plot for spectrum {spectrum_name} in variant {variant}:", file=sys.stderr)
            print(f"Error type: {type(e).__name__}", file=sys.stderr)
            print(f"Error details: {e!s}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise

    # Run the noise estimation process per spectrum
    def analyze_spectra_errors(self):
        """Save per-phantom results and collect only valid reference-scaled spectra."""
        try:
            series_path = os.path.join(Cfg.val['path_benchmark'], self.series)
            preferred_variants = ["MEGA_Combi_WS_ON", "MEGA_RAW_Combi_WS_ON"]
            variants = []
            for variant in preferred_variants:
                variant_path = os.path.join(series_path, variant)
                if os.path.isdir(variant_path):
                    variants.append(variant)
            if len(variants) == 0:
                raise ValueError(
                    f"No supported benchmark variants found for {self.series} in {series_path}. "
                    f"Expected one of: {', '.join(preferred_variants)}"
                )

            for variant in variants:
                variant_output_dir = os.path.join(self.output_dir, variant)
                os.makedirs(variant_output_dir, exist_ok=True)

                plots_dir = os.path.join(variant_output_dir, "plots") if (self.plot_noise or self.plot_maxnorm) else None
                if plots_dir is not None:
                    os.makedirs(plots_dir, exist_ok=True)

                exp_dataset = Dataset(self.series)
                exp_dataset.load_dicoms(
                    os.path.join(Cfg.val['path_benchmark'], self.series, variant),
                    concentrations=self.conc_file,
                    metabolites=list(self.metabolites),
                    verbose=1
                )

                results = {
                    "series": self.series,
                    "variant": variant,
                    "fitting_method": self.fitting_method,
                    "frequency_ranges": self.frequency_ranges,
                    "spectra": {}
                }

                num_cores = max(1, mp.cpu_count() - 2)
                with mp.Pool(num_cores) as pool:
                    process_func = partial(self.process_spectrum, variant=variant, plots_dir=plots_dir)

                    spectrum_results = pool.starmap(
                        process_func,
                        zip(exp_dataset.spectra, exp_dataset.concentrations, strict=True)
                    )

                    for spectrum_name, spectrum_result, freq_errors, full_concentrations in spectrum_results:
                        if spectrum_result is not None:
                            results["spectra"][spectrum_name] = spectrum_result
                            if freq_errors is not None:
                                self.freq_errors[self.series+"-"+variant+"-"+spectrum_name] = freq_errors
                                self.full_concentrations[self.series+"-"+variant+"-"+spectrum_name] = full_concentrations

                output_file = os.path.join(variant_output_dir, "spectra_gg-noise_models.json")
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=2)

            return results

        except Exception as e:
            print("Error during noise estimation:", file=sys.stderr)
            print(f"Error type: {type(e).__name__}", file=sys.stderr)
            print(f"Error details: {e!s}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise

    def plot_maxnorm_comparisons(self):
        """Generate standalone maximum-concentration plots for supported variants."""
        if self.maxnorm_plot_basis is None:
            print(
                "Skipping max-normalized comparison plots because the selected basis source does not support linewidth-specific plotting.",
                file=sys.stderr
            )
            return

        try:
            series_path = os.path.join(Cfg.val['path_benchmark'], self.series)
            preferred_variants = ["MEGA_Combi_WS_ON", "MEGA_RAW_Combi_WS_ON"]
            variants = []
            for variant in preferred_variants:
                variant_path = os.path.join(series_path, variant)
                if os.path.isdir(variant_path):
                    variants.append(variant)
            if len(variants) == 0:
                raise ValueError(
                    f"No supported benchmark variants found for {self.series} in {series_path}. "
                    f"Expected one of: {', '.join(preferred_variants)}"
                )

            for variant in variants:
                variant_output_dir = os.path.join(self.output_dir, variant)
                os.makedirs(variant_output_dir, exist_ok=True)
                plots_dir = os.path.join(variant_output_dir, "plots")
                os.makedirs(plots_dir, exist_ok=True)

                exp_dataset = Dataset(self.series)
                exp_dataset.load_dicoms(
                    os.path.join(Cfg.val['path_benchmark'], self.series, variant),
                    concentrations=self.conc_file,
                    metabolites=list(self.metabolites),
                    verbose=1
                )

                num_cores = max(1, mp.cpu_count() - 2)
                with mp.Pool(num_cores) as pool:
                    process_func = partial(self.process_maxnorm_plot_spectrum, variant=variant, plots_dir=plots_dir)
                    pool.starmap(
                        process_func,
                        zip(exp_dataset.spectra, exp_dataset.concentrations, strict=True)
                    )
        except Exception as e:
            print("Error during max-normalized comparison plot generation:", file=sys.stderr)
            print(f"Error type: {type(e).__name__}", file=sys.stderr)
            print(f"Error details: {e!s}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise
