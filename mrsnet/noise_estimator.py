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

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import traceback
import multiprocessing as mp
from functools import partial

from mrsnet.cfg import Cfg
from mrsnet.dataset import Dataset
from mrsnet.basis import Basis
import mrsnet.molecules as molecules
from mrsnet.noise_model_fitter import GGNoiseModelFitter

# Class to estimate noise parameters from MEGAPRESS spectra
class GGNoiseEstimator:
    def __init__(self, series, output_dir="data/noise-estimation", plot=False,
                 metabolites=None, source='fid-a', manufacturer='siemens',
                 omega=123.23, linewidth=2.0, pulse_sequence='megapress',
                 sample_rate=2000, samples=4096, fitting_method='curve_fit',
                 frequency_ranges=None, freq_analysis_range=None):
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

        self.freq_errors = {}
        self.full_concentrations = {}

        # Generate basis information string
        basis_info = self._generate_basis_info_string()

        # Create output directories
        self.output_dir = os.path.join(output_dir, f"{series}_{basis_info}_{fitting_method}")
        os.makedirs(self.base_output_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        # Load benchmark data
        self.benchmark_path = os.path.join("data", "benchmark", series)
        if not os.path.exists(self.benchmark_path):
            raise ValueError(f"Benchmark series {series} not found at {self.benchmark_path}")

        self.conc_file = os.path.join(self.benchmark_path, "concentrations.json")
        if not os.path.exists(self.conc_file):
            raise ValueError(f"Concentrations file not found at {self.conc_file}")

        with open(self.conc_file, 'r') as f:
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
            raise TypeError(f"path_basis must be a string or path-like object")

        if not os.path.exists(path_basis):
            raise ValueError(f"path_basis directory does not exist: {path_basis}")

        if not isinstance(search_basis, list):
            raise TypeError(f"search_basis must be a list")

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
            print(f"Error details: {str(e)}", file=sys.stderr)
            print("Configuration values:", file=sys.stderr)
            print(f"  path_basis: {path_basis}", file=sys.stderr)
            print(f"  search_basis: {search_basis}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise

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
        naa_range_mask = (freq <= -1.8) & (freq >= -2.2)

        naa_data = np.abs(data[naa_range_mask])
        naa_freq = freq[naa_range_mask]

        max_idx = np.argmax(naa_data)
        max_val = naa_data[max_idx]
        max_ppm = naa_freq[max_idx]

        return {
            'Max': max_val,
            'Index': max_idx,
            'PPM': max_ppm
        }

    # Plot the noise in the spectrum
    def plot_spectrum_noise(self, spectrum_name, series, variant, sim_data, exp_data, errors, exp_freqs, results, plots_dir):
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
                ymin, ymax = ax_real.get_ylim()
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
                ymin, ymax = ax_imag.get_ylim()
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
                ymin, ymax = ax_diff.get_ylim()
                for start, end in self.frequency_ranges:
                    ax_diff.axvspan(start, end, alpha=0.2, color='yellow')

            if self.frequency_ranges:
                mask = np.zeros_like(freq, dtype=bool)
                for start, end in self.frequency_ranges:
                    mask |= (start <= freq) & (freq <= end)
            else:
                mask = np.ones_like(freq, dtype=bool)

            error_real = err.real[mask]
            hist_real, bins_real = np.histogram(error_real.flatten(), bins='auto', density=True)
            center_real = (bins_real[:-1] + bins_real[1:]) / 2
            ax_dist.hist(error_real.flatten(), bins='auto', density=True, color='red',
                        alpha=0.4, label=f'Re (MAE: {results[acq]["real"]["mae_error_dist"]:.4e})')

            error_imag = err.imag[mask]
            hist_imag, bins_imag = np.histogram(error_imag.flatten(), bins='auto', density=True)
            center_imag = (bins_imag[:-1] + bins_imag[1:]) / 2
            ax_dist.hist(error_imag.flatten(), bins='auto', density=True, color='green',
                        alpha=0.4, label=f'Im (MAE: {results[acq]["imaginary"]["mae_error_dist"]:.4e})')

            params_real = results[acq]["real"]
            params_imag = results[acq]["imaginary"]

            x_real = np.linspace(np.min(error_real), np.max(error_real), 100)
            x_imag = np.linspace(np.min(error_imag), np.max(error_imag), 100)

            y_real = GGNoiseModelFitter().gen_gaussian(x_real, params_real["location"], params_real["scale"], params_real["shape"])
            y_imag = GGNoiseModelFitter().gen_gaussian(x_imag, params_imag["location"], params_imag["scale"], params_imag["shape"])

            ax_dist.plot(x_real, y_real, 'r-',
                        label=f'ReFit (μ={params_real["location"]:.2f}, σ={params_real["scale"]:.2f}, β={params_real["shape"]:.2f})')
            ax_dist.plot(x_imag, y_imag, 'g-',
                        label=f'ImFit (μ={params_imag["location"]:.2f}, σ={params_imag["scale"]:.2f}, β={params_imag["shape"]:.2f})')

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

    # Plot frequency errors
    def plot_frequency_errors(self, in_freqs, errors, results, output_path):
        freqs = -in_freqs

        fig_hist, axes_hist = plt.subplots(2, 2, figsize=(20, 15))
        fig_hist.suptitle('Error Distributions Across Frequencies', fontsize=16)

        for ax_row, acq in enumerate(['edit_on', 'edit_off']):
            for ax_col, comp in enumerate(['real', 'imag']):
                ax = axes_hist[ax_row, ax_col]

                hist, xedges, yedges = np.histogram2d(
                    np.tile(freqs, errors[acq][comp].shape[0]),
                    errors[acq][comp].flatten(),
                    bins=[errors[acq][comp].shape[1], 100]
                )

                X, Y = np.meshgrid((xedges[:-1] + xedges[1:])/2,
                                   (yedges[:-1] + yedges[1:])/2)

                pcm = ax.pcolormesh(X, Y, hist.T, cmap='viridis', shading='auto')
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
                    if fit is not None:
                        valid_freqs.append(freqs[freq_idx])
                        scales.append(fit['scale'])
                        shapes.append(fit['shape'])
                        locs.append(fit['location'])

                if valid_freqs:
                    ax.errorbar(valid_freqs, locs, yerr=scales,
                                fmt='r.', markersize=5,
                                ecolor='blue', capsize=2,
                                label='μ ± α', zorder=2)

                    ln2 = ax2.scatter(valid_freqs, shapes, marker='o', c='g',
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
                        "real": np.interp(freqs, orig_freqs, freq_errors[acq]["real"]),
                        "imag": np.interp(freqs, orig_freqs, freq_errors[acq]["imag"]),
                        "freq": freqs
                    }
            self.freq_errors = resampled_errors
        else:
            freqs = ref_freqs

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
        try:
            spectrum_name = spectrum["edit_on"].id.split("/")[-2]
            exp_on, exp_freq_on = spectrum["edit_on"].get_f()
            exp_off, exp_freq_off = spectrum["edit_off"].get_f()

            full_concentrations = {metab: 0.0 for metab in self.basis.metabolites}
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
            scaling = naa_basis_max / naa_exp['Max'] * concentrations['NAA']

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
                "scaling": float(scaling),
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

            if self.plot:
                self.plot_spectrum_noise(spectrum_name,
                                         self.series,
                                         variant,
                                         simulated_data,
                                         scaled_exp_data,
                                         errors,
                                         exp_freq_off,
                                         results,
                                         plots_dir)

            return spectrum_name, results, freq_errors, full_concentrations

        except Exception as e:
            print(f"Error processing spectrum {spectrum_name} for variant {variant}:", file=sys.stderr)
            print(f"Error type: {type(e).__name__}", file=sys.stderr)
            print(f"Error details: {str(e)}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise

    # Run the noise estimation process per spectrum
    def analyze_spectra_errors(self):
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

                plots_dir = os.path.join(variant_output_dir, "plots") if self.plot else None
                if self.plot:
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
                        zip(exp_dataset.spectra, exp_dataset.concentrations)
                    )

                    for spectrum_name, spectrum_result, freq_errors, full_concentrations in spectrum_results:
                        if spectrum_result is not None:
                            results["spectra"][spectrum_name] = spectrum_result
                            self.freq_errors[self.series+"-"+variant+"-"+spectrum_name] = freq_errors
                            self.full_concentrations[self.series+"-"+variant+"-"+spectrum_name] = full_concentrations

                output_file = os.path.join(variant_output_dir, "spectra_gg-noise_models.json")
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=2)

            return results

        except Exception as e:
            print("Error during noise estimation:", file=sys.stderr)
            print(f"Error type: {type(e).__name__}", file=sys.stderr)
            print(f"Error details: {str(e)}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise
