#!/usr/bin/env python3
#
# estimate_noise.py - Estimate noise parameters from MEGAPRESS spectra
#
# This script estimates noise parameters by comparing experimental and simulated MEGAPRESS spectra
# and fitting generalized gaussian distributions to their differences. It supports two fitting methods:
# - curve_fit: Traditional least-squares fitting using scipy.optimize.curve_fit
# - mcmc: Markov Chain Monte Carlo fitting using emcee, providing more robust parameter estimation
#         and uncertainty quantification
#
# The script processes each variant of a benchmark series and:
# 1. Loads experimental MEGAPRESS spectra and their corresponding concentrations
# 2. Generates simulated spectra using basis sets and known concentrations
# 3. Scales the spectra using the NAA peak in the edit-off spectrum
# 4. Calculates differences between experimental and simulated spectra
# 5. Fits generalized Gaussian distributions to the real and imaginary components
# 6. Generates diagnostic plots and saves results for each variant
# 7. Computes errors across the frequency axis for each series
# 8. Fits generalized Gaussian distributions to the errors per frequency
# 9. Saves noise models and frequency errors for each variant
#
# Results are organized by series, fitting method, and variant:
# data/noise-estimation/
# └── {series}_{basis_info}_{fitting_method}/
#     └── {variant}/
#     |   ├── plots/
#     |   │   └── gg-noise_cmp_*.png
#     |   └── spectra_gg-noise_models.json
#     └── frequency_errors_gg-noise_model.json
#     └── frequency_errors_gg-noise_models.png
#     └── frequency_errors.npz
#     └── frequency_errors.png
#
# SPDX-FileCopyrightText: Copyright (C) 2025 Frank C Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: Copyright (C) 2025 Oktay Karakus
# SPDX-FileCopyrightText: Copyright (C) 2025 Zien Ma
# SPDX-FileCopyrightText: Copyright (C) 2025 S Shermer <lw1660@gmail.com>, Swansea University
# SPDX-License-Identifier: AGPL-3.0-or-later

import os
import sys
import argparse
import numpy as np
import traceback

from mrsnet.cfg import Cfg
import mrsnet.molecules as molecules
from mrsnet.noise_estimator import GGNoiseEstimator

def parse_frequency_ranges(ranges_str):
    """Parse frequency ranges string into list of tuples.

    Args:
        ranges_str (str): Comma-separated list of START:END ranges

    Returns:
        list: List of (start, end) tuples in ascending ppm order

    Example:
        "2.8:3.2,1.8:2.2" -> [(1.8, 2.2), (2.8, 3.2)]
    """
    if not ranges_str:
        return None

    try:
        # Split ranges and parse each START:END pair
        ranges = []
        for r in ranges_str.split(','):
            start, end = map(float, r.split(':'))
            ranges.append((min(start, end), max(start, end)))

        # Sort ranges by start value
        return sorted(ranges)
    except Exception as e:
        raise ValueError(f"Invalid frequency range format. Expected START:END,START:END,... Got: {ranges_str}") from e

def parse_frequency_analysis_range(str):
    """Parse frequency analysis range string into array of frequency values.

    Args:
        str (str): String in format MIN:STEP:MAX defining frequency range

    Returns:
        np.ndarray: Array of frequency values from MIN to MAX with step STEP

    Example:
        "0:0.1:4.0" -> array([0.0, 0.1, 0.2, ..., 3.9, 4.0])
    """
    if not str:
        return None

    try:
        # Parse MIN:STEP:MAX format
        parts = str.split(':')
        if len(parts) != 3:
            raise ValueError("Frequency analysis range must be in format MIN:STEP:MAX")

        min_freq, step, max_freq = map(float, parts)

        # Ensure min < max and step > 0
        if min_freq >= max_freq:
            raise ValueError(f"Min frequency ({min_freq}) must be less than max frequency ({max_freq})")
        if step <= 0:
            raise ValueError(f"Step size ({step}) must be greater than 0")

        # Create array of frequency values
        return np.arange(min_freq, max_freq + step/2, step)  # Add step/2 to ensure max_freq is included
    except Exception as e:
        raise ValueError(f"Invalid frequency analysis range format. Expected MIN:STEP:MAX. Got: {str}") from e

def main():
    su_b = Cfg.get_su_bases()

    parser = argparse.ArgumentParser(description='Estimate noise parameters from MEGAPRESS spectra')
    parser.add_argument('series', nargs='+', help='One or more benchmark series identifiers (e.g., E1 E2 E3)')
    parser.add_argument('--results-dir', default='data/noise-estimation', help='Output directory')
    parser.add_argument('--plot', action='store_true', help='Generate diagnostic plots')
    parser.add_argument('--filter', type=str, help='Frequency ranges (in ppm) to use for error distribution calculation. Format: START:END,START:END,...')
    parser.add_argument('--fitting-method', choices=['curve_fit', 'mcmc'], default='curve_fit',
                      help='Method to use for fitting generalized Gaussian distribution')
    parser.add_argument('--freq-analysis-range', type=str,
                      help='Frequency analysis range (in ppm) for resampling in frequency error analysis. Format: MIN:STEP:MAX')
    parser.add_argument('--metabolites', type=lambda s : molecules.short_name(s), nargs='+',
                        default=sorted(['Cr', 'GABA', 'Glu', 'Gln', 'NAA']),
                        help='List of metabolites to use, as defined in mrsnet.molecules: '+str(molecules.NAMES)+'.')
    parser.add_argument('--source', type=lambda s : s.lower(),
                        choices=['lcmodel', 'fid-a', 'fid-a-2d', 'pygamma', *su_b], default='fid-a',
                        nargs=1,
                        help='Data source(s) for the basis spectra.')
    parser.add_argument('--manufacturer', type=lambda s : s.lower(),
                        choices=['siemens', 'ge', 'phillips'], default='siemens',
                        nargs=1,
                        help='Scanner manufacturer (fid-a* and pygamma only support siemens).')
    parser.add_argument('--omega', type=float, default=123.23, nargs=1,
                        help='Scanner frequency in MHz (default 123.23 MHz for 2.89 T Siemens scanner).')
    parser.add_argument('--linewidth', type=float, nargs=1, default=2.0,
                        help='Linewidths to be used for simulation (not possible for lcmodel, su-*).')
    parser.add_argument('--pulse_sequence', type=lambda s : s.lower(), nargs=1,
                        choices=['megapress'], default="megapress",
                        help='Pulse sequence (placeholder).')
    parser.add_argument('--sample_rate', type=lambda v : (abs(int(v))//2)*2, default=2000,
                        help='FFT sample rate for basis/simulation in Hz (even, positive integer; ignored for lcmodel, su*).')
    parser.add_argument('--samples', type=lambda v : (abs(int(v))//2)*2, default=4096,
                        help='FFT time samples for basis/simulation (even, positive integer; ignored for lcmodel, su-*).')
    args = parser.parse_args()

    # Process each series
    for series in args.series:
        try:
            print(f"Processing series: {series}")
            estimator = GGNoiseEstimator(
                series=series,
                output_dir=args.results_dir,
                plot=args.plot,
                metabolites=args.metabolites,
                source=args.source,
                manufacturer=args.manufacturer,
                omega=args.omega,
                linewidth=args.linewidth,
                pulse_sequence=args.pulse_sequence,
                sample_rate=args.sample_rate,
                samples=args.samples,
                fitting_method=args.fitting_method,
                frequency_ranges=parse_frequency_ranges(args.filter),
                freq_analysis_range=parse_frequency_analysis_range(args.freq_analysis_range)
            )
            print("  Estimating noise per spectrum...")
            spectra_noise = estimator.analyze_spectra_errors()
            print("  Estimating per frequency noise over spectra...")
            freq_noise = estimator.analyze_frequency_errors()

        except Exception as e:
            print(f"\nError processing series {series}:", file=sys.stderr)
            print(f"Error type: {type(e).__name__}", file=sys.stderr)
            print(f"Error details: {str(e)}", file=sys.stderr)
            print("Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            print("\nContinuing with next series...", file=sys.stderr)
            continue

if __name__ == '__main__':
    # Find base folder
    if not os.name == 'posix':
        print("**WARNING - MRSNet only runs reliably and is only supported on Linux/POSIX**", file=sys.stderr)
    bin_path = os.path.realpath(__file__)
    if not os.path.isfile(bin_path):
        raise RuntimeError("Cannot find location of estimate_noise.py root folder")
    Cfg.init(bin_path)
    main()