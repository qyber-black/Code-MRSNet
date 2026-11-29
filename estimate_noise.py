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

"""Run original or component-filtered MEGAPRESS noise estimation and diagnostic plots."""

import argparse
import os
import sys
import traceback

import numpy as np

import mrsnet.molecules as molecules
from component_mask_noise_estimator import ComponentMaskGGNoiseEstimator, build_component_frequency_ranges
from mrsnet.cfg import Cfg
from mrsnet.noise_estimator import GGNoiseEstimator
from mrsnet.noise_model_fitter import METHODS as FITTING_METHODS
from noise_ppm_mask_selector import run_ppm_mask_selection


def parse_frequency_ranges(ranges_str):
  """Parse frequency ranges string into list of tuples.

  Args:
      ranges_str (str): Comma-separated list of START:END ranges

  Returns
  -------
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

  Returns
  -------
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
  """Parse noise-estimation options and run the selected independent workflow."""
  su_b = Cfg.get_su_bases()

  parser = argparse.ArgumentParser(description='Estimate noise parameters from MEGAPRESS spectra')
  parser.add_argument('series', nargs='+', help='One or more benchmark series identifiers (e.g., E1 E2 E3)')
  parser.add_argument('--results-dir', default=os.path.join(Cfg.val['path_root'], 'data', 'noise-estimation'),
                      help='Output directory (default: data/noise-estimation in the MRSNet folder)')
  parser.add_argument('--plot', action='store_true', help='Generate diagnostic plots')
  parser.add_argument('--plot-maxnorm', action='store_true',
                      help='Add independent max-normalized comparison plots without changing noise fitting.')
  parser.add_argument(
      '--select-ppm-mask-only',
      action='store_true',
      help='Only build and output the final global ppm mask for noise estimation.'
  )
  parser.add_argument(
      '--ppm-mask-epsilon',
      type=float,
      default=0.01,
      help='Near-zero threshold epsilon used for automatic global ppm mask selection.'
  )
  parser.add_argument(
      '--ppm-mask-min-interval-length',
      type=float,
      default=0.1,
      help='Minimum ppm interval length retained in the final automatic global ppm mask.'
  )
  parser.add_argument(
      '--ppm-mask-reference-linewidth',
      type=float,
      default=None,
      help='Reference linewidth in Hz used to build the global ppm mask reference spectrum. Defaults to --linewidth.'
  )
  parser.add_argument(
      '--ppm-mask-reference-concentration',
      type=float,
      default=1.0,
      help='Common metabolite concentration value used to build the global ppm mask reference spectrum.'
  )
  parser.add_argument(
      '--ppm-mask-reference-acquisition',
      type=str,
      choices=['edit_off', 'edit_on', 'difference'],
      default=None,
      help='Reference acquisition used for ppm mask simulation. Defaults to both edit_off and edit_on.'
  )
  parser.add_argument(
      '--maxnorm-plot-only',
      action='store_true',
      help='Generate only the max-normalized simulated-vs-experimental comparison plots and skip noise estimation.'
  )
  parser.add_argument(
      '--plot-mask-reference-overlay',
      action='store_true',
      help='Generate extra diagnostic plots that overlay the global mask reference spectrum on each phantom plot.'
  )
  parser.add_argument(
      '--mask-reference-overlay-sample-rate',
      type=lambda v : (abs(int(v))//2)*2,
      default=None,
      help='Sample rate for the overlaid mask reference spectrum. Defaults to --sample_rate.'
  )
  parser.add_argument(
      '--mask-reference-overlay-samples',
      type=lambda v : (abs(int(v))//2)*2,
      default=None,
      help='Number of samples for the overlaid mask reference spectrum. Defaults to --samples.'
  )
  parser.add_argument('--filter', type=str, help='Frequency ranges (in ppm) to use for error distribution calculation. Format: START:END,START:END,...')
  parser.add_argument(
      '--filter-real',
      '--real-filter',
      dest='filter_real',
      type=str,
      help='Frequency ranges (in ppm) used only for real-component noise fitting. Format: START:END,START:END,...'
  )
  parser.add_argument(
      '--filter-imaginary',
      '--imaginary-filter',
      '--filter-imag',
      dest='filter_imaginary',
      type=str,
      help='Frequency ranges (in ppm) used only for imaginary-component noise fitting. Format: START:END,START:END,...'
  )
  parser.add_argument(
      '--component-fit-target',
      choices=['residual', 'experimental'],
      default='residual',
      help='Signal fitted in component-filter mode: residual fits experimental-simulated; experimental fits scaled experimental signal directly.'
  )
  parser.add_argument('--component-min-samples', type=int, default=8,
                      help='Minimum finite samples for each component fit, including per-frequency fits (minimum 4).')
  parser.add_argument('--fitting-method', choices=list(FITTING_METHODS), default='mle',
                    help='Method to fit the generalised Gaussian: mle (maximum likelihood), curve_fit '
                         '(least squares on a histogram) or mcmc (posterior median, needs emcee).')
  parser.add_argument('--parameter-file', type=str, default=None,
                      help='Folder in which to write the per-spectrum GG parameters of all series as one table, '
                           'named so that the simulator finds it there (e.g. the basis_files folder of the basis).')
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
                      choices=['siemens', 'ge', 'philips'], default='siemens',
                      nargs=1,
                      help='Scanner manufacturer (fid-a* and pygamma only support siemens).')
  parser.add_argument('--omega', type=float, default=123.23, nargs=1,
                      help='Scanner frequency in MHz (default 123.23 MHz for 2.89 T Siemens scanner).')
  parser.add_argument('--linewidth', type=float, nargs=1, default=None,
                      help='Linewidth to be used for noise-estimation simulation and original comparison plots '
                           '(default 2.0; not possible for lcmodel, su-*, which have a fixed linewidth).')
  parser.add_argument('--maxnorm-plot-linewidth', '--unit-plot-linewidth', type=float, nargs=1, default=10.0,
                      help='Linewidth used only for max-normalized concentration simulated-vs-experimental plots.')
  parser.add_argument('--pulse_sequence', type=lambda s : s.lower(), nargs=1,
                      choices=['megapress'], default="megapress",
                      help='Pulse sequence (placeholder).')
  parser.add_argument('--sample_rate', type=lambda v : (abs(int(v))//2)*2, default=2000,
                      help='FFT sample rate for basis/simulation in Hz (even, positive integer; ignored for lcmodel, su*).')
  parser.add_argument('--samples', type=lambda v : (abs(int(v))//2)*2, default=4096,
                      help='FFT time samples for basis/simulation (even, positive integer; ignored for lcmodel, su-*).')
  args = parser.parse_args()
  source = args.source[0] if isinstance(args.source, list) else args.source
  if args.linewidth is None and source != 'lcmodel' and source not in su_b:
    args.linewidth = [2.0]
  all_rows = []
  parameter_estimator = None

  # Process each series
  had_errors = False
  for series in args.series:
    try:
      print(f"Processing series: {series}")
      if args.select_ppm_mask_only:
        basis_source = args.source[0] if isinstance(args.source, list) else args.source
        basis_manufacturer = args.manufacturer[0] if isinstance(args.manufacturer, list) else args.manufacturer
        basis_omega = args.omega[0] if isinstance(args.omega, list) else args.omega
        basis_pulse_sequence = args.pulse_sequence[0] if isinstance(args.pulse_sequence, list) else args.pulse_sequence
        basis_linewidth = args.linewidth[0] if isinstance(args.linewidth, list) else args.linewidth
        basis_metabolites_tag = "-".join(args.metabolites)
        epsilon_tag = f"{args.ppm_mask_epsilon:g}".replace(".", "p")
        linewidth_tag = f"{basis_linewidth:g}".replace(".", "p")
        mask_output_dir = os.path.join(
            args.results_dir,
            f"{series}_{basis_source}_{basis_pulse_sequence}_{basis_metabolites_tag}_lw{linewidth_tag}_eps{epsilon_tag}_mask-selection"
        )
        result = run_ppm_mask_selection(
            series=series,
            output_dir=mask_output_dir,
            metabolites=args.metabolites,
            source=basis_source,
            manufacturer=basis_manufacturer,
            omega=basis_omega,
            pulse_sequence=basis_pulse_sequence,
            sample_rate=args.sample_rate,
            samples=args.samples,
            epsilon=args.ppm_mask_epsilon,
            min_interval_length=args.ppm_mask_min_interval_length,
            reference_linewidth=(
                basis_linewidth if args.ppm_mask_reference_linewidth is None else args.ppm_mask_reference_linewidth
            ),
            reference_concentration=args.ppm_mask_reference_concentration,
            reference_acquisitions=(
                (args.ppm_mask_reference_acquisition,)
                if args.ppm_mask_reference_acquisition is not None
                else ("edit_off", "edit_on")
            ),
            plot=args.plot,
        )
        print("  Final selected ppm intervals by component and acquisition:")
        for component, component_result in result["components"].items():
          print(f"    {component}:")
          for acquisition, acquisition_result in component_result.items():
            print(f"      {acquisition}:")
            for start, end in acquisition_result["intervals_display_ppm"]:
              print(f"        [{start:.6f}, {end:.6f}]")
        print(f"  Saved mask JSON: {result['mask_file']}")
        continue
      component_frequency_ranges = None
      estimator_cls = GGNoiseEstimator
      using_component_filters = args.filter_real is not None or args.filter_imaginary is not None
      basis_linewidth = args.linewidth[0] if isinstance(args.linewidth, list) else args.linewidth
      if args.component_fit_target != "residual" and not using_component_filters:
        raise ValueError("--component-fit-target experimental requires --filter-real and/or --filter-imaginary")
      if args.plot_mask_reference_overlay and not using_component_filters:
        raise ValueError("--plot-mask-reference-overlay requires --filter-real and/or --filter-imaginary")
      if args.plot_mask_reference_overlay and not args.plot:
        raise ValueError("--plot-mask-reference-overlay requires --plot")
      if args.plot_mask_reference_overlay and args.maxnorm_plot_only:
        raise ValueError("--plot-mask-reference-overlay cannot be used with --maxnorm-plot-only")
      if using_component_filters:
        if args.filter is not None:
          raise ValueError("--filter cannot be combined with --filter-real/--filter-imaginary")
        component_frequency_ranges = build_component_frequency_ranges(
            parse_frequency_ranges(args.filter_real) if args.filter_real is not None else None,
            parse_frequency_ranges(args.filter_imaginary) if args.filter_imaginary is not None else None,
        )
        epsilon_tag = f"eps{args.ppm_mask_epsilon:g}".replace(".", "p")
        estimator_cls = ComponentMaskGGNoiseEstimator
      estimator_kwargs = {
          'series': series,
          'output_dir': args.results_dir,
          'plot': args.plot,
          'maxnorm_plot_only': args.maxnorm_plot_only,
          'plot_maxnorm': args.plot_maxnorm,
          'metabolites': args.metabolites,
          'source': args.source,
          'manufacturer': args.manufacturer,
          'omega': args.omega,
          'linewidth': args.linewidth,
          'maxnorm_plot_linewidth': args.maxnorm_plot_linewidth,
          'pulse_sequence': args.pulse_sequence,
          'sample_rate': args.sample_rate,
          'samples': args.samples,
          'fitting_method': args.fitting_method,
          'frequency_ranges': parse_frequency_ranges(args.filter),
          'freq_analysis_range': parse_frequency_analysis_range(args.freq_analysis_range)
      }
      if component_frequency_ranges is not None:
        estimator_kwargs["component_frequency_ranges"] = component_frequency_ranges
        estimator_kwargs["component_filter_directory_tag"] = epsilon_tag
        estimator_kwargs["component_fit_target"] = args.component_fit_target
        estimator_kwargs["component_min_samples"] = args.component_min_samples
        if args.plot_mask_reference_overlay:
          overlay_linewidth = (
              basis_linewidth
              if args.ppm_mask_reference_linewidth is None
              else args.ppm_mask_reference_linewidth
          )
          estimator_kwargs["mask_reference_overlay_config"] = {
              "enabled": True,
              "linewidth": overlay_linewidth,
              "concentration": args.ppm_mask_reference_concentration,
              "sample_rate": (
                  args.sample_rate
                  if args.mask_reference_overlay_sample_rate is None
                  else args.mask_reference_overlay_sample_rate
              ),
              "samples": (
                  args.samples
                  if args.mask_reference_overlay_samples is None
                  else args.mask_reference_overlay_samples
              ),
          }
      estimator = estimator_cls(**estimator_kwargs)
      if args.maxnorm_plot_only:
        print("  Generating max-normalized comparison plots only...")
        estimator.plot_maxnorm_comparisons()
      else:
        print("  Estimating noise per spectrum...")
        estimator.analyze_spectra_errors()
        all_rows.extend(estimator.parameter_rows)
        parameter_estimator = estimator
        print("  Estimating per frequency noise over spectra...")
        estimator.analyze_frequency_errors()

    except Exception as e:
      had_errors = True
      print(f"\nError processing series {series}:", file=sys.stderr)
      print(f"Error type: {type(e).__name__}", file=sys.stderr)
      print(f"Error details: {e!s}", file=sys.stderr)
      print("Traceback:", file=sys.stderr)
      traceback.print_exc(file=sys.stderr)
      print("\nContinuing with next series...", file=sys.stderr)
      continue
  if args.parameter_file is not None:
    if parameter_estimator is None or len(all_rows) == 0:
      print("No GG noise parameters to write", file=sys.stderr)
      had_errors = True
    else:
      os.makedirs(args.parameter_file, exist_ok=True)
      path = os.path.join(args.parameter_file, parameter_estimator.parameter_file_name())
      parameter_estimator.write_parameter_table(path, all_rows)
      print(f"GG noise parameters of {len(all_rows)} spectrum components written to {path}")
  return int(had_errors)

if __name__ == '__main__':
  # Find base folder
  if not os.name == 'posix':
    print("**WARNING - MRSNet only runs reliably and is only supported on Linux/POSIX**", file=sys.stderr)
  bin_path = os.path.realpath(__file__)
  if not os.path.isfile(bin_path):
    raise RuntimeError("Cannot find location of estimate_noise.py root folder")
  Cfg.init(bin_path)
  sys.exit(main())
