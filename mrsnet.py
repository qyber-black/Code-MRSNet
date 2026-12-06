#!/usr/bin/env python3
#
# mrsnet.py - MRSNet - command line MRSNet interface
#
# SPDX-FileCopyrightText: Copyright (C) 2019 Max Chandler, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2022-2024 Zien Ma, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2020-2025 Frank C Langbein <frank@langbein.org>, Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# See --help for arguments, uses sub-commands

"""MRSNet command-line interface.

This module provides the main command-line interface for MRSNet, including
subcommands for basis generation, simulation, training, and quantification.
"""

import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt

import mrsnet.molecules as molecules
from mrsnet.cfg import Cfg
from mrsnet.constants import (
    SOURCE_DEFAULT,
    SOURCE_FIDA,
    SOURCE_FIDA_2D,
    SOURCE_LCMODEL,
    SOURCE_PYGAMMA,
)


def main():
  """Parse arguments, setup basic environment and run - Main function of MRSNet.

  Sets up the command-line interface with subcommands for various MRSNet operations
  including basis generation, simulation, training, and quantification.
  """
  # Process arguments
  parser = argparse.ArgumentParser(description='Magnetic Resonance Spectra (MRS) Quantification',
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  subparsers = parser.add_subparsers(title="Valid sub-commands")

  # Generate basis
  p_basis = subparsers.add_parser('basis', help='Generate basis, if it does not exist.',
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_basis)
  add_arguments_metabolites(p_basis)
  add_arguments_basis(p_basis)
  add_arguments_fft(p_basis)
  p_basis.set_defaults(func=gen_basis)

  # Generate simulated dataset
  p_simulate = subparsers.add_parser('simulate', help='Generate simulated spectra dataset.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_simulate)
  add_arguments_metabolites(p_simulate)
  add_arguments_basis(p_simulate)
  add_arguments_simulate(p_simulate)
  add_arguments_fft(p_simulate)
  p_simulate.set_defaults(func=simulate)

  # Generate all datasets
  p_gen_ds = subparsers.add_parser('generate_datasets', help='Generate standard datasets.',
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_gen_ds)
  p_gen_ds.add_argument('collection', type=str, help='Dataset collection json filename')
  p_gen_ds.set_defaults(func=generate_datasets)

  # Compare spectra
  p_compare = subparsers.add_parser('compare', help='Compare spectra.',
                                    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_compare)
  add_arguments_compare(p_compare)
  add_arguments_fft(p_compare)
  add_arguments_noise_mc(p_compare)
  p_compare.set_defaults(func=compare)

  # Train
  p_train = subparsers.add_parser('train', help='Train model on dataset.',
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_train)
  add_arguments_metabolites(p_train)
  add_arguments_train_select(p_train)
  add_arguments_train(p_train)
  p_train.set_defaults(func=train)

  # Model selection
  p_select = subparsers.add_parser('select', help='Model selection on dataset.',
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_select)
  add_arguments_metabolites(p_select)
  add_arguments_train_select(p_select)
  p_select.add_argument('--method', choices=['grid', 'qmc', 'gpo', 'ga'], default='random',
                        help='Model selection approach')
  p_select.add_argument('-r', '--repeats', type=int, default=100,
                        help='Maximum number of repeats (for qmc, gpo, ga).')
  p_select.add_argument('--remote', type=str, default='',
                        help='Remote execution: scheduler:user:[max_parallel_tasks=10:[wait_minutes=15]]')
  p_select.add_argument('collection', type=str, help='Model collection json filename')
  p_select.set_defaults(func=model_selection)

  # Quantify
  p_quantify = subparsers.add_parser('quantify', help='Quantify spectra in dicoms.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_quantify)
  add_arguments_quantify(p_quantify)
  p_quantify.set_defaults(func=quantify)

  # Benchmark
  p_benchmark = subparsers.add_parser('benchmark', help='Run benchmark on model.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_benchmark)
  add_arguments_benchmark(p_benchmark)
  p_benchmark.set_defaults(func=benchmark)

  # Gradient (GradCAM-like) visualization for caeq
  p_gradient = subparsers.add_parser('gradient', help='Input-gradient (GradCAM-like) visualization for caeq models.',
                                    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_gradient)
  add_arguments_gradient(p_gradient)
  p_gradient.set_defaults(func=gradient)
  # Export decoder spectra
  p_export_decoder = subparsers.add_parser('export-decoder', help='Export CAEQ/YAE decoder spectra.')
  add_arguments_default(p_export_decoder)
  add_arguments_export_decoder(p_export_decoder)
  p_export_decoder.set_defaults(func=export_decoder)

  # Sim-to-real benchmark comparison
  p_sim2real = subparsers.add_parser('sim2real', help='Analyse sim-to-real gap across benchmark series.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  add_arguments_default(p_sim2real)
  add_arguments_basis(p_sim2real)
  add_arguments_fft(p_sim2real)
  add_arguments_noise_mc(p_sim2real)
  add_arguments_linewidth_estimation(p_sim2real)
  p_sim2real.set_defaults(func=sim2real)

  args = parser.parse_args()
  if hasattr(args,"metabolites"):
    if "GlX" in args.metabolites and ("Gln" in args.metabolites or "Glu" in args.metabolites):
      raise RuntimeError("GlX with Gln or Glu is not possible")
  if hasattr(args,"noise_p"):
    # noise_sigma is the maximum ADC sigma for adc_normal and the gain on the measured noise
    # level for gg_random (which has no mu).
    if args.noise_type == "gg_random":
      if args.noise_sigma is None:
        args.noise_sigma = 1.0
      args.noise_mu = 0.0
    elif args.noise_sigma is None:
      args.noise_sigma = 0.03
    if args.noise_p <= 0.0 or (args.noise_sigma <= 0.0 and args.noise_mu <= 0.0) or args.noise_type == "none":
      args.noise_p = 0.0
      args.noise_sigma = 0.0
      args.noise_mu = 0.0
      args.noise_type = "none"

  if hasattr(args,"func"):
    args.func(args)
  else:
    print(f"{sys.argv[0]}: illegal sub-command or sub-command not specified, see help [-h]", file=sys.stderr)

def add_arguments_default(p):
  """Add default command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add arguments for all sub-commands
  p.add_argument('-v', '--verbose', action='count', help='Increase output verbosity (0: none; 1: main text; 2: +main plots; 3: detailed text; 4: +detailed plots; 5: +tests and debug; 6: +extra plots).', default=0)

def add_arguments_metabolites(p):
  """Add metabolites command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add metabolites argument
  p.add_argument('--metabolites', type=lambda s : molecules.short_name(s), nargs='+',
                 default=sorted(['Cr', 'GABA', 'Glu', 'Gln', 'NAA']),
                 help='List of metabolites to use, as defined in mrsnet.molecules: '+str(molecules.NAMES)+'.')

def add_arguments_basis(p):
  """Add basis source command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add basis source arguments
  su_b = Cfg.get_su_bases()
  p.add_argument('--source', type=lambda s : s.lower(),
                 choices=[SOURCE_LCMODEL, SOURCE_FIDA, SOURCE_FIDA_2D, SOURCE_PYGAMMA, *su_b], default=[SOURCE_FIDA_2D],
                 nargs='+',
                 help='Data source(s) for the basis spectra (fid-a* requires Matlab).')
  p.add_argument('--manufacturer', type=lambda s : s.lower(),
                 choices=['siemens', 'ge', 'philips'], default=['siemens'],
                 nargs='+',
                 help='Scanner manufacturer (fid-a* and pygamma only support siemens).')
  p.add_argument('--omega', type=float, default=[123.23], nargs='+',
                 help='Scanner frequency in MHz (default 123.23 MHz for 2.89 T Siemens scanner).')
  p.add_argument('--linewidth', type=str, nargs='+', default=['2.0'],
                 help='Linewidths to be used. For simulation, supports ranges: a:step:b (per-spectrum) and a::step::b (per-metabolite). For lcmodel/su-* only a single fixed value or None is allowed.')
  p.add_argument('--pulse_sequence', type=lambda s : s.lower(), nargs='+',
                 choices=['megapress', 'press'], default=["megapress"],
                 help='Pulse sequence(s) to simulate.')

def add_arguments_fft(p):
  """Add FFT command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add fft arguments
  p.add_argument('--sample_rate', type=lambda v : (abs(int(v))//2)*2, default=2000,
                 help='FFT sample rate for basis/simulation in Hz (even, positive integer; ignored for lcmodel, su*).')
  p.add_argument('--samples', type=lambda v : (abs(int(v))//2)*2, default=4096,
                 help='FFT time samples for basis/simulation (even, positive integer; ignored for lcmodel, su-*).')

def add_arguments_simulate(p):
  """Add simulation command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add dataset simulation arguments
  p.add_argument('-n', '--num', type=int, default=10000, help='Dataset size.')
  p.add_argument('--sample', nargs='+', choices=['linear_NAA_all','linear_Cr','linear_NAA','linear_NAA_Cr_GABA','linear_Cr_GABA','linear_NAA_GABA','linear_NAA_Cr','random', 'dirichlet', 'sobol', 'in_vivo_like', 'biggaba_like', 'biggaba_like_independent', 'biggaba_like_independent_naa1', 'dirichlet-zeros', 'random-zeros', 'sobol-zeros', 'random-one', 'dirichlet-one', 'sobol-one'],
                 default=['sobol'], help='Concentration sampling method(s).')
  p.add_argument('--noise_p', type=float, default=1.0,
                 help='Probability of noise applied to spectrum. If noise is requested, clean spectra are also saved.')
  p.add_argument('--noise_type', choices=['none', 'adc_normal', 'gg_random'], default="adc_normal",
                 help='Type of noise to be added: adc_normal, normal noise on the time signal; gg_random, '
                      'generalised Gaussian noise on the spectrum with parameters fitted to measured spectra.')
  p.add_argument('--noise_sigma', type=float, default=None,
                 help='adc_normal: maximum sigma of the ADC noise (uniform distribution; default 0.03). '
                      'gg_random: gain on the measured noise level (default 1.0, the measured level).')
  p.add_argument('--noise_mu', type=float, default=0.0,
                 help='adc_normal: maximum mu of the ADC noise (uniform distribution). Not used by gg_random.')
  p.add_argument('--artifact_profile', choices=['none', 'baseline_water', 'biggaba', 'biggaba_processed'], default='none',
                 help='Optional artifact profile added after basis combination and before noise. Default none preserves legacy simulation behaviour.')

def add_arguments_compare(p):
  """Add comparison command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add compare arguments
  p.add_argument('-d', '--dataset', type=str, help='Dataset comparison (path ending SOURCE/MANUFACTURER/OMEGA/LINEWIDTH/METABOLITES/PULSE_SEQUENCE/NOISE_P-NOISE_TYPE-NOISE_MU-NOISE_SIGMA/SIZE-ID or dicom folder)')
  p.add_argument('--metabolites', type=lambda s : molecules.short_name(s), nargs='+',
                 default=sorted(['Cr', 'GABA', 'Glu', 'Gln', 'NAA']),
                 help='List of metabolites to use, as defined in mrsnet.molecules: '+str(molecules.NAMES)+'.')
  su_b = Cfg.get_su_bases()
  p.add_argument('--source', type=lambda s : s.lower(),
                 choices=[SOURCE_LCMODEL, SOURCE_FIDA, SOURCE_FIDA_2D, SOURCE_PYGAMMA, *su_b], default=SOURCE_DEFAULT,
                 help='Data source for the basis spectra (fid-a* requires Matlab).')
  p.add_argument('--manufacturer', type=lambda s : s.lower(),
                 choices=['siemens', 'ge', 'philips'], default='siemens',
                 help='Scanner manufacturer (fid-a* and pygamma only support siemens).')
  p.add_argument('--omega', type=float, default=123.23, nargs=1,
                 help='Scanner frequency in MHz (default 123.23 MHz for 2.98 T Siemens scanner).')
  p.add_argument('--linewidth', type=float, default=2.0,
                 help='Linewidths to be used for simulation (ignored for lcmodel, su-*).')
  p.add_argument('--pulse_sequence', type=lambda s : s.lower(), nargs=1,
                 choices=['megapress', 'press'], default="megapress",
                 help='Pulse sequence to simulate.')

def add_arguments_train_select(p):
  """Add model selection command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add training/selection arguments
  p.add_argument('-d', '--dataset', type=str, help='Folder with dataset for training (path ending SOURCE/MANUFACTURER/OMEGA/LINEWIDTH/METABOLITES/PULSE_SEQUENCE/NOISE_P-NOISE_TYPE-NOISE_MU-NOISE_SIGMA/SIZE-ID).')
  p.add_argument('-e', '--epochs', type=int, default=500,
                 help='Number of training epochs.')
  p.add_argument('-k', '--validate', type=float, default=0.8,
                 help='Validation (k>1: k-fold cross-validation; k<-1: duplex k-fold cross-validation; 0..1: train percentage split; -1..0: duplex train percentage split; 0: no split/testing).')

def add_arguments_train(p):
  """Add training command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add training arguments
  p.add_argument('--norm', choices=['sum', 'max'], default='sum',
                 help='Concentration normalisation: sum or max equal to 1')
  p.add_argument('--acquisitions', type=str, nargs='+', default=['edit_off', 'edit_on', 'difference'],
                 help='Acquisitions from pulse sequence used (megapress: edit_off, edit_on, difference).')
  p.add_argument('--datatype', type=lambda s : s.lower(), nargs='+',
                 choices=['magnitude', 'phase', 'real', 'imaginary'], default=['magnitude', 'phase'],
                 help='Data representation of spectrum.')
  p.add_argument('-m', '--model', type=str, default='cnn_small_softmax',
                 help='Model architecture: cnn_[small,medium,large]_[softmax,sigmoid][_pool], or cnn_[S1]_[S2]_[C1]_[C2]_[C3]_[C4]_[O1]_[O2]_[F1]_[F2]_[D]_[softmax,sigmoid], or ae_fc_[LIN]_[LOUT]_[ACT]_[ACT-LAST]_[DO], or aeq_fc_[UNITS]_[LAYERS]_[ACT]_[ACT-LAST]_[DO], or caeq_fc_[LIN]_[LOUT]_[ACT]_[ACT-LAST]_[DO]_[UNITS]_[LAYERS]_[ACT]_[ACT-LAST]_[DP], or qnet_[IF_FILTERS]_[MM_FILTERS]_[KERNEL]_[IF_FC]_[MM_FC]_[IF_FACTORS], or qnet_basis_[IF_FILTERS]_[MM_FILTERS]_[KERNEL]_[IF_FC]_[MM_FC]_[IF_FACTORS], or fcnn_[CONV_FILTERS]_[KERNEL]_[POOL]_[FC_UNITS]_[DROPOUT], or qmrs_[INITIAL_FILTERS]_[INCEPTION_FILTERS]_[LSTM_UNITS]_[MLP_UNITS]_[DROPOUT]_[BASELINE_COEFFS], or encdec_[ACQUISITIONS]_[FILTERS] - see models in mrsnet for details; for default paper parameters for fcnn, qnet, qmrs or encdec use _default.')
  p.add_argument('-a', '--autoencoder', type=str,
                 help='Autoencoder model folder, only for aeq_ model training (path ending MODEL/METABOLITES/PULSE_SEQUENCE/ACQUISITIONS/DATATYPE/NORM/BATCH_SIZE/EPOCHS/TRAIN_DATASET/TRAINER-ID[/fold-N]).')
  p.add_argument('-b', '--batchsize', type=int, default=16,
                 help='Batch size (per GPU if multi-GPU).')
  p.add_argument('--gan_path', type=str, default=None,
                 help='GAN output spectra path if is not None')

def add_arguments_quantify(p):
  """Add quantification command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add quantification arguments
  p.add_argument('-d', '--dataset', type=str, help='Dataset for quantification (path ending SOURCE/MANUFACTURER/OMEGA/LINEWIDTH/METABOLITES/PULSE_SEQUENCE/NOISE_P-NOISE_TYPE-NOISE_MU-NOISE_SIGMA-SIZE-ID or dicom folder)')
  p.add_argument('-m', '--model', help='Model to quantify spectra (path ending MODEL/METABOLITES/PULSE_SEQUENCE/ACQUISITIONS/DATATYPE/NORM/BATCH_SIZE/EPOCHS/TRAIN_DATASET/TRAINER-ID[/fold-N]).')
  p.add_argument('--norm', choices=['sum', 'max', 'none', 'default'], default='default',
                 help='Concentration normalisation: sum or max equal to 1; default means to use quantifier norm; none uses raw output)')

def add_arguments_benchmark(p):
  """Add benchmark command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  # Add benchmark arguments
  p.add_argument('-m', '--model', help='Model to quantify spectra (path ending MODEL/METABOLITES/PULSE_SEQUENCE/ACQUISITIONS/DATATYPE/NORM/BATCH_SIZE/EPOCHS/TRAIN_DATASET/TRAINER-ID[/fold-N]).')
  p.add_argument('--norm', choices=['sum', 'max', 'none', 'default'], default='max',
                 help='Concentration normalisation: sum or max equal to 1; default means to use quantifier norm; none uses raw output)')
  p.add_argument('--gradient', action='store_true',
                 help='Also run gradient (GradCAM-like) visualization per variant (caeq models only).')
  p.add_argument('--gradient-output-dir', type=str, default=None,
                 help='Directory for gradient figures when --gradient is set.')
  p.add_argument('--benchmark_sequences', type=str, default='benchmark_sequences.json',
                 help='Sequence-list JSON (under path_benchmark) defining which phantoms/variants to evaluate. '
                      'Use selection_sequences.json for the held-out hyperparameter-selection set; the default '
                      'benchmark_sequences.json is the reported 144-recipe test set.')
  p.add_argument('--exclude_recipes', type=str, default='',
                 help='Comma-separated recipe tokens to drop from the loaded spectra (matched against spectrum id, '
                      'i.e. the recipe directory name, e.g. "GLN04"). Used to remove near-duplicate selection recipes.')

def add_arguments_gradient(p):
  """Add gradient (GradCAM-like) visualization command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  p.add_argument('-d', '--dataset', type=str, default=None,
                 help='Dataset path (dicom folder or path ending SOURCE/.../SIZE-ID).')
  p.add_argument('-m', '--model', default=None,
                 help='caeq model path (path ending CAEQ/METABOLITES/.../TRAINER-ID[/fold-N]).')
  p.add_argument('--output-dir', type=str, default=None,
                 help='Directory to save gradient figures (default: dataset path).')
  p.add_argument('--metabolite', type=str, nargs='*', default=None,
                 help='Metabolite(s) to plot (e.g. GABA); default all with concentration > 0.')
  p.add_argument('--threshold', choices=['mad', 'median'], default='mad',
                 help='Threshold method for gradient highlighting.')
  p.add_argument('--k-mad', type=float, default=2.3,
                 help='k for MAD threshold.')
  p.add_argument('--screen-dpi', type=int, default=300,
                 help='DPI for saved figures.')
  p.add_argument('--no-show', action='store_true',
                 help='Do not call plt.show() (save only when --verbose > 0).')

def add_arguments_export_decoder(p):
  """Add decoder export command-line arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  p.add_argument('-m', '--model', required=True,
                 help='CAEQ/YAE model folder or model path ending MODEL/METABOLITES/PULSE_SEQUENCE/ACQUISITIONS/DATATYPE/NORM/BATCH_SIZE/EPOCHS/TRAIN_DATASET/TRAINER-ID[/fold-N].')
  p.add_argument('-d', '--dataset', type=str, default=None,
                 help='Dataset folder to export. If omitted, use --benchmark.')
  p.add_argument('--benchmark', action='store_true',
                 help='Export all configured benchmark series and an aggregate benchmark_all file.')
  p.add_argument('--output', type=str, default=None,
                 help='Output folder for decoder-export npz/json files (default: data/decoder-spectra).')
  p.add_argument('--label', type=str, default=None,
                 help='Output label prefix. Defaults to dataset name or benchmark_all.')
  p.add_argument('--norm', choices=['sum', 'max', 'none', 'default'], default='default',
                 help='Concentration normalisation for exported labels; default means model norm.')
  p.add_argument('--force-clean', action='store_true',
                 help='For saved simulated datasets, load clean spectra instead of noisy spectra.')
  p.add_argument('--no-normalise', action='store_true',
                 help='Do not normalise spectra before feeding them to the model. Normally leave disabled.')
  p.add_argument('--limit', type=int, default=0,
                 help='Limit number of spectra exported from each dataset or benchmark series.')

def add_arguments_noise_mc(p):
  """Add noise Monte Carlo comparison arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  p.add_argument('--noise_mc_trials', type=int, default=100,
                 help='Number of Monte Carlo trials with ADC noise on reference spectra (0 disables).')
  p.add_argument('--noise_sigma', type=float, default=0.03,
                 help='Maximum sigma for simulated ADC noise per trial (uniform in [0, sigma]).')
  p.add_argument('--noise_mu', type=float, default=0.0,
                 help='Maximum mu for simulated ADC noise per trial (uniform in [0, mu]).')

def add_arguments_linewidth_estimation(p):
  """Add linewidth estimation arguments.

  Args:
      p (argparse.ArgumentParser): Parser to add arguments to
  """
  p.add_argument('--estimate_linewidth', action='store_true',
                 help='Estimate linewidth from experimental spectra instead of using fixed value.')
  p.add_argument('--linewidth_method', choices=['water_peak', 'metabolite_peak', 'lorentzian', 'auto'], default='metabolite_peak',
                 help='Method for linewidth estimation: water_peak (4.7 ppm), metabolite_peak (strongest peak), lorentzian (Lorentzian fitting with FWHM fallback), auto (try lorentzian, then water, then metabolite).')
  p.add_argument('--linewidth_range', type=float, nargs=2, default=[0.5, 10.0],
                 help='Valid range for estimated linewidth in Hz [min, max].')
  p.add_argument('--linewidth_step', type=float, default=0.5,
                 help='Step size for rounding estimated linewidth to nearest value (Hz).')
  p.add_argument('--linewidth_fallback', type=float, default=2.0,
                 help='Fallback linewidth in Hz if estimation fails.')
  p.add_argument('--linewidth_single_spectrum', action='store_true',
                 help='Estimate linewidth from only the first spectrum (faster but less accurate).')
  p.add_argument('--linewidth_use_fixed', action='store_true',
                 help='Use fixed linewidth for basis generation instead of estimated values (default: use estimated).')
  p.add_argument('--linewidth_min_snr', type=float, default=3.0,
                 help='Minimum SNR threshold for peak detection in linewidth estimation.')
  p.add_argument('--linewidth_max_peaks', type=int, default=3,
                 help='Maximum number of peaks to use for averaging in linewidth estimation.')
  # Linewidth Monte Carlo (uncertainty) options
  p.add_argument('--lw_mc_trials', type=int, default=0,
                 help='Number of Monte Carlo trials for linewidth jitter (0 disables).')
  p.add_argument('--lw_mc_scale', type=float, default=1.0,
                 help='Global multiplier for per-spectrum linewidth uncertainty (sigma).')
  p.add_argument('--lw_mc_dist', choices=['normal', 'uniform'], default='normal',
                 help='Distribution to sample linewidth jitter from.')
  # Prefer single estimator with confidence gating
  p.add_argument('--linewidth_prefer_single', choices=['none', 'lorentzian', 'water_peak', 'metabolite_peak'], default='none',
                 help='Prefer a single estimator when confident; otherwise fallback to auto/median.')
  p.add_argument('--linewidth_prefer_mad_thresh', type=float, default=None,
                 help='Max |preferred - median| in Hz to accept single estimator (default: 2*linewidth_step).')
  p.add_argument('--linewidth_prefer_snr_min', type=float, default=None,
                 help='Minimum SNR proxy to accept single estimator (default: linewidth_min_snr).')
  p.add_argument('--linewidth_prefer_sigma_mode', choices=['snr', 'mad', 'hybrid'], default='hybrid',
                 help='How to compute sigma when single estimator is accepted: snr floor, MAD spread, or max of both.')


def gen_basis(args):
  """Generate basis set for MRS spectra.

  Args:
      args: Parsed command-line arguments
  """
  # Basis sub-command
  import mrsnet.basis as basis
  from mrsnet.basis_wide_plot import plot_basis_wide_ppm
  if args.verbose > 0:
    print("# Setting up basis")
  bases = basis.BasisCollection()
  args.metabolites.sort()
  args.manufacturer.sort()
  args.omega.sort(key=float)
  args.linewidth.sort(key=float)
  args.pulse_sequence.sort()
  for s in args.source:
    for m in args.manufacturer:
      for o in args.omega:
        for l in args.linewidth:
          for p in args.pulse_sequence:
            bases.add(args.metabolites, s, m, o, l, p,
                      args.sample_rate, args.samples,
                      path_basis=Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
  if args.verbose > 0:
    print("# Generating plots")
  for b in bases:
    if args.verbose > 0:
      print(f"Basis {b!s}")
    if b.path is None:
      raise RuntimeError("Basis path is not set")
    plot_path = os.path.join(Cfg.val['path_basis'], b.source)
    os.makedirs(plot_path, exist_ok=True)
    for f in glob.glob(os.path.join(plot_path, "*.png")):
      os.remove(f)
    for d in ['magnitude','phase','real','imaginary']:
      fig = b.plot(data=d, type='fft')
      if args.verbose > 0:
        print(f"Figure {b.name()}")
      for dpi in Cfg.val['image_dpi']:
        filename = os.path.join(plot_path,b.name()+"-"+d+"@"+str(dpi)+".png")
        if not os.path.exists(filename): # Do not overwrite (the files should be correct if no one messes with them or we have a broken simulator)
          plt.savefig(filename, dpi=dpi)
      if args.verbose > 1:
        fig.set_dpi(Cfg.val['screen_dpi'])
        plt.show(block=True)
      plt.close()
      wide_fig = plot_basis_wide_ppm(b, data=d)
      if args.verbose > 0:
        print(f"Wide PPM Figure {b.name()}")
      for dpi in Cfg.val['image_dpi']:
        wide_filename = os.path.join(plot_path, b.name()+"-"+d+"-wideppm@"+str(dpi)+".png")
        if not os.path.exists(wide_filename):
          wide_fig.savefig(wide_filename, dpi=dpi)
      if args.verbose > 1:
        wide_fig.set_dpi(Cfg.val['screen_dpi'])
        plt.show(block=True)
      plt.close(wide_fig)

def simulate(args):
  """Generate simulated MRS spectra dataset.

  Args:
      args: Parsed command-line arguments
  """
  # FIXME: Add our own custom simulator
  # Simulate sub-command
  import mrsnet.basis as basis
  import mrsnet.dataset as dataset
  import mrsnet.spectrum as spectrum
  if args.verbose > 0:
    print("# Setting up bases")
  args.source.sort()
  args.manufacturer.sort()
  args.omega = sorted(args.omega, key=float)
  # Parse linewidth specs (numbers or ranges)
  def _expand_uniform_range(a, s, b):
    values = []
    k = 0
    # inclusive endpoints, guard rounding
    while True:
      v = a + k*s
      if v > b + 1e-8:
        break
      values.append(round(v, 8))
      k += 1
    if len(values) == 0 or abs(values[-1] - b) > 1e-6:
      values.append(round(b, 8))
    return values
  def _parse_lw_tokens(tokens):
    mode = 'fixed'
    lw_grid = []
    tag_tokens = []
    for tok in tokens:
      t = str(tok)
      if '::' in t:  # per-metabolite
        try:
          a, s, b = t.split('::')
          a = float(a)
          s = float(s)
          b = float(b)
        except Exception as err:
          raise RuntimeError(f"Invalid linewidth range spec: {t}") from err
        lw_grid.extend(_expand_uniform_range(a, s, b))
        tag_tokens.append(t)
        mode = 'perMetabolite'
      elif ':' in t:  # per-spectrum
        try:
          a, s, b = t.split(':')
          a = float(a)
          s = float(s)
          b = float(b)
        except Exception as err:
          raise RuntimeError(f"Invalid linewidth range spec: {t}") from err
        lw_grid.extend(_expand_uniform_range(a, s, b))
        tag_tokens.append(t)
        if mode != 'perMetabolite':
          mode = 'perSpectrum'
      else:
        try:
          lw_grid.append(float(t))
        except Exception as err:
          if t.lower() == 'none':
            lw_grid.append(None)
          else:
            raise RuntimeError(f"Invalid linewidth token: {t}") from err
        tag_tokens.append(t)
    # unique, sort numerics and preserve None if present
    lw_unique = []
    has_none = any([v is None for v in lw_grid]) # noqa: C419
    nums = sorted([v for v in lw_grid if v is not None], key=float)
    if has_none:
      lw_unique = [*nums, None]
    else:
      lw_unique = nums
    tag = "-".join(tag_tokens)
    return mode, lw_unique, tag

  linewidth_mode, lw_grid, linewidth_tag = _parse_lw_tokens(args.linewidth)
  args.metabolites.sort()
  args.pulse_sequence.sort()
  lw = [v for v in lw_grid] # noqa: C416
  only_none = True
  for src in args.source:
    if src == "lcmodel" or src[0:3] == "su-":
      if None not in lw:
        lw.append(None)
    else:
      only_none = False
      print(src)
  if only_none:
    lw = [None]
  args.linewidth = lw
  name_parts = [
    "-".join(args.source)+"_"+str(args.sample_rate)+"_"+str(args.samples),
    "-".join(args.manufacturer),
    "-".join([str(k) for k in args.omega]),
    linewidth_tag if (':' in linewidth_tag) else "-".join([str(k) for k in lw]),
    "-".join(args.metabolites),
    "-".join(args.pulse_sequence),
    "-".join(args.sample),
  ]
  if args.artifact_profile != 'none':
    name_parts.append("artifact-"+args.artifact_profile)
  name_parts.append(str(args.noise_p)+"-"+args.noise_type+"-"+str(args.noise_mu)+"-"+str(args.noise_sigma))
  name=os.path.join(*name_parts)

  bases = basis.BasisCollection()
  basis_pool = {}
  # Keep one representative basis per (source, manufacturer, omega, pulse_sequence)
  rep_basis = {}
  num_bases = 0
  for s in args.source:
    for m in args.manufacturer:
      for o in args.omega:
        for l in lw:
          for ps in args.pulse_sequence:
            if ((s == "lcmodel" or s[0:3] == "su-") and l is None) or \
               ((s != "lcmodel" and s[0:3] != "su-") and l is not None):
              use_multi = (
                any(metabolite.startswith('x') for metabolite in args.metabolites) or
                Cfg.val['use_multibasis']
              )
              if use_multi:
                bases.add_multi(args.metabolites, s, m, o, l, ps,
                               args.sample_rate, args.samples,
                               path_basis=Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
              else:
                bases.add(args.metabolites, s, m, o, l, ps,
                          args.sample_rate, args.samples,
                          path_basis=Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
              # Cache pool by linewidth for current s/m/o/ps combination only when unique
              try:
                b = bases.get(args.metabolites, s, m, o, l, ps, sample_rate=args.sample_rate, samples=args.samples)
                if b is not None:
                  basis_pool.setdefault((s,m,o,ps), {})[l] = b
                  # Record a representative basis for this (s,m,o,ps) group (first seen)
                  if (s,m,o,ps) not in rep_basis:
                    rep_basis[(s,m,o,ps)] = b
              except Exception: # noqa: S110
                pass
          num_bases += 1
  if args.verbose > 0:
    print("# Generating dataset")
  # Generate datasets
  dataset = dataset.Dataset(name)
  bases_list = []
  spectra_basis_idx = []
  if linewidth_mode == 'fixed':
    # Legacy behavior: split evenly across all basis entries (including linewidth)
    bases_list = list(bases)
    n0 = args.num // num_bases
    n1 = args.num % num_bases
    for i, b in enumerate(bases_list):
      n = n0 + (1 if n1 > 0 else 0)
      n1 -= 1
      if args.verbose > 0:
        print(f"Generating {n} spectra for {b}")
      dataset.generate_spectra(b, n, args.sample, verbose=args.verbose, artifact_profile=args.artifact_profile)
      spectra_basis_idx.extend([i] * n)
  else:
    # Group by (source, manufacturer, omega, pulse_sequence) and generate once per group
    group_items = list(rep_basis.items())
    if len(group_items) == 0:
      raise RuntimeError("No representative basis found for grouped linewidth generation")
    n0 = args.num // len(group_items)
    n1 = args.num % len(group_items)
    lw_vals = [v for v in lw if v is not None]
    for idx, (key, b) in enumerate(group_items):
      n = n0 + (1 if n1 > 0 else 0)
      n1 -= 1
      bases_list.append(b)
      pool = basis_pool.get(key, None)
      if pool is None:
        # Fallback: generate using the representative basis without mixing
        if args.verbose > 0:
          print(f"Generating {n} spectra for {b} (no pool available)")
        dataset.generate_spectra(b, n, args.sample, verbose=args.verbose, artifact_profile=args.artifact_profile)
      else:
        if args.verbose > 0:
          s,m,o,ps = key
          print(f"Generating {n} spectra for {s}/{m}/{o}/{ps} with mixed {linewidth_mode} linewidths")
        dataset.generate_spectra(b, n, args.sample, verbose=args.verbose,
                                 linewidth_mode=linewidth_mode,
                                 basis_pool=pool,
                                 lw_values=lw_vals,
                                 artifact_profile=args.artifact_profile)
      spectra_basis_idx.extend([idx] * n)
  # Save without noise
  if args.verbose > 0:
    print(f"Saving dataset without noise: {dataset.name}")
  path = dataset.save(Cfg.val['path_simulation'])
  # Save with noise
  if args.noise_p > 0.0:
    if args.noise_type == "gg_random" and linewidth_mode != 'fixed':
      from mrsnet.gg_noise import find_parameter_file as find_gg_parameter_file
      # Mixed linewidths: take the noise parameters of the first linewidth in the pool that has them,
      # starting with the representative basis.
      for i, (key, b) in enumerate(group_items):
        pool = basis_pool.get(key) or {b.linewidth: b}
        for cand in [b, *[pool[k] for k in sorted(pool) if pool[k] is not b]]:
          try:
            find_gg_parameter_file(cand.search_paths, cand.source, cand.pulse_sequence, cand.linewidth,
                                   cand.sample_rate, cand.samples, cand.omega)
          except RuntimeError:
            continue
          bases_list[i] = cand
          break
    add_noise_kw = dict(verbose=args.verbose)
    if args.noise_type == "gg_random" and len(bases_list) > 0:
      add_noise_kw["bases"] = bases_list
      add_noise_kw["spectra_basis_idx"] = spectra_basis_idx
    dataset.add_noise(args.noise_p, args.noise_type, args.noise_mu, args.noise_sigma, **add_noise_kw)
    if args.verbose > 0:
      print(f"Saving dataset with noise: {dataset.name}")
    path = dataset.save(Cfg.val['path_simulation'], path, spectra_only=True)
  # Plots
  if args.verbose > 0:
    print("Plotting concentrations")
  for norm in ['none', 'sum', 'max']:
    fig = dataset.plot_concentrations(norm=norm)
    if args.verbose > 0:
      print(f"Saving {norm}-normalised concentration figure")
    for f in glob.glob(os.path.join(path,f"concentrations-{norm}@*.png")):
      os.remove(f)
    for dpi in Cfg.val['image_dpi']:
      plt.savefig(os.path.join(path,f"concentrations-{norm}@{dpi}.png"), dpi=dpi)
    if args.verbose >= 2:
      fig.set_dpi(Cfg.val['screen_dpi'])
      plt.show(block=True)
    plt.close()
  if args.verbose >= 4:
    for s,c in zip(dataset.spectra,dataset.concentrations, strict=False):
      spectrum.Spectrum.plot_full_spectrum(s,c,screen_dpi=Cfg.val['screen_dpi'])
      plt.show(block=True)
      plt.close()

def generate_datasets(args):
  """Generate standard datasets from collection configuration.

  Args:
      args: Parsed command-line arguments
  """
  # Generate datasets sub-command
  import subprocess

  import mrsnet.grid as grid
  datasets = grid.Grid.load(args.collection)
  k = [str(k) for k in datasets.values.keys()]
  for v in datasets:
    # Check if it exists already
    # Note, if we have a basis without linewidth, and we iterate over
    # linewidth options, then this will iterate also over this basis.
    # It detects that the dataset already exists and does not generate
    # another one, but as we generated over a grid we cannot avoid it
    # checks for each linewidth.
    na = {}
    for ki in range(0,len(k)):
      if isinstance(v[ki],list):
        na[k[ki]] = [str(val) for val in v[ki]]
      else:
        na[k[ki]] = [str(v[ki])]
    lw = na['linewidth']
    only_none = True
    for src in na['source']:
      if src == "lcmodel" or src[0:3] == "su-":
        if None not in lw:
          lw.append(None)
      else:
        only_none = False
    if only_none:
      lw = [None]
    name=os.path.join("-".join(na['source'])+"_"+str(na['sample_rate'][0])+"_"+str(na['samples'][0]),
                      "-".join(na['manufacturer']),
                      "-".join([str(k) for k in na['omega']]),
                      "-".join([str(k) for k in lw]),
                      "-".join(na['metabolites']),
                      "-".join(na['pulse_sequence']),
                      "-".join(na['sample']),
                      na['noise_p'][0]+"-"+na['noise_type'][0]+"-"+na['noise_mu'][0]+"-"+na['noise_sigma'][0])
    if (os.path.exists(os.path.join(Cfg.val['path_simulation'],name,na['num'][0]+"-1","spectra_clean.joblib")) or
        os.path.exists(os.path.join(Cfg.val['path_simulation'],name,na['num'][0]+"-1","spectra_noisy.joblib"))):
      if float(na['noise_p'][0]) > 0.0:
        if not os.path.exists(os.path.join(Cfg.val['path_simulation'],name,na['num'][0]+"-1","spectra_noisy.joblib")):
          raise RuntimeError(f"No noisy dataset, even if requested: {os.path.join(Cfg.val['path_simulation'], name, na['num'][0]+'-1')}")
      if not os.path.exists(os.path.join(Cfg.val['path_simulation'],name,na['num'][0]+"-1","spectra_clean.joblib")):
        raise RuntimeError(f"Only noisy dataset exists for {os.path.join(Cfg.val['path_simulation'], name, na['num'][0]+'-1')}")
      if args.verbose > 0:
        print(f"# Exists: {name}:{na['num'][0]}")
    else:
      # Create
      if args.verbose > 0:
        print(f"# Creating {name}")
      cmd = ['/usr/bin/env', 'python3', 'mrsnet.py', 'simulate']
      if args.verbose > 0:
        cmd += ['-v']*args.verbose
      skip_lw = False
      for ki in range(0,len(k)):
        cmd.append("--"+k[ki])
        if isinstance(v[ki],list):
          for val in v[ki]:
            cmd.append(str(val))
        else:
          cmd.append(str(v[ki]))
      if not skip_lw: # Skip unsupported linewidths for lcmodel/su-*
        if args.verbose > 0:
          print('# Run '+' '.join(cmd[3:]))
        try:
          p = subprocess.Popen(cmd)  # noqa: S603
        except OSError as e:
          raise RuntimeError('MRSNet simulation failed') from e
        p.wait()
      else:
        if args.verbose > 0:
          print("Skipping linewidth for lcmodel")

def compare(args):
  """Compare MRS spectra datasets.

  Args:
      args: Parsed command-line arguments
  """
  # Compare sub-command
  import mrsnet.dataset as dataset
  if (os.path.isfile(os.path.join(args.dataset,"spectra_noisy.joblib")) or
      os.path.isfile(os.path.join(args.dataset,"spectra_clean.joblib"))):
    name, ds_rest = parse_dataset_path(args.dataset)
    if args.verbose > 0:
      print(f"# Loading dataset {name} : {ds_rest}")
    ds = dataset.Dataset.load(args.dataset)
  else:
    if args.verbose > 0:
      print(f"# Loading dicom data {args.dataset}")
    from mrsnet.benchmark_data import concentration_source_for
    concentrations = concentration_source_for(args.dataset)
    ds= dataset.Dataset(args.dataset).load_dicoms(args.dataset,
                                                  concentrations=concentrations,
                                                  metabolites=args.metabolites,
                                                  verbose=args.verbose)
  if len(ds.concentrations) > 0:
    # Get basis
    import mrsnet.basis as basis
    if args.verbose > 0:
      print("# Setting up basis")
    # Guard against range tokens for compare: requires single numeric linewidth
    if isinstance(args.linewidth, list):
      lw_tokens = [str(x) for x in args.linewidth]
    else:
      lw_tokens = [str(args.linewidth)]
    for t in lw_tokens:
      if ':' in t:
        raise RuntimeError('Linewidth ranges are not supported for compare; provide a single numeric linewidth')
    basis = basis.Basis(metabolites=sorted(ds.metabolites), source=args.source,
                        manufacturer=args.manufacturer, omega=args.omega,
                        linewidth=float(args.linewidth[0]) if isinstance(args.linewidth, list) else float(args.linewidth), pulse_sequence=args.pulse_sequence,
                        sample_rate=args.sample_rate, samples=args.samples).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
    # Analyse with given concentrations
    from mrsnet.compare import compare_basis
    # Decide output directory for comparison artifacts
    out_dir = None
    try:
      # Prefer dataset folder if joblib, else use dataset path
      if os.path.isdir(args.dataset):
        out_dir = args.dataset
      else:
        out_dir = os.path.dirname(args.dataset)
    except Exception:
      out_dir = None
    # Construct a clear save prefix
    save_prefix = f"{basis.source}_{basis.manufacturer}_{basis.omega}_{basis.linewidth}_{basis.pulse_sequence}_{args.sample_rate}_{args.samples}"
    compare_basis(ds, basis, verbose=args.verbose, screen_dpi=Cfg.val['screen_dpi'], out_dir=out_dir, save_prefix=save_prefix,
                  noise_mc_trials=args.noise_mc_trials, noise_sigma=args.noise_sigma, noise_mu=args.noise_mu)
  else:
    if args.verbose > 0:
      print("Nothing to compare, as no concentrations available/found")

def train(args):
  """Train MRS spectra quantification model.

  Args:
      args: Parsed command-line arguments
  """
  # Train sub-command
  import mrsnet.dataset as dataset
  # Standardise name, but could be path anyway
  name, ds_rest = parse_dataset_path(args.dataset)
  args.metabolites.sort()
  args.acquisitions.sort()
  args.datatype.sort()

  if args.model[0:4] == 'cnn_':
    from mrsnet.cnn import CNN
    if args.verbose > 0:
      print(f"# Loading dataset {name} : {ds_rest}")
    ds = None
    try:
      ds = dataset.Dataset.load(args.dataset, gan_path=args.gan_path)
    except Exception:
      ds = None
    if ds is None:
      for spath in [Cfg.val['path_simulation'], *Cfg.val['search_simulation']]:
        dn = os.path.join(spath,name,ds_rest)
        if os.path.isdir(dn):
          ds = dataset.Dataset.load(dn, gan_path=args.gan_path)
          break
    if ds is None:
      raise RuntimeError(f"Dataset {args.dataset} not found")
    model = CNN(args.model, args.metabolites, ds.pulse_sequence,
                args.acquisitions, args.datatype, args.norm)
    d_inp, d_out = ds.export(metabolites=args.metabolites, norm=args.norm,
                             acquisitions=args.acquisitions, datatype=args.datatype,
                             high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                             verbose=args.verbose)
    data = [d_inp, d_out]
    data_name = ds.name+"_"+ds_rest
  elif args.model[0:3] == 'ae_' or args.model[0:4] == 'aeq_':
    from mrsnet.autoencoder import Autoencoder
    if args.verbose > 0:
      print(f"# Loading dataset {name} : {ds_rest}")
    # Load noisy dataset first, searching across configured simulation paths
    ds_noisy = None
    try:
      ds_noisy = dataset.Dataset.load(args.dataset, gan_path=args.gan_path)
      ds_noisy_path = args.dataset
    except Exception:
      ds_noisy = None
    if ds_noisy is None:
      for spath in [Cfg.val['path_simulation'], *Cfg.val['search_simulation']]:
        dn = os.path.join(spath, name, ds_rest)
        if os.path.isdir(dn):
          ds_noisy = dataset.Dataset.load(dn, gan_path=args.gan_path)
          ds_noisy_path = dn
          break
    if ds_noisy is None:
      raise RuntimeError(f"Dataset {args.dataset} not found")
    if args.model[0:3] == 'ae_':
      # If we train the autoencoder, not the quantifier, load clean dataset, if
      # dataset loaded was actualy noisy; otherwise we loaded clean dataset and
      # use it as input and output for the autoencoder
      # Find clean version in same dataset folder using search paths
      ds_clean = None
      try:
        ds_clean = dataset.Dataset.load(ds_noisy_path, force_clean=True)
      except Exception:
        ds_clean = None
      model = Autoencoder(args.model, args.metabolites, ds_noisy.pulse_sequence,
                          args.acquisitions, args.datatype, args.norm)
      d_noise, _ = ds_noisy.export(metabolites=args.metabolites, norm=args.norm,
                                   acquisitions=args.acquisitions, datatype=args.datatype,
                                   high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                                   export_concentrations=False, verbose=args.verbose)
      if ds_clean is None:
        print("WARNING: Training on clean dataset")
        import numpy as np
        d_clean = np.copy(d_noise)
      else:
        if args.verbose > 0:
          print("# Loaded clean dataset")
        d_clean, _ = ds_clean.export(metabolites=args.metabolites, norm=args.norm,
                                     acquisitions=args.acquisitions, datatype=args.datatype,
                                     high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                                     export_concentrations=False, verbose=args.verbose)
      data = [d_noise, d_clean] # output last
      data_name = ds_noisy.name+"_"+ds_rest
    else:
      # Or we train the autoencoder as quantifier, meaning the autoencoder model
      # needs to exist already and we just load it.
      #
      # Load the autoencoder model
      name, batchsize, epochs, train_model, trainer, rest, _ = parse_model_path(args.autoencoder, ['ae', 'aeq'])
      if args.verbose > 0:
        print(f"# Loading autoencoder model {name} : {batchsize} : {epochs} {train_model} : {trainer} : {rest}")
      folder = os.path.join(Cfg.val['path_model'], name, batchsize, epochs, train_model, trainer, rest)
      ae_model = Autoencoder.load(folder)
      encoder = ae_model.ae.encoder
      # Prepare quantifier conversion - need to reconstruct and only set encoder
      # and make sure other parameters ar ethe same than in the autoencoder model
      model = Autoencoder(args.model, ae_model.metabolites, ae_model.pulse_sequence,
                          ae_model.acquisitions, ae_model.datatype, ae_model.norm,
                          encoder=encoder, encoder_model=ae_model.model,
                          encoder_train_dataset_name=ae_model.train_dataset_name)
      model.ae_path = os.path.join(Cfg.val['path_model'], name, batchsize, epochs, train_model, trainer, rest)
      # Get data
      d_noise, d_conc = ds_noisy.export(metabolites=args.metabolites, norm=args.norm,
                                        acquisitions=args.acquisitions, datatype=args.datatype,
                                        high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                                        verbose=args.verbose)
      data = [d_noise, d_conc] # output last
      data_name = ds_noisy.name+"_"+ds_rest
  elif args.model[0:4] == 'caeq':
    from mrsnet.ae_quantifier import AutoencoderQuantifier
    if args.verbose > 0:
      print(f"# Loading dataset {name} : {ds_rest}")
    # Load noisy dataset first, searching across configured simulation paths
    ds_noisy = None
    try:
      ds_noisy = dataset.Dataset.load(args.dataset, gan_path=args.gan_path)
      ds_noisy_path = args.dataset
    except Exception:
      ds_noisy = None
    if ds_noisy is None:
      for spath in [Cfg.val['path_simulation'], *Cfg.val['search_simulation']]:
        dn = os.path.join(spath, name, ds_rest)
        if os.path.isdir(dn):
          ds_noisy = dataset.Dataset.load(dn, gan_path=args.gan_path)
          ds_noisy_path = dn
          break
    if ds_noisy is None:
      raise RuntimeError(f"Dataset {args.dataset} not found")
    model = AutoencoderQuantifier(args.model, args.metabolites, ds_noisy.pulse_sequence,
                                  args.acquisitions, args.datatype, args.norm)
    # free_spectra=True releases each ~20 GB complex source array *inside*
    # export(), before its doubling np.array() copy, so we never hold a source
    # array and its float64 export copy at once. Combined with loading the clean
    # set only after the noisy export, this keeps the caeq peak well under the
    # 62 GB host (previously >50 GB -> kernel OOM-kill). Results are unchanged.
    import gc
    d_noise, d_conc = ds_noisy.export(metabolites=args.metabolites, norm=args.norm,
                                      acquisitions=args.acquisitions, datatype=args.datatype,
                                      high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                                      export_concentrations=True, verbose=args.verbose,
                                      free_spectra=True)
    ds_noisy.spectra = None
    gc.collect()
    ds_clean = None
    try:
      ds_clean = dataset.Dataset.load(ds_noisy_path, force_clean=True)
    except Exception:
      ds_clean = None
    if ds_clean is None:
      print("WARNING: Training on clean dataset")
      import numpy as np
      d_clean = np.copy(d_noise)
    else:
      if args.verbose > 0:
        print("# Loaded clean dataset")
      d_clean, _ = ds_clean.export(metabolites=args.metabolites, norm=args.norm,
                                   acquisitions=args.acquisitions, datatype=args.datatype,
                                   high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                                   export_concentrations=False, verbose=args.verbose,
                                   free_spectra=True)
      ds_clean.spectra = None
      gc.collect()
    data = [d_noise, d_clean, d_conc]  # output last
    data_name = ds_noisy.name + "_" + ds_rest
  elif args.model[0:4] == 'qnet':
    if args.model.startswith('qnet_basis_'):
      from mrsnet.qnet import QNetBasis
      model_class = QNetBasis
    else:
      from mrsnet.qnet import QNet
      model_class = QNet

    if args.verbose > 0:
      print(f"# Loading dataset {name} : {ds_rest}")
    ds = None
    try:
      ds = dataset.Dataset.load(args.dataset)
    except Exception:
      ds = None
    if ds is None:
      for spath in [Cfg.val['path_simulation'], *Cfg.val['search_simulation']]:
        dn = os.path.join(spath,name,ds_rest)
        if os.path.isdir(dn):
          ds = dataset.Dataset.load(dn)
          break
    if ds is None:
      raise RuntimeError(f"Dataset {args.dataset} not found")

    if args.model.startswith('qnet_basis_'):
      model = model_class(args.model, args.metabolites, ds.pulse_sequence,
                         args.acquisitions, args.datatype, args.norm,
                         dataset_path=args.dataset)
    else:
      model = model_class(args.model, args.metabolites, ds.pulse_sequence,
                         args.acquisitions, args.datatype, args.norm)

    d_inp, d_out = ds.export(metabolites=args.metabolites, norm=args.norm,
                             acquisitions=args.acquisitions, datatype=args.datatype,
                             high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                             verbose=args.verbose)
    data = [d_inp, d_out]
    data_name = ds.name+"_"+ds_rest
  elif args.model[0:4] == 'fcnn':
    from mrsnet.fcnn import FoundationalCNN
    if args.verbose > 0:
      print(f"# Loading dataset {name} : {ds_rest}")
    ds = None
    try:
      ds = dataset.Dataset.load(args.dataset)
    except Exception:
      ds = None
    if ds is None:
      for spath in [Cfg.val['path_simulation'], *Cfg.val['search_simulation']]:
        dn = os.path.join(spath,name,ds_rest)
        if os.path.isdir(dn):
          ds = dataset.Dataset.load(dn)
          break
    if ds is None:
      raise RuntimeError(f"Dataset {args.dataset} not found")
    model = FoundationalCNN(args.model, args.metabolites, ds.pulse_sequence,
                           args.acquisitions, args.datatype, args.norm)
    d_inp, d_out = ds.export(metabolites=args.metabolites, norm=args.norm,
                             acquisitions=args.acquisitions, datatype=args.datatype,
                             high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                             verbose=args.verbose)
    data = [d_inp, d_out]
    data_name = ds.name+"_"+ds_rest
  elif args.model[0:4] == 'qmrs':
    from mrsnet.qmrs import QMRS
    if args.verbose > 0:
      print(f"# Loading dataset {name} : {ds_rest}")
    ds = None
    try:
      ds = dataset.Dataset.load(args.dataset)
    except Exception:
      ds = None
    if ds is None:
      for spath in [Cfg.val['path_simulation'], *Cfg.val['search_simulation']]:
        dn = os.path.join(spath,name,ds_rest)
        if os.path.isdir(dn):
          ds = dataset.Dataset.load(dn)
          break
    if ds is None:
      raise RuntimeError(f"Dataset {args.dataset} not found")
    model = QMRS(args.model, args.metabolites, ds.pulse_sequence,
                args.acquisitions, args.datatype, args.norm)
    d_inp, d_out = ds.export(metabolites=args.metabolites, norm=args.norm,
                            acquisitions=args.acquisitions, datatype=args.datatype,
                            high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                            verbose=args.verbose)
    data = [d_inp, d_out]
    data_name = ds.name+"_"+ds_rest
  elif args.model[0:6] == 'encdec':
    from mrsnet.encdec import EncDec
    if args.verbose > 0:
      print(f"# Loading dataset {name} : {ds_rest}")
    ds = None
    try:
      ds = dataset.Dataset.load(args.dataset)
    except Exception:
      ds = None
    if ds is None:
      for spath in [Cfg.val['path_simulation'], *Cfg.val['search_simulation']]:
        dn = os.path.join(spath,name,ds_rest)
        if os.path.isdir(dn):
          ds = dataset.Dataset.load(dn)
          break
    if ds is None:
      raise RuntimeError(f"Dataset {args.dataset} not found")
    model = EncDec(args.model, args.metabolites, ds.pulse_sequence,
                  args.acquisitions, args.datatype, args.norm)
    d_inp, d_out = ds.export(metabolites=args.metabolites, norm=args.norm,
                            acquisitions=args.acquisitions, datatype=args.datatype,
                            high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples,
                            verbose=args.verbose)
    data = [d_inp, d_out]
    data_name = ds.name+"_"+ds_rest
  else:
    raise RuntimeError(f"Unknown model {args.model}")
  if args.verbose > 0:
    print(f"# Model:\n  {model!s}")

  if args.validate > 1.0:
    from mrsnet.train import KFold
    trainer = KFold(k=int(args.validate))
  elif args.validate < -1.0:
    from mrsnet.train import DuplexKFold
    trainer = DuplexKFold(k=int(-args.validate))
  elif args.validate > 0.0:
    from mrsnet.train import Split
    trainer = Split(p=args.validate)
  elif args.validate < 0.0:
    from mrsnet.train import DuplexSplit
    trainer = DuplexSplit(p=-args.validate)
  elif args.validate == 0.0:
    from mrsnet.train import NoValidation
    trainer = NoValidation()
  else:
    raise RuntimeError(f"Unknown validation {args.validate}")
  trainer.train(model, data, args.epochs, args.batchsize,
                Cfg.val['path_model'], train_dataset_name=data_name,
                image_dpi=Cfg.val['image_dpi'], screen_dpi=Cfg.val['screen_dpi'],
                verbose=args.verbose)

def model_selection(args):
  """Perform model selection and hyperparameter optimization.

  Args:
      args: Parsed command-line arguments
  """
  # Select sub-command
  import mrsnet.grid as grid
  args.metabolites.sort()
  models = grid.Grid.load(args.collection)
  if args.method == "grid":
    from mrsnet.selection import SelectGrid
    selector = SelectGrid(args.metabolites,args.dataset,args.epochs,args.validate,args.remote,
                          Cfg.val['screen_dpi'],Cfg.val['image_dpi'],Cfg.val['search_model'],args.verbose)
  elif args.method == "qmc":
    from mrsnet.selection import SelectQMC
    selector = SelectQMC(args.metabolites,args.dataset,args.epochs,args.validate,args.repeats,args.remote,
                         Cfg.val['screen_dpi'],Cfg.val['image_dpi'],Cfg.val['search_model'],args.verbose)
  elif args.method == "gpo":
    from mrsnet.selection import SelectGPO
    selector = SelectGPO(args.metabolites,args.dataset,args.epochs,args.validate,args.repeats,args.remote,
                         Cfg.val['screen_dpi'],Cfg.val['image_dpi'],Cfg.val['search_model'],args.verbose)
  elif args.method == "ga":
    from mrsnet.selection import SelectGA
    selector = SelectGA(args.metabolites,args.dataset,args.epochs,args.validate,args.repeats,args.remote,
                        Cfg.val['screen_dpi'],Cfg.val['image_dpi'],Cfg.val['search_model'],args.verbose)
  else:
    raise RuntimeError(f"Unknown model selection method {args.method}")
  selector.optimise(args.collection, models, Cfg.val['path_model'])

def quantify(args):
  """Quantify metabolite concentrations from MRS spectra.

  Args:
      args: Parsed command-line arguments
  """
  # Quantify sub-command
  import mrsnet.dataset as dataset
  if os.path.isfile(os.path.join(args.dataset,"spectra_noisy.joblib")) or \
     os.path.isfile(os.path.join(args.dataset,"spectra_clean.joblib")):
    ds_name, ds_rest = parse_dataset_path(args.dataset)
    if args.verbose > 0:
      print(f"# Loading dataset {ds_name} : {ds_rest}")
    ds = dataset.Dataset.load(args.dataset)
  else:
    ds = None # Load later, as dicom and we don't know metabolites
  name, batchsize, epochs, train_model, trainer, rest, model_path = parse_model_path(args.model)
  if args.verbose > 0:
    print(f"# Loading model {name} : {batchsize} : {epochs} {train_model} : {trainer} : {rest}")
  folder = None
  if name[0:4] == "cnn_":
    from mrsnet.cnn import CNN
    quantifier = None
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = CNN.load(folder)
    except Exception:
      quantifier = None
    if quantifier is None:
      try:
        for spath in [Cfg.val['path_model'], *Cfg.val['search_model']]:
          folder = os.path.join(spath, name, batchsize, epochs, train_model, trainer, rest)
          quantifier = CNN.load(folder)
          break
      except Exception:
        quantifier = None
      if quantifier is None:
        raise RuntimeError("Model not found")

  elif name[0:3] == "ae_" or name[0:4] == "aeq_":
    from mrsnet.autoencoder import Autoencoder
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = Autoencoder.load(folder)
    except Exception:
      try:
        folder = os.path.join(Cfg.val['path_model'], name, batchsize, epochs, train_model, trainer, rest)
        quantifier = Autoencoder.load(folder)
      except Exception:
        raise RuntimeError("Model not found") from None
  elif is_model_type(name, 'caeq'):
    from mrsnet.ae_quantifier import AutoencoderQuantifier
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = AutoencoderQuantifier.load(folder)
    except Exception:
      try:
        folder = os.path.join(Cfg.val['path_model'], name, batchsize, epochs, train_model, trainer, rest)
        quantifier = AutoencoderQuantifier.load(folder)
      except Exception:
        raise RuntimeError("Model not found") from None
  elif name[0:4] == "qnet":
    if name.startswith('qnet_basis_'):
      from mrsnet.qnet import QNetBasis
      load_class = QNetBasis
    else:
      from mrsnet.qnet import QNet
      load_class = QNet

    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = load_class.load(folder)
    except Exception:
      try:
        folder = os.path.join(Cfg.val['path_model'], name, batchsize, epochs, train_model, trainer, rest)
        quantifier = load_class.load(folder)
      except Exception:
        raise RuntimeError("Model not found") from None
  elif name[0:4] == "fcnn":
    from mrsnet.fcnn import FoundationalCNN
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = FoundationalCNN.load(folder)
    except Exception:
      try:
        folder = os.path.join(Cfg.val['path_model'], name, batchsize, epochs, train_model, trainer, rest)
        quantifier = FoundationalCNN.load(folder)
      except Exception:
        raise RuntimeError("Model not found") from None
  elif name[0:4] == "qmrs":
    from mrsnet.qmrs import QMRS
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = QMRS.load(folder)
    except Exception:
      try:
        folder = os.path.join(Cfg.val['path_model'], name, batchsize, epochs, train_model, trainer, rest)
        quantifier = QMRS.load(folder)
      except Exception:
        raise RuntimeError("Model not found") from None
  elif name[0:6] == "encdec":
    from mrsnet.encdec import EncDec
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = EncDec.load(folder)
    except Exception:
      try:
        folder = os.path.join(Cfg.val['path_model'], name, batchsize, epochs, train_model, trainer, rest)
        quantifier = EncDec.load(folder)
      except Exception:
        raise RuntimeError("Model not found") from None

  else:
    raise RuntimeError("Unknown model "+name)
  if folder is None:
    raise RuntimeError("Result folder is not set")
  if ds is None:
    if args.verbose > 0:
      print(f"# Loading dicom data {args.dataset}")
    from mrsnet.benchmark_data import concentration_source_for
    concentrations = concentration_source_for(args.dataset)
    ds = dataset.Dataset(args.dataset).load_dicoms(args.dataset,
                                                   concentrations=concentrations,
                                                   metabolites=quantifier.metabolites,
                                                   verbose=args.verbose)
    if len(ds.spectra) < 1:
      raise RuntimeError("No spectra found")
    idl = get_std_name(args.dataset)
    while idl[0] == '.' or idl[0] == '..':
      idl = idl[1:]
    ds_name = os.path.join(*idl[:-2])
    ds_rest = idl[-1]
    ds_type = "dicom"
  # Export for quantification
  d_inp, d_out = ds.export(metabolites=quantifier.metabolites, norm=quantifier.norm,
                           acquisitions=quantifier.acquisitions, datatype=quantifier.datatype,
                           low_ppm=quantifier.low_ppm, high_ppm=quantifier.high_ppm,
                           n_fft_pts=quantifier.fft_samples, verbose=args.verbose)
  if name[0:3] == "ae_": # Only for autoencoder, not quantifiers
    if ds_type == "joblib_clean":
      d_out = d_inp
    elif ds_type == "joblib_noisy":
      dsc = dataset.Dataset.load(os.path.join(Cfg.val['path_simulation'],ds_name,ds_rest),force_clean=True)
      d_out, _ = dsc.export(metabolites=quantifier.metabolites, norm=quantifier.norm,
                            acquisitions=quantifier.acquisitions, datatype=quantifier.datatype,
                            low_ppm=quantifier.low_ppm, high_ppm=quantifier.high_ppm,
                            n_fft_pts=quantifier.fft_samples, verbose=args.verbose,
                            export_concentrations=False)
    else:
      raise RuntimeError("Unknown dataset type "+ds_type)
  id_ref = sorted(ds.spectra[0].keys())[0]
  # Store results in data repository
  from mrsnet.analyse import analyse_model
  if args.norm == "default":
    args.norm = quantifier.norm
  analyse_model(quantifier, d_inp, d_out, folder,
                id=[s[id_ref].id for s in ds.spectra],
                show_conc=True, save_conc=True,
                verbose=args.verbose, prefix=os.path.join(ds_name,ds_rest).replace("/","_")+"_"+args.norm,
                image_dpi=Cfg.val['image_dpi'], screen_dpi=Cfg.val['screen_dpi'], norm=args.norm)


def run_gradient_visualization(quantifier, d_inp, d_out, output_dir, metabolite_filter=None,
                              threshold='mad', k_mad=2.3, screen_dpi=300, verbose=0, show=True, ids=None):
  """GradCAM-like input-gradient visualization for caeq models.

  For every spectrum and every selected metabolite with a concentration above
  zero, computes the gradient of the predicted concentration with respect to the
  input and saves one figure with a panel per input row (acquisition and
  datatype): the input, the gradient and the bins where the gradient magnitude
  exceeds the threshold, with runs of more than one such bin shaded.

  Args:
      quantifier: AutoencoderQuantifier instance (must have .caeq).
      d_inp: Exported input, shape (spectrum, acquisition, datatype, frequency).
      d_out: Exported concentrations, shape (spectrum, metabolite).
      output_dir: Directory to save figures.
      metabolite_filter: Optional list of metabolite names to plot (e.g. ['GABA']); None = all.
      threshold: 'mad' (median + k_mad * MAD of the gradient) or 'median' (median of |gradient|).
      k_mad: k for MAD threshold.
      screen_dpi: DPI for saved figures.
      verbose: Verbosity level.
      show: Whether to call plt.show() for each figure.
      ids: Optional spectrum identifiers for titles and file names.
  """
  import numpy as np
  import tensorflow as tf
  if not hasattr(quantifier, 'caeq') or quantifier.caeq is None:
    raise RuntimeError("run_gradient_visualization requires an AutoencoderQuantifier (caeq) with .caeq model")
  if d_inp.ndim != 4 or d_inp.shape[1] != len(quantifier.acquisitions) or d_inp.shape[2] != len(quantifier.datatype):
    raise RuntimeError(f"Unexpected input shape {d_inp.shape} for acquisitions {quantifier.acquisitions} "
                       f"and datatypes {quantifier.datatype}")
  if metabolite_filter:
    unknown = [m for m in metabolite_filter if m not in quantifier.metabolites]
    if unknown:
      raise RuntimeError(f"Metabolites {unknown} not quantified by the model {quantifier.metabolites}")
  os.makedirs(output_dir, exist_ok=True)
  n_samples = d_inp.shape[0]
  rows = [f"{a} {dt}" for a in quantifier.acquisitions for dt in quantifier.datatype]
  inp = tf.convert_to_tensor(d_inp.reshape(n_samples, len(rows), d_inp.shape[3]), dtype=tf.float32)
  # Display ppm (positive, decreasing to the right as usual for MR spectra)
  ppm = -np.linspace(quantifier.high_ppm, quantifier.low_ppm, d_inp.shape[3])
  tag = f"mad-k{k_mad}" if threshold == 'mad' else "median"
  n_saved = 0
  for i in range(n_samples):
    sid = str(ids[i]) if ids is not None else str(i)
    x = inp[i:i + 1]
    for c, metabolite_str in enumerate(quantifier.metabolites):
      if (metabolite_filter and metabolite_str not in metabolite_filter) or d_out[i, c] <= 0:
        continue
      with tf.GradientTape() as tape:
        tape.watch(x)
        conc = quantifier.caeq(x)[1][:, c]
      grads = tape.gradient(conc, x).numpy()[0]
      freq = x.numpy()[0]
      fig, axes = plt.subplots(len(rows), 1, figsize=(12, 3 * len(rows)), sharex=True, squeeze=False)
      for r, label in enumerate(rows):
        g = grads[r]
        ga = np.abs(g)
        if threshold == 'median':
          mask = ga > np.median(ga)
        else:
          med = np.median(g)
          mask = ga > med + k_mad * np.median(np.abs(g - med))
        ax = axes[r, 0]
        ax.plot(ppm, freq[r], label='input', color='tab:blue', linewidth=0.8)
        ax.set_ylabel('Input', color='tab:blue')
        # Gradient on its own axis; its magnitude is unrelated to the input's
        axg = ax.twinx()
        axg.plot(ppm, g, label='gradient', color='orange', linewidth=1.2, alpha=0.8)
        axg.plot(ppm[mask], g[mask], 'o', color='red', alpha=0.7, markersize=1, label='above threshold')
        axg.set_ylabel('Gradient', color='orange')
        # Shade runs of more than one bin above the threshold
        edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
        for start, stop in zip(edges[0::2], edges[1::2], strict=True):
          if stop - start > 1:
            ax.axvspan(ppm[start], ppm[stop - 1], color='red', alpha=0.2)
        ax.set_title(f"{label}: {metabolite_str}, spectrum {sid}, concentration {d_out[i, c]:.4f} ({quantifier.norm})")
        lines = ax.get_legend_handles_labels()
        lines_g = axg.get_legend_handles_labels()
        ax.legend(lines[0] + lines_g[0], lines[1] + lines_g[1], loc='upper right')
      axes[-1, 0].set_xlabel('ppm')
      axes[-1, 0].invert_xaxis()
      fig.tight_layout()
      fn = os.path.join(output_dir, f"Gradient_{tag}_{metabolite_str}_{sid.replace(os.sep, '_')}@{screen_dpi}.png")
      fig.savefig(fn, dpi=screen_dpi)
      n_saved += 1
      if show:
        plt.show()
      plt.close(fig)
  if verbose > 0:
    print(f"Saved {n_saved} gradient figures to {output_dir}")


def gradient(args):
  """GradCAM-like input-gradient visualization for caeq models.

  Loads a caeq model and a dataset (simulated dataset folder or DICOM folder
  with benchmark concentrations), exports it as the model expects and runs
  run_gradient_visualization. Only caeq models are supported.
  """
  if not args.model or not args.dataset:
    raise RuntimeError("gradient subcommand requires -m/--model and -d/--dataset")
  try:
    name, batchsize, epochs, train_model, trainer, rest, model_path = parse_model_path(args.model, ['caeq'])
  except RuntimeError:
    raise RuntimeError("gradient subcommand only supports caeq models; model path must contain caeq_... (got -m/--model)") from None
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  quantifier = None
  for base in [model_path, Cfg.val['path_model'], *Cfg.val['search_model']]:
    folder = os.path.join(base, name, batchsize, epochs, train_model, trainer, rest)
    if os.path.isdir(folder):
      quantifier = AutoencoderQuantifier.load(folder)
      break
  if quantifier is None:
    raise RuntimeError("caeq model not found")
  import mrsnet.dataset as dataset
  if args.verbose > 0:
    print(f"# Loading dataset {args.dataset}")
  if os.path.isfile(os.path.join(args.dataset, "spectra_noisy.joblib")) or \
     os.path.isfile(os.path.join(args.dataset, "spectra_clean.joblib")):
    ds = dataset.Dataset.load(args.dataset)
  else:
    from mrsnet.benchmark_data import concentration_source_for
    concentrations = concentration_source_for(args.dataset)
    if concentrations is None:
      raise RuntimeError(f"No concentrations (info.json or concentrations.json) found for {args.dataset}")
    ds = dataset.Dataset(args.dataset).load_dicoms(args.dataset,
                                                   concentrations=concentrations,
                                                   metabolites=quantifier.metabolites,
                                                   verbose=args.verbose)
  if len(ds.spectra) < 1:
    raise RuntimeError("No spectra found")
  ids = [(s['edit_off'] if 'edit_off' in s else s[next(iter(s))]).id for s in ds.spectra]
  d_inp, d_out = ds.export(metabolites=quantifier.metabolites, norm=quantifier.norm,
                           acquisitions=quantifier.acquisitions, datatype=quantifier.datatype,
                           low_ppm=quantifier.low_ppm, high_ppm=quantifier.high_ppm,
                           n_fft_pts=quantifier.fft_samples, verbose=args.verbose)
  output_dir = args.output_dir if args.output_dir else os.path.join(os.getcwd(), args.dataset)
  run_gradient_visualization(quantifier, d_inp, d_out, output_dir,
                            metabolite_filter=args.metabolite,
                            threshold=args.threshold,
                            k_mad=args.k_mad,
                            screen_dpi=args.screen_dpi,
                            verbose=args.verbose,
                            show=not args.no_show,
                            ids=ids)


def benchmark(args):
  """Benchmark MRS spectra quantification model.

  Args:
      args: Parsed command-line arguments
  """
  # Benchmark sub-command
  if args.verbose > 0:
    print(f"# Loading model {args.model}")
  name, batchsize, epochs, train_model, trainer, rest, model_path = parse_model_path(args.model)
  if args.verbose > 0:
    print(f"# Model {name} : {batchsize} : {epochs} : {train_model} : {trainer} : {rest}")
  if name[0:4] == "cnn_":
    from mrsnet.cnn import CNN
    quantifier = None
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = CNN.load(folder)
    except Exception:
      quantifier = None
    if quantifier is None:
      try:
        for spath in [Cfg.val['path_model'], *Cfg.val['search_model']]:
          folder = os.path.join(spath, name, batchsize, epochs, train_model, trainer, rest)
          quantifier = CNN.load(folder)
          break
      except Exception:
        quantifier = None
      if quantifier is None:
        raise RuntimeError("Model not found")
  elif name[0:4] == "aeq_":
    from mrsnet.autoencoder import Autoencoder
    quantifier = None
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = Autoencoder.load(folder)
    except Exception:
      quantifier = None
    if quantifier is None:
      try:
        for spath in [Cfg.val['path_model'], *Cfg.val['search_model']]:
          folder = os.path.join(spath, name, batchsize, epochs, train_model, trainer, rest)
          quantifier = Autoencoder.load(folder)
          break
      except Exception:
        quantifier = None
      if quantifier is None:
        raise RuntimeError("Model not found")
  elif is_model_type(name, 'caeq'):
    from mrsnet.ae_quantifier import AutoencoderQuantifier
    quantifier = None
    # try:
    folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
    quantifier = AutoencoderQuantifier.load(folder)
    # except Exception:
    #   quantifier = None
    if quantifier is None:
      try:
        for spath in [Cfg.val['path_model'], *Cfg.val['search_model']]:
          folder = os.path.join(spath, name, batchsize, epochs, train_model, trainer, rest)
          quantifier = AutoencoderQuantifier.load(folder)
          break
      except Exception:
        quantifier = None
      if quantifier is None:
        raise RuntimeError("Model not found")
  elif name[0:4] == "qnet":
    if name.startswith('qnet_basis_'):
      from mrsnet.qnet import QNetBasis
      load_class = QNetBasis
    else:
      from mrsnet.qnet import QNet
      load_class = QNet

    quantifier = None
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = load_class.load(folder)
    except Exception as e:
      if args.verbose > 0:
        print(f"# Failed to load from {folder}: {e}")
      quantifier = None
    if quantifier is None:
      try:
        for spath in [Cfg.val['path_model'], *Cfg.val['search_model']]:
          folder = os.path.join(spath, name, batchsize, epochs, train_model, trainer, rest)
          quantifier = load_class.load(folder)
          break
      except Exception:
        quantifier = None
      if quantifier is None:
        raise RuntimeError("Model not found")
  elif name[0:4] == "fcnn":
    from mrsnet.fcnn import FoundationalCNN
    quantifier = None
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      print(f"# Loading model from {folder}")
      quantifier = FoundationalCNN.load(folder)
    except Exception as e:
      print(f"# Error loading model from {folder}: {e}")
      quantifier = None
    if quantifier is None:
      try:
        for spath in [Cfg.val['path_model'], *Cfg.val['search_model']]:
          folder = os.path.join(spath, name, batchsize, epochs, train_model, trainer, rest)
          quantifier = FoundationalCNN.load(folder)
          break
      except Exception:
        quantifier = None
      if quantifier is None:
        raise RuntimeError("Model not found")
  elif name[0:4] == "qmrs":
    from mrsnet.qmrs import QMRS
    quantifier = None
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = QMRS.load(folder)
    except Exception:
      quantifier = None
    if quantifier is None:
      try:
        for spath in [Cfg.val['path_model'], *Cfg.val['search_model']]:
          folder = os.path.join(spath, name, batchsize, epochs, train_model, trainer, rest)
          quantifier = QMRS.load(folder)
          break
      except Exception:
        quantifier = None
      if quantifier is None:
        raise RuntimeError("Model not found")
  elif name[0:6] == "encdec":
    from mrsnet.encdec import EncDec
    quantifier = None
    try:
      folder = os.path.join(model_path, name, batchsize, epochs, train_model, trainer, rest)
      quantifier = EncDec.load(folder)
    except Exception:
      quantifier = None
    if quantifier is None:
      try:
        for spath in [Cfg.val['path_model'], *Cfg.val['search_model']]:
          folder = os.path.join(spath, name, batchsize, epochs, train_model, trainer, rest)
          quantifier = EncDec.load(folder)
          break
      except Exception:
        quantifier = None
      if quantifier is None:
        raise RuntimeError("Model not found")
  elif name[0:3] == "ae_":
    raise RuntimeError("No concentration prediction implemented")
  else:
    raise RuntimeError("Unknown model "+name)
  import json
  from mrsnet.benchmark_data import concentrations_for_series
  seq_filename = getattr(args, 'benchmark_sequences', 'benchmark_sequences.json') or 'benchmark_sequences.json'
  with open(os.path.join(Cfg.val['path_benchmark'], seq_filename)) as f:
    benchmark_seqs = json.load(f)
  _exclude_recipes = [t.strip() for t in (getattr(args, 'exclude_recipes', '') or '').split(',') if t.strip()]
  # Tag output filenames when evaluating a non-default sequence list (e.g. the held-out
  # selection set) so selection runs do NOT overwrite the reported 144-recipe test JSONs.
  _seq_stem = os.path.splitext(os.path.basename(seq_filename))[0]
  _out_tag = "" if _seq_stem == "benchmark_sequences" else _seq_stem.replace("_sequences", "") + "_"
  import mrsnet.dataset as dataset
  # Accumulate all sequences for an aggregated analysis run
  all_inp = []
  all_out = []
  all_predictions = []
  all_ids = []
  dest_folder = folder
  for b_id in benchmark_seqs.keys():
    for variant in benchmark_seqs[b_id]:
      if args.verbose > 0:
        print(f"# Loading Benchmark {b_id}")
      bm = dataset.Dataset(b_id).load_dicoms(os.path.join(Cfg.val['path_benchmark'], b_id, variant),
                                             concentrations=concentrations_for_series(Cfg.val['path_benchmark'], b_id),
                                             metabolites=quantifier.metabolites,
                                             verbose=args.verbose)
      if _exclude_recipes and len(bm.spectra) > 0:
        keep = [i for i, s in enumerate(bm.spectra)
                if not any(tok in s[sorted(s.keys())[0]].id for tok in _exclude_recipes)]
        n_drop = len(bm.spectra) - len(keep)
        if n_drop > 0:
          bm.spectra = [bm.spectra[i] for i in keep]
          if bm.concentrations:
            bm.concentrations = [bm.concentrations[i] for i in keep]
          if args.verbose > 0:
            print(f"# {b_id}/{variant}: excluded {n_drop} recipe(s) matching {_exclude_recipes}")
      # Drop buffer-only / all-zero ground-truth acquisitions: they are degenerate under
      # max-normalisation (divide by zero -> NaN) and carry no metabolite label.
      if len(bm.spectra) > 0 and len(bm.concentrations) == len(bm.spectra):
        nz = [i for i, c in enumerate(bm.concentrations)
              if any(abs(float(v)) > 0 for v in (c.values() if hasattr(c, 'values') else c))]
        if len(nz) < len(bm.spectra):
          ndz = len(bm.spectra) - len(nz)
          bm.spectra = [bm.spectra[i] for i in nz]
          bm.concentrations = [bm.concentrations[i] for i in nz]
          if args.verbose > 0:
            print(f"# {b_id}/{variant}: dropped {ndz} all-zero-GT (buffer) recipe(s)")
      if len(bm.spectra) == 0:
        if args.verbose > 0:
          print(f"# {b_id}/{variant}: no loadable spectra (.ima/.csv) — skipped")
        continue
      if args.verbose >= 4:
        for s,c in zip(bm.spectra,bm.concentrations, strict=False):
          for a in s.keys():
            s[a].plot_spectrum(c,screen_dpi=Cfg.val['screen_dpi'])
            plt.show(block=True)
            plt.close()
      d_inp, d_out = bm.export(metabolites=quantifier.metabolites, n_fft_pts=quantifier.fft_samples,
                               high_ppm=quantifier.high_ppm, low_ppm=quantifier.low_ppm,
                               norm=quantifier.norm, acquisitions=quantifier.acquisitions,
                               datatype=quantifier.datatype,
                               verbose=args.verbose)
      from mrsnet.analyse import analyse_model
      id_ref = sorted(bm.spectra[0].keys())[0]
      if args.norm == "default":
        args.norm = quantifier.norm
      # Per-sequence analysis
      predictions = quantifier.predict(d_inp, verbose=args.verbose)
      analyse_model(quantifier, d_inp, d_out, dest_folder,
                    id=[s[id_ref].id for s in bm.spectra],
                    show_conc=True, save_conc=True,
                    verbose=args.verbose, prefix=_out_tag+b_id+"_"+variant+"_"+args.norm, image_dpi=Cfg.val['image_dpi'],
                    screen_dpi=Cfg.val['screen_dpi'],norm=args.norm,
                    predictions=predictions)
      if getattr(args, 'gradient', False) and hasattr(quantifier, 'caeq') and quantifier.caeq is not None:
        base = getattr(args, 'gradient_output_dir', None) or os.path.join(dest_folder, 'gradient')
        grad_dir = os.path.join(base, b_id, variant)
        run_gradient_visualization(quantifier, d_inp, d_out, grad_dir,
                                  metabolite_filter=None, threshold='mad', k_mad=2.3,
                                  screen_dpi=Cfg.val['screen_dpi'], verbose=args.verbose, show=False)
      # Accumulate for aggregated analysis
      all_inp.append(d_inp)
      all_out.append(d_out)
      all_predictions.append(predictions)
      all_ids.extend([s[id_ref].id for s in bm.spectra])

  # Run aggregated analysis across all sequences to compute total error
  if len(all_inp) > 0:
    if args.verbose > 0:
      print("# Benchmark All")
    import numpy as np
    d_inp_all = np.concatenate(all_inp, axis=0)
    d_out_all = np.concatenate(all_out, axis=0)
    analyse_model(quantifier, d_inp_all, d_out_all, dest_folder,
                  id=all_ids,
                  show_conc=True, save_conc=True,
                  verbose=args.verbose, prefix=_out_tag+"benchmark_all_"+args.norm,
                  image_dpi=Cfg.val['image_dpi'], screen_dpi=Cfg.val['screen_dpi'], norm=args.norm,
                  predictions=np.concatenate(all_predictions, axis=0))

def export_decoder(args):
  """Export decoder spectra from a trained CAEQ/YAE model.

  Args:
      args: Parsed command-line arguments
  """
  from mrsnet.decoder_export import export_decoder as _export_decoder
  _export_decoder(args)

def sim2real(args):
  """Analyse sim-to-real gap across benchmark series using basis-to-dataset comparison.

  For each benchmark sequence/variant, load experimental spectra, construct a matching basis
  from provided args, and run basis-to-dataset comparison. Save per-series plots/metrics and
  also combine all series into one dataset and analyse it in the same way.

  If estimate_linewidth is enabled, estimates linewidth from experimental spectra and uses
  the closest available basis linewidth for comparison.
  """
  import json as _json

  from mrsnet.benchmark_data import concentrations_for_series
  import mrsnet.basis as basis
  import mrsnet.dataset as dataset
  from mrsnet.compare import compare_basis

  with open(os.path.join(Cfg.val['path_benchmark'],"benchmark_sequences.json")) as f:
    benchmark_seqs = _json.load(f)

  # Coerce args possibly given as lists (from add_arguments_basis)
  src = args.source[0] if isinstance(args.source, list) else args.source
  man = args.manufacturer[0] if isinstance(args.manufacturer, list) else args.manufacturer
  omg = args.omega[0] if isinstance(args.omega, list) else args.omega
  # Guard against range tokens for sim2real fixed basis construction here
  lw = args.linewidth[0] if isinstance(args.linewidth, list) else args.linewidth
  if isinstance(lw, str) and ':' in lw:
    raise RuntimeError('Linewidth ranges are not supported in sim2real; provide a single numeric linewidth or use estimation flags')
  ps = args.pulse_sequence[0] if isinstance(args.pulse_sequence, list) else args.pulse_sequence

  # Combined dataset across all benchmark series
  combined = dataset.Dataset("Sim2Real All")
  combined.metabolites = sorted(['Cr','GABA','Glu','Gln','NAA'])
  combined.pulse_sequence = ps

  # Output base folder for this basis
  basis_tag = f"{src}_{man}_{omg}_{lw}_{ps}_{args.sample_rate}_{args.samples}"
  # If using linewidth estimation to build per-spectrum bases, reflect that in folder name
  if args.estimate_linewidth and not args.linewidth_use_fixed:
    est_mode = "single" if args.linewidth_single_spectrum else "perSpec"
    # Include key estimator constraints to disambiguate runs
    basis_tag += f"_estLW-{args.linewidth_method}-step{args.linewidth_step}-{est_mode}-rng{args.linewidth_range[0]}-{args.linewidth_range[1]}-snr{args.linewidth_min_snr}-pk{args.linewidth_max_peaks}"
  # Always include noise MC configuration tags to avoid overwrites between noise settings
  if isinstance(args.noise_mc_trials, int) and args.noise_mc_trials > 0 and (args.noise_sigma > 0.0 or args.noise_mu > 0.0):
    basis_tag += f"_noiseT{int(args.noise_mc_trials)}-S{float(args.noise_sigma)}-M{float(args.noise_mu)}"
  # Add LW-MC tags if enabled
  if isinstance(args.lw_mc_trials, int) and args.lw_mc_trials > 0:
    basis_tag += f"_lwMC{int(args.lw_mc_trials)}-S{float(args.lw_mc_scale)}-{args.lw_mc_dist}"
  out_base = os.path.join(Cfg.val['path_sim2real'], basis_tag)
  os.makedirs(out_base, exist_ok=True)

  for b_id in benchmark_seqs.keys():
    for variant in benchmark_seqs[b_id]:
      if args.verbose > 0:
        print(f"# Sim2Real: {b_id} / {variant}")
      bm = dataset.Dataset(b_id).load_dicoms(os.path.join(Cfg.val['path_benchmark'], b_id, variant),
                                             concentrations=concentrations_for_series(Cfg.val['path_benchmark'], b_id),
                                             metabolites=combined.metabolites,
                                             verbose=args.verbose)

      # Estimate linewidth if requested
      if args.estimate_linewidth:
        estimated_lw = estimate_linewidth_from_dataset(bm, args, verbose=args.verbose)
        if estimated_lw is not None:
          if args.verbose > 0:
            print(f"# Estimated linewidth for {b_id}/{variant}: {estimated_lw:.2f} Hz")
        else:
          if args.verbose > 0:
            print(f"# Linewidth estimation failed for {b_id}/{variant}, use fallback: {args.linewidth_fallback:.2f} Hz")

      # Prepare individual bases with per-spectrum linewidths
      individual_bases = []
      individual_linewidths = []
      individual_sigmas = []

      if args.estimate_linewidth and not args.linewidth_use_fixed:
        # Use individual estimated linewidths for each spectrum
        if args.verbose > 0:
          print("# Creating individual basis sets with per-spectrum linewidths")

        for i, s in enumerate(bm.spectra):
          # Estimate linewidth for this specific spectrum
          spectrum_lw, spectrum_sigma = estimate_linewidth_for_spectrum(s, args, verbose=0)  # Silent estimation

          if spectrum_lw is not None:
            individual_linewidths.append(spectrum_lw)
            individual_sigmas.append(spectrum_sigma if spectrum_sigma is not None else args.linewidth_step)
            # Create basis with this spectrum's linewidth
            ba_i = basis.Basis(metabolites=combined.metabolites,
                               source=src, manufacturer=man,
                               omega=omg, linewidth=spectrum_lw,
                               pulse_sequence=ps,
                               sample_rate=args.sample_rate, samples=args.samples).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
            individual_bases.append(ba_i)
            if args.verbose > 1:
              print(f"# Spectrum {i}: using linewidth {spectrum_lw:.2f} Hz (σ≈{spectrum_sigma:.2f} Hz)")
          else:
            # Fallback to averaged or fixed linewidth
            fallback_lw = estimated_lw if estimated_lw is not None else args.linewidth_fallback
            individual_linewidths.append(fallback_lw)
            individual_sigmas.append(args.linewidth_step)
            ba_i = basis.Basis(metabolites=combined.metabolites,
                               source=src, manufacturer=man,
                               omega=omg, linewidth=fallback_lw,
                               pulse_sequence=ps,
                               sample_rate=args.sample_rate, samples=args.samples).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
            individual_bases.append(ba_i)
            if args.verbose > 1:
              print(f"# Spectrum {i}: estimation failed, using fallback {fallback_lw:.2f} Hz")
      else:
        # Use fixed linewidth for all spectra
        if args.verbose > 0:
          print(f"# Using fixed linewidth {float(lw):.2f} Hz for all spectra")

        for _ in enumerate(bm.spectra):
          individual_linewidths.append(float(lw))
          ba_i = basis.Basis(metabolites=combined.metabolites,
                             source=src, manufacturer=man,
                             omega=omg, linewidth=float(lw),
                             pulse_sequence=ps,
                             sample_rate=args.sample_rate, samples=args.samples).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
          individual_bases.append(ba_i)

      # Store results in path_sim2real/basis_tag, include series, variant and LW info in filenames
      out_dir = out_base
      lw_tag = None
      if individual_linewidths:
        try:
          import numpy as _np
          lw_tag = f"LWmed-{float(_np.median(individual_linewidths)):.2f}"
        except Exception:
          lw_tag = None
      save_prefix = f"{b_id}_{variant}" + (f"_{lw_tag}" if lw_tag else "")

      # Calculate series-specific linewidth (median of individual linewidths for this series)
      series_lw = None
      if individual_linewidths:
        import numpy as np
        series_lw = float(np.median(individual_linewidths))

      base_metrics = compare_basis(bm, individual_bases, verbose=args.verbose, screen_dpi=Cfg.val['screen_dpi'],
                                   out_dir=out_dir, save_prefix=save_prefix,
                                   noise_mc_trials=args.noise_mc_trials, noise_sigma=args.noise_sigma, noise_mu=args.noise_mu,
                                   individual_linewidths=individual_linewidths, overall_linewidth=series_lw)

      # Print per-series LW uncertainty summary when available
      if args.estimate_linewidth and not args.linewidth_use_fixed and len(individual_sigmas) == len(individual_linewidths) and len(individual_sigmas) > 0:
        try:
          import numpy as _np
          med = float(_np.median(individual_sigmas))
          q1 = float(_np.percentile(individual_sigmas, 25))
          q3 = float(_np.percentile(individual_sigmas, 75))
          if args.verbose > 0:
            print(f"# LW σ for {b_id}/{variant}: median={med:.2f} Hz, IQR={q1:.2f}–{q3:.2f} Hz (n={len(individual_sigmas)})")
        except Exception:
          pass

      # Optional LW-MC over per-spectrum linewidths
      if isinstance(args.lw_mc_trials, int) and args.lw_mc_trials > 0 and len(individual_linewidths) == len(bm.spectra):
        import numpy as _np
        lw_trials = int(args.lw_mc_trials)
        scale = float(args.lw_mc_scale)
        dist = args.lw_mc_dist
        min_lw, max_lw = args.linewidth_range
        step = args.linewidth_step
        # Construct sigmas: use per-spectrum estimates when available; else fallback to step
        sigmas = individual_sigmas if len(individual_sigmas) == len(individual_linewidths) else [step for _ in range(len(individual_linewidths))]
        trial_metrics = []
        med_lw_trials = []
        # Sigma summary and nominal jitter bounds
        try:
          import numpy as _np
          sig_arr = _np.array(sigmas, dtype=float)
          sigma_median = float(_np.median(sig_arr))
          sigma_q1 = float(_np.percentile(sig_arr, 25))
          sigma_q3 = float(_np.percentile(sig_arr, 75))
          lower_bounds = [max(min_lw, float(individual_linewidths[i]) - scale * float(sigmas[i])) for i in range(len(individual_linewidths))]
          upper_bounds = [min(max_lw, float(individual_linewidths[i]) + scale * float(sigmas[i])) for i in range(len(individual_linewidths))]
          lb_min = float(_np.min(lower_bounds)) if len(lower_bounds) else None
          ub_max = float(_np.max(upper_bounds)) if len(upper_bounds) else None
        except Exception:
          sigma_median = None; sigma_q1 = None; sigma_q3 = None; lb_min = None; ub_max = None

        if args.verbose > 0:
          try:
            print(f"# LW-MC for {b_id}/{variant}: dist={dist}, trials={lw_trials}, step={step:.2f} Hz, clamp=[{min_lw:.2f},{max_lw:.2f}] Hz, nominal jitter bounds≈[{lb_min:.2f if lb_min is not None else float('nan')},{ub_max:.2f if ub_max is not None else float('nan')}] Hz, σ median={sigma_median:.2f if sigma_median is not None else float('nan')} Hz, IQR={sigma_q1:.2f if sigma_q1 is not None else float('nan')}–{sigma_q3:.2f if sigma_q3 is not None else float('nan')} Hz")
          except Exception:
            pass
        err_trials = []
        for _t in range(lw_trials):
          lw_samp = []
          for i, mu in enumerate(individual_linewidths):
            sd = max(step, scale * (sigmas[i]))
            if dist == 'uniform':
              a = mu - sd
              b = mu + sd
              v = _np.random.uniform(a, b)
            else:
              v = _np.random.normal(mu, sd)
            v = max(min_lw, min(max_lw, v))
            # round to nearest step
            v = round(v / step) * step
            lw_samp.append(float(v))
          med_lw_trials.append(float(_np.median(lw_samp)))
          # Build trial bases
          trial_bases = []
          for v in lw_samp:
            ba_i = basis.Basis(metabolites=bm.metabolites,
                               source=src, manufacturer=man,
                               omega=omg, linewidth=v,
                               pulse_sequence=ps,
                               sample_rate=args.sample_rate, samples=args.samples).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
            trial_bases.append(ba_i)
          m = compare_basis(bm, trial_bases, verbose=0, screen_dpi=Cfg.val['screen_dpi'],
                            out_dir=None, save_prefix=None,
                            noise_mc_trials=0, noise_sigma=0.0, noise_mu=0.0,
                            individual_linewidths=lw_samp, overall_linewidth=float(_np.median(lw_samp)))
          trial_metrics.append(m['summary'])
          err_trials.append(m.get('signed_spectrum'))
        # Write LW-MC summary JSON adjacent to metrics (same prefix)
        try:
          import json as _json
          out_json = os.path.join(out_dir, f"{save_prefix}_metrics_lw_mc.json")
          with open(out_json, 'w') as f:
            _json.dump({
              'trials': lw_trials,
              'scale': scale,
              'dist': dist,
              'clamp_min': float(min_lw),
              'clamp_max': float(max_lw),
              'step': float(step),
              'sigma_median': sigma_median,
              'sigma_q1': sigma_q1,
              'sigma_q3': sigma_q3,
              'nominal_lower_min': lb_min,
              'nominal_upper_max': ub_max,
              'median_lw_trials': med_lw_trials,
              'summary_trials': trial_metrics
            }, f, indent=2)
        except Exception:
          pass

        # Render bands including LW-MC effect
        try:
          _ = compare_basis(bm, individual_bases, verbose=0, screen_dpi=Cfg.val['screen_dpi'],
                            out_dir=out_dir, save_prefix=save_prefix,
                            noise_mc_trials=0, noise_sigma=0.0, noise_mu=0.0,
                            individual_linewidths=individual_linewidths, overall_linewidth=series_lw,
                            extra_error_trials=err_trials)
        except Exception:
          pass

      # Append to combined dataset
      for s, c in zip(bm.spectra, bm.concentrations, strict=False):
        combined.spectra.append(s)
        combined.concentrations.append(c)

  # Analyse combined dataset like a single series
  if len(combined.spectra) > 0 and len(combined.concentrations) == len(combined.spectra):
    # Prepare overall linewidth holder for combined analysis
    combined_overall_lw = None
    # Estimate linewidth for combined analysis if requested
    if args.estimate_linewidth:
      combined_overall_lw = estimate_linewidth_from_dataset(combined, args, verbose=args.verbose)
      if combined_overall_lw is not None:
        if args.verbose > 2:
          print(f"# Estimated mean linewidth for combined analysis: {combined_overall_lw:.2f} Hz")
      else:
        if args.verbose > 0:
          print(f"# Linewidth estimation failed for combined analysis, use fallback: {args.linewidth_fallback:.2f} Hz")

    # Prepare individual bases for combined analysis with per-spectrum linewidths and uncertainties
    combined_individual_bases = []
    combined_individual_linewidths = []
    combined_individual_sigmas = []

    if args.estimate_linewidth and not args.linewidth_use_fixed:
      # Use individual estimated linewidths for each spectrum in combined analysis
      if args.verbose > 2:
        print("# Creating individual basis sets for combined analysis with per-spectrum linewidths")

      for i, s in enumerate(combined.spectra):
        # Estimate linewidth and sigma for this specific spectrum
        spectrum_lw, spectrum_sigma = estimate_linewidth_for_spectrum(s, args, verbose=0)  # Silent estimation

        if spectrum_lw is not None:
          combined_individual_linewidths.append(spectrum_lw)
          combined_individual_sigmas.append(spectrum_sigma if spectrum_sigma is not None else args.linewidth_step)
          # Create basis with this spectrum's linewidth
          ba_i = basis.Basis(metabolites=combined.metabolites,
                             source=src, manufacturer=man,
                             omega=omg, linewidth=spectrum_lw,
                             pulse_sequence=ps,
                             sample_rate=args.sample_rate, samples=args.samples).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
          combined_individual_bases.append(ba_i)
          if args.verbose > 1:
            print(f"# Combined spectrum {i}: using linewidth {spectrum_lw:.2f} Hz")
        else:
          # Fallback to averaged or fixed linewidth
          fallback_lw = estimated_lw if estimated_lw is not None else args.linewidth_fallback
          combined_individual_linewidths.append(fallback_lw)
          combined_individual_sigmas.append(args.linewidth_step)
          ba_i = basis.Basis(metabolites=combined.metabolites,
                             source=src, manufacturer=man,
                             omega=omg, linewidth=fallback_lw,
                             pulse_sequence=ps,
                             sample_rate=args.sample_rate, samples=args.samples).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
          combined_individual_bases.append(ba_i)
          if args.verbose > 1:
            print(f"# Combined spectrum {i}: estimation failed, using fallback {fallback_lw:.2f} Hz")
    else:
      # Use fixed linewidth for all spectra in combined analysis
      lw_val = float(lw)
      if args.verbose > 0:
        print(f"# Using fixed linewidth {lw_val:.2f} Hz for all combined analysis spectra")

      for _ in enumerate(combined.spectra):
        combined_individual_linewidths.append(lw_val)
        combined_individual_sigmas.append(args.linewidth_step)
        ba_i = basis.Basis(metabolites=combined.metabolites,
                           source=src, manufacturer=man,
                           omega=omg, linewidth=lw_val,
                           pulse_sequence=ps,
                           sample_rate=args.sample_rate, samples=args.samples).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
        combined_individual_bases.append(ba_i)

    # Include LW info for combined analysis in save prefix
    save_prefix = "all"
    if args.estimate_linewidth:
      try:
        import numpy as _np
        if combined_individual_linewidths:
          save_prefix = f"all_LWmed-{float(_np.median(combined_individual_linewidths)):.2f}"
      except Exception: # noqa: S110
        pass

    # If overall LW was not estimated (fixed-mode) try to compute median of individual LWs
    if combined_overall_lw is None and len(combined_individual_linewidths) > 0:
      try:
        import numpy as _np
        combined_overall_lw = float(_np.median(combined_individual_linewidths))
      except Exception:
        combined_overall_lw = None

    _ = compare_basis(combined, combined_individual_bases, verbose=args.verbose, screen_dpi=Cfg.val['screen_dpi'],
                      out_dir=out_base, save_prefix=save_prefix,
                      noise_mc_trials=args.noise_mc_trials, noise_sigma=args.noise_sigma, noise_mu=args.noise_mu,
                      individual_linewidths=combined_individual_linewidths, overall_linewidth=combined_overall_lw)

def estimate_linewidth_for_spectrum(spectrum_dict, args, verbose=0):
  """Estimate linewidth for a single spectrum (individual acquisition) with uncertainty.

  For MEGAPRESS spectra, preferentially uses edit_off spectra which have
  the best SNR and no editing artifacts.

  Parameters
  ----------
  spectrum_dict : dict
      Dictionary containing spectrum acquisitions (edit_off, edit_on, difference)
  args : argparse.Namespace
      Command line arguments containing estimation parameters
  verbose : int
      Verbosity level

  Returns
  -------
  tuple[float | None, float | None]
      (estimated linewidth in Hz rounded to step, estimated sigma in Hz) or (None, None) if estimation fails
  """
  # For MEGAPRESS, prefer edit_off spectra for linewidth estimation
  spectrum = None
  acquisition_order = ['edit_off', 'edit_on', 'difference']

  for acq_type in acquisition_order:
    if acq_type in spectrum_dict and spectrum_dict[acq_type].fft is not None:
      spectrum = spectrum_dict[acq_type]
      break

  if spectrum is None:
    # Fallback to any available spectrum
    for acq in spectrum_dict.values():
      if acq.fft is not None:
        spectrum = acq
        break

  if spectrum is None:
    if verbose > 1:
      print("# No valid spectrum data found for linewidth estimation")
    return None, None

  try:
    # Estimate linewidth for this spectrum using requested method and fallbacks for variability
    methods_to_try = []
    if args.linewidth_method == 'auto':
      methods_to_try = ['lorentzian', 'water_peak', 'metabolite_peak']
    else:
      methods_to_try = [args.linewidth_method]

    estimates = []
    for meth in methods_to_try:
      try:
        v = spectrum.estimate_linewidth(method=meth, verbose=max(0, verbose-1),
                                       min_snr=getattr(args, 'linewidth_min_snr', 3.0),
                                       max_peaks=getattr(args, 'linewidth_max_peaks', 3))
        if v is not None:
          estimates.append(float(v))
      except Exception:
        continue

    if len(estimates) == 0:
      if verbose > 1:
        print(f"# Linewidth estimation failed for all methods")
      return None, None
    # Aggregate and derive uncertainty proxy as robust spread across methods
    import numpy as _np
    estimated_lw = float(_np.median(estimates))
    # Robust sigma from MAD scaled to std (~1.4826 * MAD) with floor at step
    mad = float(_np.median(_np.abs(estimates - estimated_lw))) if len(estimates) > 1 else 0.0
    robust_sigma = 1.4826 * mad

    if not _np.isfinite(estimated_lw):
      if verbose > 1:
        print(f"# Linewidth estimation failed for {spectrum.acquisition} spectrum")
      return None, None

    # Validate range
    min_lw, max_lw = args.linewidth_range
    if estimated_lw < min_lw or estimated_lw > max_lw:
      if verbose > 1:
        print(f"# Estimated linewidth {estimated_lw:.2f} Hz outside valid range [{min_lw}, {max_lw}] for {spectrum.acquisition}")
      return None, None

    # Round to nearest step
    rounded_lw = round(estimated_lw / args.linewidth_step) * args.linewidth_step

    if verbose > 1:
      print(f"# {spectrum.acquisition} spectrum linewidth: {estimated_lw:.2f} Hz -> {rounded_lw:.2f} Hz")

    # Compose sigma with optional preference for a single estimator if confident
    snr_floor = args.linewidth_min_snr if hasattr(args, 'linewidth_min_snr') else 3.0
    frac = 1.0 / max(snr_floor, 1.0)
    sigma_floor = frac * max(rounded_lw, args.linewidth_step)
    sigma_est = max(robust_sigma, sigma_floor)

    preferred = getattr(args, 'linewidth_prefer_single', 'none')
    if preferred and preferred != 'none':
      # If the preferred method produced a value, and it's close to the median within threshold, accept it
      try:
        v_pref = None
        if preferred in methods_to_try:
          # Recompute preferred only to capture exact value if present
          v_pref = spectrum.estimate_linewidth(method=preferred, verbose=0,
                                               min_snr=getattr(args, 'linewidth_min_snr', 3.0),
                                               max_peaks=getattr(args, 'linewidth_max_peaks', 3))
        if v_pref is not None:
          v_pref = float(v_pref)
          thresh = args.linewidth_prefer_mad_thresh if args.linewidth_prefer_mad_thresh is not None else (2.0 * args.linewidth_step)
          snr_req = args.linewidth_prefer_snr_min if args.linewidth_prefer_snr_min is not None else snr_floor
          # Simple SNR proxy: inverse of sigma_floor factor
          snr_proxy = 1.0 / max(frac, 1e-6)
          if abs(v_pref - estimated_lw) <= thresh and snr_proxy >= snr_req:
            estimated_lw = v_pref
            rounded_lw = round(estimated_lw / args.linewidth_step) * args.linewidth_step
            mode = getattr(args, 'linewidth_prefer_sigma_mode', 'hybrid')
            if mode == 'snr':
              sigma_est = sigma_floor
            elif mode == 'mad':
              sigma_est = robust_sigma if robust_sigma > 0 else args.linewidth_step
            else:  # hybrid -> max
              sigma_est = max(sigma_floor, robust_sigma)
      except Exception:
        pass
    # Clamp and floor sigma
    min_lw, max_lw = args.linewidth_range
    if not min_lw <= rounded_lw <= max_lw:
      return None, None
    sigma_est = max(args.linewidth_step, min(sigma_est, (max_lw - min_lw) / 4.0))

    return rounded_lw, sigma_est

  except Exception as e:
    if verbose > 1:
      print(f"# Linewidth estimation failed for {spectrum.acquisition}: {e}")
    return None, None

def estimate_linewidth_from_dataset(dataset, args, verbose=0):
  """Estimate linewidth from experimental dataset.

  For MEGAPRESS spectra, preferentially uses edit_off spectra which have
  the best SNR and no editing artifacts. By default estimates linewidth for
  each individual spectrum and returns statistics, but can be set to use
  only the first spectrum for speed.

  Parameters
  ----------
  dataset : Dataset
      Experimental dataset to analyze
  args : argparse.Namespace
      Command line arguments containing estimation parameters
  verbose : int
      Verbosity level

  Returns
  -------
  float or None
      Estimated linewidth in Hz, rounded to nearest step, or None if estimation fails
  """
  if len(dataset.spectra) == 0:
    if verbose > 0:
      print("# No spectra available for linewidth estimation")
    return None

  if args.linewidth_single_spectrum:
    # Use only the first spectrum (legacy behavior)
    if verbose > 0:
      print("# Using single spectrum for linewidth estimation")

    # Find the first valid spectrum
    spectrum = None
    acquisition_order = ['edit_off', 'edit_on', 'difference']

    for s in dataset.spectra:
      for acq_type in acquisition_order:
        if acq_type in s and s[acq_type].fft is not None:
          spectrum = s[acq_type]
          break
      if spectrum is not None:
        break

    if spectrum is None:
      # Fallback to any available spectrum
      for s in dataset.spectra:
        for acq in s.values():
          if acq.fft is not None:
            spectrum = acq
            break
        if spectrum is not None:
          break

    if spectrum is None:
      if verbose > 0:
        print("# No valid spectrum data found for linewidth estimation")
      return None

    try:
      # Estimate linewidth for this spectrum
      estimated_lw = spectrum.estimate_linewidth(method=args.linewidth_method, verbose=verbose,
                                                 min_snr=args.linewidth_min_snr, max_peaks=args.linewidth_max_peaks)

      if estimated_lw is None:
        if verbose > 0:
          print("# Linewidth estimation returned None")
        return None

      # Validate range
      min_lw, max_lw = args.linewidth_range
      if estimated_lw < min_lw or estimated_lw > max_lw:
        if verbose > 0:
          print(f"# Estimated linewidth {estimated_lw:.2f} Hz outside valid range [{min_lw}, {max_lw}], using fallback")
        return None

      # Round to nearest step
      rounded_lw = round(estimated_lw / args.linewidth_step) * args.linewidth_step

      if verbose > 0:
        print(f"# Linewidth estimation: {estimated_lw:.2f} Hz -> {rounded_lw:.2f} Hz (rounded to {args.linewidth_step} Hz steps)")

      return rounded_lw

    except Exception as e:
      if verbose > 0:
        print(f"# Linewidth estimation failed: {e}")
      return None

  else:
    # Per-spectrum estimation (default behavior)
    if verbose > 2:
      print("# Using per-spectrum linewidth estimation (recommended for MEGAPRESS)")

    # Collect linewidth estimates from all spectra
    linewidths = []

    for i, s in enumerate(dataset.spectra):
      # For MEGAPRESS, prefer edit_off spectra for linewidth estimation
      spectrum = None
      acquisition_order = ['edit_off', 'edit_on', 'difference']

      for acq_type in acquisition_order:
        if acq_type in s and s[acq_type].fft is not None:
          spectrum = s[acq_type]
          break

      if spectrum is None:
        # Fallback to any available spectrum
        for acq in s.values():
          if acq.fft is not None:
            spectrum = acq
            break

      if spectrum is None:
        if verbose > 1:
          print(f"# No valid spectrum data found for spectrum {i}")
        continue

      try:
        # Estimate linewidth for this spectrum
        estimated_lw = spectrum.estimate_linewidth(method=args.linewidth_method, verbose=verbose,
                                                   min_snr=args.linewidth_min_snr, max_peaks=args.linewidth_max_peaks)

        if estimated_lw is not None:
          # Validate range
          min_lw, max_lw = args.linewidth_range
          if min_lw <= estimated_lw <= max_lw:
            linewidths.append(estimated_lw)
            if verbose > 1:
              print(f"# Spectrum {i} ({spectrum.acquisition}): {estimated_lw:.2f} Hz")
          else:
            if verbose > 1:
              print(f"# Spectrum {i} ({spectrum.acquisition}): {estimated_lw:.2f} Hz (outside range [{min_lw}, {max_lw}])")
        else:
          if verbose > 1:
            print(f"# Spectrum {i} ({spectrum.acquisition}): estimation failed")

      except Exception as e:
        if verbose > 1:
          print(f"# Spectrum {i} ({spectrum.acquisition}): estimation failed: {e}")

    if len(linewidths) == 0:
      if verbose > 0:
        print("# No valid linewidth estimates obtained")
      return None

    # Calculate statistics
    import numpy as np
    mean_lw = np.mean(linewidths)
    std_lw = np.std(linewidths)
    median_lw = np.median(linewidths)

    if verbose > 0:
      print(f"# Linewidth statistics: mean={mean_lw:.2f}±{std_lw:.2f} Hz, median={median_lw:.2f} Hz (n={len(linewidths)})")

    # Use median as it's more robust to outliers
    estimated_lw = median_lw

    # Round to nearest step
    rounded_lw = round(estimated_lw / args.linewidth_step) * args.linewidth_step

    return rounded_lw

def get_std_name(name):
  """Get standard name from path.

  Converts a file path to a standardized list of path components.

  Args:
      name (str): File path to standardize

  Returns
  -------
      list: List of path components in order
  """
  _, path = os.path.splitdrive(name)
  idl = []
  while True:
    path, folder = os.path.split(path)
    if folder != "":
      idl.append(folder)
    if path == '/':
      idl.append('/')
      break
    if path == "":
      break
  idl.reverse()
  return idl


def parse_dataset_path(dataset_path):
  """Parse dataset path into name and rest components.

  Args:
      dataset_path (str): Path to dataset (e.g. .../SOURCE/MANUFACTURER/OMEGA/LINEWIDTH/METABOLITES/PULSE_SEQUENCE/SAMPLE/NOISE_SPEC/SIZE-ID).

  Returns
  -------
      tuple: (name, ds_rest) where name is os.path.join of components -9:-1, ds_rest is last component.
  """
  idl = get_std_name(dataset_path)
  if len(idl) < 2:
    raise RuntimeError("Dataset path too short to parse")
  name = os.path.join(*idl[-9:-1]) if len(idl) >= 9 else os.path.join(*idl[:-1])
  ds_rest = idl[-1]
  return (name, ds_rest)


# Model types; a model folder is named TYPE or TYPE_ARCHITECTURE (e.g. caeq, caeq_fc_5_6_..., cnn_medium_sigmoid_pool)
MODEL_TYPES = ('cnn', 'ae', 'aeq', 'caeq', 'qnet', 'fcnn', 'qmrs', 'encdec')


def is_model_type(name, model_type):
  """Return whether a model name or path (TYPE[_ARCHITECTURE]/...) is of the given type."""
  arch = name.split(os.sep, 1)[0]
  return arch == model_type or arch.startswith(model_type + '_')


def parse_model_path(model_arg, prefixes=None):
  """Parse model path into components for loading.

  Args:
      model_arg (str): Path or path fragment containing model type and folder structure.
      prefixes (list, optional): Model types to match (see MODEL_TYPES), e.g. ['caeq']. If None, uses all.

  Returns
  -------
      tuple: (name, batchsize, epochs, train_model, trainer, rest, model_path).

  Raises
  ------
      RuntimeError: If no known model prefix found in path.
  """
  if prefixes is None:
    prefixes = MODEL_TYPES
  idl = get_std_name(model_arg)
  for k in range(len(idl)):
    for p in prefixes:
      if is_model_type(idl[k], p) and len(idl) >= k + 10:
        name = os.path.join(*idl[k:k+6])
        batchsize = idl[k+6]
        epochs = idl[k+7]
        train_model = idl[k+8]
        trainer = idl[k+9]
        rest = idl[k+10] if len(idl) > k+10 else ''
        model_path = os.path.join(*idl[0:k]) if k > 0 else ""
        return (name, batchsize, epochs, train_model, trainer, rest, model_path)
  raise RuntimeError("Cannot get model name from model argument")


if __name__ == '__main__':
  # Find base folder
  if not os.name == 'posix':
    print("**WARNING - MRSNet only runs reliably and is only supported on Linux/POSIX**")
  bin_path = os.path.realpath(__file__)
  if not os.path.isfile(bin_path):
    raise RuntimeError("Cannot find location of mrsnet.py root folder")
  Cfg.init(bin_path)
  # Only print warnings and errors for tf (set before importing tf)
  if 'TF_CPP_MIN_LOG_LEVEL' not in os.environ:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
  if 'TF_ENABLE_ONEDNN_OPTS' not in os.environ:
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '2'  # Disable oneDNN optimizations that cause warnings
  if 'TF_CPP_MIN_VLOG_LEVEL' not in os.environ:
    os.environ['TF_CPP_MIN_VLOG_LEVEL'] = '0'  # Suppress all verbose logging
  # Suppress TensorFlow deprecation warnings at the C++ level
  import logging
  logging.getLogger('tensorflow').setLevel(logging.ERROR)
  # Headless mode
  if "DISPLAY" not in os.environ:
    from matplotlib import use
    use("Agg")
  # Disable GPUs, mainly for testing / if in use elsewhere
  if Cfg.val["disable_gpu"]:
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    for device in tf.config.get_visible_devices():
      assert device.device_type != 'GPU'  # noqa: S101
    print("**WARNING - GPUs disabled on request**")
  main()
