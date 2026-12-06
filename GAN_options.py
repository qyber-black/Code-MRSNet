#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Unified argument definitions for CycleGAN training/testing in this repo.

Style follows typical argparse usage like:
  self.parser.add_argument('--n_epochs', type=int, default=40, help='...')

This module only declares options; it does not run any training or testing.
"""

import argparse
import os

# Defaults are derived from this file's location so they follow the checkout
# rather than one machine's home directory. BigGABA lives outside the repo, as a
# sibling of the checkout; BIGGABA_ROOT overrides it (same convention as the
# run_*.sh scripts).
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_SIM_PATH = os.path.join(
    _REPO_ROOT,
    'data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0'
    '/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1',
)
_DEFAULT_BIGGABA_ROOT = os.environ.get('BIGGABA_ROOT') or os.path.join(
    os.path.dirname(_REPO_ROOT), 'data-biggaba/processed_big_gaba',
)


class GANOptions:
  def __init__(self):
    self.parser = argparse.ArgumentParser(description='CycleGAN Options')
    self.initialized = False

  def initialize(self):
    # Top-level entry
    self.parser.add_argument('--entry', choices=['train', 'train_reg', 'train_quantizer', 'test', 'test_reg', 'plot'], default='train',
                             help='Entry point: train / train_reg / train_quantizer / test / test_reg / plot')
    self.parser.add_argument('--plot_target', choices=['spectra', 'history'], default='spectra',
                             help='What the plot entry should render')

    # Dataset / domains
    self.parser.add_argument('--mode', choices=['on', 'off', 'paired'], default='paired',
                             help='Training mode: on/off/paired')
    self.parser.add_argument('--sim_path', type=str, default=_DEFAULT_SIM_PATH,
                             help='Path to simulated dataset root (domain A)')
    self.parser.add_argument('--sim_data', type=str, choices=['clean', 'noise'], default='clean',
                             help='Choose simulation data variant to load')
    # Domain B sources: allow disabling by passing an empty string ""
    self.parser.add_argument('--phantom_benchmark_path', type=str, default='',
                             help='Path to phantom benchmark root (domain B); pass "" to disable')
    self.parser.add_argument('--biggaba_root', type=str, default=_DEFAULT_BIGGABA_ROOT,
                             help='Path to BigGABA processed root (domain B); pass "" to disable')
    self.parser.add_argument('--biggaba_remove_water_peak', action='store_true',
                             help='Apply water-peak suppression to BigGABA CSV before resampling')
    self.parser.add_argument('--biggaba_water_ppm', type=float, default=4.7,
                             help='BigGABA water reference ppm (positive value)')
    self.parser.add_argument('--biggaba_water_window_ppm', type=float, default=1.3,
                             help='BigGABA suppression window width around water peak in ppm')
    self.parser.add_argument('--biggaba_off_sources', type=str, default='mp+press',
                             choices=['mp+press', 'mp', 'press'],
                             help='OFF-domain pool: historical default mixes 420 MEGA-PRESS OFF with 216 PRESS '
                                  'EDIT_OFF; mp / press restrict to one acquisition (2026-08-27 PRESS ablation)')
    self.parser.add_argument('--target_spec_len', type=int, default=2048,
                             help='Number of frequency points for export (L)')
    self.parser.add_argument('--target_train_len', type=int, default=2000,
                             help='Number of training samples to use')
    # Debug-only
    self.parser.add_argument('--idx', type=int, default=0, help='Sample index to debug or plot')

    # Training schedule / batching
    self.parser.add_argument('--n_epochs', type=int, default=20,
                             help='# of epochs at starting learning rate')
    self.parser.add_argument('--batch_size', type=int, default=16,
                             help='Mini-batch size for training')
    self.parser.add_argument('--save_epoch_freq', type=int, default=10,
                             help='Save a full training checkpoint every N epochs')
    self.parser.add_argument('--resume', action='store_true',
                             help='Resume training from the latest checkpoint in the checkpoint directory')
    self.parser.add_argument('--resume_checkpoint_dir', type=str, default='',
                             help='Checkpoint directory to resume from; defaults to <train_result>/checkpoints')
    self.parser.add_argument('--val_ratio', type=float, default=0.1,
                             help='Holdout ratio for validation; set 0 to disable validation')
    self.parser.add_argument('--val_every', type=int, default=1,
                             help='Run validation every N epochs')
    self.parser.add_argument('--val_batch_size', type=int, default=0,
                             help='Validation batch size; 0 means reuse --batch_size')
    self.parser.add_argument('--val_seed', type=int, default=42,
                             help='Random seed for train/validation split')
    self.parser.add_argument('--seed', type=int, default=42,
                             help='Random seed for model initialization and training shuffles')
    self.parser.add_argument('--cyc_legacy_exp_tile_split', action='store_true',
                             help='CycleGAN-only legacy experiment-domain split: tile experiment spectra to the lane length before train/validation split')
    self.parser.add_argument('--no_plot_history_after_train', action='store_false', dest='plot_history_after_train',
                             help='Disable automatic history plotting after training')

    # Model config (CycleGAN)
    self.parser.add_argument('--in_channels', type=int, default=2,
                             help='Generator input channels')
    self.parser.add_argument('--out_channels', type=int, default=2,
                             help='Generator output channels')
    self.parser.add_argument('--g_base', type=int, default=64,
                             help='Generator base channel width')
    self.parser.add_argument('--q_residual_scale', type=float, default=0.25,
                             help='Residual scale for learnable quantizer; controls how much the residual CNN can adjust the LCM baseline output')
    self.parser.add_argument('--q_lr', type=float, default=1e-3,
                             help='Learning rate for learnable quantizer training')
    self.parser.add_argument('--q_weight_decay', type=float, default=0.0,
                             help='Weight decay for learnable quantizer training')
    self.parser.add_argument('--sim_quantizer_ridge', type=float, default=1e-4,
                             help='Ridge regularization for the linear LCM baseline fit on simulation data')
    self.parser.add_argument('--q_base', type=int, default=64,
                             help='Quantifier base channel width for REG training')
    self.parser.add_argument('--d_base', type=int, default=64,
                             help='Discriminator base channel width')
    self.parser.add_argument('--g_blocks', type=int, default=6,
                             help='Number of ResNet blocks in generator')
    self.parser.add_argument('--cyc_g_steps_start', type=int, default=-1,
                             help='CycleGAN-only: generator updates per discriminator update during the first --cyc_g_steps_warmup_epochs epochs (train G ahead, let D catch up later). <1 disables the curriculum and --cyc_g_steps stays constant')
    self.parser.add_argument('--cyc_g_steps_warmup_epochs', type=int, default=0,
                             help='CycleGAN-only: number of leading epochs that use --cyc_g_steps_start; 0 disables the curriculum')
    self.parser.add_argument('--cyc_d_spectral_norm', action='store_true',
                             help='CycleGAN-only: apply spectral norm to every discriminator Conv1d (Lipschitz-regularised "stable strong D"). Pair with --cyc_d_no_norm for the canonical SN-GAN discriminator')
    self.parser.add_argument('--cyc_d_no_norm', action='store_true',
                             help='CycleGAN-only: replace InstanceNorm1d in the discriminators with Identity (InstanceNorm rescales by a data-dependent std and voids the spectral-norm Lipschitz bound)')
    self.parser.add_argument('--cyc_weak_discriminator', action='store_true',
                             help='CycleGAN-only preset: if D settings are left at defaults, shrink D width, lower D LR, and enable a fake history pool')
    self.parser.add_argument('--cyc_exp_discriminator_view', type=str, default='full',
                             choices=['full', 'highpass', 'roi_mask', 'basis_residual_patch'],
                             help='CycleGAN-only experiment discriminator view: full spectrum, high-pass residual, ROI-masked, or fixed basis-residual non-ROI patch')
    self.parser.add_argument('--cyc_exp_residual_projection_path', type=str, default='',
                             help='NPZ containing the fixed orthonormal span required by --cyc_exp_discriminator_view=basis_residual_patch')
    self.parser.add_argument('--cyc_exp_disc_smooth_kernel', type=int, default=33,
                             help='Odd smoothing kernel used when --cyc_exp_discriminator_view=highpass')
    self.parser.add_argument('--cyc_residual_sim_to_exp', action='store_true',
                             help='CycleGAN-only: make G_sim_to_exp predict a bounded residual added to the simulation input')
    self.parser.add_argument('--cyc_g_sim_to_exp_arch', type=str, default='resnet', choices=['resnet', 'fcae'],
                             help='CycleGAN-only: architecture for G_sim_to_exp (resnet=conv ResNet, fcae=fully-connected autoencoder)')
    self.parser.add_argument('--cyc_fcae_bottleneck', type=int, default=128,
                             help='Bottleneck dim of the FC-AE generator when --cyc_g_sim_to_exp_arch fcae')
    self.parser.add_argument('--cyc_fcae_pretrained_path', type=str, default='',
                             help='CycleGAN-only: path to a pretrain_FCAE.py state bundle (.pth) used to initialise '
                                  'G_sim_to_exp when --cyc_g_sim_to_exp_arch fcae (empty = random init)')
    self.parser.add_argument('--cyc_g_sim_to_exp_noise_cond', action='store_true',
                             help='CycleGAN-only: condition G_sim_to_exp on highpass(real_exp) as a noise reference (extra input channels)')
    self.parser.add_argument('--cyc_noise_cond_kernel', type=int, default=33,
                             help='Odd kernel used to extract highpass noise reference for G_sim_to_exp noise conditioning')
    self.parser.add_argument('--cyc_g_sim_to_exp_latent_dim', type=int, default=0,
                             help='CycleGAN-only (R-next): feed G_sim_to_exp an independent per-sample latent z ~ N(0,I) '
                                  'of this dim (0 = deterministic G)')
    self.parser.add_argument('--cyc_g_sim_to_exp_latent_inject', type=str, default='film', choices=['film', 'concat'],
                             help='CycleGAN-only: how z enters G. film = FiLM (gamma,beta) after each res block / '
                                  'decoder conv (survives InstanceNorm); concat = constant channels (falsified 09-03)')
    self.parser.add_argument('--cyc_lambda_latent_div', type=float, default=0.0,
                             help='Latent diversity-match weight: z-driven smooth non-ROI spread must equal the real pairwise spread')
    self.parser.add_argument('--cyc_lambda_latent_inv', type=float, default=0.0,
                             help='Latent content-invariance weight: smooth non-ROI delta must depend on z, not on the SIM content')
    self.parser.add_argument('--cyc_lambda_latent_sub', type=float, default=0.0,
                             help='Latent subspace weight: per-sample smooth non-ROI deviation confined to the top-k real residual PCs')
    self.parser.add_argument('--cyc_latent_sub_k', type=int, default=11,
                             help='Number of real smooth non-ROI residual PCs for --cyc_lambda_latent_sub')
    self.parser.add_argument('--cyc_latent_smooth_kernel', type=int, default=9,
                             help='Odd moving-average kernel defining the smooth component for the latent terms')
    self.parser.add_argument('--cyc_lambda_latent_wmean', type=float, default=0.0,
                             help='Whitened first-moment weight (R-next+1, 09-04): mean squared offset of the fake '
                                  'raw non-ROI mean vs the real mean, per real non-ROI PC in units of that PC SD. '
                                  'Targets the tail-PC mean offsets the linear C2ST separates on; needs no z')
    self.parser.add_argument('--cyc_latent_wmean_k', type=int, default=100,
                             help='Number of real raw non-ROI PCs for --cyc_lambda_latent_wmean (0 = all)')
    self.parser.add_argument('--cyc_lambda_latent_wvar', type=float, default=0.0,
                             help='Weight of the whitened per-PC second-moment term (fake non-ROI second moment '
                                  'about the real mean -> 1 in real-PCA-whitened coordinates; same k / EMA as wmean)')
    self.parser.add_argument('--cyc_latent_wmean_null', type=float, default=0.0,
                             help='Weight of the outside-real-span component of the fake mean offset '
                                  '(one extra coordinate scaled by the smallest kept sd) in --cyc_lambda_latent_wmean')
    self.parser.add_argument('--cyc_latent_wmean_ema', type=float, default=0.05,
                             help='EMA rate of the fake non-ROI mean for --cyc_lambda_latent_wmean (also the gradient scale)')
    self.parser.add_argument('--cyc_roi_noise_inject', action='store_true',
                             help='CycleGAN-only: structurally lock ROI to (real_sim + alpha*sampled_real_noise) instead of letting G predict it; physical noise injection')
    self.parser.add_argument('--cyc_roi_noise_alpha', type=float, default=0.5,
                             help='Scale of injected real noise added to ROI when --cyc_roi_noise_inject is set')
    self.parser.add_argument('--cyc_roi_noise_kernel', type=int, default=33,
                             help='Odd kernel used to extract noise (highpass of real_exp) for ROI injection')
    self.parser.add_argument('--cyc_nonroi_noise_alpha', type=float, default=0.0,
                             help='CycleGAN-only: scale of injected real high-pass noise added to non-ROI when ROI noise injection is enabled; 0 preserves G output')
    self.parser.add_argument('--cyc_nonroi_noise_kernel', type=int, default=33,
                             help='Odd kernel used to split low/high-pass components for non-ROI noise injection')
    self.parser.add_argument('--cyc_nonroi_baseline_anchor', action='store_true',
                             help='P3: anchor non-ROI on the winning per-sample real-baseline paste '
                                  'sim + (b_i - mean(sim)) and let the generator add a learned residual '
                                  'on top. Meant with --cyc_residual_sim_to_exp (zero-init) so it starts '
                                  'at the paste (0.14293 floor). Requires --cyc_roi_noise_inject.')
    self.parser.add_argument('--cyc_sim_prebaseline_npy', type=str, default='',
                             help='Phase-2 test: path to a fixed (2,L) template added to sim (domain A) '
                                  'after loading, before G. Pre-adds the learned non-ROI baseline so G only '
                                  'has to learn the sample-dependent residual. Must be paired with the same '
                                  '--sim_prebaseline_npy at export time.')
    self.parser.add_argument('--cyc_residual_delta_scale', type=float, default=0.25,
                             help='Scale for residual_sim_to_exp delta before adding it to the simulation input')
    self.parser.add_argument('--cyc_lambda_keep', type=float, default=0.0,
                             help='CycleGAN-only keep loss weight for fake_exp versus real_sim')
    self.parser.add_argument('--cyc_lambda_keep_roi', type=float, default=0.0,
                             help='CycleGAN-only ROI keep loss weight for fake_exp versus real_sim')
    self.parser.add_argument('--cyc_keep_roi_ppm_low', type=float, default=-3.2,
                             help='Lower ppm bound for CycleGAN ROI keep loss')
    self.parser.add_argument('--cyc_keep_roi_ppm_high', type=float, default=-2.8,
                             help='Upper ppm bound for CycleGAN ROI keep loss')
    self.parser.add_argument('--cyc_keep_roi_ppm_ranges', type=str, default='',
                             help='Comma-separated CycleGAN ROI keep windows, e.g. "3.9:3.65,3.35:2.85,2.55:2.15,2.12:1.85" or negative ppm with --arg=...; overrides low/high when set')
    self.parser.add_argument('--cyc_keep_roi_auto', action='store_true',
                             help='Auto-derive cyc_keep_roi_ppm_ranges from the metabolite basis '
                                  '(parameter-free peak+/-k*FWHM footprint rule via '
                                  'models/cyclegan/GAN_check/analysis/build_auto_roi.derive_roi_ranges); overrides any manual '
                                  '--cyc_keep_roi_ppm_ranges. Basis params + metabolites are parsed '
                                  'from --sim_path.')
    self.parser.add_argument('--cyc_keep_roi_auto_k', type=float, default=1.0,
                             help='k for the auto-ROI peak+/-k*FWHM rule (1.0 = 1xFWHM half-max '
                                  'footprint = the value that reproduces the manual windows and lands '
                                  'the Cr CH2 top edge in the jitter-safe zone).')
    self.parser.add_argument('--cyc_lambda_delta_smooth', type=float, default=0.0,
                             help='CycleGAN-only smoothness penalty on delta = fake_exp - real_sim')
    self.parser.add_argument('--cyc_lambda_delta_mag', type=float, default=0.0,
                             help='CycleGAN-only magnitude penalty on delta = fake_exp - real_sim')
    self.parser.add_argument('--cyc_lambda_highpass_keep', type=float, default=0.0,
                             help='CycleGAN-only high-pass keep loss weight for fake_exp versus real_sim')
    self.parser.add_argument('--cyc_highpass_keep_smooth_kernel', type=int, default=33,
                             help='Odd smoothing kernel used to define the CycleGAN high-pass keep residual')
    self.parser.add_argument('--cyc_g_steps', type=int, default=1,
                             help='CycleGAN-only number of generator updates per discriminator update')
    self.parser.add_argument('--cyc_lambda_cycle_exp', type=float, default=-1.0,
                             help='CycleGAN-only cycle_exp loss weight; <0 uses --lambda_cycle (symmetric); 0 disables cycle_exp entirely')
    self.parser.add_argument('--cyc_detach_cycle_exp', action='store_true',
                             help='CycleGAN-only: stop G_exp_to_sim gradient through cycle_exp (only updates G_sim_to_exp)')
    self.parser.add_argument('--cyc_lambda_peak_integral', type=float, default=0.0,
                             help='CycleGAN-only per-ROI integral preservation (concentration proxy); allows linewidth changes')
    self.parser.add_argument('--cyc_lambda_peak_position', type=float, default=0.0,
                             help='CycleGAN-only soft-argmax peak position lock per ROI; penalizes peak ppm shift')
    self.parser.add_argument('--cyc_peak_position_softmax_tau', type=float, default=0.1,
                             help='Temperature for soft-argmax in peak position loss; lower = sharper')
    self.parser.add_argument('--cyc_lambda_lowpass_keep_roi', type=float, default=0.0,
                             help='CycleGAN-only low-pass keep loss in ROI: locks smoothed envelope (concentration) while allowing high-freq noise to be added')
    self.parser.add_argument('--cyc_lowpass_keep_smooth_kernel', type=int, default=33,
                             help='Odd kernel size for the low-pass filter in lowpass_keep_roi; should match exp_disc_smooth_kernel for clean frequency split')
    self.parser.add_argument('--cyc_lambda_adv', type=float, default=1.0,
                             help='Weight on the sim->exp adversarial (GAN) term in the G loss; 1.0 = standard CycleGAN, 0.0 = forward adversarial off. Also the default for the reverse term unless --cyc_lambda_adv_exp_to_sim overrides it')
    self.parser.add_argument('--cyc_lambda_adv_exp_to_sim', type=float, default=-1.0,
                             help='Weight on the reverse exp->sim adversarial term; <0 inherits --cyc_lambda_adv. Set independently to isolate forward vs reverse adversarial (e.g. --cyc_lambda_adv 0 --cyc_lambda_adv_exp_to_sim 1 = forward-only OFF)')
    self.parser.add_argument('--cyc_lambda_noise_adv', type=float, default=0.0,
                             help='CycleGAN-only adversarial weight for D_noise on non-ROI high-pass fake_exp versus real_exp; 0 disables it')
    self.parser.add_argument('--cyc_noise_disc_kernel', type=int, default=33,
                             help='Odd smoothing kernel used to extract high-pass input for D_noise')
    self.parser.add_argument('--cyc_noise_disc_patch_len', type=int, default=0,
                             help='If >0, D_noise sees a random contiguous non-ROI high-pass patch of this length instead of the full non-ROI spectrum')
    self.parser.add_argument('--cyc_noise_disc_patches', type=int, default=1,
                             help='Number of random non-ROI high-pass patches sampled per spectrum for D_noise when --cyc_noise_disc_patch_len > 0')
    self.parser.add_argument('--cyc_noise_disc_patch_normalize', action='store_true',
                             help='Per-sample, per-channel z-score normalize the D_noise input patch/view before discrimination')
    self.parser.add_argument('--cyc_noise_disc_patch_fixed_seed', type=int, default=-1,
                             help='Optional fixed patch RNG seed for D_noise; <0 samples random patches during training')
    self.parser.add_argument('--cyc_lambda_baseline_smooth', type=float, default=0.0,
                             help='CycleGAN-only baseline RMS upper bound in metabolite-free ppm regions (suppresses ringing)')
    self.parser.add_argument('--cyc_baseline_ppm_ranges', type=str, default='',
                             help='Comma-separated CycleGAN baseline ppm windows, e.g. "1.5:1.0,4.5:4.2"; empty disables baseline_smooth loss')
    self.parser.add_argument('--cyc_baseline_target_rms', type=float, default=0.02,
                             help='Target RMS in baseline regions; loss kicks in above target * factor')
    self.parser.add_argument('--cyc_baseline_rms_factor', type=float, default=1.5,
                             help='Multiplier on target RMS that defines the soft upper bound')
    self.parser.add_argument('--cyc_best_min_d_exp', type=float, default=0.0,
                             help='CycleGAN best-checkpoint gate: minimum validation D_exp loss')
    self.parser.add_argument('--cyc_best_min_d_sim', type=float, default=0.10,
                             help='CycleGAN best-checkpoint gate: minimum validation D_sim loss')
    self.parser.add_argument('--cyc_best_max_d_exp', type=float, default=1.0,
                             help='CycleGAN best-checkpoint gate: maximum validation D_exp loss')
    self.parser.add_argument('--cyc_best_max_d_sim', type=float, default=1.0,
                             help='CycleGAN best-checkpoint gate: maximum validation D_sim loss')
    self.parser.add_argument('--reg_weak_discriminator', action='store_true',
                             help='REG-only preset: if key adversarial settings are left at defaults, lower lambda_adv, shrink D width, lower D LR, and enable a fake history pool')
    self.parser.add_argument('--reg_exp_discriminator_view', type=str, default='full',
                             choices=['full', 'highpass', 'highpass_edges', 'residual'],
                             help='REG-only experiment discriminator view: full spectrum, high-pass residual, high-pass residual restricted to spectrum edges, or residual relative to the physics reference')
    self.parser.add_argument('--reg_exp_disc_smooth_kernel', type=int, default=33,
                             help='Odd smoothing kernel used when --reg_exp_discriminator_view=highpass')
    self.parser.add_argument('--reg_exp_disc_edge_ratio', type=float, default=0.25,
                             help='Fraction of each spectrum edge kept when --reg_exp_discriminator_view=highpass_edges')
    self.parser.add_argument('--reg_style_source', type=str, default='ideal_pred',
                             choices=['ideal_pred', 'ideal_real', 'exp_latent'],
                             help='REG style source: encode style from ideal_pred, ideal_real, or real experiment spectra')
    self.parser.add_argument('--reg_style_base', type=int, default=32,
                             help='Base channel width for the REG style encoder')
    self.parser.add_argument('--reg_style_dim', type=int, default=8,
                             help='Latent style dimension for the REG style encoder/generator')
    self.parser.add_argument('--reg_style_ema_decay', type=float, default=0.99,
                             help='EMA decay used to maintain the fallback style_mean for REG exp-latent inference')
    self.parser.add_argument('--reg_generator_mode', type=str, default='residual', choices=['direct', 'residual'],
                             help='Generator output mode for REG training')
    self.parser.add_argument('--residual_scale', type=float, default=0.25,
                             help='Scale factor for residual generator updates in REG training')
    self.parser.add_argument('--gan_mode', type=str, default='lsgan', choices=['lsgan', 'vanilla'],
                             help='GAN loss type')
    self.parser.add_argument('--lambda_cycle', type=float, default=10.0,
                             help='Cycle consistency loss weight')
    self.parser.add_argument('--lambda_identity', type=float, default=0.5,
                             help='Identity loss weight')
    self.parser.add_argument('--lambda_adv', type=float, default=1.0,
                             help='Adversarial loss weight for REG training')
    self.parser.add_argument('--lambda_conc_sup', type=float, default=10.0,
                             help='Supervised concentration loss weight for REG training')
    self.parser.add_argument('--lambda_conc_cycle', type=float, default=10.0,
                             help='Concentration cycle loss weight for REG training')
    self.parser.add_argument('--lambda_physics', type=float, default=5.0,
                             help='Physics consistency loss weight for REG training')
    self.parser.add_argument('--lambda_keep', type=float, default=5.0,
                             help='Keep fake spectra close to ideal spectra during REG training')
    self.parser.add_argument('--lambda_keep_roi', type=float, default=0.0,
                             help='Additional keep loss weight restricted to a selected ppm ROI during REG training')
    self.parser.add_argument('--reg_keep_roi_ppm_low', type=float, default=-3.2,
                             help='Lower ppm bound for the REG ROI keep loss')
    self.parser.add_argument('--reg_keep_roi_ppm_high', type=float, default=-2.8,
                             help='Upper ppm bound for the REG ROI keep loss')
    self.parser.add_argument('--lambda_delta_smooth', type=float, default=0.0,
                             help='Smoothness penalty on delta = fake - ideal during REG training')
    self.parser.add_argument('--physics_ridge', type=float, default=1e-4,
                             help='Ridge regularisation strength when fitting the linear physics basis')
    self.parser.add_argument('--reg_disable_physics_output_normalization', action='store_true',
                             help='Disable per-sample max normalization inside the REG linear physics model')
    self.parser.add_argument('--reg_metabolite_loss_profile', type=str, default='none',
                             choices=['none', 'gaba_glx', 'primary5'],
                             help='Optional weighting preset for REG concentration losses')
    self.parser.add_argument('--reg_metabolite_loss_boost', type=float, default=2.0,
                             help='Boost factor applied to emphasized metabolites in the selected REG concentration-loss profile')
    self.parser.add_argument('--reg_background_loss_weight', type=float, default=0.05,
                             help='Relative loss weight for non-primary metabolites when --reg_metabolite_loss_profile=primary5')
    self.parser.add_argument('--reg_quantifier_input', type=str, default='default',
                             choices=['default', 'off_diff'],
                             help='Quantifier input view for REG: default uses the lane spectrum only; off_diff concatenates OFF plus difference as quantifier input in OFF mode')
    self.parser.add_argument('--reg_paired_joint_q', action='store_true',
                             help='REG-only: add a paired-aware joint quantifier head that reads (paired_sim_on, fake_off) as an independent second quantifier; OFF lane only, generator stays single-lane')
    self.parser.add_argument('--reg_q_ensemble', action='store_true',
                             help='REG-only: enable Q-ensemble consistency loss between netQ and the paired joint quantifier head (requires --reg_paired_joint_q)')
    self.parser.add_argument('--lambda_q_ensemble', type=float, default=0.0,
                             help='Weight for the Q-ensemble consistency loss between netQ(fake_off) and netQ_paired(sim_on, fake_off)')
    self.parser.add_argument('--lambda_q_paired_sup', type=float, default=10.0,
                             help='Supervised concentration loss weight applied to the paired joint quantifier head; defaults match --lambda_conc_sup')
    self.parser.add_argument('--lambda_q_paired_cycle', type=float, default=10.0,
                             help='Concentration cycle loss weight applied to the paired joint quantifier head when reading fake_off')

    # Optimizer
    self.parser.add_argument('--lr', type=float, default=2e-4,
                             help='Shared fallback learning rate for Adam optimizers')
    self.parser.add_argument('--lr_G', type=float, default=None,
                             help='Generator learning rate; defaults to --lr')
    self.parser.add_argument('--lr_D_exp', type=float, default=None,
                             help='Experiment-discriminator learning rate; defaults to --lr')
    self.parser.add_argument('--lr_D_sim', type=float, default=None,
                             help='Simulation-discriminator learning rate; defaults to --lr')
    self.parser.add_argument('--beta1', type=float, default=0.5,
                             help='Adam beta1')
    self.parser.add_argument('--beta2', type=float, default=0.999,
                             help='Adam beta2')
    self.parser.add_argument('--pool_size', type=int, default=0,
                             help='History buffer size for discriminator fake samples (0 disables it)')
    self.parser.add_argument('--lr_policy', type=str, default='warmup_cosine',
                             choices=['none', 'warmup_cosine', 'linear', 'step', 'cosine', 'plateau'],
                             help='Learning-rate schedule for GAN optimizers')
    self.parser.add_argument('--lr_warmup_epochs', type=int, default=2,
                             help='Warmup epochs before steady/decay phase')
    self.parser.add_argument('--lr_decay_start_epoch', type=int, default=-1,
                             help='Epoch to start decay; -1 means auto at about 40%% of training')
    self.parser.add_argument('--min_lr_scale', type=float, default=0.1,
                             help='Lowest learning rate as a fraction of the base LR')
    self.parser.add_argument('--lr_step_size', type=int, default=10,
                             help='Step size for step/plateau schedulers')
    self.parser.add_argument('--lr_step_gamma', type=float, default=0.5,
                             help='Gamma/factor for step or plateau LR schedulers')

    # Device / IO
    self.parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'],
                             help='Compute device selection')
    self.parser.add_argument('--train_result', type=str, default='',
                             help='Root directory for training results; if set, ON/OFF results go under this path')

    # Testing / export convenience
    self.parser.add_argument('--ckpt_dir', type=str, default='',
                             help='Checkpoint directory for testing/inference')
    self.parser.add_argument('--num', type=int, default=10,
                             help='Limit number of samples during test (0=all)')
    self.parser.add_argument('--indices', type=str, default='',
                             help='Explicit sample indices for test export, e.g. 0,3,10-12 or all; overrides --idx/--num')
    self.parser.add_argument('--template_joblib', type=str, default='',
                             help='Template joblib file to inject generated spectra')
    self.parser.add_argument('--test_result', type=str, default='',
                             help='Output directory for GAN test/check artifacts (e.g., generated spectra)')
    self.parser.add_argument('--save_npy', action='store_true',
                             help='If set, save generated spectra as .npy under test_result/ckpt_dir')
    self.parser.add_argument('--compute_domain_gap_metrics', action='store_true',
                             help='If set for test_reg, load benchmark/BigGABA targets and compute domain-gap metrics')

    # Plot options (for clean_fft_plot.plot_fft)
    self.parser.add_argument('--plot_files', nargs='*', default=[], help='Files to plot (CSV)')
    self.parser.add_argument('--plot_folders', nargs='*', default=[], help='Folders to scan recursively for CSV')
    self.parser.add_argument('--plot_mode', choices=['magnitude', 'real', 'imaginary', 'phase'], default='real', help='Plot mode')
    self.parser.add_argument('--plot_save', type=str, default='', help='If set, save figure to this path')
    self.parser.add_argument('--plot_save_dir', type=str, default='',
                             help='If set with --plot_individual, save one figure per CSV into this directory')
    self.parser.add_argument('--plot_individual', action='store_true',
                             help='Plot each CSV separately instead of overlaying all curves into one figure')
    self.parser.add_argument('--plot_title', type=str, default='', help='Plot title')
    self.parser.add_argument('--plot_normalize', action='store_true', help='Per-sample max normalization before plotting')
    self.parser.add_argument('--history_files', nargs='*', default=[], help='History JSON files to plot')
    self.parser.add_argument('--history_folders', nargs='*', default=[], help='Folders to scan recursively for *_history.json')
    self.parser.add_argument('--history_save_dir', type=str, default='',
                             help='If set, save history plots into this directory')
    self.parser.add_argument('--history_title', type=str, default='', help='History plot title override')
    # Plot uses BigGABA suppression flags and target_spec_len for resampling

    self.parser.set_defaults(plot_history_after_train=True)
    self.initialized = True

  def parse(self, args=None):
    if not self.initialized:
      self.initialize()
    return self.parser.parse_args(args=args)


__all__ = ['GANOptions']
