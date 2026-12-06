#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
gan_main.py — Single CLI entrypoint

Parses options via GAN_options and dispatches to the CycleGAN route:
  - train: cyclegan_train_torch.train_with_args
  - test:  models.cyclegan.GAN_check.test_cyclegan.run_test
  - plot:  plot_gan_history.plot_history / clean_fft_plot.plot_fft
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib  # repo-root on path (file moved to models/cyclegan/)
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
from GAN_options import GANOptions


def main():
  opt = GANOptions().parse()
  if opt.entry == 'train':
    from cyclegan_train_torch import train_with_args
    train_with_args(opt)
  elif opt.entry == 'test':
    from models.cyclegan.GAN_check.test_cyclegan import run_test
    run_test(opt)
  elif opt.entry == 'plot':
    if opt.plot_target == 'history':
      from mrsnet.gan_torch.plot_gan_history import plot_history
      plot_history(
          files=list(opt.history_files or []),
          folders=list(opt.history_folders or []),
          save_dir=(opt.history_save_dir if opt.history_save_dir else None),
          title=(opt.history_title if opt.history_title else None),
      )
    else:
      from clean_fft_plot import plot_fft
      plot_fft(
          files=list(opt.plot_files or []),
          folders=list(opt.plot_folders or []),
          mode=opt.plot_mode,
          resample_len=opt.target_spec_len,
          save=(opt.plot_save if opt.plot_save else None),
          save_dir=(opt.plot_save_dir if opt.plot_save_dir else None),
          individual=opt.plot_individual,
          title=(opt.plot_title if opt.plot_title else None),
          normalize=opt.plot_normalize,
          remove_water_peak=opt.biggaba_remove_water_peak,
          water_ppm=opt.biggaba_water_ppm,
          window_ppm=opt.biggaba_water_window_ppm,
      )
  else:
    raise RuntimeError(f"Unknown entry: {opt.entry}")


if __name__ == '__main__':
  main()
