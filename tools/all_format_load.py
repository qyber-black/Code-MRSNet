# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import joblib
import numpy as np
import os
import sys

GAN_path = sys.argv[1]  # joblib file to inspect
GAN = joblib.load(GAN_path)
print(type(GAN))
print("TYPE:", type(GAN))
print("TOP KEYS:", GAN.keys())
print(GAN.keys())
print(GAN)

# def convert_saved_joblib(spectra_tmp):
#     spectra = joblib.load("data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/random/1.0-adc_normal-0.0-0.1/2000-1/spectra_clean.joblib")
#  # to load a joblib file with correct data format to replace fft values
#     for key, value in spectra_tmp.items():
#         for k in range(len(value)):
#             value[k] = value[k][..., 0, :] + 1j * value[k][..., 1, :]  # combine real and imaginary numbers together back to complex numbers for fft
#         for j in range(len(value)):
#             spectra[j][key].fft = np.squeeze(value[j])
#     return spectra
#
# GAN = convert_saved_joblib(GAN)
# print(GAN)
# # parse the path
# dirpath = os.path.dirname(GAN_path)
# basename = os.path.basename(GAN_path)          # fakeA.joblib
# outname = f"GAN_{basename}"                # GAN_fakeA.joblib
# outpath = os.path.join(dirpath, outname)
#
# joblib.dump(GAN, outpath, compress=3)
#
# print("Saved GAN joblib to:", outpath)
