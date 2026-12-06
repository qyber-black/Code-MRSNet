#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""[Method ①] Where does MRSNet's Cr reading depend on the baseline, and do the learned vs
phase-scrambled non-ROI templates differ exactly there?

Loads the ep050 model, computes mean |d(Cr)/d(input)| over the phantom eval set (saliency),
maps to ppm per channel, then overlays the ep050-learned non-ROI template and the scrambled
template to see whether the scramble injects perturbation at Cr's high-saliency non-ROI bins.
"""
import os, sys, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, ".")
import tensorflow as tf
from mrsnet.cfg import Cfg
from mrsnet.ae_quantifier import AutoencoderQuantifier
import mrsnet.dataset as dataset

EP50_FOLD = ("data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/"
             "Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/"
             "fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_sobol_"
             "1.0-adc_normal-0.0-0.03_10000-1/KFold_5-70/fold-0")

q = AutoencoderQuantifier.load(EP50_FOLD)
print("acq", q.acquisitions, "datatype", q.datatype, "mets", q.metabolites, "L", q.fft_samples)
CR = q.metabolites.index("Cr")

# --- load phantom eval input exactly as benchmark() does ---
with open(os.path.join("data/benchmark", "benchmark_sequences.json")) as f:
  seqs = json.load(f)
inps = []
for b_id, variants in seqs.items():
  for variant in variants:
    bm = dataset.Dataset(b_id).load_dicoms(
        os.path.join("data/benchmark", b_id, variant),
        concentrations=os.path.join("data/benchmark", b_id, "concentrations.json"),
        metabolites=q.metabolites, verbose=0)
    d_inp, _ = bm.export(metabolites=q.metabolites, n_fft_pts=q.fft_samples,
                         high_ppm=q.high_ppm, low_ppm=q.low_ppm, norm=q.norm,
                         acquisitions=q.acquisitions, datatype=q.datatype, verbose=0)
    inps.append(d_inp)
d_inp = np.concatenate(inps, axis=0)                       # (N, n_acq, n_dt, L)
N = d_inp.shape[0]
x = tf.convert_to_tensor(d_inp.reshape(N, -1, d_inp.shape[-1]), dtype=tf.float32)  # (N, 4, L)
nch = x.shape[1]
chan_names = [f"{a}-{dt}" for a in q.acquisitions for dt in q.datatype]            # order matches reshape
print("input", x.shape, "channels", chan_names)

# --- mean |gradient| of Cr w.r.t. input over all phantoms ---
sal = np.zeros((nch, q.fft_samples))
bs = 16
for i in range(0, N, bs):
  xb = tf.identity(x[i:i+bs])
  with tf.GradientTape() as tape:
    tape.watch(xb)
    cr = q.caeq(xb)[1][:, CR]
  g = tape.gradient(cr, xb).numpy()                      # (b, 4, L)
  sal += np.abs(g).sum(0)
sal /= N                                                   # (4, L) mean |grad|

# --- ROI mask + learned vs scrambled non-ROI templates ---
ppm = np.linspace(4.5, 1.0, q.fft_samples); ppm_int = np.linspace(-4.5, -1.0, q.fft_samples)
def roimask(s):
  m = np.zeros(q.fft_samples, bool)
  for p in s.split(","):
    lo, hi = [float(v) for v in p.split(":")]; lo, hi = -lo, -hi; lo, hi = min(lo, hi), max(lo, hi)
    m |= (ppm_int >= lo) & (ppm_int <= hi)
  return m
cfg = json.load(open("cycle_gan_run/probe_t_ep050/probe_t_ep050_off.summary.json"))
nonroi = ~roimask(cfg["keep_roi_ppm_ranges"])
ds = dataset.Dataset.load(cfg["sim_path"], force_clean=True)
sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=q.fft_samples, acquisitions=["edit_off"],
                datatype=["real", "imaginary"], normalise=True, export_concentrations=False, verbose=0)[0][:, 0][:10000]
def tmpl(path):
  f = np.asarray(joblib.load(path)["edit_off"], np.float32)
  while f.ndim > 3: f = f[:, 0]
  return (f[:10000].astype(float).mean(0) - sim.astype(float).mean(0))   # (2, L) [real, imag]
m_learn = tmpl("cycle_gan_run/probe_t_ep050/probe_t_ep050_off.joblib")
m_scr = tmpl("cycle_gan_run/probe_t_ep050_artif/probe_t_ep050_artif_off.joblib")

# Cr saliency per channel: which off/on real/imag bins matter for Cr
salc = {chan_names[c]: sal[c] for c in range(nch)}
# off-real saliency (most interpretable baseline channel) and its non-ROI peak regions
print("\nCr mean|grad| per channel (sum over bins):")
for c in range(nch):
  print(f"  {chan_names[c]:16s} total={sal[c].sum():.4e}  nonROI-frac={sal[c][nonroi].sum()/sal[c].sum():.2f}")

fig, ax = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
# pick the edit_off real and imag channels for plotting
for c, name in enumerate(chan_names):
  if not name.startswith("edit_off"): continue
  s = sal[c].copy()
  ax[0].plot(ppm, s, label=f"Cr saliency |grad| [{name}]")
ax[0].set_title("(top) MRSNet Cr-reading saliency over ppm (edit_off channels); shaded = ROI")
for lo, hi in [(3.95,3.65),(3.35,2.85),(2.55,1.80)]:
  ax[0].axvspan(lo, hi, color="0.85", zorder=0)
for cr_ppm in (3.93, 3.03):
  ax[0].axvline(cr_ppm, color="C3", ls=":", lw=1)
ax[0].legend(fontsize=8); ax[0].invert_xaxis(); ax[0].set_ylabel("mean |dCr/dx|")

# learned vs scrambled template (real ch) with saliency-weighted non-ROI
tl = m_learn[0].copy(); ts = m_scr[0].copy()
tl[~nonroi] = np.nan; ts[~nonroi] = np.nan
ax[1].plot(ppm, tl, color="C0", label="learned non-ROI template (real)")
ax[1].plot(ppm, ts, color="C1", label="scrambled non-ROI template (real)")
for lo, hi in [(3.95,3.65),(3.35,2.85),(2.55,1.80)]:
  ax[1].axvspan(lo, hi, color="0.85", zorder=0)
for cr_ppm in (3.93, 3.03):
  ax[1].axvline(cr_ppm, color="C3", ls=":", lw=1, label="Cr peak" if cr_ppm==3.93 else None)
ax[1].axhline(0, color="k", lw=0.4); ax[1].legend(fontsize=8); ax[1].invert_xaxis()
ax[1].set_xlabel("ppm"); ax[1].set_ylabel("template delta")
ax[1].set_title("(bottom) learned vs scrambled non-ROI template; do they differ at Cr's high-saliency bins?")
fig.tight_layout(); out = "models/cyclegan/GAN_check/cr_saliency_nonroi.png"; fig.savefig(out, dpi=130); print("\nwrote", out)

# quantitative: saliency-weighted |learned - scrambled| difference in non-ROI, off-real channel
offreal = [i for i,n in enumerate(chan_names) if n=="edit_off-real"]
if offreal:
  w = sal[offreal[0]].copy(); w[~nonroi] = 0; w = w / (w.sum()+1e-30)
  diff = np.abs(m_learn[0] - m_scr[0])
  print(f"saliency-weighted mean |learned-scrambled| (non-ROI, off-real) = {np.sum(w*diff):.4f}")
  print(f"unweighted mean |learned-scrambled| (non-ROI)               = {np.mean(np.abs(m_learn[0]-m_scr[0])[nonroi]):.4f}")
  # top-5 highest-Cr-saliency non-ROI ppm and template values there
  idx = np.argsort(np.where(nonroi, sal[offreal[0]], -1))[::-1][:8]
  print("top non-ROI bins by Cr saliency (off-real): ppm | saliency | learned | scrambled")
  for j in sorted(idx, key=lambda k:-sal[offreal[0]][k]):
    print(f"  {ppm[j]:.2f}  {sal[offreal[0]][j]:.3e}  {m_learn[0][j]:+.4f}  {m_scr[0][j]:+.4f}")

# dump saliency + masks for the hybrid causal-export builder (additive; does not change plots/prints)
np.savez("models/cyclegan/GAN_check/cr_saliency_dump.npz", sal=sal, nonroi=nonroi, ppm=ppm,
         chan_names=np.array(chan_names), fft_samples=q.fft_samples)
print("\nwrote models/cyclegan/GAN_check/cr_saliency_dump.npz  sal", sal.shape)
