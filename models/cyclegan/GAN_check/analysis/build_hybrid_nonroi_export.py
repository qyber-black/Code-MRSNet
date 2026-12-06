#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""[Method ② causal nail] Region-swap hybrid non-ROI exports to test whether the LEARNED
non-ROI structure AT THE Cr-salient region (~2.6 ppm) is what protects Cr.

Construction (energy-conserving region replacement; ROI left bit-identical to ep050):
  base   = ep050 learned non-ROI template m (per channel, real+imag).
  region R = Cr-salient non-ROI bins (from models/cyclegan/GAN_check/cr_saliency_dump.npz, off real+imag saliency).
  scrambled = phase_scramble(m) (same power spectrum, randomized phase), rescaled PER REGION
              so a region's scrambled fill carries exactly the learned energy it replaces.
  H_PLUS  : learned m on R, scrambled on (nonROI \ R)   -> tests SUFFICIENCY of R
  H_MINUS : scrambled on R, learned m on (nonROI \ R)   -> tests NECESSITY  of R
Both hybrids have total non-ROI energy == ep050's (augmentation magnitude held fixed); the ONLY
difference is whether the real learned curve sits at the Cr-salient region.

Endpoints already measured: full-learned ep050 Cr=0.098 (KFold_5-70); full-scrambled Cr=0.177 (KFold_5-81).
Prediction: H_PLUS Cr ~0.098 (rescued), H_MINUS Cr ~0.177 (poisoned); GABA/Glu ~unchanged (augmentation).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import joblib, numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mrsnet import dataset  # noqa: E402

SEED = 12345
EP = "ep050"
SRC = f"cycle_gan_run/probe_t_{EP}/probe_t_{EP}_off"
SAL_DUMP = "models/cyclegan/GAN_check/cr_saliency_dump.npz"
# Cr-salient region R = the contiguous non-ROI gap just below the Cr 3.03 peak (saliency peak + PC1 location).
SALIENT_PPM_LO, SALIENT_PPM_HI = 2.55, 2.85


def _roi_mask(L, ranges_str):
  ppm = np.linspace(-4.5, -1.0, L); mask = np.zeros(L, bool)
  for part in (ranges_str or "").split(","):
    if ":" not in part: continue
    lo, hi = (float(x) for x in part.split(":", 1))
    if lo > 0 and hi > 0: lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


def phase_scramble(vec, rng):
  F = np.fft.rfft(vec); mag = np.abs(F)
  ph = rng.uniform(0, 2 * np.pi, size=mag.shape); ph[0] = 0.0
  return np.fft.irfft(mag * np.exp(1j * ph), n=len(vec))


def _scaled_scramble_on(region, m, rng):
  """phase-scrambled copy of full m, restricted to `region`, rescaled to carry the SAME
  energy that learned m carries on `region`. Returns a full-length vec (zeros off region)."""
  s = phase_scramble(m, rng)
  e_learned = float(np.sum(m[region] ** 2))
  e_scr = float(np.sum(s[region] ** 2))
  s = s * np.sqrt(e_learned / (e_scr + 1e-30))
  out = np.zeros_like(m); out[region] = s[region]
  return out


cfg = json.loads(Path(f"{SRC}.summary.json").read_text())
L = int(cfg["target_spec_len"]); n = int(cfg["n_samples"])
roi = _roi_mask(L, str(cfg["keep_roi_ppm_ranges"])); nonroi = ~roi
ppm = np.linspace(4.5, 1.0, L)

# ---- Cr-salient non-ROI region R from saliency dump (combine the two off channels we control) ----
dump = np.load(SAL_DUMP, allow_pickle=True)
sal = dump["sal"]; chan_names = [str(x) for x in dump["chan_names"]]
assert int(dump["fft_samples"]) == L
off_idx = [i for i, nm in enumerate(chan_names) if nm.startswith("edit_off-")]
sal_off = sal[off_idx].sum(0)                       # combined off-channel Cr saliency (L,)
R = nonroi & (ppm >= SALIENT_PPM_LO) & (ppm <= SALIENT_PPM_HI)   # contiguous Cr-salient region
Rc = nonroi & ~R                                    # complement within non-ROI
rp = ppm[R]
sal_mass_R = sal_off[R].sum() / (sal_off[nonroi].sum() + 1e-30)
print(f"[region] Cr-salient R = {R.sum()} bins ({R.sum()/nonroi.sum()*100:.0f}% of non-ROI), "
      f"ppm {rp.max():.2f}..{rp.min():.2f}; captures {sal_mass_R*100:.0f}% of non-ROI Cr-saliency mass "
      f"(uniform would give {R.sum()/nonroi.sum()*100:.0f}%)")

# ---- load ep050 fake + sim ----
fake_raw = joblib.load(f"{SRC}.joblib")["edit_off"]
fake = np.asarray(fake_raw, np.float64); shape_out = fake.shape
while fake.ndim > 3: fake = fake[:, 0]
fake = fake[:n]; C = fake.shape[1]
ds = dataset.Dataset.load(cfg["sim_path"], force_clean=True)
sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                datatype=["real", "imaginary"], normalise=True, export_concentrations=False,
                verbose=0)[0][:, 0].astype(np.float64)[:n]


def build(variant):
  rng = np.random.default_rng(SEED + (0 if variant == "hplus" else 7))
  out = fake.copy()
  rep = {}
  for c in range(C):
    d_nr = (fake[:, c] - sim[:, c])                      # (N, L); non-ROI is deterministic == template m
    m = d_nr.mean(0)                                     # learned template (L,)
    target_E = float(np.sum((d_nr ** 2)[:, nonroi]))     # ep50 total non-ROI energy this channel
    new = np.zeros(L)
    if variant == "hplus":      # learned on R, scrambled on Rc
      new[R] = m[R]
      new += _scaled_scramble_on(Rc, m, rng)
    else:                        # hminus: scrambled on R, learned on Rc
      new += _scaled_scramble_on(R, m, rng)
      new[Rc] = m[Rc]
    out[:, c, nonroi] = sim[:, c][:, nonroi] + new[None, nonroi]
    got_E = float(np.sum(((out[:, c] - sim[:, c]) ** 2)[:, nonroi]))
    learned_at_R_cos = float(new[R] @ m[R] / (np.linalg.norm(new[R]) * np.linalg.norm(m[R]) + 1e-30))
    rep[f"ch{c}"] = {"ep50_E": target_E, "hybrid_E": got_E, "cos_at_R_with_learned": learned_at_R_cos}
  return out, rep


for variant, tag in [("hplus", "hyb_plus"), ("hminus", "hyb_minus")]:
  out, rep = build(variant)
  roi_diff = float(np.abs(out[:, :, roi] - fake[:, :, roi]).max())
  out_dir = Path(f"cycle_gan_run/probe_t_ep050_{tag}"); out_dir.mkdir(exist_ok=True)
  oj = out_dir / f"probe_t_ep050_{tag}_off.joblib"
  arr = out.reshape(shape_out).astype(np.float32)
  joblib.dump({"edit_off": arr}, oj)
  summ = dict(cfg); summ.update({
      "output_joblib": str(oj), "joblib_shape": list(arr.shape),
      "hybrid_variant": variant,
      "hybrid_desc": ("learned non-ROI at Cr-salient R, scrambled elsewhere" if variant == "hplus"
                      else "scrambled non-ROI at Cr-salient R, learned elsewhere"),
      "salient_region_bins": int(R.sum()), "salient_ppm_window": [SALIENT_PPM_LO, SALIENT_PPM_HI],
      "salient_saliency_mass_captured": float(sal_mass_R),
      "salient_ppm_max": float(rp.max()), "salient_ppm_min": float(rp.min()),
      "seed": SEED, "source": f"{SRC}.joblib", "energy_report": rep,
  })
  Path(str(oj).replace(".joblib", ".summary.json")).write_text(json.dumps(summ, indent=2))
  print(f"[{tag}] ROI diff vs ep50 = {roi_diff:.2e} (must be ~0); "
        + "; ".join(f"ch{c} E ep50={rep[f'ch{c}']['ep50_E']:.4f}/hyb={rep[f'ch{c}']['hybrid_E']:.4f} "
                    f"cos@R={rep[f'ch{c}']['cos_at_R_with_learned']:+.2f}" for c in range(C)))
  print(f"[{tag}] wrote {oj} shape={arr.shape}")
