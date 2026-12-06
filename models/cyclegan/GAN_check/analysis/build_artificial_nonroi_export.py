#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Causal test of augmentation-vs-domain-match: build an artificial fake_off export where
the non-ROI perturbation has the SAME magnitude & spectral colour as ep050's, but its PHASE
is scrambled so it points in a non-real direction (a different curve from the same family).
ROI is left bit-identical to ep050 (injected real texture preserved) so the Cr/ROI contribution
is held fixed. If downstream 5-fold reproduces ep050's 0.133, the real-direction is irrelevant
=> non-ROI helps as baseline AUGMENTATION, not domain matching.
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
OUT_DIR = Path("cycle_gan_run/probe_t_ep050_artif")
OUT_DIR.mkdir(exist_ok=True)
OUT_JOBLIB = OUT_DIR / "probe_t_ep050_artif_off.joblib"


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
  """Return a real signal with the SAME power spectrum as vec but randomized phase."""
  F = np.fft.rfft(vec)
  mag = np.abs(F)
  ph = rng.uniform(0, 2 * np.pi, size=mag.shape)
  ph[0] = 0.0                         # keep DC real
  Fnew = mag * np.exp(1j * ph)
  out = np.fft.irfft(Fnew, n=len(vec))
  return out


cfg = json.loads(Path(f"{SRC}.summary.json").read_text())
L = int(cfg["target_spec_len"]); n = int(cfg["n_samples"])
roi = _roi_mask(L, str(cfg["keep_roi_ppm_ranges"])); nonroi = ~roi

fake_raw = joblib.load(f"{SRC}.joblib")["edit_off"]
fake = np.asarray(fake_raw, np.float64)
shape_out = fake.shape                 # (N,1,2,2048) preserve
while fake.ndim > 3: fake = fake[:, 0]
fake = fake[:n]                        # (N,2,L)
C = fake.shape[1]

ds = dataset.Dataset.load(cfg["sim_path"], force_clean=True)
sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                datatype=["real", "imaginary"], normalise=True, export_concentrations=False,
                verbose=0)[0][:, 0].astype(np.float64)[:n]

rng = np.random.default_rng(SEED)
fake_art = fake.copy()
report = {}
for c in range(C):
  d_nr = (fake[:, c] - sim[:, c])[:, nonroi]      # (N, Lnr) ep50 non-ROI perturbation
  m = d_nr.mean(0)                                  # template (Lnr,)
  m_scr = phase_scramble(m, rng)                    # same power spectrum, scrambled phase
  # rescale scrambled FIXED template so N copies match ep50's TOTAL non-ROI energy
  target_E = float(np.sum(d_nr ** 2))
  cur_E = float(n * np.sum(m_scr ** 2))
  m_scr *= np.sqrt(target_E / (cur_E + 1e-30))
  fake_art[:, c, nonroi] = sim[:, c][:, nonroi] + m_scr[None, :]
  report[f"ch{c}"] = {
      "ep50_nonroi_energy": target_E,
      "artif_nonroi_energy": float(np.sum((fake_art[:, c, nonroi] - sim[:, c][:, nonroi]) ** 2)),
      "template_real_cos_with_scrambled": float(m @ m_scr / (np.linalg.norm(m) * np.linalg.norm(m_scr) + 1e-30)),
  }

# checks: ROI must be bit-identical to ep50 fake; non-ROI energy matched
roi_diff = float(np.abs(fake_art[:, :, roi] - fake[:, :, roi]).max())
print(f"[check] max |ROI diff vs ep50| = {roi_diff:.2e}  (must be ~0)")
for c in range(C):
  r = report[f"ch{c}"]
  print(f"[check] ch{c}: nonROI energy ep50={r['ep50_nonroi_energy']:.4f} "
        f"artif={r['artif_nonroi_energy']:.4f}  cos(real template, scrambled)={r['template_real_cos_with_scrambled']:.3f}")

out = fake_art.reshape(shape_out).astype(np.float32)
joblib.dump({"edit_off": out}, OUT_JOBLIB)
summ = dict(cfg)
summ.update({"output_joblib": str(OUT_JOBLIB), "joblib_shape": list(out.shape),
            "artificial_nonroi": "phase-scrambled ep050 template, energy-matched, ROI identical",
            "scramble_seed": SEED, "source": f"{SRC}.joblib"})
Path(str(OUT_JOBLIB).replace(".joblib", ".summary.json")).write_text(json.dumps(summ, indent=2))
print(f"[done] wrote {OUT_JOBLIB}  shape={out.shape}")
