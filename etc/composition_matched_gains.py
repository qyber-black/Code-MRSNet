#!/usr/bin/env python3
#
# composition_matched_gains.py - MRSNet - metabolite gains in the composition-matched simulations
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Add the fitted metabolite gains to the composition-matched simulations.

Extends the linewidth/noise decomposition (etc/composition_matched_decomposition.py)
by two variants, scored with the five frozen fixed-linewidth checkpoints
(inference only, the same ten noise seeds):

* E-gains: A-baseline (2 Hz basis, sigma U[0, 0.03] per mixture) with each
  composition's Cr, GABA and Glu multiplied by the OFF gains, relative to NAA,
  of the spectrum's own acquisition series (etc/metabolite_gain_fit.py; the
  metabolites its recovery check recovers). Gln and NAA keep gain one.
  Multiplying a concentration by g scales that metabolite's ON and OFF basis
  signals by g; the targets stay the preparation labels, so the variant
  measures how much of the phantom error the amplitude pattern reproduces.
  Editing-efficiency differences between ON and OFF are not modelled.
* F-linewidth-noise-gains: D-linewidth-noise (linewidth-matched basis and the
  released calibrated per-spectrum sigma with A's random stream) with the
  same scaled compositions. The sigmas are not recalibrated for the scaled
  compositions.

The gains are fitted on the evaluation spectra themselves, so, as for B-D, the
variants are descriptive, not a validation. Gate: A and D are rebuilt from the
released linewidth mapping and sigmas; every exported input must have the
released SHA-256 and every prediction must equal the released one within
TOLERANCE before E and F are scored. The fraction of the phantom gap
reproduced is (MAE_variant - MAE_A) / (MAE_phantom - MAE_A), with MAE_phantom
the CPU phantom MAE of the composition-matched control.
"""

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _load_decomposition():
  """Import etc/composition_matched_decomposition.py by path, so its functions are reused."""
  path = Path(__file__).resolve().with_name("composition_matched_decomposition.py")
  spec = importlib.util.spec_from_file_location("composition_matched_decomposition", path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


DM = _load_decomposition()
CM = DM.CM
GATED = ("A-baseline", "D-linewidth-noise")
VARIANTS = ("E-gains", "F-linewidth-noise-gains")
ADJUSTED = ("Cr", "GABA", "Glu")
GAINS_CSV = "data/sim2real/paper-sim2real/metabolite-gains/series_gains.csv"
MANIFEST = "data/sim2real/paper-sim2real/benchmark_manifest.json"
DEFAULT_OUT = "data/sim2real/paper-sim2real/composition-gains"
TOLERANCE = DM.TOLERANCE


def _spectrum_gains(code, ids, sources):
  """One gain vector (Cr, GABA, Gln, Glu, NAA) per spectrum from its series' OFF fit."""
  sources[GAINS_CSV] = CM._sha256(code / GAINS_CSV)
  sources[MANIFEST] = CM._sha256(code / MANIFEST)
  series = {r["spectrum_id"]: r["acquisition_series_id"] for r in json.loads((code / MANIFEST).read_text())["records"]}
  if set(series) != set(ids):
    raise ValueError("manifest identities differ from the control")
  gains = {}
  with (code / GAINS_CSV).open(newline="") as stream:
    for r in csv.DictReader(stream):
      if r["model"] != "OFF" or r["cohort"] != "all" or r["metabolite"] not in ADJUSTED or r["role"] == "absent":
        continue
      if r["role"] != "free" or not (
        r["optimiser_success"] == "True"
        and r["identifiable"] == "True"
        and r["gain_at_zero"] == "False"
        and r["jackknife_all_success"] == "True"
      ):
        raise ValueError("gain not from a clean fit: " + str(r))
      gains[r["series"], r["metabolite"]] = float(r["gain"])
  vectors = np.ones((len(ids), len(CM.METABOLITES)))
  for i, sid in enumerate(ids):
    for j, m in enumerate(CM.METABOLITES):
      if (series[sid], m) in gains:
        vectors[i, j] = gains[series[sid], m]
  return vectors


def run(code, out, allow_thread_mismatch=False):
  """Score E and F after reproducing the released A and D inputs and predictions."""
  if out.exists():
    raise ValueError("use a new output directory")
  runtime = DM._runtime(allow_thread_mismatch)
  start = time.time()
  import tensorflow as tf

  from mrsnet.cfg import Cfg

  tf.keras.utils.set_random_seed(CM.INFERENCE_SEED)
  entries, sources = DM._registry(code)
  sources["etc/composition_matched_gains.py"] = CM._sha256(Path(__file__))
  sources["etc/composition_matched_decomposition.py"] = CM._sha256(Path(DM.__file__))
  sources["etc/composition_matched.py"] = CM._sha256(Path(CM.__file__))
  ids, truth, _ = CM._released_labels(code, entries)
  reference, _ = DM._reference(code)
  sources[DM.REFERENCE_DIR + "/metrics.csv"] = CM._sha256(code / DM.REFERENCE_DIR / "metrics.csv")
  released = {}
  for variant in GATED:
    path = code / DM.DEFAULT_OUT / (variant + ".npz")
    sources[str(path.relative_to(code))] = CM._sha256(path)
    with np.load(path, allow_pickle=False) as z:
      released[variant] = {k: z[k] for k in z.files}
    if released[variant]["id"].tolist() != ids or not np.array_equal(released[variant]["truth"], truth):
      raise ValueError("released decomposition cohort differs from the control")
  Cfg.val.update(DM.copy.deepcopy(CM.PREPROCESSING))
  Cfg.val.update(
    path_root=str(code), path_basis=str(code / "data/basis-dist"), search_basis=[], predict_batch_size=CM.BATCH_SIZE
  )
  lw_matched = released["D-linewidth-noise"]["basis_linewidth_hz"].tolist()
  sigmas = released["D-linewidth-noise"]["noise_sigma"]
  bases = {lw: DM._basis(code, lw, sources) for lw in sorted({DM.BASELINE_LINEWIDTH, *lw_matched})}
  gains = _spectrum_gains(code, ids, sources)
  scaled = truth * gains
  baseline = [DM.BASELINE_LINEWIDTH] * len(ids)
  clean = {
    "2Hz": DM._clean(bases, baseline, ids, truth),
    "matched": DM._clean(bases, lw_matched, ids, truth),
    "2Hz-gains": DM._clean(bases, baseline, ids, scaled),
    "matched-gains": DM._clean(bases, lw_matched, ids, scaled),
  }
  seeds = list(CM.NOISE_SEEDS)
  datasets = {
    "A-baseline": [clean["2Hz"], *[DM._control_noise(clean["2Hz"], s) for s in seeds]],
    "D-linewidth-noise": [None, *[DM._fixed_noise(clean["matched"], sigmas, s) for s in seeds]],
    "E-gains": [clean["2Hz-gains"], *[DM._control_noise(clean["2Hz-gains"], s) for s in seeds]],
    "F-linewidth-noise-gains": [None, *[DM._fixed_noise(clean["matched-gains"], sigmas, s) for s in seeds]],
  }
  exported = scaled / scaled.max(axis=1, keepdims=True)
  for name in ("basis.py", "dataset.py", "spectrum.py", "normalisation.py", "cfg.py", "fcnn.py", "cnn.py",
               "ae_quantifier.py", "qnet.py", "basis_lls.py"):
    sources["mrsnet/" + name] = CM._sha256(code / "mrsnet" / name)
  protocol = {
    "status": "incomplete",
    "models": list(CM.MODELS),
    "variants": {
      "E-gains": "A-baseline with Cr, GABA and Glu scaled by the spectrum's series OFF gains relative to NAA",
      "F-linewidth-noise-gains": "D-linewidth-noise (released sigmas) with the same scaled compositions",
    },
    "gains": GAINS_CSV + " (model OFF, cohort all; Gln and NAA gain one)",
    "gate": "A-baseline and D-linewidth-noise rebuilt: input SHA-256 and predictions equal the released ones",
    "noise_seeds": seeds,
    "gap_fraction": "(MAE_variant - MAE_A) / (MAE_phantom_cpu - MAE_A)",
    "per_spectrum_gains": {sid: dict(zip(CM.METABOLITES, g.tolist(), strict=True)) for sid, g in zip(ids, gains, strict=True)},
    "source_sha256": sources,
    "runtime": runtime,
    "packages": {
      "python": sys.version.split()[0],
      "tensorflow": tf.__version__,
      "numpy": np.__version__,
      "keras": importlib.metadata.version("keras"),
    },
  }
  out.mkdir(parents=True)
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  predictions = {v: {} for v in (*GATED, *VARIANTS)}
  hashes = {v: {} for v in (*GATED, *VARIANTS)}
  gate = {}
  for alias, (module, classname) in CM.MODELS.items():
    model = getattr(importlib.import_module("mrsnet." + module), classname).load(
      str(CM._child(code, entries[alias]["checkpoint_path"]).parent)
    )
    for variant, sets in datasets.items():
      preds, digests = [], []
      for ds in sets:
        if ds is None:
          preds.append(np.full((len(ids), 5), np.nan))
          digests.append("")
          continue
        values = DM._export(ds, model.acquisitions, model.datatype, truth if variant in GATED else exported)
        digests.append(hashlib.sha256(values.tobytes()).hexdigest())
        preds.append(CM._predict(model, values, ids))
      predictions[variant][alias] = np.asarray(preds)
      hashes[variant][alias] = digests
      if variant in GATED:
        ref = released[variant]
        both = ~np.isnan(ref["prediction_raw_" + alias])
        result = {
          "input_hashes_equal": ref["input_sha256_" + alias].tolist() == digests,
          "max_abs_prediction_difference": float(
            np.max(np.abs(predictions[variant][alias][both] - ref["prediction_raw_" + alias][both]))
          ),
        }
        gate[f"{alias}/{variant}"] = result
        print(alias, variant, "gate", json.dumps(result), flush=True)
        if not (result["input_hashes_equal"] and result["max_abs_prediction_difference"] <= TOLERANCE):
          protocol.update(status="gate-failed", gate=gate)
          (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
          raise RuntimeError(f"{variant} does not reproduce the released decomposition for {alias}")
    del model
    tf.keras.backend.clear_session()
  rows = []
  noisy_truth = np.tile(truth, (len(seeds), 1))
  for alias in CM.MODELS:
    phantom = [reference[alias, "phantom-cpu", m] for m in (*CM.METABOLITES, "Overall")]
    base = CM._means(predictions["A-baseline"][alias][1:], noisy_truth)
    for variant in (*GATED, *VARIANTS):
      values = CM._means(predictions[variant][alias][1:], noisy_truth)
      for m, v, ph, b in zip((*CM.METABOLITES, "Overall"), values, phantom, base, strict=True):
        rows.append(
          {
            "model": alias,
            "variant": variant,
            "domain": "matched-noisy",
            "metabolite": m,
            "mae": float(v),
            "mae_baseline_matched_noisy": float(b),
            "mae_phantom_cpu": ph,
            "gap_fraction_closed": float((v - b) / (ph - b)),
          }
        )
  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  for variant in VARIANTS:
    arrays = {
      "id": np.asarray(ids),
      "truth": truth,
      "simulated_composition": exported,
      "gains": gains,
      "noise_seeds": np.asarray(seeds),
      "basis_linewidth_hz": np.asarray(lw_matched if variant.startswith("F") else baseline),
    }
    if variant.startswith("F"):
      arrays["noise_sigma"] = sigmas
    for alias in CM.MODELS:
      arrays["prediction_raw_" + alias] = predictions[variant][alias]
      arrays["input_sha256_" + alias] = np.asarray(hashes[variant][alias])
    np.savez_compressed(out / (variant + ".npz"), **arrays)
  for relative, digest in sources.items():
    path = {
      "etc/composition_matched_gains.py": Path(__file__),
      "etc/composition_matched_decomposition.py": Path(DM.__file__),
      "etc/composition_matched.py": Path(CM.__file__),
    }.get(relative) or CM._child(code, relative)
    if CM._sha256(path) != digest:
      raise ValueError("scientific source changed during the run: " + relative)
  protocol.update(status="complete", gate=gate, runtime_seconds=round(time.time() - start, 1))
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  table = {(r["model"], r["variant"], r["metabolite"]): r for r in rows}
  for alias in CM.MODELS:
    print(
      alias,
      " ".join(
        f"{v}: GABA {table[alias, v, 'GABA']['gap_fraction_closed']:.2f} "
        f"Overall {table[alias, v, 'Overall']['gap_fraction_closed']:.2f}"
        for v in (*GATED[1:], *VARIANTS)
      ),
    )
  return True


def main():
  """Run the gain variants."""
  root = Path(__file__).resolve().parents[1]
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--outdir", type=Path, default=root / DEFAULT_OUT, help="new result folder")
  parser.add_argument("--code-root", type=Path, default=root, help="MRSNet checkout with its data submodules")
  parser.add_argument("--allow-thread-mismatch", action="store_true", help="run although the thread variables differ")
  args = parser.parse_args()
  raise SystemExit(0 if run(args.code_root.resolve(), args.outdir.resolve(), args.allow_thread_mismatch) else 1)


if __name__ == "__main__":
  main()
