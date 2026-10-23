# Noise Workflow Notes

This note describes the work on `pre-v2.2` after commit `6e46963`,
"Partially Fixed the issues after the merge". It covers the existing local additions
and the follow-up fixes made to prepare them for sharing. It is not a summary of
the separate `master` branch or a claim that the full noise-to-training experiment
has been completed.

The only later commit currently in this branch, `21e4bb8`, adds `/AGENTS.md` to
`.gitignore`; it does not change the estimator. The functional additions below
are still local working-tree changes, so the new helper modules must be included
alongside their CLI imports when preparing a commit.

## Why this work was needed

The original estimator already combined simulated metabolite spectra using known
phantom concentrations, scaled the experimental spectrum against edit-off NAA,
and fitted generalized Gaussian distributions to the residual. That remains the
starting point. Gaussian and GG noise injection were already part of MRSNet;
they were not introduced by this work.

The practical difficulty was deciding which parts of a real spectrum could be
used to estimate noise without also measuring metabolite signal. Real and
imaginary components do not necessarily have useful quiet regions in the same
places. We also needed better plots to check those choices before trusting the
fitted parameters.

## What has been added

### A comparison plot that does not change the noise model

The extra comparison uses the metabolites present in the corresponding phantom.
Each active metabolite is assigned the phantom's largest concentration. In other
words, a max-normalized concentration of 1 is a relative maximum, not 1 mM.
The original concentration mixture is still used for residual noise estimation.

`--maxnorm-plot-linewidth` controls this extra simulation independently of
`--linewidth`. Use `--maxnorm-plot-only` to make just these plots, or add
`--plot-maxnorm` to an estimation run. Plain `--plot` retains the original noise
diagnostics and does not require another basis. If an optional comparison fails,
the main noise run continues. An explicit plot-only request still reports a
plotting-basis or rendering failure instead of silently succeeding.
If any requested series raises an error, the CLI continues with the others
but returns a nonzero exit status so a batch script can detect the failure.

### An independent way to choose candidate ppm intervals

`noise_ppm_mask_selector.py` builds an equal-concentration reference, removes a
constant baseline estimate, detects near-zero intervals, and excludes the DSS
and formate regions. It works on the native simulated ppm axis and records
separate real/imaginary masks for the requested acquisitions, plus their
acquisition intersections.

The JSON and plots are there to help choose intervals, not to make the decision
invisibly. The fitting command still takes reviewed intervals through
`--filter-real` and `--filter-imaginary`. It does not automatically read a mask
file. In this manual path, epsilon is a run label rather than an instruction to
recompute the supplied filters.

### Separate fitting for real and imaginary data

`ComponentMaskGGNoiseEstimator` extends the existing estimator rather than
replacing it. There are two targets: `residual` uses scaled experimental minus
simulated data; `experimental` uses scaled experimental data directly in the
chosen intervals. The latter may include background structure and should not
automatically be described as pure noise.

Reference overlays and separate-scale plots help check ppm alignment and mask
placement. An overlay is visually scaled for comparison; it is not a new
amplitude calibration or an input to the GG fit.

### Experimental linewidth measurements

`estimate_benchmark_linewidths.py` reads Combi and RAW benchmark spectra and
writes individual measurements, summaries, and plots. Its targeted method uses
NAA in edit-off when valid, with Cr as a fallback; edit-on uses Cr. Optional
`spectrum_*` methods call the existing repository estimators and retain warning
flags for review.

These are apparent linewidth measurements. They have not yet been calibrated
into a per-phantom choice of the simulator's broadening parameter. The wide-ppm
basis plotting helper is another separate diagnostic addition; it does not
change the original spectral processing path.

## What the follow-up fixes change

The most important correction is that per-frequency fitting now follows the
same component filters as per-spectrum fitting. Previously, a component could
be skipped in one output and fitted across the full frequency axis in another.
Disabled components and out-of-mask frequencies are no longer fitted, and the
frequency-distribution plots follow the same selection. Samples outside an
explicit resampling range's measured coverage are missing data, not repeated
endpoint values.

Reference scaling is checked before fitting. A missing, non-positive, or
non-finite NAA concentration, an unusable reference peak, or an invalid scaling
factor produces a skipped spectrum with a reason. These spectra do not enter
the frequency pool. No alternative calibration has been invented for blank
phantoms. If every spectrum is skipped, the run still writes an explicit empty
frequency analysis rather than failing halfway through.

In component mode, non-finite samples are removed and each fit needs at least
8 valid samples by default. `--component-min-samples` can change that threshold,
but cannot be less than 4. At a single frequency, those samples come from
different spectra, so a small series may not have enough data. Constant or
numerically near-constant data are skipped. Optimizer errors, empty returns,
and invalid parameters or metrics are recorded as failed fits without stopping
the other component. Successful numerical checks are not a substitute for
fit-quality review or MCMC convergence assessment.

The original CLI default is again `curve_fit`. MCMC remains available through
`--fitting-method mcmc`; older local commands that relied on the temporary MCMC
default need that argument to reproduce their intended method.

Component runs now use both a stable configuration fingerprint and a unique
run directory. Identical reruns keep the same fingerprint but get a different
directory; changing filters changes the fingerprint. `run_config.json` records
the settings, and frequency JSON includes the target, filters, configuration,
and fitted/skipped/failed counts. Skipped references remain visible in the
per-spectrum JSON. The existing `mae_spectrum_fit` field in component mode is
the mean absolute fitted target in the selected intervals, not concentration
quantification MAE. In `experimental` mode, it is not a residual-error metric.

## What is still outside this change

Automatic linewidth matching has not been connected to noise estimation. The
older `sim2real` helper also has an early-return issue that must be addressed
before reusing its per-spectrum linewidth path. Neither issue is fixed by
having a linewidth summary CSV.

The per-frequency estimator still pools the loaded variants within a series
on a shared ppm grid. The NPZ retains diagnostic sample arrays on that grid;
the component filters control which GG fits and histograms are produced, not
whether the raw diagnostic arrays are saved.

The newly estimated parameters have not been exported into the simulator's GG
parameter tables, used to build a new training dataset, or validated through
retraining and held-out concentration MAE. Existing model results therefore
must not be presented as evidence for the new noise scheme.

Benchmark file moves, submodule pointer changes, generated basis images, and
interview figures are separate from these source changes. They need their own
review before being included in a repository update. This work does not merge,
commit, or push anything.

## How to check the changes

Run these commands from an environment with the project dependencies, pytest,
and Ruff installed:

```bash
ruff check estimate_noise.py mrsnet/noise_estimator.py component_mask_noise_estimator.py \
    noise_ppm_mask_selector.py estimate_benchmark_linewidths.py mrsnet/basis_wide_plot.py tests
MPLBACKEND=Agg python -m pytest -q tests
python estimate_noise.py --help
python estimate_benchmark_linewidths.py --help
git diff --check
```

The tests cover component selection, finite-sample and fit-result checks,
reference failures, resampling, output isolation, both targets, and optional
plot failures. Most use small fixtures, with a real SciPy fit and an optional
MCMC smoke test. Real E3 checks run only when the benchmark and cached 2 Hz
bases are available, and do not start MATLAB. These checks validate the code
paths, not the scientific performance of a newly trained model.

### Initial noise-estimator verification

All 45 regression cases passed locally, including the MCMC and real E3 checks;
none of those data-dependent checks were skipped. Ruff passed for the three
modified noise modules and their regression test file, and `git diff --check`
reported no whitespace errors. Both diagnostic commands also passed `--help`.
The test run emitted deprecation warnings from the installed Matplotlib /
Pyparsing combination, not failed-fit or invalid-scaling warnings.

A separate real CLI check used two worker processes and processed all 15 E3
phantoms in each of Combi and RAW. To keep this a smoke test, frequency analysis
used only three display-ppm positions: 5.0, 5.55, and 6.1. Each acquisition fitted
the first two positions for the real filter and only the last position for the
imaginary filter. This also exercised configuration saving and multiprocessing
without replacing the existing experiment outputs.

For the fifth E3 phantom, the original 2 Hz simulation and an independent 5 Hz
maximum-concentration comparison produced four diagnostic PNGs. Their rendering
was checked. These outputs were written under `/tmp`; no benchmark data,
submodule pointers, or earlier noise results were changed. The full 22-series
experiment and model training were not rerun.

### Follow-up: auxiliary checks and wide-ppm layouts

The wide-ppm helper now asks Matplotlib to keep its axes as a two-dimensional
grid. The previous manual reshape failed when several metabolites shared a
single acquisition. New tests cover that case, a single cell, a single row,
and an ordinary grid in magnitude, phase, real, and imaginary modes. They check
the curve values and panel positions as well as actual rendering and PNG output.

The outstanding Ruff findings in the three auxiliary modules have also been
cleared. This includes import cleanup, short function descriptions, and strict
pairing of mask-comparison panels. The linewidth script no longer creates a
predictable shared temporary directory or changes the plotting backend when
imported. Its CLI still selects Agg before running; Matplotlib or the caller's
`MPLCONFIGDIR` setting handles the cache.

All 62 tests passed locally, and Ruff passed for all six noise/diagnostic modules
and both test files listed above. The earlier dependency deprecation warnings
remain, but there were no test failures. To check that cleanup had not changed
the measurements, E3 was run before and after: the three CSV files were
byte-for-byte identical, and the measurement sections of the summary JSON
matched after excluding run metadata. The post-cleanup run also generated both
linewidth plots successfully. These checks used 60 spectrum/acquisition entries
and wrote their outputs under `/tmp`, without changing the input submodules.
