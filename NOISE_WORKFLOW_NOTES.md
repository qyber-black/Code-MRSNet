# Noise Workflow Notes

> SPDX-FileCopyrightText: Copyright (C) 2026 Zien Ma, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

These notes describe how noise parameters are estimated from the benchmark
phantoms and how the simulator uses them. The README gives the commands.

## From phantoms to noise parameters

`estimate_noise.py` simulates each phantom with its known concentrations,
scales the measured spectrum so that its peak in the NAA window (1.8 to 2.2
ppm) matches the peak of that simulation in the same window, and fits a
generalised Gaussian (GG) distribution to the residual, separately for the
real and imaginary parts of the edit-off and edit-on spectra. Phantoms without
a positive NAA concentration, or without a usable peak in the window, are
recorded as skipped with a reason and take no further part.

The fit uses maximum likelihood by default (`--fitting-method mle`). A bounded
least-squares fit to a histogram (`curve_fit`) and the posterior median from
MCMC (`mcmc`, needs emcee) are also available. Every method keeps the scale
positive and the shape in [0.1, 10]. The MCMC fit reports the autocorrelation
time of its chain and warns when the chain is too short for it.

The simulation uses one linewidth for all phantoms (`--linewidth`); the
phantoms differ in linewidth, and the residual therefore also contains line
shape mismatch. `estimate_benchmark_linewidths.py` measures the apparent
linewidths, but nothing yet chooses the simulation linewidth per phantom.

## Choosing the fitting intervals

Over the whole spectrum the residual contains metabolite signal as well as
noise. `noise_ppm_mask_selector.py` (via `--select-ppm-mask-only`) builds a
reference spectrum with equal concentrations, removes a constant offset
estimated outside the metabolite regions, and proposes intervals where the
reference is close to zero, separately for the real and imaginary parts. The
mask depends only on the simulated reference, not on the series.

You review the proposed intervals and pass them with `--filter-real` and
`--filter-imaginary`; they are not read automatically. In this mode
(`ComponentMaskGGNoiseEstimator`) each component is fitted only within its
intervals and needs at least `--component-min-samples` finite samples (default
8). `--component-fit-target experimental` fits the scaled measured signal
instead of the residual; those fits are not noise parameters and are not
exported for the simulator.

Use such intervals for the parameters you give the simulator. Fitted over the
whole spectrum, the residual of E3 (fid-a-2d, 2 Hz) has shapes of 0.6 to 1.3,
heavy tails from the metabolite mismatch. The distributed tables (fid-a-2d and
pygamma at 2 Hz, lcmodel) were fitted on series E1, E2, E3, E4a, E4b, E4d, E5a,
E5b, E7, E8, E9a, E9b and E11 within 0.2 to 1.41 and 8.6 to 9.7 ppm for both
parts, the intervals the mask selection leaves free of the five phantom
metabolites (10 Hz reference) away from water and inside the band of every
series. Their median shapes are 2.0 to 2.2; 23 of 860 fitted components (in
E4b, E4d, E5b and E11) have shapes above 5, from baseline structure in the
intervals. The narrow imaginary interval near 6 ppm proposed by the mask
selection gives 54 samples with an offset from the water tail and is not used.

## Parameters for the simulator

Each spectrum's fitted location and scale refer to the scale of its
simulation, in which a metabolite at concentration c has c times its basis
peak. The reference concentration of a spectrum is max_m(c_m p_m) / max_m(p_m),
where p_m are the edit-off basis peak heights: the concentration of the
highest-peak metabolite that gives the same peak as the phantom. Dividing
location and scale by it gives the noise of a spectrum whose reference peak has
unit concentration.

The estimator writes the fitted parameters of each series to
`gg_noise_parameters.csv` in its output folder. With `--parameter-file DIR` it
also writes those of all series in the run to one table in DIR, named
`PREFIX_GG-NOISE_SEQUENCE_LINEWIDTH_SAMPLERATE_SAMPLES_OMEGA.csv`. Placed in the
basis folder (for example `data/basis/fid-a-2d/basis_files`), it is what
`mrsnet.py simulate --noise_type gg_random` reads; the column for the
reference concentration is `HighestPeakMetabolitConcetration`.

The simulator (`mrsnet/gg_noise.py`) draws the parameters of one measured
spectrum for edit-off and edit-on, real and imaginary together, so their
correlations are kept, and adds Gaussian jitter with a Silverman bandwidth;
shape and scale are jittered on the logarithmic scale. Each simulated spectrum
gets the gain `--noise_sigma` times its own reference concentration, computed
as above from its concentrations. With the default gain of 1 the simulated
spectra have the noise level of the phantoms relative to their signal.

## Per-frequency analysis

`analyze_frequency_errors` fits one distribution per frequency across the
spectra of a series. It uses one reconstruction per phantom (Combi or RAW, not
both, as they come from the same acquisition), divides each residual by the
spectrum's reference concentration, and fits the real and imaginary parts
independently. With one value per phantom, a series has only some tens of
samples at each frequency; treat these fits as diagnostics. `frequency_errors.npz`
holds the residuals, the frequencies, the spectrum keys and the concentrations
as a plain array with the metabolite names alongside.

## Linewidths

`estimate_benchmark_linewidths.py` measures the full width at half maximum of
the magnitude spectrum around NAA (edit-off) and Cr (edit-off and edit-on); Cr
cancels in the difference spectrum, which is therefore not offered. For a
Lorentzian line the magnitude width is sqrt(3) times the absorption-mode width
that the simulator's linewidth sets; the column `fwhm_hz_lorentzian_absorption`
gives that conversion.

## Not yet done

The noise per frequency bin depends on the acquisition (sample rate, number of
points, filtering), and the series differ in it; the tables pool them and the
simulator adds the noise white on its own grid. Several series have correlated
noise between bins (E5b about 0.65 at a lag of one bin), which GG noise does
not reproduce.

The noise parameters have not been used to train models and compared on the
benchmark against the normal ADC noise; no result shows yet whether GG noise
improves quantification.
