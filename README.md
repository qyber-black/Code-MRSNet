# MRSNet

> SPDX-FileCopyrightText: Copyright (C) 2019 Max Chandler, PhD student at Cardiff University\
> SPDX-FileCopyrightText: Copyright (C) 2020-2026 Frank C Langbein <frank@langbein.org>, Cardiff University\
> SPDX-FileCopyrightText: Copyright (C) 2021-2022, 2025 S Shermer <lw1660@gmail.com>, Swansea University\
> SPDX-FileCopyrightText: Copyright (C) 2022-2026 Zien Ma, PhD student at Cardiff University\
> SPDX-FileCopyrightText: Copyright (C) 2025 Oktay Karakus, Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

MRSNet is aimed at MR spectral quantification using artificial neural
networks. It is aimed at MEGAPRESS spectra. It also provides methods to
generate datasets from loaded LCModel ".BASIS" files or simulated by
[FID-A](https://github.com/CIC-methods/FID-A) or
[PyGamma](https://vespa-mrs.github.io/vespa.io/other_packages/dev_gamma).

More information can be found in the associated paper:

M Chandler, C Jenkins, SM Shermer, FC Langbein. **MRSNet: Metabolite
Quantification from Edited Magnetic Resonance Spectra With Convolutional Neural
Network**. Preprint, 2019. [arXiv:1909.03836](https://arxiv.org/abs/1909.03836)
<https://langbein.org/mrsnet-paper/>

## Normalisation and distributed models

Spectral amplitudes share one scaling factor across acquisitions: the maximum
absolute OFF amplitude when OFF is present, otherwise the maximum across all
requested acquisitions. OFF and ON are not independently rescaled.

Model targets use the configured none, sum or max normalisation. Evaluation
normalisation is separate and configurable; with max normalisation, truth and
predictions are each divided by their own maximum over the quantified
metabolites. Finite negative predictions are retained; non-finite values and
non-positive normalisation denominators raise errors. Such errors measure
relative composition, not concentrations in mM.

The distributed models in `data/model-dist` are indexed in
`data/model-dist/paper-model-registry/model_registry.json`. Checkpoints follow
the standard model/configuration/dataset/trainer paths.

## Analysis modules

These library modules can be used without the command-line interface:

* `mrsnet.magnitude.magnitude_descriptors` measures paired magnitude arrays
  using supplied ppm coordinates, metabolite windows and baseline exclusions.
  It preserves shared OFF scaling across acquisitions and does not use phase.
* `mrsnet.linewidth.fit_basis_linewidth` fits an effective linewidth and
  frequency shift to a fixed-composition FID and an observed magnitude.

## Getting Started

### Prerequisites

* Tested on Linux and may not work on any other platform without some adjustments.
  Standard packages for Linux are:
  * Git and git-lfs for git with submodules and LFS support.
  * Python 3.12+ (this version has been tested with Python 3.13).
  * Install these using your package manager with root privileges. E.g. Debian
    based distributions:
    `sudo apt update && sudo apt install git git-lfs python3.13 python3.13-venv`
* For all standard python packages used, see `requirements.txt`. These will be
  installed with the commands below, but here are some extra notes on potential
  issues.
  * [Tensorflow](https://www.tensorflow.org/) as machine learning library. In particular
    for training, but also for quantification, a GPU (with tensorflow support) is strongly
    recommended, with [cudnn](https://developer.nvidia.com/cudnn). Version 2.21 is
    currently supported and tested.
  * Model selection with Optuna's Gaussian-process sampler needs PyTorch; without it,
    selection falls back to Optuna's TPE sampler.
  * Model diagrams (written during training) need the graphviz programs (`dot`).
  * For scipy/numpy you may need to install lapack and blas libraries for your
    system. By default we use numpy's fft, but you can also use fftw3 for the
    Fourier transform functions via pyfftw (see the `npfft_module` config
    variable and configuration files below), for which you should install `libfftw3`.
  * [PyGamma](https://github.com/pygamma-mrs/gamma),
    a MRS simulation toolbox. You only need this if you wish to use the pygamma basis
    spectra simulation. It is currently commented out in `requirements.txt` as not
    supported in recent Python versions. If needed you can still try to install it manually or use a
    supported python version. See <https://pygamma-mrs.github.io/gamma.io/release/GammaBuildingLibrary.html>
    for installation instructions.
  * GPyOpt is no longer maintained, but usable, and depends on gpy. It can be safely
    commented out from `requirements.txt` if model selection is not used.
  * Any missing libraries may cause the pip3 install command below to fail.
* [FID-A](https://github.com/CIC-methods/FID-A), a MRS simulation toolbox. This is provided
  via a git submodule and integrated during the installation process below.
  * [MATLAB](https://mathworks.com/) - Only required if you plan to simulate new FID-A spectra (the basis
    sets we used in the paper are in the git data/basis-dist submodule).

### Install Instructions (Linux)

1. Clone the repository:

   ```
   git clone https://qyber.black/mrs/code-mrsnet.git mrsnet
   ```

   Check the clone url, as it may be different if you use a different
   repository, e.g. from a mirror or alternative versions for development, etc.
2. Navigate to the directory:

   ```
   cd mrsnet
   ```

   Make sure to select a branch or tag with `git checkout BRANCH_OR_TAG` for a
   specific version instead of the main branch.
3. Update submodules:

   ```
   git submodule update --init --recursive
   ```

4. Install the requirements:

   ```
   pip3 install -r requirements.txt
   ```

  Of course, you can and probably should install these in a virtual environment to avoid
  conflicts. Note that the requirements may need additional system libraries that pip does
  not install (see note above). Potentially you may have to set this up in a virtual
  environment or use the `--break-system-packages` option (at your own risk of breaking
  something else). Optionally you may want to install PyGamma manually (see prerequisites
  above). In general, dependency issues of Python packages failing to install can be
  addressed by commenting them out in `requirements.txt`, but it may mean that certain
  MRSNet functionality will not work.

To update to the latest version (of your selected branch), run `git pull` and
step 3 and 4 above in the project folder. To switch to another version or branch
run `git checkout BRANCH_OR_TAG` first.

### CLI reference

Full options for the main script and each subcommand are shown by
`mrsnet.py --help` and `mrsnet.py COMMAND --help`. Subcommands:

* **basis** — Generate basis, if it does not exist.
* **simulate** — Generate simulated spectra dataset.
* **generate_datasets** — Generate standard simulated spectra datasets.
* **compare** — Compare spectra with basis.
* **train** — Train model on dataset.
* **select** — Model selection on dataset.
* **quantify** — Quantify spectra in dicoms.
* **benchmark** — Run benchmark on model.
* **gradient** — Input-gradient (GradCAM-like) visualization for caeq models.
* **sim2real** — Analyse sim-to-real gap across benchmark series.

### Configuration

Folder locations (e.g. for data, basis, models) and other options are determined
by the real location of the `mrsnet.py` file and by configuration. Precedence
(later overrides earlier):

1. Defaults in `mrsnet/cfg.py` (`Cfg.val`).
2. Project `cfg.json` in the repository root (generated on first run).
3. User `~/.config/mrsnet.json`.

Main keys include `path_basis`, `path_simulation`, `path_model`, `path_benchmark`,
`search_basis`, `search_simulation`, `search_model`. See `Cfg` in
[mrsnet/cfg.py](mrsnet/cfg.py) and any generated `cfg.json` in the project root for default values. If you change the location of the folders in data, you do have
to make sure the submodule data is available in the new location. MRSNet has
search paths for basis, model and simulation datasets defined as `search_*`
variables in the configuration files. It stores any newly generated data
under the data folder in `basis`, `sim-spectra`, or `model` as default paths
that are always added by `cfg.py`. MRSNet also stores other configuration
values in `cfg.json` in the project folder or alternatively `mrsnet.json` in
the config folder. This overwrites the defaults from `cfg.py` (`mrsnet.json`
overwrites `cfg.json`).

### Folders and Git Submodules

The benchmark dataset is in `data/benchmark`. Newly generated basis sets are stored in
`data/basis`. The default basis set is in a separate git repository as submodule in
`data/basis-dist`. Newly generated artificial neural network models are stored under
`data/model`. Our best models we distribute are stored in `data/model-dist` as a separate
git submodule. Newly simulated spectra are stored in `data/sim-spectra`. The submodules
with this data are automatically installed with the above git submodule command. The
`*-dist` paths are automatically added to the search paths in the configuration.

The additional git submodules containing the data are

* [Data - MRS - MEGAPRESS Spectra](https://qyber.black/mrs/data-megapress-spectra) -
  Swansea benchmark phantom datasets collected at Swansea University's 3T Siemens scanner (in `data/benchmark`);
* [Results - MRSNet - Models](https://qyber.black/mrs/results-mrsnet-models) -
  Best performing trained models for MRSNet (in `data/model-dist`);
* [Data - MRSNet - Basis Spectra - Dist](https://qyber.black/mrs/data-mrsnet-basis) -
  Standard basis sets used for MEGAPRESS simulation (in `data/basis-dist`).
* [Code - QDicom Utilities](https://qyber.black/ca/code-qdicom-utilities) -
  Library to read dicoms.

There are further git repositories on qyber.black with more data, generated for the
publications, etc. that you can also use for your own analysis:

  a large amount of CNN models that you could clone into `data/model-cnn` and then add that
  path to the model search path in `cfg.json` or `mrsnet.json`. Note that this is a very
  large repository. It contains the complete analysis data for the CNN models.

* [Data - MRSNet - Models YAE](https://qyber.black/mrs/results-mrsnet-models-yae): contains
  a large amount of YAE models that you could clone into `data/model-yae` and then add that
  path to the model search path in `cfg.json` or `mrsnet.json`. Note that this is a very
  large repository. It contains the complete analysis data for the YAE models for model selection.
* [Results - MRSNet - Extra Models](https://qyber.black/mrs/results-mrsnet-models-extra):
  Non-selected external-model checkpoints and exploratory evaluation results for
  EncDec, FCNN, QMRS, QNet and QNet-basis. Selected final models belong in
  `data/model-dist`. Clone this repository into `data/model-extra` and add that
  directory to the model search path in `cfg.json` or `mrsnet.json` to load its
  retained checkpoints. Metric-only fold folders are not runnable models.
* [Data - MRSNet - Simulated Spectra - MEGAPRESS](https://qyber.black/mrs/data-mrsnet-simulated-spectra-megapress):
  contains a range of simulated MEGAPRESS spectra with our simulators using the basis datasets in
  `data/basis-dist`. These datasets have been used in the papers for training and testing the
  models. You may use these to train your own models, etc. You can clone this into
  `data/sim-spectra-megapress`. Note, this is a very large repository.
* [Results - MRSNet - Sim2Real](https://qyber.black/mrs/results-mrsnet-sim2real):
  contains results from comparing simulated basis spectra against the phantom benchmark
  to quantify the sim2real gap.

## Simulating Spectra

To generate a simulated spectra dataset with the standard set of metabolites use

```
./mrsnet.py simulate --source lcmodel --sample random --noise_sigma 0.1 -n 10 -vv
```

This uses the lcmodel basis set (see basis subcommand for other basis sets and
how to generate them, if needed) to generate 10 spectra, sampling the
concentrations randomly, adding normal distributed noise to the time domain
signal with a standard deviation drawn uniformly from [0, 0.1] for each
spectrum. The spectra are stored in a joblib datafile under `data/sim-spectra`
according to the parameters that were used to generate them. The above would be
stored in
`data/sim-spectra/lcmodel_2000_4096/siemens/123.23/None/Cr-GABA-Gln-Glu-NAA/megapress/random/1.0-adc_normal-0.0-0.1/10-1`
where the folder `10-1` indicates that this is the 1st set of 10 spectra generated.

With `--noise_type gg_random` the noise is instead generalised Gaussian noise
added to the spectrum, with parameters fitted to the benchmark phantoms (see
Noise Parameter Estimation). It needs the parameter table for the basis, for
example `FIDA2D_GG-NOISE_MEGAPRESS_2.00_2000_4096_123.23.csv` for fid-a-2d at 2
Hz, in the basis folder; the basis distribution has them for fid-a-2d (2 Hz),
lcmodel and pygamma (2 Hz). For this noise type `--noise_sigma` is a gain on the
measured noise level (default 1, the level of the phantoms relative to their
signal) and `--noise_mu` is not used.

Metabolite names with an x prefix (e.g. `xGABA1`) are spin-system variants of a
metabolite (here GABA), simulated with FID-A from `MRSNet-spinSystems.mat`.
With them the dataset keeps the standard names, and each spectrum uses one
randomly chosen variant per metabolite (e.g. `--metabolites Cr GABA xGABA1 Gln
Glu NAA` mixes GABA and xGABA1). The configuration value `use_multibasis` does
the same without variants.

## Training a Network

To train a model run, e.g.,

```
./mrsnet.py train -d TRAIN-DATA-PATH -e 100 --validate 5 -m cnn_small_softmax -vv
```

This trains a model based on the simulated spectra in the TRAIN-DATA-PATH (see
previous section of how to generate these and what these paths are) for 100
epochs using 5-fold cross validating on the cnn_small_softmax model with some
verbosity.

### Available Models

MRSNet supports several deep learning architectures:

* `cnn_*` - Convolutional Neural Networks (various configurations)
* `ae_*` - Autoencoder models
* `aeq_*` - Autoencoder-quantifier models
* `caeq_*` - Convolutional Autoencoder-Quantifier (CAEQ) models
* `encdec_*` - Encoder-Decoder architecture with WaveNet blocks and attention GRU
* `fcnn_*` - FoundationalCNN with CReLU activation and 7-layer architecture
* `qmrs_*` - CNN-LSTM hybrid with multi-headed MLP for parameter prediction
* `qnet_*` - Dual-branch network with IF extraction and LLS quantification
* `qnet_basis_*` - QNet with full basis set LLS (scientifically accurate)

Each model supports configurable parameters via model strings. For example:

* `encdec_default` - Default EncDec configuration
* `fcnn_32_64_128` - FCNN with custom filter sizes
* `qmrs_16_32_64_128_0.3_6` - QMRS with custom architecture parameters
* `qnet_default` - QNet with simplified LLS (practical implementation)
* `qnet_basis_default` - QNet with full basis set LLS (scientifically accurate)

### QNet Implementation Variants

MRSNet provides two QNet implementations for different use cases:

#### QNet (Basic Implementation)

* Uses `BasicLLSModule` with learnable linear combinations

* Simplified LLS for practical implementation
* Suitable for general-purpose metabolite quantification
* Faster training and inference

#### QNetBasis (Full Basis Set LLS)

* Implements the complete LLS approach from the original QNet paper

* Uses actual metabolite basis spectra with imperfection factor modulation
* Automatically extracts basis parameters from dataset paths
* Scientifically accurate metabolite quantification
* Requires basis files in `data/basis-dist/`

**Usage Examples:**

```bash
# Basic QNet (simplified LLS)
./mrsnet.py train -d TRAIN-DATA-PATH -e 100 -m qnet_default -vv

# Full basis set QNet (scientifically accurate)
./mrsnet.py train -d TRAIN-DATA-PATH -e 100 -m qnet_basis_default -vv
```

The QNetBasis variant automatically extracts basis parameters (source, manufacturer, omega, linewidth) from the training dataset path, ensuring the correct basis set is used for each training run.

See `mrsnet.py train --help` for detailed model configuration options.

MRSNet can run model selection approaches over a set of model parameters
(currently hardcoded in `mrsnet/selection.py`) and also run the training
on a remote system using a separate script - see `etc/run_scw.sh` for
an example running on Supercomputing Wales. For example, run

```
./mrsnet.py select -d DATASET_PATH -e 100 --validate 0.8 --method grid cnn-simple-all --remote ./etc/run_scw.sh:USERNAME:10:15 -vv
```

The SCW launcher defaults to 32G memory, two GPUs and a one-day limit. For the
former high-memory profile, pass resource options before the user and command:

```bash
./etc/run_scw.sh --mem 128G --gpus 1 --time 2-00:00:00 USERNAME run MODEL_PATH ARGS
```

`--help` lists resource options; `sync` and `check` retain their existing forms.


## Running the Benchmark

To run the benchmark dataset on a model run

```
./mrsnet.py benchmark --model MODEL -vv
```

where MODEL is the path to the trained tensorflow model in the `data/model-dist`
or `data/model` folders (the path indicates the parameters used for the model
architecture and the training/testing data). Results are stored in the model
folder.

## Quantifying your own MEGA-PRESS Spectra

Quantifying your own spectra in dicom files or spectra joblib files (from
simulate) is done via

```
./mrsnet.py quantify -d DATASET -m MODEL -vv
```

DATASET is either a joblib file or a folder with dicom spectra. The MODEL is the
folder with the trained tensorflow model. Results are stored in the data folder
specified, as csv file. If there is a `concentrations.json` file at the top-level
in the data folder, this is assumed to contain the ground truth and quantification
results are compared to it.

## Sim-to-Real Analysis

MRSNet provides a sim2real analysis tool to evaluate the gap between simulated
and experimental spectra by comparing experimental benchmark data against basis
spectra. This helps assess how well simulated training data represents real
experimental conditions.

```
./mrsnet.py sim2real --source fid-a-2d --manufacturer siemens --omega 123.23 --linewidth 2.0 -vv
```

Key features:

* **Linewidth Estimation**: Automatically estimates linewidth from experimental spectra
* **Basis Comparison**: Compares experimental spectra against simulated basis sets
* **Per-Spectrum Analysis**: Supports individual linewidth estimation for each spectrum
* **Monte Carlo Noise**: Includes noise analysis for robustness testing

### Linewidth Monte Carlo (LW-MC) Uncertainty

Estimate the impact of linewidth estimation uncertainty on sim2real metrics by jittering per-spectrum linewidths and recomputing the comparison across trials.

Usage (in addition to estimation flags):

```
./mrsnet.py sim2real --source fid-a-2d --manufacturer siemens --omega 123.23 --linewidth 2.0 \
  --pulse_sequence megapress --sample_rate 2000 --samples 4096 \
  --estimate_linewidth --linewidth_method auto --linewidth_range 0.5 10.0 --linewidth_step 0.5 \
  --lw_mc_trials 50 --lw_mc_scale 1.0 --lw_mc_dist normal -v
```

Outputs and plots:

* Writes `<series>_<variant>_metrics_lw_mc.json` with per-trial summaries (mean/std across trials)
* Per-trial summaries are available for downstream plotting
* Appends folder tags `_lwMC<trials>-S<scale>-<dist>` to separate runs

Notes:

* LW-MC is independent from ADC noise MC. Run both to quantify separate effects; combined bands will be shown when both are present.

The analysis generates comparison plots and metrics stored in `data/sim2real/` showing
how well the simulated basis matches experimental data across different benchmark
series.

The code will attempt to analyse all of the spectra contained in the provided
directory. There are a couple of caveats to enable this to work correctly:

1. All three acquisitions for each MEGA-PRESS scan must be present (edit on,
   edit off, difference).
2. Spectra that belong to the same scan must have a unique ID of your choice
   added to their filename (e.g. SCAN_001 or be in separate folders where the
   folder becomes the ID).
3. Spectra of the different acquisition types must be labelled, by adding either
   "EDIT_OFF", "EDIT_ON" or "DIFF" to anywhere after the unique ID from 2 in
   their filename.

An example for two MEGA-PRESS scan would be six files:

```
SCAN_000_EDIT_OFF.ima
SCAN_000_EDIT_ON.ima
SCAN_000_DIFF.ima
SCAN_001_EDIT_OFF.ima
SCAN_001_EDIT_ON.ima
SCAN_001_DIFF.ima
```

Also see the folders in the benchmark dataset (`data/benchmark`), which you
can use as an example structure where folders separate the spectra (e.g.
`data/benchmark/E1/MEGA_Combi_WS_ON`; note that the `concentrations.json`
file is not at the top-level for each of the spectra collections, so would
not be used if you run quantify on it; it is found separately by the benchmark
sub-command only).

Note, loading of non-Siemens DICOM files has not been tested.

## Sim-to-Real Augmentation (v2.3)

The code of the MIDL 2027 submission on quantifier-aware sim-to-real evaluation
augments simulated MEGA-PRESS spectra with measured in vivo spectra from Big GABA.
Within the metabolite windows it keeps the simulated signal and adds donor texture;
outside them it either adds the measured donor residual directly (Paste) or a
1D CycleGAN supplies the content.

* `mrsnet/gan_torch/` - 1D CycleGAN (PyTorch); `mrsnet/generative_data.py` and the
  `--gan_path` option of `train` read exported augmented spectra.
* `models/cyclegan/` - construction of the matched inputs, CycleGAN training and
  export; `models/cyclegan/GAN_check/analysis/` holds the runners and audits of each
  experiment, `models/off_guided_on/` the paired OFF/ON controls.
* `models/flow/`, `models/cfm/`, `models/nuisance_invariance/`, `models/reg/` and
  `realism/` are the exploratory routes of the same project (flows, conditional flow
  matching, nuisance invariance, realism probes), kept as the record of the work.

The run records, summaries and paired bootstrap outputs of the paper are released
in the separate repository
[Results - MRS-GEN](https://qyber.black/mrs/results-mrs-gen), which names the runner
and the frozen inputs of every reported number. The runners expect the data
repositories under `data/` and write to `outputs/`.
They read the Big GABA donors from `data/data-biggaba/processed_big_gaba`, made by
the processing scripts of the Big GABA data repository, and the figure scripts take
their style from `models/cyclegan/GAN_check/analysis/figure_style.py`.

## Run command

For orchestrating multiple runs via JSON, see `run.py` and the companion guide `README-run.md`.

* `run.py` lets you define common and per-run arguments, skips already-completed results, and handles dependencies.
* Example configs: `example_config.json`, `example_common_command.json`, `example_mixed_command.json`.

### Aggregating results

After you have training/validation and benchmark outputs, you can aggregate results into a single CSV per model root:

```
./aggregate.py PATH_TO_MODEL_ROOT
```

This writes `PATH_TO_MODEL_ROOT/aggregate/all_results.csv` (overwriting if it exists).

Run-local `evaluation*/phantom/metrics.json` summaries take precedence over
older standalone benchmark files. Missing uncertainty summaries remain empty;
training-target normalisation does not determine evaluation normalisation.

The aggregation script:

* Combines training/validation results with benchmark results
* Extracts model parameters from folder structure
* Creates a unified CSV with all performance metrics
* Handles multiple model variants and cross-validation folds

## Noise Parameter Estimation

`NOISE_WORKFLOW_NOTES.md` describes the full noise workflow and its helper scripts. The notebook
`etc/uncertainty.ipynb` holds the exploratory analysis of noise and linewidth uncertainty on the benchmark
series; run it with the repository root as working directory, as it reads `data/benchmark` and
`data/basis-dist` relative to it.

The `estimate_noise.py` script estimates noise parameters from MEGAPRESS spectra by comparing experimental and simulated data. It fits generalized Gaussian distributions to the differences between experimental and simulated spectra, providing insights into the noise characteristics:

* Processes multiple variants of benchmark series
* Supports different basis sets (lcmodel, fid-a, fid-a-2d, pygamma, and SU bases)
* Three fitting methods:
  * `mle`: maximum likelihood (the default)
  * `curve_fit`: bounded least-squares fit of the density to a histogram of the data
  * `mcmc`: posterior median from Markov chain Monte Carlo (needs emcee; slower, reports uncertainties)
* Generates noise models per experimental spectra across the frequencies and per series per frequency across the spectra in the series
* Writes the per-spectrum parameters as a table the simulator reads (`gg_noise_parameters.csv`;
  with `--parameter-file DIR`, all series of the run in one table named for the basis)
* Generates diagnostic plots for visual inspection
* Organizes results by series, fitting method, and variant

Note:

* For lcmodel and SU bases no linewidth may be given; for the others it defaults to 2 Hz
* `--sample_rate` and `--samples` are rounded down to even numbers
* Output goes to `data/noise-estimation` in the MRSNet folder unless `--results-dir` is given

To make the parameter table for fid-a-2d at 2 Hz from all MEGA-PRESS series:

```bash
python estimate_noise.py E1 E2 E3 --source fid-a-2d --linewidth 2.0 \
    --parameter-file data/basis/fid-a-2d/basis_files
```

### Usage

Use the `--help` option to see all arguments. Basic usage:

```bash
python estimate_noise.py E1
```

With custom parameters:

```bash
python estimate_noise.py E1 \
    --fitting-method mcmc \
    --source fid-a-2d \
    --linewidth 2.0 \
    --plot
```

Only generate the max-normalized simulated-vs-experimental comparison plots with a custom linewidth,
without running the noise estimation pipeline:

```bash
python estimate_noise.py E1 \
    --source fid-a-2d \
    --linewidth 2.0 \
    --maxnorm-plot-linewidth 6.0 \
    --maxnorm-plot-only
```

`--plot` keeps the original noise diagnostics. Add `--plot-maxnorm` to also generate the
equal-maximum-concentration comparison during a noise run. Its linewidth is controlled only by
`--maxnorm-plot-linewidth`; it does not change the simulation used for noise fitting.
Here, a max-normalized concentration of 1 means the largest concentration in that phantom,
not a literal concentration of 1 mM. Metabolites absent from the phantom remain absent.
An optional comparison-plot failure is reported without discarding the noise-estimation results.

### Component-specific noise fitting

Real and imaginary components can use different display-ppm intervals. For example:

```bash
python estimate_noise.py E3 --source fid-a-2d --linewidth 2.0 \
    --filter-real=4.7:6.0 --filter-imaginary=6.058:6.224 \
    --component-fit-target residual --plot
```

Both per-spectrum and per-frequency fits now respect these filters. Either filter can be omitted;
that component is skipped rather than fitted over the whole spectrum. Intervals with no measured
points are also skipped. Use `--component-fit-target experimental` to fit the **scaled experimental
signal** directly instead of subtracting the simulation. This is not raw scanner amplitude.

`mle` is the default fitting method. In component
mode, `--component-min-samples` defaults to 8 finite samples (minimum allowed: 4). The same limit
applies to the number of spectra available at each frequency, so small series may have skipped
per-frequency fits. Constant data, invalid parameters, and failed fits receive explicit reasons.
A numerically valid fit is not, by itself, evidence of a scientifically reliable noise model.

Spectra without a valid positive NAA reference are recorded as skipped and excluded from the
frequency pool. Component runs have a configuration fingerprint and a unique run directory,
including `run_config.json`, so repeated runs do not overwrite earlier results. Frequency JSON
files include the fit target, filters, run configuration, and component status counts.

To generate candidate noise intervals separately:

```bash
python estimate_noise.py E3 --source fid-a-2d --linewidth 10.0 \
    --metabolites Lac Tau MyI Cr GABA Glu Gln NAA \
    --select-ppm-mask-only --ppm-mask-epsilon 0.01 --plot
```

Review the real/imaginary acquisition intersections in `global_ppm_mask.json`, then pass the
chosen display-ppm intervals through the component filter arguments. They are not loaded
automatically. During manual fitting, `--ppm-mask-epsilon` labels the run; changing it alone
does not recalculate the filters.

The independent `estimate_benchmark_linewidths.py` script measures experimental linewidths
(magnitude-mode widths, with the Lorentzian absorption-mode equivalent) and writes CSV/JSON
summaries and plots. It does **not** automatically match the noise-estimation simulation to each
phantom. See [Noise Workflow Notes](NOISE_WORKFLOW_NOTES.md) for how the parameters are scaled,
exported and used, and the known limits.

## Issues

* If GPyOpt for gpo selection fails with "not positive definite, even with jitter.",
  see <https://github.com/SheffieldML/GPy/issues/660> for a solution. Changing

  ```
  L = linalg.cholesky(A + np.eye(A.shape[0]) * jitter, lower=True)
  ```

  to

  ```
  L = np.linalg.cholesky(A + np.eye(A.shape[0]) * jitter)
  ```

  in `GPy/util/linalg.py` (GPy is a dependency of GPyOpt) seems to fix this.

## Versioning

Released versions:

* v1.0 - first release, tensorflow 1 and python2.
* v2.0 - update to python3 and tensorflow 2; code, api and ui cleanups; updates to
  spectra processing; extended dataset generation, model training, model selection,
  and quantification.
* v2.1 - TensorFlow 2.20, Python 3.13 support, and enhanced
  model architectures including autoencoders, autoencoder-quantifiers, and four extra
  deep learning models: EncDec, FoundationalCNN (fCNN), QMRS, and QNet (with both basic
  and full basis set LLS variants). Includes sim2real analysis, linewidth estimation,
  and JSON-based execution via run.py.
* v2.1.1 - checkpoint restoration, input-channel and basis-solver fixes,
  separate evaluation normalisation, robust basis-linewidth fitting and
  updated distributed models and results.
* v2.1.2 - scripts in `etc/` reproducing the result data of the sim2real
  paper from the distributed models and basis.
* v2.1.3 - composition-matched gap decomposition and metabolite gain fit in `etc/` and
  their stages in the paper data generator.
* v2.1.4 - further sim2real analyses in `etc/` and their stages in the paper data
  generator, now `etc/paper_sim2real.py`; alternative checkpoints in `data/model-dist`.
* v2.2 - Gradient visualization, generalized Gaussian (GG) noise support, MultiBasis generation
  and mixed-linewidth datasets, adaptive Huber loss for robust training, noise parameter
  estimation and linewidth analysis for sim2real, plus assorted fixes and documentation updates.
* v2.3 - region-constrained sim-to-real augmentation of MEGA-PRESS training
  data with measured Big GABA spectra (direct transfer and a 1D CycleGAN),
  input windowing and normalisation controls, and the scripts of the
  quantifier-aware evaluation on the phantom benchmark (MIDL 2027 submission).

## Locations

The code is developed and maintained on [qyber\\black](https://qyber.black)
at <https://qyber.black/mrs/code-mrsnet>

This code is mirrored at

* <https://github.com/qyber-black/code-mrsnet>

The mirrors are only for convenience, accessibility and backup.

## People

* [Zien Ma](https://qyber.black/zien), [School of Computer Science and Informatics](https://www.cardiff.ac.uk/computer-science), [Cardiff University](https://www.cardiff.ac.uk/)
* Jiayu Xu, School of Computational and Mathematical Sciences, [Cardiff University](https://www.cardiff.ac.uk/)
* [Max Chandler](https://qyber.black/max), [School of Computer Science and Informatics](https://www.cardiff.ac.uk/computer-science), [Cardiff University](https://www.cardiff.ac.uk/)
* [Frank C Langbein](https://qyber.black/xis10z), [School of Computer Science and Informatics](https://www.cardiff.ac.uk/computer-science), [Cardiff University](https://www.cardiff.ac.uk/); [langbein.org](https://langbein.org/)
* [Sophie M Shermer](https://qyber.black/lw1660), [Physics](https://www.swansea.ac.uk/physics), [Swansea University](https://www.swansea.ac.uk/)
* [Christopher W Jenkins](https://qyber.black/chris), [Physics](https://www.swansea.ac.uk/physics) and [Centre for Nanohealth](https://www.swansea.ac.uk/nanohealth/facilities/) and [Clinical Imaging Unit](https://www.swansea.ac.uk/medicine/research/researchfacilities/jointclinicalresearchfacility/clinicalimagingfacility/), [Swansea University](https://www.swansea.ac.uk/); [Cardiff University Brain Research Imaging Centre (CUBRIC)](https://www.cardiff.ac.uk/cardiff-university-brain-research-imaging-centre)

## Acknowledgments

* Brian Soher (VeSPA/PyGamma) for help locating the PyGamma pulse sequence code for MEGA-PRESS, PRESS and STEAM.

## Contact

For any general enquiries relating to this project, [send an e-mail](mailto:gitlab+mrs-code-mrsnet-38-issue-@qyber.black).

## Citation

Z Ma, J Xu, M Chandler, O Karakus, SM Shermer, FC Langbein. **Code - MRSNet**. Version 2.3. Software, 2026.
[[DEV:https://qyber.black/mrs/code-mrsnet]](https://qyber.black/mrs/code-mrsnet)
[[MIRROR:https://github.com/qyber-black/code-mrsnet]](https://github.com/qyber-black/code-mrsnet)

Machine-readable release metadata is provided in `CITATION.cff` for GitHub
and `.zenodo.json` for Zenodo. Zenodo uses `.zenodo.json` when both files are
present and assigns a new DOI to every release after it is tagged, so neither
file carries a DOI; the DOI of each release is listed on Zenodo. Before a
release, update the version in both files and the release date in
`CITATION.cff`.
