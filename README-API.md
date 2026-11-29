# MRSNet API Documentation

> SPDX-FileCopyrightText: Copyright (C) 2019 Max Chandler, PhD student at Cardiff University\
> SPDX-FileCopyrightText: Copyright (C) 2022-2025 Zien Ma, PhD student at Cardiff University\
> SPDX-FileCopyrightText: Copyright (C) 2020-2025 Frank C Langbein <frank@langbein.org>, Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

## Overview

MRSNet is a Python package for Magnetic Resonance Spectra (MRS) quantification using artificial neural networks, specifically designed for MEGAPRESS spectra. The package provides methods to generate datasets from LCModel basis files or simulated spectra using FID-A or PyGamma.

## Package Structure

The main package is located in `mrsnet/` and contains the following modules:

- `__init__.py` - Package initialization
- `cfg.py` - Configuration management
- `molecules.py` - Metabolite definitions and utilities
- `basis.py` - Spectral basis management
- `spectrum.py` - Individual spectrum handling
- `dataset.py` - Dataset management and operations
- `cnn.py` - Convolutional Neural Network models
- `autoencoder.py` - Autoencoder models
- `ae_quantifier.py` - Autoencoder-quantifier models
- `encdec.py` - Encoder-Decoder model with WaveNet blocks and attention
- `fcnn.py` - FoundationalCNN model with CReLU activation
- `qmrs.py` - QMRS CNN-LSTM hybrid model
- `qnet.py` - QNet dual-branch model with LLS quantification (basic and full basis set variants)
- `basis_lls.py` - Full basis set LLS module for scientifically accurate metabolite quantification
- `train.py` - Training utilities and validation
- `analyse.py` - Model analysis and evaluation
- `compare.py` - Spectrum comparison utilities
- `grid.py` - Grid search utilities
- `selection.py` - Model selection algorithms
- `getfolder.py` - File system utilities
- `qdicom/` - DICOM file handling utilities
- `simulators/` - Simulation tools (FID-A, PyGamma)

## Main Entry Point

### `mrsnet.py`

The main command-line interface providing the following subcommands:

- `basis` - Generate basis spectra
- `simulate` - Generate simulated spectra datasets
- `generate_datasets` - Generate standard datasets
- `compare` - Compare spectra with basis
- `train` - Train models on datasets
- `select` - Model selection on datasets
- `quantify` - Quantify spectra in DICOM files
- `benchmark` - Run benchmark on models
- `sim2real` - Analyse sim-to-real gap across benchmark series

## Core Classes and Functions

### Configuration (`mrsnet.cfg`)

#### `Cfg` Class
Configuration management for MRSNet.

**Static Methods:**
- `init(bin_path)` - Initialize configuration with root path
- `get_su_bases(reload=False)` - Get list of SU-* basis sets
- `dev(flag)` - Check if development flag is set
- `_screen_dpi()` - Get screen DPI for plotting

**Configuration Variables:**
- `path_root` - MRSNet root path
- `path_basis` - Save path for basis spectra
- `path_simulation` - Save path for simulation data
- `path_model` - Save path for trained models
- `path_benchmark` - Save path for benchmark data
- `search_basis` - Search paths for basis spectra
- `search_simulation` - Search paths for simulation data
- `search_model` - Search paths for models
- `figsize` - Default figure size for plots
- `fft_peak_location_estimator` - FFT peak location estimation method
- `b0_correct_ppm_range` - B0 correction PPM range
- `water_peak_ppm_range` - Water peak PPM range
- `phase_correct` - Phase correction algorithm
- `base_learning_rate` - Base learning rate for training
- `beta1`, `beta2`, `epsilon` - Adam optimizer parameters
- `disable_gpu` - Disable GPU usage flag

### Molecules (`mrsnet.molecules`)

#### Constants
- `NAMES` - Dictionary mapping long metabolite names to short names
- `B0_CORRECTION` - List of metabolites for B0 correction with reference peaks
- `WATER_REFERENCE` - Water peak reference PPM
- `GYROMAGNETIC_RATIO` - 1H gyromagnetic ratio in MHz/T

#### Functions
- `convert_names(molecules, shorten=False)` - Convert molecule names to standard form
- `short_name(names)` - Get short molecule name
- `long_name(names)` - Get long molecule name

### Basis Management (`mrsnet.basis`)

#### `BasisCollection` Class
Manages collections of basis spectra.

**Methods:**
- `__init__()` - Initialize empty collection
- `add(metabolites, source, manufacturer, omega, linewidth, pulse_sequence, sample_rate, samples, path_basis, search_basis)` - Add basis to collection
- `get(metabolites, source, manufacturer, omega, linewidth, pulse_sequence)` - Get basis from collection
- `describe()` - Get description of all bases in collection

#### `Basis` Class
Individual basis spectrum management.

**Methods:**
- `__init__(metabolites, source, manufacturer, omega, linewidth, pulse_sequence, sample_rate, samples)` - Initialize basis
- `setup(path_basis, search_basis)` - Load and setup basis spectra
- `name()` - Get basis name string
- `combine(concentrations, id)` - Combine basis spectra with concentrations
- `plot(data, type)` - Plot basis spectra

**Private Methods:**
- `_load(path_basis, search_basis)` - Load basis from files
- `_load_fida(path_basis, search_basis, source, second_call)` - Load FID-A basis
- `_load_su3t(path_basis, search_basis, source)` - Load SU-3TSkyra basis
- `_load_pygamma(path_basis, search_basis)` - Load PyGamma basis
- `_load_lcm(path_basis, search_basis)` - Load LCModel basis
- `_add_missing_spectra()` - Add missing MEGAPRESS spectra
- `_normalise()` - Normalize all spectra
- `_correct_b0()` - Apply B0 correction

### Spectrum Handling (`mrsnet.spectrum`)

#### `Spectrum` Class
Individual spectrum representation and manipulation.

**Methods:**
- `__init__(id, pulse_sequence, acquisition, omega, source, metabolites, linewidth)` - Initialize spectrum
- `set_f(fft, sample_rate, center_ppm, b0_shift_ppm, scale, remove_water_peak, phase_correct, force_phase_correct)` - Set frequency domain data
- `set_t(adc, sample_rate, center_ppm, b0_shift_ppm, scale, remove_water_peak, phase_correct, force_phase_correct)` - Set time domain data
- `get_f()` - Get frequency domain data
- `get_t()` - Get time domain data
- `correct_b0(shift)` - Apply B0 correction
- `rescale_fft(high_ppm, low_ppm, npts)` - Rescale FFT to specified range
- `add_noise_adc_normal(mu, sigma)` - Add ADC noise
- `plot(axes, type, mode)` - Plot spectrum
- `plot_spectrum(concentrations, screen_dpi, type)` - Plot full spectrum
- `save_json(filename, version)` - Save spectrum to JSON

**Static Methods:**
- `plot_full_spectrum(spectra, concentrations, screen_dpi, type)` - Plot multiple spectra
- `comb(f1, s1, f2, s2, id, acq)` - Combine two spectra
- `combs(fs, ss, id, acq)` - Combine multiple spectra
- `correct_b0_multi(spectra)` - Apply B0 correction to multiple spectra
- `load_fida(fida_file, id, source, su)` - Load FID-A spectrum
- `load_pygamma(pygamma_dir, search_path, metabolite, pulse_sequence, omega, linewidth, npts, dt, simulate, force_phase_correct)` - Load PyGamma spectrum
- `load_lcm(basis_file, acquisition, req_omega, req_metabolites)` - Load LCModel spectrum
- `load_dicom(file, concentrations, metabolites, verbose)` - Load DICOM spectrum
- `load_csv(file, concentrations, metabolites, verbose)` - Load CSV spectrum

**Private Methods:**
- `_set(sample_rate, center_ppm, b0_shift_ppm, scale, remove_water_peak, phase_correct, force_phase_correct)` - Internal data setting
- `_fft_peak_location(location, ppm_range)` - Find FFT peak location
- `_phase_correct_ernst()` - Apply Ernst phase correction
- `_phase_correct_acme()` - Apply ACME phase correction
- `_fft_remove_water_peak()` - Remove water peak from FFT

### Dataset Management (`mrsnet.dataset`)

#### `Dataset` Class
Manages collections of spectra and concentrations.

**Methods:**
- `__init__(name)` - Initialize dataset
- `load_dicoms(folder, concentrations, metabolites, verbose)` - Load DICOM data
- `generate_spectra(basis, num, samplers, verbose)` - Generate spectra from basis
- `add_noise(noise_p, noise_type, noise_mu, noise_sigma, verbose)` - Add noise to spectra
- `save(path, folder, spectra_only)` - Save dataset
- `plot_concentrations(norm)` - Plot concentration distributions
- `export(metabolites, high_ppm, low_ppm, n_fft_pts, norm, acquisitions, datatype, normalise, export_concentrations, verbose)` - Export data for training

**Static Methods:**
- `load(folder, force_clean, info_only)` - Load dataset from file
- `_export_spectra(s, acquisitions, datatypes, high_ppm, low_ppm, n_fft_pts, normalise)` - Export single spectrum
- `_export_concentrations(c, metabolites, norm)` - Export concentrations

**Private Methods:**
- `_check_export(d_inp, d_out, metabolites, high_ppm, low_ppm, n_fft_pts, norm, acquisitions, datatype, normalise, verbose)` - Check export correctness

### Neural Network Models

#### CNN Models (`mrsnet.cnn`)

#### `CNN` Class
Convolutional Neural Network for concentration prediction.

**Methods:**
- `__init__(model, metabolites, pulse_sequence, acquisitions, datatype, norm)` - Initialize CNN
- `reset()` - Reset model state
- `train(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name)` - Train model
- `predict(d_inp, reshape, verbose)` - Predict concentrations
- `save(folder)` - Save trained model

**Static Methods:**
- `load(path)` - Load trained model

**Private Methods:**
- `_freq_conv_layer(filter, c, s, dropout)` - Add frequency convolution layer
- `_construct(input_shape, output_shape)` - Construct CNN architecture
- `_save_results(folder, history, d_score, v_score, image_dpi, screen_dpi, verbose)` - Save training results

#### `TimeHistory` Class
Callback for tracking training time.

**Methods:**
- `__init__(epochs)` - Initialize timer
- `on_train_begin(logs)` - Called at training start
- `on_epoch_begin(batch, logs)` - Called at epoch start
- `on_epoch_end(batch, logs)` - Called at epoch end

#### Autoencoder Models (`mrsnet.autoencoder`)

#### `FCAutoEnc` Class
Fully connected autoencoder model.

**Methods:**
- `__init__(n_specs, n_freqs, layers_enc, layers_dec, activation, activation_last, dropout, name)` - Initialize autoencoder
- `call(x)` - Forward pass

#### `EncQuant` Class
Encoder-quantifier model.

**Methods:**
- `__init__(encoder, n_specs, n_freqs, output_conc, units, layers, act, act_last, dp, name)` - Initialize quantifier
- `call(x)` - Forward pass

#### `Autoencoder` Class
Main autoencoder interface.

**Methods:**
- `__init__(model, metabolites, pulse_sequence, acquisitions, datatype, norm, encoder, encoder_model, encoder_train_dataset_name)` - Initialize autoencoder
- `reset()` - Reset model state
- `train(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name)` - Train model
- `predict(spec_in, reshape, verbose)` - Predict output
- `save(folder)` - Save model

**Static Methods:**
- `load(path)` - Load trained model

**Private Methods:**
- `_construct(ae_shape, output_conc)` - Construct autoencoder architecture
- `_train_ae(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name, devices)` - Train autoencoder
- `_train_aeq(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name, devices)` - Train quantifier
- `_save_results(folder, prefix, history, d_score, v_score, loss, image_dpi, screen_dpi, verbose)` - Save training results

#### Autoencoder-Quantifier Models (`mrsnet.ae_quantifier`)

#### `FCAutoEncQuant` Class
Fully connected autoencoder-quantifier model.

**Methods:**
- `__init__(n_specs, n_freqs, layers_enc, layers_dec, activation, activation_last, dropout, output_conc, unit, layers, act, act_last, dp, name)` - Initialize model
- `call(x)` - Forward pass

#### `AutoencoderQuantifier` Class
Main autoencoder-quantifier interface.

**Methods:**
- `__init__(model, metabolites, pulse_sequence, acquisitions, datatype, norm)` - Initialize model
- `reset()` - Reset model state
- `train(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name)` - Train model
- `predict(spec_in, reshape, verbose)` - Predict output
- `save(folder)` - Save model

**Static Methods:**
- `load(path)` - Load trained model

**Private Methods:**
- `_construct(ae_shape, output_conc)` - Construct model architecture
- `_train_aeq(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name, devices)` - Train model
- `_save_results(folder, prefix, history, d_score, v_score, loss, image_dpi, screen_dpi, verbose)` - Save training results

#### Encoder-Decoder Models (`mrsnet.encdec`)

#### `WaveNetBlock` Class
WaveNet-style convolutional block with dilated convolutions.

**Methods:**
- `__init__(filters, kernel_size, dilation_rate, name)` - Initialize WaveNet block
- `call(inputs)` - Forward pass through WaveNet block

#### `AttentionGRU` Class
Bidirectional GRU with Bahdanau attention mechanism.

**Methods:**
- `__init__(units, name)` - Initialize attention GRU
- `call(inputs)` - Forward pass with attention

#### `ContextConverter` Class
Converts multi-acquisition input to context format.

**Methods:**
- `__init__(n_acquisitions, n_datatypes, name)` - Initialize converter
- `call(inputs)` - Convert input to context format

#### `EncDecModel` Class
Main Encoder-Decoder model combining WaveNet blocks and attention GRU.

**Methods:**
- `__init__(n_acquisitions, n_freqs, n_metabolites, n_datatypes, filters, name)` - Initialize model
- `call(inputs)` - Forward pass through encoder-decoder

#### `EncDec` Class
Main EncDec interface for MRSNet integration.

**Methods:**
- `__init__(model, metabolites, pulse_sequence, acquisitions, datatype, norm)` - Initialize EncDec
- `reset()` - Reset model state
- `train(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name)` - Train model
- `predict(d_inp, reshape, verbose)` - Predict concentrations
- `save(folder)` - Save trained model

**Static Methods:**
- `load(path)` - Load trained model

**Private Methods:**
- `_parse_model_config(input_shape)` - Parse model configuration string
- `_create_training_model(input_shape, output_shape)` - Create training wrapper
- `_construct(input_shape, output_shape)` - Construct EncDec architecture
- `_save_results(folder, history, d_score, v_score, image_dpi, screen_dpi, verbose)` - Save training results

#### FoundationalCNN Models (`mrsnet.fcnn`)

#### `CReLU` Class
Concatenated ReLU activation function.

**Methods:**
- `__init__(name)` - Initialize CReLU layer
- `call(inputs)` - Apply CReLU activation

#### `FoundationalCNNModel` Class
7-layer CNN with CReLU activation for metabolite quantification.

**Methods:**
- `__init__(n_freqs, n_metabolites, filters, name)` - Initialize model
- `call(inputs)` - Forward pass through CNN

#### `FoundationalCNN` Class
Main FoundationalCNN interface for MRSNet integration.

**Methods:**
- `__init__(model, metabolites, pulse_sequence, acquisitions, datatype, norm)` - Initialize FCNN
- `reset()` - Reset model state
- `train(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name)` - Train model
- `predict(d_inp, reshape, verbose)` - Predict concentrations
- `save(folder)` - Save trained model

**Static Methods:**
- `load(path)` - Load trained model

**Private Methods:**
- `_parse_model_config(input_shape)` - Parse model configuration string
- `_construct(input_shape, output_shape)` - Construct FCNN architecture
- `_convert_to_2channel(inputs)` - Convert to 2-channel input format
- `_save_results(folder, history, d_score, v_score, image_dpi, screen_dpi, verbose)` - Save training results

#### QMRS Models (`mrsnet.qmrs`)

#### `InceptionModule` Class
Inception-style module with multi-scale convolutions.

**Methods:**
- `__init__(n_filters, name)` - Initialize inception module
- `call(inputs)` - Forward pass through inception module

#### `MultiHeadMLP` Class
Multi-headed MLP for different parameter types.

**Methods:**
- `__init__(n_metabolites, n_baseline_coeffs, mlp_hidden_units, dropout_rate, name)` - Initialize MLP
- `call(inputs)` - Forward pass through multi-head MLP

#### `QMRSModel` Class
CNN-LSTM hybrid model for metabolite parameter prediction.

**Methods:**
- `__init__(n_freqs, n_metabolites, n_baseline_coeffs, initial_filters, inception_filters, lstm_units, mlp_hidden_units, dropout_rate, name)` - Initialize model
- `call(inputs)` - Forward pass through QMRS

#### `QMRS` Class
Main QMRS interface for MRSNet integration.

**Methods:**
- `__init__(model, metabolites, pulse_sequence, acquisitions, datatype, norm)` - Initialize QMRS
- `reset()` - Reset model state
- `train(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name)` - Train model
- `predict(d_inp, reshape, verbose)` - Predict concentrations
- `save(folder)` - Save trained model

**Static Methods:**
- `load(path)` - Load trained model

**Private Methods:**
- `_parse_model_config(input_shape)` - Parse model configuration string
- `_create_training_model(input_shape, output_shape)` - Create training wrapper
- `_construct(input_shape, output_shape)` - Construct QMRS architecture
- `_save_results(folder, history, d_score, v_score, image_dpi, screen_dpi, verbose)` - Save training results

#### QNet Models (`mrsnet.qnet`)

QNet implements the dual-branch architecture from the paper "Quantification of Magnetic Resonance Spectroscopy Data Using Deep Learning" (Chen et al., IEEE Trans Biomed Eng, 2024). MRSNet provides two QNet variants:

##### QNet (Basic Implementation)
- Uses `BasicLLSModule` with learnable linear combinations
- Simplified LLS for practical implementation
- Suitable for general-purpose metabolite quantification

##### QNetBasis (Full Basis Set LLS)
- Implements the complete LLS approach from the original paper
- Uses actual metabolite basis spectra with imperfection factor modulation
- Automatically extracts basis parameters from dataset paths
- Scientifically accurate metabolite quantification

#### `StackedConvolutionalBlock` Class
Stacked convolutional block with Conv1D, BatchNorm, and ReLU.

**Methods:**
- `__init__(filters, kernel_size, name)` - Initialize SCB
- `call(inputs)` - Forward pass through SCB

#### `AcquisitionSplitter` Class
Custom layer to split multi-acquisition input.

**Methods:**
- `__init__(acquisition_idx, name)` - Initialize splitter
- `call(inputs)` - Extract single acquisition
- `compute_output_shape(input_shape)` - Compute output shape

#### `IFConcatenator` Class
Custom layer to concatenate IF factors from multiple acquisitions.

**Methods:**
- `__init__(name)` - Initialize concatenator
- `call(inputs)` - Concatenate IF factors
- `compute_output_shape(input_shape)` - Compute output shape

#### `BasicLLSModule` Class
Basic Linear Least Squares module for metabolite quantification.

**Methods:**
- `__init__(n_metabolites, n_if_factors, name)` - Initialize LLS module
- `build(input_shape)` - Build LLS matrix
- `call(if_factors)` - Apply LLS to IF factors

#### `QNetModel` Class
Dual-branch model combining IF extraction and MM prediction.

**Methods:**
- `__init__(n_freqs, n_metabolites, n_if_factors, if_scb_filters, mm_scb_filters, kernel_size, if_fc_units, mm_fc_units, name)` - Initialize model
- `build(input_shape)` - Build model architecture
- `call(inputs)` - Forward pass through QNet

#### `QNet` Class
Main QNet interface for MRSNet integration.

**Methods:**
- `__init__(model, metabolites, pulse_sequence, acquisitions, datatype, norm)` - Initialize QNet
- `reset()` - Reset model state
- `train(d_data, v_data, epochs, batch_size, folder, verbose, image_dpi, screen_dpi, train_dataset_name)` - Train model
- `predict(d_inp, reshape, verbose)` - Predict concentrations
- `save(folder)` - Save trained model

**Static Methods:**
- `load(path)` - Load trained model

**Private Methods:**
- `_parse_model_config(input_shape)` - Parse model configuration string
- `_create_training_model()` - Create training wrapper
- `_construct(input_shape, output_shape)` - Construct QNet architecture
- `_validate_context()` - Validate acquisition/datatype context
- `_save_results(folder, history, d_score, v_score, image_dpi, screen_dpi, verbose)` - Save training results

#### `QNetBasis` Class
QNet with full basis set LLS for scientifically accurate metabolite quantification.

**Methods:**
- `__init__(model, metabolites, pulse_sequence, acquisitions, datatype, norm, basis_source, manufacturer, omega, linewidth, dataset_path)` - Initialize QNetBasis
- `_create_training_model()` - Create training model with full basis set LLS
- `save(path)` - Save QNetBasis model
- `load(path)` - Load QNetBasis model

**Key Features:**
- **Basis Set Matrix Construction**: Converts MRSNet Basis objects to numerical matrices
- **Imperfection Factor Modulation**: Applies phase, frequency, and linewidth shifts to basis spectra
- **Analytical LLS Solution**: Uses pseudo-inverse for metabolite concentration estimation
- **Automatic Parameter Extraction**: Extracts basis parameters from dataset paths
- **TensorFlow Integration**: Fully differentiable for training

**Basis Parameter Extraction:**
Automatically extracts basis parameters from MRSNet dataset paths:
- Format: `source_sample_rate_samples/manufacturer/omega/linewidth/metabolites/pulse_sequence/...`
- Example: `fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/...`
- Supported sources: `fid-a`, `fid-a-2d`, `lcmodel`, `pygamma`, `su-*`

#### Basis Set LLS Module (`mrsnet.basis_lls`)

#### `BasisLLSModule` Class
Full basis set LLS module implementing the complete approach from the original QNet paper.

**Methods:**
- `__init__(metabolites, basis_source, manufacturer, omega, linewidth, pulse_sequence, acquisitions, n_freqs, sample_rate, name)` - Initialize module
- `build(input_shape)` - Build basis set matrices and frequency axis
- `call(if_factors, observed_spectrum, acquisition)` - Apply LLS to estimate concentrations
- `compute_output_shape(input_shape)` - Compute output shape
- `get_config()` - Get configuration for serialization

**Private Methods:**
- `_construct_basis_matrix(basis_obj, acquisition)` - Construct basis matrix for acquisition
- `_apply_imperfection_factors(basis_matrix, if_factors)` - Apply imperfection factors to basis matrix

#### `extract_basis_params_from_dataset_path` Function
Extract basis parameters from MRSNet dataset path.

**Parameters:**
- `dataset_path` (str): Path to the dataset

**Returns:**
- `dict`: Dictionary containing basis parameters (source, manufacturer, omega, linewidth, metabolites, pulse_sequence, sample_rate, samples)

#### `create_basis_lls_module` Function
Create a BasisLLSModule with default parameters.

**Parameters:**
- `metabolites` (list): List of metabolite names
- `basis_source` (str, optional): Basis source. Defaults to 'lcmodel'
- `manufacturer` (str, optional): Scanner manufacturer. Defaults to 'siemens'
- `omega` (float, optional): Larmor frequency in Hz. Defaults to 123.23
- `linewidth` (float, optional): Linewidth parameter. Defaults to 2.0
- `pulse_sequence` (str, optional): Pulse sequence type. Defaults to 'megapress'
- `acquisitions` (list, optional): List of acquisition types. Defaults to ['edit_off', 'difference']
- `n_freqs` (int, optional): Number of frequency points. Defaults to 2048
- `sample_rate` (float, optional): Sample rate in Hz. Defaults to 2000
- `name` (str, optional): Module name. Defaults to 'basis_lls'

**Returns:**
- `BasisLLSModule`: Configured basis set LLS module

### Training Utilities (`mrsnet.train`)

#### `Train` Class
Base class for training strategies.

**Methods:**
- `__init__(k)` - Initialize trainer
- `_plot_distributions(d_out, folder, image_dpi, screen_dpi, verbose)` - Plot output distributions
- `_cross_validate(model, epochs, batch_size, data, folder, train_dataset_name, verbose, image_dpi, screen_dpi)` - Perform cross-validation
- `_plot_cross_validate(model, train_res, val_res, has_error, folder, verbose, image_dpi, screen_dpi)` - Plot cross-validation results

#### `NoValidation` Class
Training without validation.

**Methods:**
- `__init__()` - Initialize no-validation trainer
- `train(model, data, epochs, batch_size, path_model, train_dataset_name, image_dpi, screen_dpi, shuffle, verbose)` - Train without validation

#### `Split` Class
Train/validation split.

**Methods:**
- `__init__(p)` - Initialize split trainer
- `train(model, data, epochs, batch_size, path_model, train_dataset_name, image_dpi, screen_dpi, shuffle, verbose)` - Train with split

#### `DuplexSplit` Class
Duplex train/validation split.

**Methods:**
- `__init__(p)` - Initialize duplex split trainer
- `train(model, data, epochs, batch_size, path_model, train_dataset_name, image_dpi, screen_dpi, shuffle, verbose)` - Train with duplex split

#### `KFold` Class
K-fold cross-validation.

**Methods:**
- `__init__(k)` - Initialize K-fold trainer
- `train(model, data, epochs, batch_size, path_model, train_dataset_name, image_dpi, screen_dpi, shuffle, verbose)` - Train with K-fold CV

#### `DuplexKFold` Class
Duplex K-fold cross-validation.

**Methods:**
- `__init__(k)` - Initialize duplex K-fold trainer
- `train(model, data, epochs, batch_size, path_model, train_dataset_name, image_dpi, screen_dpi, shuffle, verbose)` - Train with duplex K-fold CV

### Analysis and Evaluation (`mrsnet.analyse`)

#### Functions
- `analyse_model(model, inp, out, folder, prefix, id, save_conc, show_conc, norm, verbose, image_dpi, screen_dpi)` - Analyze model performance
- `_analyse_model_error(model, pre, out, folder, prefix, verbose, image_dpi, screen_dpi)` - Analyze concentration prediction errors
- `_analyse_spectra_error(model, pre, inp, out, folder, prefix, id, verbose, image_dpi, screen_dpi)` - Analyze spectra prediction errors
- `_plot_predicted_spectra(model, prefix, s, inp, pre, out)` - Plot predicted spectra

### Comparison Utilities (`mrsnet.compare`)

#### Functions
- `compare_basis(ds, basis, high_ppm, low_ppm, n_fft_pts, verbose, screen_dpi)` - Compare dataset to basis spectra
- `plot_diff_spectra(r, d, c, nu, metabolites, source, screen_dpi)` - Plot difference between spectra

### Grid Search (`mrsnet.grid`)

#### `Grid` Class
Key-value grid for parameter search.

**Methods:**
- `__init__(values)` - Initialize grid
- `__iter__()` - Iterate over grid combinations

**Static Methods:**
- `load(filename)` - Load grid from JSON file
- `all_combinations_sort(lst)` - Generate all combinations of list

#### `GridIterator` Class
Iterator for grid combinations.

**Methods:**
- `__init__(grid)` - Initialize iterator
- `__next__()` - Get next combination

### Model Selection (`mrsnet.selection`)

#### `Select` Class
Base class for model selection.

**Methods:**
- `__init__(remote, metabolites, dataset, epochs, validate, screen_dpi, image_dpi, verbose)` - Initialize selector
- `_add_task(key_vals, path_model)` - Add training task
- `_run_tasks(load_only)` - Run training tasks
- `_run(args)` - Run single training job
- `_run_remote(id, all)` - Run remote training job
- `_load_performance(model_path, fold)` - Load performance metrics
- `_save_performance(collection_name, var_keys, fix_keys)` - Save performance results

#### `SelectGrid` Class
Grid search model selection.

**Methods:**
- `__init__(metabolites, dataset, epochs, validate, remote, screen_dpi, image_dpi, verbose)` - Initialize grid selector
- `optimise(collection_name, models, path_model)` - Run grid search optimization

#### `SelectQMC` Class
Quasi-Monte Carlo model selection.

**Methods:**
- `__init__(metabolites, dataset, epochs, validate, repeats, remote, screen_dpi, image_dpi, verbose)` - Initialize QMC selector
- `optimise(collection_name, models, path_model)` - Run QMC optimization

#### `SelectGPO` Class
Gaussian Process Optimization model selection.

**Methods:**
- `__init__(metabolites, dataset, epochs, validate, repeats, remote, screen_dpi, image_dpi, verbose)` - Initialize GPO selector
- `optimise(collection_name, models, path_model)` - Run GPO optimization

#### `SelectGA` Class
Genetic Algorithm model selection.

**Methods:**
- `__init__(metabolites, dataset, epochs, validate, repeats, remote, screen_dpi, image_dpi, verbose)` - Initialize GA selector
- `optimise(collection_name, models, path_model)` - Run GA optimization

#### Helper Functions
- `_ga_fitness_func(solution, solution_idx)` - GA fitness function
- `_ga_on_generation(ga_instance)` - GA generation callback
- `_get_std_name(name)` - Get standard name from path

### File System Utilities (`mrsnet.getfolder`)

#### Functions
- `get_folder(folder, subfolder_pattern, timeout, delay)` - Get unique subfolder for data storage

## API Usage Patterns

The MRSNet API follows a consistent pattern across all modules:

1. **Configuration**: Initialize the configuration system with `Cfg.init()`
2. **Data Loading**: Use `Dataset.load()` or `Spectrum.load_*()` methods
3. **Model Creation**: Instantiate models (CNN, Autoencoder, etc.) with parameters
4. **Training**: Use training classes from `mrsnet.train` module
5. **Prediction**: Call `predict()` method on trained models
6. **Analysis**: Use `analyse.py` functions for evaluation

### Key Design Principles

- **Modular Architecture**: Each component (basis, spectrum, dataset, model) is self-contained
- **Consistent Interfaces**: All models implement similar `train()`, `predict()`, and `save()` methods
- **Flexible Configuration**: Configuration can be overridden via JSON files
- **Multiple Data Sources**: Support for LCModel, FID-A, PyGamma, and DICOM data
- **Extensible Models**: Easy to add new model architectures
- **Optimized Training**: Unused architectural components are disabled to eliminate gradient warnings and improve performance

## Usage Examples

### Basic Usage

```python
from mrsnet.cfg import Cfg
from mrsnet.dataset import Dataset
from mrsnet.cnn import CNN
from mrsnet.encdec import EncDec
from mrsnet.fcnn import FoundationalCNN
from mrsnet.qmrs import QMRS
from mrsnet.qnet import QNet, QNetBasis
from mrsnet.train import KFold

# Initialize configuration (give absolute path to mrsnet.py to resolve paths)
Cfg.init('/absolute/path/to/repo/mrsnet.py')

# Load dataset
ds = Dataset.load('/path/to/dataset')

# Train different models
models = [
    CNN('cnn_medium_sigmoid_pool', ['Cr', 'GABA', 'Glu', 'Gln', 'NAA'],
        'megapress', ['edit_off', 'difference'], ['magnitude', 'phase'], 'sum'),
    AutoencoderQuantifier('caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0', ['Cr', 'GABA', 'Glu', 'Gln', 'NAA'],
                          'megapress', ['edit_off', 'difference'], ['magnitude', 'phase'], 'sum'),
    EncDec('encdec_default', ['Cr', 'GABA', 'Glu', 'Gln', 'NAA'],
           'megapress', ['edit_off', 'difference'], ['magnitude', 'phase'], 'sum'),
    FoundationalCNN('fcnn_default', ['Cr', 'GABA', 'Glu', 'Gln', 'NAA'],
                    'megapress', ['edit_off', 'difference'], ['magnitude', 'phase'], 'sum'),
    QMRS('qmrs_default', ['Cr', 'GABA', 'Glu', 'Gln', 'NAA'],
         'megapress', ['edit_off', 'difference'], ['magnitude', 'phase'], 'sum'),
    QNet('qnet_default', ['Cr', 'GABA', 'Glu', 'Gln', 'NAA'],
         'megapress', ['edit_off', 'difference'], ['magnitude', 'phase'], 'sum'),
    QNetBasis('qnet_basis_default', ['Cr', 'GABA', 'Glu', 'Gln', 'NAA'],
              'megapress', ['edit_off', 'difference'], ['magnitude', 'phase'], 'sum',
              dataset_path='/path/to/dataset')
]

# Train with K-fold cross-validation
trainer = KFold(k=5)

# Export tensors for training from the dataset
inp, out = ds.export(metabolites=['Cr','GABA','Glu','Gln','NAA'],
                     high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=2048,
                     norm='sum', acquisitions=['edit_off','difference'],
                     datatype='magnitude', normalise=True, export_concentrations=True)

# Package into [train_inp, train_out] for trainer.train()
data = [inp, out]

# Train each model
for model in models:
    trainer.train(model, data, epochs=100, batch_size=16,
                  path_model='/path/to/models', train_dataset_name=ds.name,
                  image_dpi=[300], screen_dpi=96, shuffle=True, verbose=1)

# Quantify spectra (numpy array shaped like ds.export input)
predictions = model.predict(inp, reshape=True)
```

### Example: Display a spectrum (etc/display_spectrum.py)

A minimal end-to-end example that loads either a simulated dataset or DICOM spectra and plots the acquisitions of a single spectrum.

```python
from mrsnet.dataset import Dataset
import matplotlib.pyplot as plt

simulated = False  # toggle between simulated and DICOM spectra

if simulated:
    path = '/absolute/path/to/data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1/'
    ds = Dataset.load(path)
else:
    path = '/absolute/path/to/data/benchmark/E16/MEGA_RAW_Combi_WS_ON'
    ds = Dataset('dicom dataset').load_dicoms(
        path,
        metabolites=sorted(['Cr', 'GABA', 'Glu', 'Gln', 'NAA'])
    )

show_spec = 0  # index of spectrum to show
print(f"Showing spectrum {ds.spectra[show_spec]['edit_on'].id}")
for acq in ds.spectra[show_spec]:
    fig = ds.spectra[show_spec][acq].plot_spectrum()
    plt.show()
```

### Example: Export basis spectra to JSON (etc/export_bases_json.py)

This example initializes configuration, constructs basis sets from multiple sources/linewidths, and saves each acquisition to JSON. The JSON contains FFT data encoded as pairs of real/imag values.

```python
import os
from mrsnet.cfg import Cfg
import mrsnet.basis as basis

# Initialize configuration so MRSNet can resolve data/basis paths
# If running from the repo root, you can pass the absolute path to mrsnet.py
# e.g., Cfg.init('/absolute/path/to/repo/mrsnet.py')
Cfg.init(os.path.dirname(os.path.realpath(__file__)))

metabolites = sorted(['Cr', 'GABA', 'Glu', 'Gln', 'NAA'])

for source, linewidth in [
    ('lcmodel', None),
    ('pygamma', 1.0),
    ('pygamma', 2.0),
    ('pygamma', 3.0),
    ('pygamma', 4.0),
]:
    ba = basis.Basis(
        metabolites=metabolites,
        source=source,
        manufacturer='siemens',
        omega=123.23,
        linewidth=linewidth,
        pulse_sequence='megapress',
        sample_rate=2000,
        samples=4096,
    ).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])

    for m in metabolites:
        print(f"{source} - {linewidth}: {m}")
        conc = {mm: 0.0 for mm in metabolites}
        conc[m] = 1.0
        name = "_".join([
            ba.source,
            ba.manufacturer,
            str(ba.omega),
            str(ba.linewidth),
            ba.pulse_sequence,
            str(ba.sample_rate),
            str(ba.samples),
            m,
        ])
        spectra, _ = ba.combine(conc, name)
        for acq in spectra:
            spectra[acq].save_json(f"{name}_{acq}.json")
```

### Example: Construct a spectrum from a basis (etc/construct_spectrum.py)

This example normalizes user-specified metabolite concentrations, loads a chosen basis set, combines them to construct a spectrum, and plots all acquisitions.

```python
#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt

from mrsnet.cfg import Cfg
import mrsnet.basis as basis

# Metabolites (sorted) and target concentrations
metabolites = sorted(['Cr', 'GABA', 'Glu', 'Gln', 'NAA'])
concentrations = {'Cr': 8, 'GABA': 3, 'Glu': 12, 'Gln': 3, 'NAA': 15}

# Normalize concentrations (sum to 1.0)
total = np.sum([concentrations[m] for m in concentrations])
concentrations = {m: concentrations[m] / total for m in concentrations}
print(f"Requested concentrations: {concentrations}")

# Initialize configuration to resolve search paths
Cfg.init(os.path.dirname(os.path.realpath(__file__)))

# Create and setup a basis
ba = basis.Basis(
    metabolites=metabolites,
    source='fid-a-2d',
    manufacturer='siemens',
    omega=123.23,
    linewidth=2.0,
    pulse_sequence='megapress',
    sample_rate=2000,
    samples=4096,
).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])

# Combine concentrations with basis to create a spectrum
spectra, created_conc = ba.combine(concentrations, 'test_spectrum_id')
print(f"Created concentrations: {created_conc}")

# Plot all acquisitions
for acq in spectra:
    fig = spectra[acq].plot_spectrum()
    plt.show()
```

### Command Line Usage

```bash
# Generate basis spectra
python mrsnet.py basis --source lcmodel --metabolites Cr GABA Glu Gln NAA

# Simulate dataset
python mrsnet.py simulate --source lcmodel --sample random --num 1000

# Train different models
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m cnn_medium_sigmoid_pool
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m encdec_default
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m fcnn_default
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m qmrs_default
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m qnet_default

# Train with custom parameters
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m encdec_2_32
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m fcnn_16_32_64_128_256
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m qmrs_16_32_64_128_0.3_6
python mrsnet.py train -d /path/to/dataset -e 100 --validate 5 -m qnet_8_16_32_64_128_256_3_64_256_2

# Quantify DICOM spectra
python mrsnet.py quantify -d /path/to/dicoms -m /path/to/model

# Sim-to-real analysis
python mrsnet.py sim2real --source fid-a-2d --manufacturer siemens \
  --omega 123.23 --linewidth 2.0 --pulse_sequence megapress \
  --sample_rate 2000 --samples 4096
```

## Dependencies

- Python 3.12+ (tested with Python 3.13)
- TensorFlow 2.21 (Keras 3)
- NumPy 2.5, SciPy 1.18, pandas 3.1, Matplotlib 3.11, Seaborn 0.13
- joblib, tqdm, threadpoolctl, sobol_seq, colorama, screeninfo
- pydicom 3.0 (DICOM spectra)
- lmfit 1.3 (linewidth fits), emcee 3.1 (MCMC noise fits)
- Optuna 5.1 (GPO model selection) with torch 2.8 for its Gaussian-process sampler
- pygad 3.9 (GA model selection)
- pydot (model diagrams; needs the graphviz programs)
- pyfftw 0.15 (optional; enables FFTW usage if configured)
- GPy and GPyOpt (optional; commented out in requirements.txt)
- PyGamma (optional; commented out in requirements.txt)

See `requirements.txt` for the exact versions.

## License

AGPL-3.0-or-later

## Authors

- Max Chandler (Cardiff University)
- Frank C Langbein (Cardiff University)
- Sophie M Shermer (Swansea University)
- Christopher W Jenkins (Swansea University)
- Zien Ma (Cardiff University)
