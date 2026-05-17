
# GAN-Based Synthetic Eye-Movement Trajectory Generation

This repository contains the implementation code, training scripts, evaluation utilities, and experimental outputs for the master's thesis:

**Comprehensive Review and Systematic Evaluation of Generative Adversarial Networks Applied to Eye-Tracking Data Across Multiple Tasks**

The project evaluates GAN-based architectures for generating synthetic eye-movement trajectories from high-frequency eye-tracking data. The experiments compare recurrent, Wasserstein-based, and Temporal Convolutional Network (TCN)-based GAN models across multiple gaze tasks and feature representations.

## Project Overview

The aim of this project is to benchmark generative adversarial models for synthetic eye-tracking trajectory generation. The models are evaluated across four task conditions:

- Random Pixel
- Vanishing Saccade
- Flickering Cross
- Waldo visual search

Two feature representations are used:

- **Velocity-only (`vel`)**: single-channel velocity representation.
- **Position--velocity (`posvel`)**: three-channel representation using horizontal displacement, vertical displacement, and velocity:  
  `(dx, dy, v)`.

The evaluated model families are:

- LSTM--CNN baseline
- WGAN-GP
- TCN-BCE
- TCN-LSGAN
- TCN-WGAN-GP

Model performance is assessed using:

- Histogram Jensen--Shannon divergence
- Spectral Jensen--Shannon divergence
- Autocorrelation mean absolute error
- Qualitative distribution, spectral, temporal, and trajectory visualizations

## Repository Structure

```text
FinalThesisCode/
│
├── README.md
├── requirements.txt
│
├── LSTM_CNN_Baseline/
│   ├── gan_package/
│   │   ├── dataloader.py
│   │   ├── main.py
│   │   ├── models.py
│   │   ├── testing.py
│   │   ├── train.py
│   │   ├── utils.py
│   │   └── LSTM_Posvel/
│   │       ├── dataloader_posvel.py
│   │       ├── main_posvel.py
│   │       ├── testing_posvel.py
│   │       └── train_posvel.py
│   │
│   └── results/
│       └── Trained model checkpoints, evaluation metrics, and figures
│
└── WGAN&TCN_Models/
    ├── gan_package/
    │   ├── main.py
    │   ├── participant_count_check.py
    │   ├── datamodule/
    │   │   └── dataloader.py
    │   ├── models/
    │   │   ├── baseline_lstmcnn_generator.py
    │   │   ├── lstmcnn_wgangp.py
    │   │   ├── lstm_generator.py
    │   │   └── tcn_lsgan.py
    │   ├── testing/
    │   │   └── evaluate.py
    │   ├── train/
    │   │   ├── trainer_tcn_bce.py
    │   │   ├── trainer_tcn_lsgan.py
    │   │   ├── trainer_tcn_wgangp.py
    │   │   └── trainer_wgangp.py
    │   └── utils/
    │       └── utils.py
    │
    ├── results/
    │   ├── random_5participants/
    │   ├── vanishing_5participants/
    │   ├── flickering_5participants/
    │   └── waldo_5participants/
    │
    └── visuals/
        ├── heatmap.py
        └── heatmap.png
````

## Dataset

The experiments use a publicly available high-frequency eye-tracking dataset introduced by Mathema et al. The original recordings were collected at 1000 Hz using the EyeLink Portable Duo eye tracker.

In this thesis implementation:

* Recordings are downsampled from 1000 Hz to 250 Hz.
* Five participants are used for the final benchmark experiments.
* Fixed-length sequences of `T = 1000` samples are used, corresponding to approximately 4 seconds of gaze data at 250 Hz.
* Four task conditions are evaluated: Random Pixel, Vanishing Saccade, Flickering Cross, and Waldo.

The raw dataset is not included in this repository. Users should obtain the dataset from the original public source and adjust the data paths in the scripts accordingly.


## Dataset Access

The raw dataset is not included directly in this repository due to file size limitations. The dataset used for the thesis experiments is stored separately in OneDrive and can be accessed using the following link:

[OneDrive Dataset Folder](https://1drv.ms/f/c/f10d70ae1355a61c/IgACmibM2pvXRZSWkFEm7mF1AU7jGSYIThjS-DhL5PNfWd8?e=QIbRfj)

Users should download the dataset from the OneDrive folder and update the data paths in the training scripts before running the experiments.

## Installation

Create and activate a Python environment:

```bash
conda create -n eye_gan python=3.10
conda activate eye_gan
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project was implemented using Python and PyTorch. CUDA-enabled GPU acceleration is recommended for training.

## Running the LSTM--CNN Baseline

Velocity-only baseline:

```bash
cd LSTM_CNN_Baseline/gan_package
python main.py
```

Position--velocity extension:

```bash
cd LSTM_CNN_Baseline/gan_package/LSTM_Posvel
python main_posvel.py
```

## Running WGAN-GP and TCN-Based Models

```bash
cd WGAN&TCN_Models/gan_package
python main.py
```

The main script controls the selected task, model type, representation, and training configuration. Available model families include:

* `wgan_gp`
* `tcn_bce`
* `tcn_lsgan`
* `tcn_wgan_gp`

Depending on the configuration, outputs are saved under:

```text
WGAN&TCN_Models/results/
```

## Evaluation

Evaluation is performed using the shared evaluation script:

```text
WGAN&TCN_Models/gan_package/testing/evaluate.py
```

The evaluation pipeline computes:

* Histogram JS divergence
* Spectral JS divergence
* ACF MAE
* Distribution plots
* Spectral plots
* Autocorrelation plots
* Metrics files in `.txt` and `.json` formats

Model checkpoints and evaluation outputs are saved in the corresponding task/model result folders.

## Heatmap Visualization

The benchmark heatmap can be generated from:

```bash
cd WGAN&TCN_Models/visuals
python heatmap.py
```

The resulting figure is saved as:

```text
heatmap.png
```

## Results

The `results/` folders contain trained model checkpoints, evaluation metric files, and generated figures for each task and representation.

Typical result files include:

* `generator.pt`
* `generator_best.pt`
* `discriminator.pt` or `critic.pt`
* `eval_metrics.txt`
* `metrics.json`
* `js_scores.npy`
* `spec_mse_scores.npy`
* histogram plots
* spectral plots
* autocorrelation plots

## Notes on Reproducibility

The experiments were conducted as single-run implementations under fixed experimental settings. The same preprocessing logic, sequence length, evaluation metrics, and training configurations were applied consistently across the evaluated models.

Due to the stochastic nature of GAN training, exact numerical results may vary slightly across hardware, software environments, and repeated runs. The included checkpoints and metric files correspond to the final benchmark results reported in the thesis.

## Thesis Summary

This implementation supports the thesis benchmark showing that TCN-based GAN architectures provide the most consistent performance under the evaluated experimental settings. In this architecture, TCN-LSGAN gives the strongest overall balance across distributional, spectral, and temporal evaluation criteria, while velocity-only modeling produces more stable quantitative results than the higher-dimensional position--velocity representation.

## License

This repository is provided for academic and research purposes. Please cite the thesis and the original dataset source when using or extending this work.

```
```
