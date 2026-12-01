# Postmortem Heart CT Reconstruction with 3D Latent Diffusion

Semester thesis in Biomedical Engineering at the University of Basel.

This project investigates whether models trained on relatively healthy postmortem heart CT scans can reconstruct cardiac anatomy and highlight unusual regions through reconstruction differences. CT scans and cardiac autopsy reports were provided by the Institute of Forensic Medicine of the University of Basel.

## Research

The workflow combines a 3D autoencoder with latent diffusion models. CT scans are cropped around the pericardium, resampled and normalized before training. The autoencoder compresses each scan, and diffusion reconstructs it after noise is added to this compressed representation.

The study compares:

- Autoencoder reconstruction with diffusion reconstruction.
- Diffusion models with and without anatomical heart masks.
- Different noise timesteps and their effects on reconstruction accuracy and error maps.

Healthy reconstruction is evaluated using MAE and RMSE. Selected cases of pericardial calcification, lipomatous hypertrophy and haemopericardium provide an exploratory visual assessment.

## Interface

A local [interface](Interface/) was developed for:

- Loading, preparing and viewing postmortem heart CT scans.
- Generating segmentation masks with TotalSegmentator.
- Comparing original scans with autoencoder and diffusion reconstructions.
- Displaying reconstruction error maps in 2D and 3D.
- Using the models evaluated in the thesis and additional experimental variants.

The results provide a proof of concept. Reconstruction differences can also occur in normal tissue and do not, by themselves, establish a diagnosis.
