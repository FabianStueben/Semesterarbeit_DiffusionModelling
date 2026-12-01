# Heart CT — Installation and Quick Start

Heart CT is a research application for preparing and viewing post-mortem heart CT scans, generating segmentation masks and displaying autoencoder/diffusion reconstruction-error maps in 2D and 3D.

This guide starts with **only the downloaded `Interface` folder**. Commands target **Ubuntu 24.04, Python 3.12 and an NVIDIA GPU**. Windows users need the separate Windows distribution; these Linux commands are not a Windows installer.

## Before you start

- An internet connection is needed for software and segmentation-model downloads.
- Viewing scans and saved results does not require the trained anomaly models or CUDA.
- New anomaly runs require an NVIDIA GPU, a working driver and separately supplied trained-model files. The Interface folder alone does **not** contain these weights.
- Administrator access is needed only for missing system packages/drivers. If you cannot use `sudo`, ask your administrator to complete Step 2.

## 1. Locate your downloaded Interface folder

Extract the GitHub download and locate the complete **Interface** folder containing `launch.sh`, `requirements.txt` and `assets`. You may keep it anywhere you have write access; its parent folder can have any name. Choose a permanent location before installing the environments.

1. Open **Interface** in the file manager.
2. Right-click an empty area and choose **Open in Terminal**. Alternatively, open Terminal, type `cd ` (including the space), drag the Interface folder into it and press Enter.
3. Move one level up and check the files:

```bash
cd ..
ls Interface/launch.sh Interface/requirements.txt
```

Both filenames should appear. **All installation commands below run from this parent folder**, not from inside Interface. The environments and default results will be created alongside Interface. No specific username, Documents path or repository-folder name is assumed.

If you close the terminal or restart the computer, repeat these steps to return to the correct location.

## 2. Install Python and system libraries

On Ubuntu 24.04:

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-xinerama0 libxcb-xkb1 libgl1 libegl1
python3.12 --version
```

For GPU processing, open Ubuntu **Software & Updates → Additional Drivers**, install the recommended compatible NVIDIA driver and restart. Then check:

```bash
nvidia-smi
```

It should list your NVIDIA GPU. Resolve driver errors before attempting GPU inference. Other Ubuntu releases may need different Python installation steps.

## 3. Install and start the viewer

Run from the parent folder identified in Step 1:

```bash
python3.12 -m venv .venv-interface
.venv-interface/bin/python -m pip install --upgrade pip
.venv-interface/bin/python -m pip install -r Interface/requirements.txt "PySide6==6.8.3"
bash Interface/launch.sh
```

**What this installs:** `requirements.txt` installs the viewer libraries (PySide6/Qt, SimpleITK, Matplotlib, NumPy and VTK). It does **not** install TotalSegmentator, the anomaly-inference environment, licenses or trained anomaly weights. Complete Step 4 for segmentation and Step 5 for anomaly detection.

The Home screen should open. You can now open NIfTI (`.nii`, `.nii.gz`), DICOM folders or saved scenes. Stop here if you only need viewing.

For every later launch, open a terminal **inside Interface** as in Step 1, then run:

```bash
cd ..
bash Interface/launch.sh
```

The following environments stay separate to avoid conflicts. Commands use each environment's Python directly, so manual activation is unnecessary.

## 4. Install segmentation — for preparing original CTs

Close the viewer while installing. From the same parent folder, run the following block; **this is the step that installs TotalSegmentator and its Python dependencies**:

```bash
python3.12 -m venv .venv-totalseg
.venv-totalseg/bin/python -m pip install --upgrade pip
.venv-totalseg/bin/python -m pip install "torch==2.5.1+cu124" --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
.venv-totalseg/bin/python -m pip install "TotalSegmentator==2.13.0" "nnunetv2==2.6.2" "torch==2.5.1" "numpy<2"
.venv-totalseg/bin/python -m pip check
.venv-totalseg/bin/TotalSegmentator --help
```

These versions retain the `trunk_cavities` task used by the application. Do not substitute an older TotalSegmentator release that lacks it.

**License setup is separate from installation.** Obtain the required license for the selected tasks through the [TotalSegmentator license page](https://backend.totalsegmentator.com/license-academic/). The installer does not request or activate a license automatically. Register your actual key in this environment, replacing `YOUR_LICENSE_KEY`:

```bash
.venv-totalseg/bin/totalseg_set_license -l YOUR_LICENSE_KEY
```

Restart the viewer and open **Prepare CT & masks → Advanced settings**. Select the executable at the path printed by:

```bash
realpath .venv-totalseg/bin/TotalSegmentator
```

Select original **NIfTI CT files in Hounsfield units**, choose a results directory and GPU/CPU device, then start preparation. Heart structures and effusion extraction are enabled by default; deselect tasks you do not need. Model weights may download on first use.

Prepared scans are **208³ voxels at 1 mm**, normalized from **−200…+150 HU to 0…1**. Masks are aligned to the same grid. Multiple scans run sequentially. **Skip existing outputs** resumes validated completed steps; **Overwrite** reruns them. Original scans are preserved.

## 5. Install anomaly inference — optional

This uses another environment and needs the trained model package described below:

```bash
python3.12 -m venv .venv-inference
.venv-inference/bin/python -m pip install --upgrade pip
.venv-inference/bin/python -m pip install "torch==2.5.1+cu124" --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
.venv-inference/bin/python -m pip install "torch==2.5.1" "monai==1.4.0" "monai-generative==0.2.3" "SimpleITK>=2.3,<3" "numpy<2"
.venv-inference/bin/python -m pip check
.venv-inference/bin/python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The last line must report **CUDA available: True**. The interface field named **Training Python** also accepts this inference-only environment; no training is required.

### Get the trained files

Request the matching model package from the project author. Installing Python packages does not download the project's trained anomaly models. For each model you want to use, place its files alongside `Interface`, relative to the parent folder, as follows:

| File | Default location |
| --- | --- |
| Diffusion weights | `data/diffusion_training/<experiment>/best.pt` |
| Frozen autoencoder | `data/diffusion_inputs/<experiment>/frozen_autoencoder/best.pt` |
| Export manifest | `data/diffusion_inputs/<experiment>/conditioned_manifest.json` |
| Latent scaling | `data/diffusion_inputs/<experiment>/latent_scaling.json` |

For `combined_ldm_v1`, the manifest is named **`latent_manifest.json`** instead. Keep any additional supplied metadata and relative paths intact. Only matching checkpoint, autoencoder and export/scaling files work together; training datasets are not required.

### Configure and run

Load a prepared normalized CT and its prepared pericardium. Choose **Run anomaly detection → New run**, then select:

| Model | Experiment folder | Additional conditioning masks |
| --- | --- | --- |
| No masks | `combined_ldm_v1` | None |
| v1 | `combined_mask_conditioned_v1` | Seven heart masks |
| v2 | `combined_mask_conditioned_2020_2021_v2` | Seven heart masks |
| Heart + effusion masks | `combined_mask_effusion_2014_2019_v1` | Seven heart masks + effusion |

All models still require pericardium for error scoring. Effusion may be empty, but its file must exist when required.

Set **Training Python** to the path printed by:

```bash
echo "$PWD/.venv-inference/bin/python"
```

Keep the `.venv-inference/bin/python` path; do not replace it with the system Python it links to. Check the diffusion checkpoint, matching export folder and autoencoder fields; browse to their locations if automatic defaults differ. Settings are remembered separately for each model.

Choose a timestep **1–999** and seeds, then generate maps. Standard mode reconstructs the full CT. **Full reconstruction + effusion inpainting** uses the effusion model, inserts generated replacement tissue into that reconstruction and measures errors against the original CT; the replacement pass starts at 999.

## Everyday controls and saving

- **2D:** scroll through slices, right-drag to zoom, middle-drag to pan.
- **Layers:** select a row for settings; click its eye to show/hide it.
- **3D:** press **Build / refresh 3D**, then adjust threshold, opacity and clipping.
- **Results:** select generated maps or reopen a previous run without recalculating.
- **Scenes:** `Ctrl+S` saves images/settings into `.heartscene`; later saves overwrite it. `Ctrl+Shift+S` saves another copy; `Ctrl+O` loads one.

Preparation defaults to `Interface_Results/<case>/` inside that parent folder; anomaly runs normally sit inside that case's `anomaly/` folder. The interface shows the actual destination. Keep complete case folders when moving results.

## If something fails

- **Qt/xcb error:** check Step 2. For 3D, use X11/XWayland; try `QT_QPA_PLATFORM=xcb bash Interface/launch.sh`.
- **Unknown segmentation task:** verify TotalSegmentator 2.13.0 and the selected executable.
- **License or segmentation error:** inspect the case's segmentation log.
- **Model mismatch/missing mask:** verify the selected model's files and native prepared masks.
- **CUDA False/out of memory:** check the driver/environment or close other GPU applications.

Heatmaps are exploratory reconstruction differences, not disease probabilities or a validated diagnosis. These instructions describe the supplied Ubuntu interface; a complete fresh-machine GPU installation still needs local verification.

Installation references: [PyTorch versions](https://pytorch.org/get-started/previous-versions/) · [TotalSegmentator](https://github.com/wasserth/TotalSegmentator).
