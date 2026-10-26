# Heart CT — frozen-model anomaly maps

## Install the update

Close the running application. Extract this archive into:

~/Documents/Semesterarbeit_DiffusionModelling

Replace the files inside Interface when prompted. Keep your existing Interface/qt-libs directory and Python environments. This archive contains application files only; no scans, masks, environments or results are included. It includes the previous 3D clipping update.

The interface needs no new packages. Model inference uses your existing CUDA training Python environment with PyTorch, monai-generative, SimpleITK and NumPy; these do not need to be installed in .venv-interface.

Launch as before:

```bash
cd ~/Documents/Semesterarbeit_DiffusionModelling
bash Interface/launch.sh
```

## Save and load a scene

Use File → Save scene (Ctrl+S) to save the current setup. The first save asks for a `.heartscene` filename; subsequent Ctrl+S saves overwrite that same scene with your latest settings, without opening another dialog. Loading a scene also makes it the current save destination. Use File → Save scene as… (Ctrl+Shift+S) to choose a different filename and make that the current destination. Use File → Load scene… (Ctrl+O) to reopen a scene, including from the start screen. Opening a different CT clears the current scene filename so the next save asks for a new destination.

Scenes are self-contained: they embed the native CT, exact display volume, loaded mask, active error map and reconstruction. Available generated map choices and their matching reconstructions are included too, so original scan/result paths can be moved or removed. No model inference or segmentation is rerun when opening a scene.

Saved visualization settings include:

- CT window/level, mask visibility and opacity, heatmap palette/range/gamma/opacity/brightness, ROI and error-only display.
- Slice indices, physical geometry, zoom/pan for all 2D and comparison panels, and comparison orientation.
- 3D CT/surface visibility and opacity, renderer, crop/mask-exclusion settings, clipping position/axis/side, cut-slice/outline visibility, and full camera view/zoom/projection.
- Active tab, open/closed settings sections, separate sidebar offsets, and window size/maximized state.

Scene saving runs in the background and replaces the destination only after a successful complete write. Loading validates the embedded data and settings before replacing the current case. A saved built 3D scene is rebuilt and its camera restored; if 3D is unavailable on the destination machine, the image data and controls remain usable in 2D. Scene data keep their original native geometry for later inference. Embedded generated maps are available through the usual Anomaly detection map selector while the scene is open.

The scene contains medical image data and may be similar in size to the loaded volumes. Model checkpoints, Python environments and machine-specific inference setup remain separate; existing model selections are still remembered by the application. An original results directory is linked only when it still exists, while the embedded images and maps remain portable.

## Generate maps with your frozen models

1. Use Prepare Mask as before. After the normalized CT and pericardium mask load, click Run anomaly detection below the preparation result. For an already prepared case, open its normalized CT and matching mask, then expand Anomaly detection in the 2D sidebar.
2. Select Training Python from your existing training environment, normally `/home/fabianst/.venv/bin/python` or your project `.venv/bin/python`. Keep using `.venv-interface` for the viewer itself.
3. Select the frozen autoencoder checkpoint and matching diffusion `best.pt`. The default diffusion location is `data/diffusion_training/combined_ldm_v1/best.pt`.
4. Select the original latent export folder, normally `data/diffusion_inputs/combined_ldm_v1/latents`. It must contain `latent_manifest.json` and `latent_scaling.json`. The autoencoder path can be filled from the manifest if its field is empty. The original metadata are required to verify the exact model pair and scaling; no latent arrays are read for patient inference.
5. Choose Save results under. Inference settings defaults to noise timestep 250 and seeds 42, 123, 456; expand that section to use the same timestep/seeds as your validation experiment. These are reproducible starting settings, not an established optimal detection setting. Click Generate anomaly maps. Paths and inference settings are remembered.

The button is enabled only for a nonconstant normalized 208³ CT at 1 mm with a loaded binary mask. Raw HU scans must be prepared first. The original native prepared CT and mask are retained separately from the LPS display copy. Inference uses the native voxel ordering, spacing, origin and direction, never a screen-oriented or oblique display reformat.

The background process performs the same inference operations as `10_evaluate_pathological_cases.py`: load the frozen AE and saved diffusion inference weights (EMA when saved that way), verify AE SHA256, architecture, export signature, latent shape and scale; encode the AE posterior mean; multiply the raw latent by the saved scale exactly once; add seeded noise; run every DDIM step from the selected timestep down to zero using the saved 1000-step scheduler and eta 0; divide by the scale exactly once before AE decoding. Both models use eval/inference mode with gradients disabled. No training or checkpoint changes occur. Recognized IRM IDs use the same per-patient seed hash as script 10; unnamed scans use a stable image-content ID.

On completion, the diffusion mean reconstruction becomes available in Reconstruction comparison, and the full mean absolute error map overlays the original CT. This score is the average of individual seeds' absolute residuals, rather than the absolute residual of the averaged reconstruction. In 3D, the existing mask-exclusion toggle can filter the full map. Generated maps in the Anomaly detection section switches between full diffusion error, pericardium-only diffusion error, AE baseline error and pericardium seed variability, with the corresponding reconstruction loaded for comparison. Seed variability is descriptive, not calibrated uncertainty.

Progress follows actual reverse steps. Cancel stops the separate inference process and retains partial files; failures preserve the currently displayed scan and overlays. Open results opens the current inference folder. You can rerun with different settings; every run has a new timestamp/unique ID.

Default anomaly results location:

`Interface_Results/anomaly/<timestamp>_<unique-id>/`

- `inputs/`: snapshots of the native prepared CT and its mask.
- `outputs/mean_reconstruction.nii.gz`: average diffusion reconstruction.
- `outputs/mean_absolute_error.nii.gz`: full-volume mean absolute residual across seeds.
- `outputs/mean_absolute_error_pericardium.nii.gz`: the same score restricted to the full pericardium, including its boundary.
- `outputs/autoencoder_only_reconstruction.nii.gz`, `autoencoder_only_error.nii.gz`, `autoencoder_only_error_pericardium.nii.gz`: AE-only comparison.
- `outputs/seed_variability_std_pericardium.nii.gz`: population standard deviation across seed reconstructions inside the mask.
- `outputs/run_report.json`, `run.json`, `inference.log`: model hashes, settings, native geometry, source hashes, status, metrics, generated paths and processing log.

These are exploratory reconstruction-error maps, not disease probabilities or automatic diagnoses. No validation-reference threshold is silently applied. The viewer allows inspection of known training/validation/test cases and records recognized split membership; an interactive viewer run is not a held-out detection evaluation. Existing cohort evaluation scripts and source scans are unchanged.

## CT + reconstruction error

1. Open NIfTI and select the original prepared normalized CT (the model input).
2. Click Import error map in the top bar and select its error NIfTI. It overlays the CT in all three slice planes.
3. In the left sidebar, adjust the lower error threshold, color maximum, palette, gamma and heatmap opacity. Auto range uses the 75th–99.5th percentiles of positive error values in the selected region; Hotspots uses the 95th–99.9th percentiles. These set only the display range, preserving the imported values.
4. Select 3D volume and Build / refresh 3D. Use independent CT and heatmap opacity/visibility. Adjust the CT intensity minimum/maximum separately from the error threshold/color maximum. Lower CT opacity helps reveal interior errors. Error color/range and region are shared between 2D and 3D; visibility and opacity are separate.
5. Enable Clip interior for a combined CT/error cross-section. The cut follows both components. Camera presets, reverse side, surface opacity and mask cropping remain available. Renderer and focus changes require Build / refresh; color, range and opacity update immediately.

Build / refresh 3D stays fixed above the scrolling sidebar, so it remains available at every scroll position. In the 3D reconstruction-error settings, Heatmap brightness ranges from 25% to 400% (100% preserves the original palette). It brightens error colors immediately in the volume, cut slice and 3D legend, independently of CT appearance, heatmap opacity and threshold. It changes display colors only; stored error values and the 2D palette stay unchanged.

For normalized inputs, the initial error region is CT foreground (>0), excluding the masked-out background. Choose Whole volume to include all scores, or import a matching pericardium mask and select Pericardium mask. In 3D settings → Focus region, Exclude errors outside mask is enabled by default. Its status text explicitly states whether outside-mask errors are included or excluded. Toggling it updates the existing 3D volume and cut slice immediately, independently of CT inside mask only. The slice overlay follows the explicit Show errors inside selection.

Crop near mask still limits both 3D components to a padded mask bounding box. To inspect all outside-mask errors, disable Exclude errors outside mask, choose Whole volume in Show errors inside, disable Crop near mask, then Build / refresh 3D. The error exclusion toggle is disabled when no mask is loaded.

Inferno, Magma and Turbo palettes are available. Values at or below the lower threshold, including zero, are transparent; values above the color maximum saturate. Signed error maps display absolute magnitude with a note in the controls. Reconstruction error is displayed as its native scalar units, not HU. Imported maps are displayed as supplied; frozen-model generation is available through the separate Run anomaly detection action. No diagnostic classification is computed.

Optional: Import reconstruction in the 2D sidebar adds a Reconstruction comparison tab showing original, reconstruction and original + error. Navigation is linked across these three panels, with an axial/coronal/sagittal selector. All use the same CT window and level.

Scalar NIfTI images must be finite and three-dimensional. Imports are aligned to the CT's physical display grid with linear interpolation when needed, including orientation differences. Non-overlapping images are rejected; partial coverage is reported and uncovered voxels are displayed as zero. This aligns image geometry; it does not register different patients or scans. The import always uses the currently loaded original CT as its reference. Loading a different CT clears the old error, reconstruction and mask. Imported source files are never rewritten.

The 3D display samples at most 256 points per axis. CT and error share one two-component volume and the same physical sampling/crop, preventing depth ordering errors from separately stacked volumes. CT can use grayscale or warm tissue coloring. A scalar legend shows the current error range.

## Start screen

The start screen contains three large clickable cards:

- Open NIfTI: select a CT volume (.nii or .nii.gz).
- Open DICOM: choose the directory directly containing a CT series and select the desired series.
- Prepare Mask: select a raw CT NIfTI, the TotalSegmentator executable and a results directory, then generate the pericardium mask and prepared CT.

Choosing a card opens its selection flow and leads to the workspace. Cancelling returns to the start screen. Home returns to the cards. After a scan is loaded, Back to viewer appears on Home and returns to the same scan, mask, slice positions, window settings and 3D view within this session. Keyboard Tab and Space can be used to select cards.

## Saved results

In Prepare Mask, enable **Also extract pericardial effusion** to run the additional
TotalSegmentator `pleural_pericard_effusion` task on the original HU scan. Its model
may download on first use. The checkbox is remembered for later preparations.
This saves a separate binary `pericardial_effusion` label; the pericardium mask
continues to control CT preparation and anomaly inference.

Two extra files appear in the same run folder:

- `<scan>_pericardial_effusion.nii.gz`: original-resolution prediction, retaining its full field of view.
- `prepared/<scan>/<scan>_pericardial_effusion_prepared.nii.gz`: nearest-neighbor copy on the exact prepared CT grid (208³ at 1 mm), without dilation or intersection with the pericardium mask. Predictions outside this crop remain in the original-resolution file.

The result panel reports voxel counts and the prepared mask path. Empty predictions
are saved and explicitly reported as “no effusion voxels predicted”. Additional
task output and logs are in `effusion_segmentation/` and `effusion_segmentation.log`;
`run.json` records both commands and output paths. Failure or cancellation retains
the already prepared CT and pericardium files in the run folder, with the failed or
cancelled status recorded. The viewer keeps the pericardium as its active mask.

The preparation dialog's Save results under field controls the destination. Its default is:

~/Documents/Semesterarbeit_DiffusionModelling/Interface_Results

Each run creates a fresh directory named <scan>_<timestamp>_<unique-id>. Inside it:

- <scan>_pericardium.nii.gz: full-size binary pericardium mask.
- prepared/<scan>/CT_<scan>_cardiac_208x208x208_1p0mm_HU.nii.gz: CT crop in HU.
- prepared/<scan>/CT_<scan>_cardiac_208x208x208_1p0mm_masked_normalized.nii.gz: model input.
- prepared/<scan>/pericardium_<scan>_cardiac_208x208x208_1p0mm.nii.gz: matching cropped mask.
- segmentation/: TotalSegmentator results; segmentation.log and run.json retain the run information.

After successful preparation, Open results opens the exact run directory in the file manager. Hover over the result path to read it in full. If you selected another destination in the dialog, that location is used instead of the default.

## Animated preparation preview

During Prepare Mask, the workspace displays a 3D visualization of the original CT. It uses a true inclusive display threshold of -100 to 200 HU: voxels outside that band are transparent. The CT rotates about its physical Z axis and a cyan grid plane sweeps through it, while actual stage messages and elapsed time remain visible. Pause animation pauses the visual effect without pausing processing.

The preview is a small display copy, typically capped at 144 samples per axis before oblique reformatting, generated from the raw CT already in memory. It is independent of the -200 to 150 HU training normalization. It runs at a limited frame rate and releases its rendering resources on success, failure, cancellation or window close. On success the prepared CT and mask appear automatically. If preview creation fails, preparation continues and the reason appears in the log.

The scanner effect is decorative; it does not show live segmentation accuracy or completion percentage. Actual processing stage messages are separate.

## Workspace

- A light application shell surrounds dark medical image panels.
- The left sidebar groups settings into compact fold-out sections. Click a section's arrow or title to open or close it; closing a section preserves its values and active effects. Unused sections start closed. Importing an error map opens the heatmap section, and importing a 2D mask opens its mask controls. Detailed heatmap controls are inside Color & error range.
- Build / refresh 3D stays pinned above the sidebar while sections scroll. Numeric fields, closed dropdowns and sliders pass mouse-wheel and trackpad scrolling to the surrounding panel, even if focused; edit them by typing, dragging, clicking their arrows or using keyboard arrows. Scrolling directly over the CT images still navigates slices.
- Numeric inputs trim trailing zeros without reducing their configured precision: 0.01 is shown as 0.01 rather than 0.010000. Typed numeric changes apply on Enter or when leaving the field, allowing a decimal value to be entered completely before the display updates.
- In each 2D image, hold the right mouse button and drag up/down to zoom around the pointer. Hold the middle mouse button and drag to pan. Scroll still changes the slice. Zoom/pan stays in place while changing slices, display range or overlays; CT, mask and heatmap share the same view transform. Double right-click resets that image, or use CT display → Reset zoom & pan to reset all slice/comparison panels.
- CT display → Show CT image can be switched off for heatmap-only inspection. It hides the CT and green mask overlay in the three slice views and in the comparison's error panel; the two comparison references remain visible. Error heatmap visibility/opacity remain independently adjustable. A newly loaded CT starts visible.
- Each slice reports its voxel index and physical position in millimetres: axial Z, coronal Y, sagittal X. Positions are voxel-centre LPS coordinates from the display image origin and spacing, including the original physical offset. The comparison panels use the same geometry.
- Settings scroll positions are remembered separately for 2D slices, 3D volume and Reconstruction comparison. Switching tabs restores each tab's own offset after its sections and the fixed 3D toolbar have finished laying out; switching Home and back retains the current position.
- 2D slices: select a window preset or change level/width; import the corresponding 0/1 pericardium mask and change overlay opacity or visibility.
- 3D volume: click Build / refresh 3D, then use the sidebar for CT/surface visibility, opacity, rendering range, focus, camera and clipping.
- Enable Clip interior and move its slider to cut into the volume. Show cut slice displays the cross-section; Plane outline marks the cutting plane. Reverse side retains the other half.
- Preparation status and logs appear below the viewer during processing. Show log / Hide log expands or collapses the log. Cancel stops segmentation; an already-started preparation finishes safely.
- Long filenames and result paths shorten to fit the window; hover to read the complete text.
- The window supports layouts down to 1024×720. Vector icons and sliders scale with the desktop display.

## Startup compatibility

The launcher now initializes Qt before importing the imaging and viewer libraries. It uses PySide6's bundled plugin directory, the built-in Fusion style and the generic platform theme for this process. Your local xcb libraries are retained. Direct launches of ct_viewer.py use the same startup code.

Fault tracebacks are enabled automatically. Startup prints three checkpoints: Initializing Qt, Qt ready, and Viewer ready. If it still fails, paste these checkpoints and the traceback.

An optional isolated Qt check is available:

```bash
bash Interface/launch.sh --check-qt
```

It displays a small test window for one second and exits, without importing the viewer or processing libraries.

## Processing and compatibility

Saved results retain the existing 208³, 1 mm training settings, HU range, mask buffer and native orientation. Optional effusion extraction adds an independent second segmentation task. The existing Qt workaround, saved TotalSegmentator executable path and results directory are retained.

TotalSegmentator continues to run from its own environment. Frozen-model inference runs in the selected training environment through a separate process; PyTorch is not imported into the GUI. The 3D renderer now supports combined CT/error display while retaining the mask surface, physical camera views and clipping controls.

The demo remains available from the terminal:

```bash
bash Interface/launch.sh --demo
```

## Verification

Visually checked the start screen, viewer, settings sidebar and preparation dialog at 1440×900 and 1024×720. Tested the three card routes, cancellation, real background NIfTI/DICOM/mask loading with synthetic data, mask visibility/opacity, tab/sidebar switching, and preparation result loading with a simulated processing result.

The test environment has no desktop X11 session. Native graphics embedding and GPU segmentation keep the same environment requirements as the working previous version.

Startup checks: isolated Qt initialization, full viewer startup, and direct-script startup passed using Qt's offscreen platform, including with deliberately invalid inherited plugin/theme settings. The workstation X11 crash cannot be reproduced in this headless environment; this compatibility update needs verification on that workstation.

Navigation/preview verification: Home/resume preserves the scan, mask, slice and window level; Open results targets the completed run; the preview retains only -100..200 HU, has bounded resolution, rotates around Z, moves its scanner plane, supports pause and releases resources on success/failure/cancellation. Scene rendering was checked offscreen. An end-to-end preparation test used a simulated TotalSegmentator executable with real image preprocessing and saving; original CT bytes remained unchanged.

Effusion verification: exercised both segmentation commands with a simulated executable and real preprocessing/saving. Checked exact prepared-grid alignment with native direction/origin/spacing, binary nearest-neighbor resampling without dilation or pericardium intersection, unchanged standard preparation outputs, empty predictions, failure/cancellation retention, remembered checkbox and result paths. The actual TotalSegmentator effusion model still needs a run on the workstation.

Reconstruction-error update verification: tested the supplied 208³ normalized CT, error and reconstruction with their physical orientations; all slice planes, linked comparison, signed/zero/non-finite/non-overlapping maps, threshold/opacity controls, ROI, removal and new-case reset. Combined-volume scenes rendered offscreen with both GPU and CPU VTK mappers, including CT-only/error-only views, clipped heatmap slices and mask cropping. Native Qt/VTK desktop embedding still requires the workstation display.

Frozen-inference integration verification: real background process execution with synthetic output fixtures, native-vs-display orientation, exact original input preservation, settings persistence, map/reconstruction loading and switching, failure recovery and cancellation. Numerical tests used real CPU tensors with lightweight model/scheduler test doubles to check single scaling/unscaling, full reverse-chain execution, seed-averaged MAE, population standard deviation and output geometry. Checkpoint provenance mismatches were rejected in fixtures. The user's trained checkpoints and CUDA GPU are not available in the test environment; real trained-model inference must be verified on the workstation.

Slice-navigation update verification: real Qt mouse events in axial/coronal/sagittal panels, right-drag pointer-centred zoom, middle-drag pan, preserved transforms across slice/style changes, aligned CT/mask/error layers, heatmap-only visibility and reset. Checked physical positions against SimpleITK voxel-centre transforms, including a flipped source direction and anisotropic spacing. Confirmed independent 2D/3D/comparison sidebar offsets, collapsed-page return, rapid switches and Home/resume. Frozen-inference GUI integration and scroll-safe controls remained functional.

Scene verification: background save/load round-trips preserve exact native and display voxels, geometry, mask/error/reconstruction, heatmap/CT controls, slice transforms, all panel states and offsets, and 3D camera/clipping. Tested deletion of original generated files, re-saving/reopening an already-loaded scene, CT-only scenes, corrupt/unsafe scene rejection without replacing the case, and atomic-write failure preserving an existing scene. Imaging/model preprocessing remains unchanged.
