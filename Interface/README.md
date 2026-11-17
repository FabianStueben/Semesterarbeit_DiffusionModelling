# Heart CT — cardiac anatomy and anomaly maps

## Install the update

Close the running application. Extract this archive into:

~/Documents/Semesterarbeit_DiffusionModelling

Replace the files inside Interface when prompted. Keep your existing Interface/qt-libs directory and Python environments. This archive contains application files only; no scans, masks, environments or results are included. It includes the previous 3D clipping update.

The interface needs no new packages. Model inference uses your existing CUDA training Python environment with PyTorch, monai-generative, SimpleITK and NumPy; these do not need to be installed in .venv-interface.

## Preparation setup

The application uses the approved white anatomical-heart mark with a red anomaly
hotspot on a blue rounded tile, on Home, window branding and workspace/preparation
headers. The bundled image asset requires no new package. Pericardium has its own
vector icon: a gray heart inside a larger red heart outline, with no ECG trace.
It appears in preparation, the layer list and pericardium import controls.

Prepare CT & masks opens its own full page in the main window. It does not open a
modal over the CT viewer. Scans & destination contains a NIfTI drop area, Select
scans, a removable scan list, Edit queue, output location and Reuse/Overwrite
controls. Advanced settings contains the TotalSegmentator executable, GPU/CPU and
license information. The Start preparation action/count stays pinned while the
body scrolls on smaller windows. Back returns to Home or the previous viewer,
retaining the loaded case and the setup draft.

Heart structures uses a four-part heart outline with curved separations, retaining
the same 2D line style. Heart structures and Pericardial effusion each have exactly
one Prepare for anomaly detection checkbox, both selected by default. Each box
directly includes or skips its segmentation task: clear heart structures to skip
all seven heart masks, or clear effusion to skip its extraction/alignment. The other
selection is unchanged. Unchecked sections show Not selected; no additional
inclusion checkbox appears. The pipeline rejects requests that mark a mask
required but disable its extraction.
Empty effusion predictions remain valid and are saved on both grids. Missing
masks are generated while validated CT/pericardium/heart outputs are reused.

Start opens a separate processing page containing the preview, progress, log and
cancel controls. The workspace appears when the prepared result loads. Errors or
cancellation keep the processing page/log available with Back to setup; successful
batch cases remain available through Batch queue / results.

The anomaly dialog offers v1 and v2, both conditioned on seven heart masks,
and Heart + effusion masks, conditioned on eight masks. Each uses its
own matching checkpoint, frozen autoencoder, manifest and latent scaling.

## Layers and inspector

The workspace now follows the Layers + inspector design. The five pinned rows are
CT volume, Error map, Heart parts, Pericardial effusion and Pericardium. Select a row to see only that
layer's controls; its eye button controls visibility in the current 2D or 3D view.
Use the + button or top Import menu to load a layer. Open scan offers NIfTI and
DICOM, Prepare starts the existing preparation workflow, and Save scene uses the
same current file as Ctrl+S. The short scan heading retains the complete original
filename internally; hover it or use the information button for full details.

Drag the thin handle to the right of the sidebar to resize it (264–480 px, bounded
to keep the image view usable). Layer rows and Run anomaly detection remain pinned
while only the selected inspector scrolls. In 3D, Build / refresh 3D also stays
pinned. View tools contains clipping, focus/mask exclusion, camera and renderer
settings. Results contains reconstruction import and the generated-map selector.
Selections and scroll offsets are retained per layer and view, including the
comparison tab. The new scene files retain the sidebar width and inspector state;
older scenes remain supported.

Opacity values are editable alongside their sliders. Thresholds and color maxima
show three significant digits while idle, expanding to full available precision
for editing. Focusing a number or saving a scene does not round its stored value.
Full precision is also available in tooltips. Wheel/trackpad movement over fields,
sliders and closed dropdowns continues to scroll the inspector without changing
values. Existing CT preparation, model inputs, anomaly history and inference are
unchanged.

### Heatmap palettes

The primary swatches are Inferno, Viridis, Cyan and Custom. More contains Cividis,
Turbo and the legacy Magma palette. Region buttons select Whole CT, Foreground or
the pericardium Mask; Mask is disabled until a mask is loaded. Auto range and
Hotspots still change display thresholds only.

Under Advanced settings, adjust gamma, reverse colors, or change low-error opacity
independently of overall opacity. Custom gradients support 2–8 stops. Select a stop
and use Stop color…; drag an interior stop or edit its fractional position. Endpoint
positions stay at 0 and 1. Add stop inserts a stop in the largest gap; Remove stop
removes an interior stop. Editing a gradient selects Custom automatically. Reversal
affects colors, preserving which values the opacity and threshold suppress.

Save preset… stores the palette, stops, direction and low-error opacity for later
use through Load preset…. Reusing a preset name replaces that color preset. These
presets do not change the data-specific threshold or color maximum. Scenes embed
their own complete palette settings, so custom gradients also travel with a scene.
All palettes use the same color sampling in 2D slices, 3D volume, cut slices and
legends. 3D brightness remains a separate display-only adjustment. Stored CT/error
values and anomaly calculations do not change.

## Prepare multiple CT scans

1. Open **Prepare CT & masks** and click **Select scans…**. Select several original CT
   NIfTI files with Ctrl/Shift, or drag them into the drop area. The list shows the selected scans.
2. Use **Edit queue…** to review full paths, add more files, add all NIfTI files
   directly in a folder, or remove selected entries. Folder addition is not recursive;
   review the queue and remove masks, reconstructions and already prepared scans.
   Duplicate paths are removed. Different scans with the same filename are rejected
   before processing; rename them to distinct case names first.
3. Choose a common parent results directory and the usual GPU/CPU, Skip/Overwrite,
   required heart/effusion-mask settings. These settings apply to each
   scan. Click **Start preparation · N scans**. A single selected scan keeps the original
   single-case workflow.
4. Cases run sequentially, with one TotalSegmentator process at a time in this queue.
   The progress bar counts finished cases; the case name and log identify the active
   scan. The rotating/scanning preview switches to each new CT. A failed scan is
   recorded and the next case continues; no modal error interrupts individual failures.
5. **Batch queue / results…** opens the status table during processing. At completion
   it opens automatically and the last successfully prepared case loads in the viewer.
   Select any successful/reused row and click **Open selected case** to load its CT,
   pericardium, heart parts and optional effusion without repeating preparation.
   The results dialog also opens each case's folder and the batch report folder.

**Cancel** stops the active segmentation process and prevents remaining cases from
starting. Completed outputs are kept. The cancelled case and not-started cases are
listed separately. To retry, select the same sources again with Skip existing outputs;
completed steps will be reused. Closing the results window does not stop preparation;
reopen it with Batch queue / results. Anomaly inference is still started separately.

Each case keeps its own existing/new case folder and CT-specific mask names. Batch
status and errors are saved after every case to:

`Interface_Results/batches/<timestamp>_<unique-id>/batch_report.json`

`Interface_Results/batches/<timestamp>_<unique-id>/batch_report.csv`

Reports include source paths, IRM IDs when present, status, case folders and error
messages. JSON also includes preparation settings and output metadata. Statuses are
pending, running, completed, reused, failed, cancelled and not_started. Batch reports
contain metadata only; CT image arrays are not accumulated in the queue. If every
case fails or is stopped before completion, the previously displayed case remains.

Batch verification: tested real preprocessing and file saving with a simulated
TotalSegmentator executable, sequential execution, failure continuation, per-case
JSON/CSV records, cancellation within/between cases and through the actual Cancel
button, cached reuse without an executable, duplicate/colliding filenames, queue
editing, real Qt worker/viewer routing, direct loading of another completed case,
all-failed preservation of the current viewer, 1024×720 layout and single-case
compatibility. The queue test substitutes preview rendering to run headlessly;
the existing native rendering implementation is unchanged.

## Reuse or overwrite preparation results

Mask files now include the original CT filename (without `.nii`/`.nii.gz`), for example:

- `heart_myocardium_IRM_14-1215_OVERVIEW_1_5_B31S.nii.gz`
- `heart_myocardium_prepared_IRM_14-1215_OVERVIEW_1_5_B31S.nii.gz`
- `aorta_prepared_IRM_14-1215_OVERVIEW_1_5_B31S.nii.gz`
- `pericardial_effusion_prepared_IRM_14-1215_OVERVIEW_1_5_B31S.nii.gz`

The `prepared` marker distinguishes cropped-grid masks from original-resolution
masks even when copied out of their folders. Existing prepared pericardium filenames
already include the CT name and crop/spacing information and keep that format.
On the next preparation, old generic or scan-first mask names inside the verified
case folder are renamed to the new convention without rerunning segmentation or
rewriting their pixel data. `run.json` is updated to the current paths. Files already
open in saved scenes remain embedded and usable; external scripts referencing the
old filenames should use the updated paths. Duplicate legacy files are left intact
if the new destination filename already exists.

Mask-validation crash fix: foreground checks now retain the owning SimpleITK image
while NumPy reads its buffer. This fixes the segmentation fault that occurred after
saving large TotalSegmentator predictions, in both trunk/pericardium and heart-part
tasks, and in the equivalent cached-mask check. The old expression was reproduced
crashing in an isolated process with a synthetic 512×512×256 mask. Regression tests
exercise large nonempty/empty masks, fresh and cached background preparation,
cavity-only mask saving/recovery, seven heart-part outputs and recoverable empty-mask
errors. Segmentation itself is simulated; validation, NIfTI saving, resampling and
Qt worker loading use the real application code.

In Prepare CT & masks, **Existing outputs** offers two modes:

- **Skip existing outputs** (default): reuse completed preparation and segmentation
  steps. For example, if the CT and pericardium already exist and you now select
  heart parts, only the missing heart segmentation runs. Existing selected effusion
  and heart masks are also reused. This mode is the default each time the dialog opens.
- **Overwrite existing outputs**: rerun pericardium segmentation and CT preparation,
  plus the optional effusion/heart tasks you select, replacing their outputs in the
  same case folder. Unselected optional tasks are not rerun. The original input CT
  is never replaced.

New cases use `Save results under/<original CT filename without .nii.gz>/`. If no
such folder exists, the application looks for its older timestamped run folders
with a matching source CT in `run.json` and reuses the newest matching folder in
place. You can also select an existing run folder itself as the results directory.
Older records whose absolute output paths are stale after moving the folder are
resolved using the files in the current case folder.

Reuse validates readable image data, binary labels and physical grids. The base
crop is checked against the input CT, normalization and available pericardium.
Existing prepared CT/pericardium files can be reused even if the original-resolution
pericardium is no longer present. Source CT contents are recorded by SHA256 to
prevent mixing a different scan into a case with the same name. If this identity
check fails, choose a different results directory.

Missing/corrupt/outdated prepared files are rebuilt from existing native masks
without rerunning TotalSegmentator. If one native heart-part mask is missing, the
heart task runs again but its other valid native masks are kept in Skip mode.
Derived masks are checked against their current native masks and CT grid before
reuse; they are realigned when needed. A wholly cached run does not need a working
TotalSegmentator executable. Existing files that are reused keep their contents
and modification times.

The log identifies reused steps with `SKIP:` and records generated/aligned outputs.
`run.json` records the current policy and per-step actions; earlier reports are kept
in `history/`. Segmentation runs in a temporary task folder and only validated
successful predictions replace existing masks. Failure/cancellation leaves the
previous complete prediction for that task intact and retains completed earlier
steps. Retry in Skip mode to resume. Only one preparation process can modify a case
folder at a time.

## Prepare and inspect heart parts

1. Open **Prepare CT & masks** and select an original CT NIfTI in HU as usual.
2. Both mask sections have their own **Prepare for anomaly detection** checkbox,
   checked by default. Heart structures runs `heartchambers_highres`; effusion
   runs `pleural_pericard_effusion`. Clear the effusion checkbox to leave out that
   task without affecting required heart masks. Clearing the heart checkbox
   directly skips all seven heart masks; no second inclusion control appears.
   Inference is started separately.
3. This task needs a TotalSegmentator license configured in that environment.
   Free academic licenses are available at https://backend.totalsegmentator.com/license-academic/.
   Follow the license setup instructions provided by TotalSegmentator. Model weights
   may download on first use. A missing license/task or failed prediction appears
   in the processing log; completed CT/pericardium files remain in the run folder.
4. On success, colored masks load automatically. Select **Heart parts** in the
   layer list in 2D or 3D. Each checkbox has a color swatch and toggles one part:
   myocardium, left/right atria, left/right ventricles, aorta and pulmonary artery.
   Hover a part to see its volume on the currently loaded CT grid. Empty labels
   are identified in the tooltip.
5. **2D:** use Show colored overlays and Overlay opacity. The masks follow slice
   navigation, physical spacing and zoom/pan. They remain visible if Show CT image
   is disabled, allowing inspection of the parts alone. Heatmaps have their own
   visibility and draw above the anatomy overlays.
6. **3D:** select 3D volume and click **Build / refresh 3D**. Show heart-part surfaces
   and Parts opacity work independently of CT and pericardium visibility/opacity.
   Use Hide all then select individual parts to inspect inner chambers. The existing
   clipping plane cuts all heart-part surfaces. Toggling parts and opacity updates
   immediately without resetting the camera. Renderer/focus changes still use Build.

Individual part selection is shared across 2D and 3D; overall visibility and opacity
are separate. The colored parts do not replace the pericardium mask used for CT
preparation, anomaly inference, or error exclusion. The 3D crop limits surfaces to
the same preview region as the CT. Disable Crop near mask and rebuild to inspect
vessel sections elsewhere within the loaded CT crop.

For already segmented cases, load the corresponding CT, select Heart parts,
and choose **Import heart masks…**. Select the directory directly containing
named binary files such as `myocardium.nii.gz`, `atrium_left.nii.gz`, etc. `.nii` also
works. Model versions that save `heart_myocardium.nii.gz`, `heart_atrium_left.nii.gz`,
`heart_ventricle_left.nii.gz`, `heart_atrium_right.nii.gz` and
`heart_ventricle_right.nii.gz` are supported too. Aorta and pulmonary artery keep
their usual names. Either naming format (or a mixture) works in preparation,
cached native outputs and folder imports. New outputs use the scan-suffixed names
above. If an imported folder contains several scans, the interface asks which CT
name to load and only uses masks for that name. It never fills in missing parts from
another named scan or from ambiguous generic files in that shared folder. A subset
of the named parts can be imported. Files are physically aligned
using nearest-neighbor resampling; mismatched/nonbinary files are rejected. This
does not register different scans. Import replaces the currently loaded anatomy
layer set. The regular Import mask action remains for the binary pericardium.

Each preparation run additionally saves:

- `heartchambers_segmentation/heart_<part>_<scan>.nii.gz`: original-resolution myocardium/chamber masks; vessels use `aorta_<scan>.nii.gz` and `pulmonary_artery_<scan>.nii.gz`.
- `prepared/<scan>/heartchambers_highres/heart_<part>_prepared_<scan>.nii.gz`: seven separate binary masks (vessel names have no `heart_` prefix)
  on the exact 208³, 1 mm prepared CT grid, retaining its native direction and origin.
- `heartchambers_segmentation.log`: the additional task log.
- `run.json`: task command, individual output paths, voxel counts and volumes.

Masks are neither dilated nor intersected with the pericardium. Vessel portions
outside the prepared CT crop remain available in the original-resolution masks.
The standard CT normalization, mask buffering and pericardium outputs are unchanged.
All-empty/missing/invalid heart results fail explicitly; no geometry repair or
substitution with another task is attempted.

Scenes embed the loaded anatomy arrays, colors (fixed per part), part selection,
2D/3D visibility and opacity, and open/closed anatomy sections. They can be reopened
without the original segmentation folders. Existing scenes without anatomy still
load. Native heart masks are also embedded for the new model's inference.
This update does not retrain models.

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

1. Open a prepared normalized 208³ CT at 1 mm and its prepared pericardium. Use
   Prepare CT & masks to generate the other masks, or import the matching prepared
   heart-parts/effusion masks for this CT. Pericardium is used for scoring in every
   model. Both v1 and v2 require the seven heart masks.
2. Run anomaly detection opens this CT's saved runs. **Run type** distinguishes
   standard reconstruction from effusion inpainting. The **Model** column replaces
   Epoch; Checkpoint shows its short hash. Model names and experiment folder names
   distinguish runs, including previous runs whose reports recorded the checkpoint
   path or structures. Unknown legacy models are labelled as unknown rather than
   inferred from an epoch. Viewing saved results needs no CUDA or complete mask set.
3. Choose New run… and select the model. New installations default to the effusion
   model; your last accepted choice is remembered. Missing, empty or misaligned
   required masks are reported before running. Heart masks must be nonempty;
   **effusion may be empty but must exist**. Overlay visibility does not affect inputs.
4. Use Training Python from your existing CUDA training environment (normally
   `/home/fabianst/.venv/bin/python`); keep `.venv-interface` for the viewer. Each
   choice restores its own checkpoint, export folder and frozen AE paths. The AE
   path comes from the matching export manifest. Browsing to another export updates
   the AE field; a relocated AE is accepted only when its SHA256 matches.
5. Generate anomaly maps. The inference section defaults to timestep 250 and seeds
   42, 123, 456. The trained scheduler has 1000 levels (allowed starting levels
   1–999). Every run gets a separate model-named timestamped folder in this CT's
   anomaly folder. Same-timestep runs from different models stay distinguishable.

The central registry is `Interface/model_profiles.py`. All checkpoint defaults are
`data/diffusion_training/<experiment>/best.pt`; matching exports default to
`data/diffusion_inputs/<experiment>/`.
When available, the trainer's `run_config.json` supplies its recorded latent folder.

| Model choice | Experiment folder | Diffusion inputs | Conditioning |
| --- | --- | --- | --- |
| v1 | `combined_mask_conditioned_v1` | 11 | CT latent + 7 heart masks |
| v2 | `combined_mask_conditioned_2020_2021_v2` | 11 | CT latent + 7 heart masks |
| Heart + effusion masks | `combined_mask_effusion_2014_2019_v1` | 12 | CT latent + 7 heart masks + effusion last |

All three choices use `conditioned_manifest.json` and `latent_scaling.json` from
that experiment's export. v1 and v2 both require eleven model input channels;
the effusion model requires twelve. Checkpoint, channel order, frozen AE and
scaling checks reject mismatched files. No training arrays are needed for inference.
Saved v1/v2 results are labelled by their known experiment folder, including old
reports that used the generic Heart masks label. The former misidentified
No mask conditioning choice now maps to v1; its incorrect four-channel defaults
are not restored.

The run/history button remains available for eligible CTs even if masks are
missing, so you can view old results or choose a model with fewer requirements.
Generating a run validates exactly the selected requirements; a missing mask is
never substituted by an invented zero mask. Use masks from the same CT: geometry
checks alone cannot prove patient identity.

The native prepared CT and heart masks are retained separately from the LPS display copy. Inference never uses a screen-oriented or oblique display reformat. Scene saves now also embed native heart masks; reopening a new scene preserves them for inference without the original mask folders. Older scenes containing only display masks support inference if their display and native grids are identical; otherwise reimport the prepared heart masks.

Seven-mask conditioning matches scripts 7d/8b and 9b/10: mean occupancy of each 4³ block produces seven 52³ channels, with the same float16-to-float32 round trip. Channel order is myocardium, left atrium, left ventricle, right atrium, right ventricle, aorta, pulmonary artery. These seven unchanged channels concatenate with the four noisy CT latent channels at every denoising step (11 inputs, four predicted-noise outputs). Masks are not intersected with the pericardium. Part visibility, opacity, CT windows and 3D clipping affect visualization only. The effusion model matches 7f/8c and appends pericardial_effusion as channel eight (12 diffusion inputs). Only selected masks are copied into run inputs and sent to inference; masks stay clean, unscaled and unchanged during denoising.

The background process performs the same inference operations as `10_evaluate_pathological_cases.py`: load the frozen AE and saved diffusion inference weights (EMA when saved that way), verify AE SHA256, architecture, export signature, latent shape and scale; encode the AE posterior mean; multiply the raw latent by the saved scale exactly once; add seeded noise; run every DDIM step from the selected timestep down to zero using the saved 1000-step scheduler and eta 0; divide by the scale exactly once before AE decoding. Both models use eval/inference mode with gradients disabled. No training or checkpoint changes occur. Recognized IRM IDs use the same per-patient seed hash as script 10; unnamed scans use a stable image-content ID.

The completion panel, comparison tab and log identify the model and timestep; reports retain checkpoint epochs/hashes for provenance.

The Reconstruction comparison tab displays the run's noise timestep, seeds and model name above the linked slices. This information follows the selected run and survives scene saving/loading. Selecting the AE baseline explicitly identifies it as having no diffusion steps, with its parent run's timestep. A manually imported reconstruction without run metadata shows “timestep unknown” rather than retaining an earlier run's value.

On completion or when opening a saved anomaly run, the diffusion mean reconstruction becomes available in Reconstruction comparison, and Diffusion error · pericardium is selected and loaded by default. The full error map remains available in Generated maps. This score is the average of individual seeds' absolute residuals, rather than the absolute residual of the averaged reconstruction. In 3D, the existing mask-exclusion toggle can filter the full map. Generated maps in the Anomaly detection section switches between full diffusion error, pericardium-only diffusion error, AE baseline error and pericardium seed variability, with the corresponding reconstruction loaded for comparison. Seed variability is descriptive, not calibrated uncertainty.

Progress follows actual reverse steps. Cancel stops the separate inference process and retains partial files; failures preserve the currently displayed scan and overlays. Open results opens the current inference folder. You can rerun with different settings; every run has a new timestamp/unique ID.

For a case prepared by the interface, all new anomaly inputs, maps, reports and logs are saved inside that case:

`Interface_Results/<CT-case-folder>/anomaly/heart_effusion_t0700_<timestamp>_<unique-id>/`

Opening an existing prepared CT in that case also finds the same location. Loose CT files without an interface case folder use `<CT-file-directory>/anomaly/<CT-file-stem>/t0700_<timestamp>_<unique-id>/`. The destination is displayed in both dialogs and is fixed to the loaded case. Scenes retain their case location; when original paths are unavailable, new runs use a scan-named folder under Interface_Results.

Previous runs in the former global `Interface_Results/anomaly/` directory (or the remembered older output directory) are also discovered, without moving or deleting them. Discovery matches native CT voxel contents and physical geometry, rather than only patient ID or filename. Failed/incomplete runs and runs with missing outputs cannot be opened. The selected saved run is checked again when loaded. Moving an entire run/case folder is supported even when reports retain old absolute output paths. Readable output files are always resolved inside that run's own outputs folder.

- `inputs/`: snapshots of the native prepared CT and its mask.
- `outputs/mean_reconstruction.nii.gz`: average diffusion reconstruction.
- `outputs/mean_absolute_error.nii.gz`: full-volume mean absolute residual across seeds.
- `outputs/mean_absolute_error_pericardium.nii.gz`: the same score restricted to the full pericardium, including its boundary.
- `outputs/autoencoder_only_reconstruction.nii.gz`, `autoencoder_only_error.nii.gz`, `autoencoder_only_error_pericardium.nii.gz`: AE-only comparison.
- `outputs/seed_variability_std_pericardium.nii.gz`: population standard deviation across seed reconstructions inside the mask.
- `inputs/`: exact native prepared CT, pericardium and only the selected conditioning masks (7 or 8).
- `outputs/run_report.json`, `run.json`, `inference.log`: model epoch/hashes, conditioning method and channel order, pooled-condition hash, input-mask hashes, settings, native geometry, status, metrics, generated paths and processing log.

These are exploratory reconstruction-error maps, not disease probabilities or automatic diagnoses. No validation-reference threshold is silently applied. The viewer allows inspection of known training/validation/test cases and records recognized split membership; an interactive viewer run is not a held-out detection evaluation. Existing cohort evaluation scripts and source scans are unchanged.

## Holographic heart waiting screen

Starting a NEW anomaly run opens a turntable preview of the loaded scan's seven
heart masks. Each part keeps its anatomy color. A cyan scan plane sweeps through
the slowly rotating, translucent surfaces. This shows the input segmentation;
it is not a live reconstruction or a changing anomaly map.

The side summary shows the requested noise timestep, seeds, conditioning-mask count
and selected model name. Metric cards display the actual
reverse timestep, current seed and elapsed wall-clock time. Seed chips distinguish
queued, denoising, decoding and completed reconstructions. The pipeline indicator
follows input checks, encoding, denoising and saving. Denoising percentage counts
real reverse iterations across all seeds; decoding/saving can still be running
after it reaches 100%. Neither rotation nor the scan effect advances progress.

The waiting screen keeps raster drawing off the UI thread, with a bounded-size
QImage and only one pending frame request. Slow machines drop obsolete visual
frames instead of queuing them. The UI timer runs independently; elapsed time uses
the wall clock, and fixed-width digits avoid horizontal movement as numbers change.
Incoming progress bursts are combined at up to eight UI updates per second; seed
completion events are retained. Styles and unchanged text are not rebuilt for each
iteration. The bar and percentage ease toward the most recently reported progress,
never ahead of it. The displayed timestep and completed-step count remain the real
backend values (the backend reports denoising every five iterations), so they can
still advance in groups. No estimate advances progress while inference is stalled.

Hide animation stops drawing the heart while inference and live counters continue;
Show animation resumes it. Show log, Open results and Cancel remain available in
the pinned processing bar. Completion loads the results as usual. Failure and
cancellation restore the existing viewer. Reopening an already saved run does not
start the animation. Timers and meshes are released when the run ends.

Preview surfaces are built in a background CPU worker, at bounded resolution and
roughly 300 triangles per part. Qt paints the turntable without a second OpenGL
render window or GPU volume renderer, leaving GPU memory to diffusion. The
original masks/CT and inference channels are never modified. The preview uses
the existing VTK installation for surface extraction; if unavailable or if preview
building fails, a text placeholder appears and inference continues normally.

## CT + reconstruction error

1. Open NIfTI and select the original prepared normalized CT (the model input).
2. Choose Import → Error map and select its error NIfTI. It overlays the CT in all three slice planes, selecting the Error map inspector.
3. In the left sidebar, adjust the lower error threshold, color maximum, palette, gamma and heatmap opacity. Auto range uses the 75th–99.5th percentiles of positive error values in the selected region; Hotspots uses the 95th–99.9th percentiles. These set only the display range, preserving the imported values.
4. Select 3D volume and Build / refresh 3D. Use independent CT and heatmap opacity/visibility. Adjust the CT intensity minimum/maximum separately from the error threshold/color maximum. Lower CT opacity helps reveal interior errors. Error color/range and region are shared between 2D and 3D; visibility and opacity are separate.
5. In View tools, enable Clip interior for a combined CT/error cross-section. The cut follows both components. Camera presets, reverse side, surface opacity and mask cropping remain available. Renderer and focus changes require Build / refresh; color, range and opacity update immediately.

Build / refresh 3D stays fixed above the scrolling sidebar, so it remains available at every scroll position. In the 3D reconstruction-error settings, Heatmap brightness ranges from 25% to 400% (100% preserves the original palette). It brightens error colors immediately in the volume, cut slice and 3D legend, independently of CT appearance, heatmap opacity and threshold. It changes display colors only; stored error values and the 2D palette stay unchanged.

For normalized inputs, the initial error region is CT foreground (>0), excluding the masked-out background. Choose Whole volume to include all scores, or import a matching pericardium mask and select Pericardium mask. In 3D settings → Focus region, Exclude errors outside mask is enabled by default. Its status text explicitly states whether outside-mask errors are included or excluded. Toggling it updates the existing 3D volume and cut slice immediately, independently of CT inside mask only. The slice overlay follows the explicit Show errors inside selection.

Crop near mask still limits both 3D components to a padded mask bounding box. To inspect all outside-mask errors, disable Exclude errors outside mask, choose Whole volume in Show errors inside, disable Crop near mask, then Build / refresh 3D. The error exclusion toggle is disabled when no mask is loaded.

Scientific and custom palettes are described above. Values at or below the lower threshold, including zero, are transparent; values above the color maximum saturate. Signed error maps display absolute magnitude with a note in the controls. Reconstruction error is displayed as its native scalar units, not HU. Imported maps are displayed as supplied; frozen-model generation is available through the separate Run anomaly detection action. No diagnostic classification is computed.

Optional: Import → Reconstruction (also available in Results) enables Comparison, showing original, reconstruction and original + error. Navigation is linked across these three panels, with an axial/coronal/sagittal selector. All use the same CT window and level.

Scalar NIfTI images must be finite and three-dimensional. Imports are aligned to the CT's physical display grid with linear interpolation when needed, including orientation differences. Non-overlapping images are rejected; partial coverage is reported and uncovered voxels are displayed as zero. This aligns image geometry; it does not register different patients or scans. The import always uses the currently loaded original CT as its reference. Loading a different CT clears the old error, reconstruction and mask. Imported source files are never rewritten.

The 3D display samples at most 256 points per axis. CT and error share one two-component volume and the same physical sampling/crop, preventing depth ordering errors from separately stacked volumes. CT can use grayscale or warm tissue coloring. A scalar legend shows the current error range.

## Start screen

The minimal welcome screen has a centred Heart CT icon/title and subtitle, above
three fully clickable cards. The larger cobalt-blue centre card is the primary
action; the white side cards provide direct imports. Icons are native vectors,
with no extra image asset or dependency required.

- Open NIfTI: select a CT volume (.nii or .nii.gz).
- Prepare CT & masks (centre): select raw CT scans, the TotalSegmentator executable and a results directory, then use the existing preparation options to generate the prepared CT, pericardium and selected heart/effusion masks. The white Start preparation action and the entire blue card open this same workflow.
- Open DICOM: choose the directory directly containing a CT series and select the desired series.

Choosing preparation opens the dedicated setup page; the viewer stays hidden through setup and processing. The import cards open their selection flow and lead to the workspace; cancelling their picker returns to the start screen. Home returns to the cards. After a scan is loaded, Back to viewer appears on Home and returns to the same scan, mask, slice positions, window settings and 3D view within this session. Keyboard Tab and Space can be used to select cards.

## Saved results

In Prepare CT & masks, pericardial effusion has a separate Prepare for anomaly
detection checkbox, selected by default. Clear it to skip the effusion task while
keeping heart structures enabled. When selected, its TotalSegmentator
`pleural_pericard_effusion` task runs on the original HU scan; the model may
download on first use.
This saves a separate binary `pericardial_effusion` label. The pericardium controls
CT preparation and error scoring; the seven heart-part masks condition diffusion.
Effusion is the eighth conditioning channel when Heart + effusion masks is selected; it is not sent to the other models.

Two extra files appear in the same run folder:

- `pericardial_effusion_<scan>.nii.gz`: original-resolution prediction, retaining its full field of view.
- `prepared/<scan>/pericardial_effusion_prepared_<scan>.nii.gz`: nearest-neighbor copy on the exact prepared CT grid (208³ at 1 mm), without dilation or intersection with the pericardium mask. Predictions outside this crop remain in the original-resolution file.

The result panel reports voxel counts and the prepared mask path. Empty predictions
are saved and explicitly reported as “no effusion voxels predicted”. Additional
task output and logs are in `effusion_segmentation/` and `effusion_segmentation.log`;
`run.json` records both commands and output paths. Failure or cancellation retains
the already prepared CT and pericardium files in the run folder, with the failed or
cancelled status recorded. The viewer keeps the pericardium as its active mask.

The preparation dialog's Save results under field controls the destination. Its default is:

~/Documents/Semesterarbeit_DiffusionModelling/Interface_Results

Each case uses a directory named <scan>, or reuses its existing timestamped run
directory as described above. Inside it:

- pericardium_<scan>.nii.gz: full-size binary pericardium mask.
- prepared/<scan>/CT_<scan>_cardiac_208x208x208_1p0mm_HU.nii.gz: CT crop in HU.
- prepared/<scan>/CT_<scan>_cardiac_208x208x208_1p0mm_masked_normalized.nii.gz: model input.
- prepared/<scan>/pericardium_<scan>_cardiac_208x208x208_1p0mm.nii.gz: matching cropped mask.
- segmentation/: TotalSegmentator results; segmentation.log and run.json retain the run information.

After successful preparation, Open results opens the exact run directory in the file manager. Hover over the result path to read it in full. If you selected another destination in the dialog, that location is used instead of the default.

## Animated preparation preview

During preparation, the workspace displays a 3D visualization of the original CT. It uses a true inclusive display threshold of -100 to 200 HU: voxels outside that band are transparent. The CT rotates about its physical Z axis and a cyan grid plane sweeps through it, while actual stage messages and elapsed time remain visible. Pause animation pauses the visual effect without pausing processing.

The preview is a small display copy, typically capped at 144 samples per axis before oblique reformatting, generated from the raw CT already in memory. It is independent of the -200 to 150 HU training normalization. It runs at a limited frame rate and releases its rendering resources on success, failure, cancellation or window close. On success the prepared CT and mask appear automatically. If preview creation fails, preparation continues and the reason appears in the log.

The scanner effect is decorative; it does not show live segmentation accuracy or completion percentage. Actual processing stage messages are separate.

## Workspace

- A light application shell surrounds dark medical image panels.
- The pinned Layers list selects one inspector at a time. Imported layers select their controls automatically. Advanced heatmap settings and the 3D View tools retain simple collapsible sections, preserving their active settings when closed.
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

On Linux, when `DISPLAY` is available, startup selects Qt's `xcb` backend for the native VTK widgets, including on a Wayland desktop through XWayland. This happens before QApplication is created. Explicit test backends such as `offscreen` and `minimal` are retained. Startup should print `Qt ready (xcb)` for native 3D use. The application's settings do not change your desktop session.

If Qt is actually running on Wayland (for example through a command-line override), the preparation preview and main 3D view reject native VTK window creation before it can receive an incompatible window handle. Preparation continues with its ordinary progress/log display; 2D viewing remains available. Without X11/XWayland, those native 3D widgets remain unavailable. This guard prevents the `vtkXOpenGLRenderWindow` / `BadWindow` crash; a Python `try/except` around VTK initialization alone cannot catch native process termination.

To retry explicitly using your existing local xcb libraries:

```bash
QT_QPA_PLATFORM=xcb bash Interface/launch.sh
```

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

Heart-parts verification: exercised the optional task alone and together with effusion using a simulated TotalSegmentator executable and real image preprocessing/saving. Checked all seven physical grids, orientation conversion in the background loader, binary labels without pericardium filtering, unchanged standard CT outputs, missing/license/invalid/all-empty failures, cancellation and option persistence. Tested real VTK surface generation and clipping, independent CT/error/part controls, 2D overlay/navigation alignment, physical folder imports, new-CT clearing, compact layout, and self-contained scene roundtrip including camera/part styles and older-scene loading. Headless QA replaces only the native Qt render-window embedding; the VTK scene itself is real. Actual high-resolution GPU segmentation requires a workstation run with the configured license.

Reuse verification: tested adding heart/effusion tasks to an existing base case,
fully cached runs without a segmentation executable, unchanged contents and
modification times for reused files, missing/corrupt native and aligned masks,
partial CT output repair, legacy timestamped folder reuse, explicit overwrite,
failed-task preservation/resume, source identity mismatch, concurrent-case locking,
prepared-only reuse, and the Skip/Overwrite dialog layout with real preprocessing
and a simulated segmentation executable.

Reconstruction-error update verification: tested the supplied 208³ normalized CT, error and reconstruction with their physical orientations; all slice planes, linked comparison, signed/zero/non-finite/non-overlapping maps, threshold/opacity controls, ROI, removal and new-case reset. Combined-volume scenes rendered offscreen with both GPU and CPU VTK mappers, including CT-only/error-only views, clipped heatmap slices and mask cropping. Native Qt/VTK desktop embedding still requires the workstation display.

Frozen-inference integration verification: real background process execution with synthetic output fixtures, native-vs-display orientation, exact original input preservation, settings persistence, map/reconstruction loading and switching, failure recovery and cancellation. Numerical tests used real CPU tensors with lightweight model/scheduler test doubles to check single scaling/unscaling, full reverse-chain execution, seed-averaged MAE, population standard deviation and output geometry. Checkpoint provenance mismatches were rejected in fixtures. The user's trained checkpoints and CUDA GPU are not available in the test environment; real trained-model inference must be verified on the workstation.

Slice-navigation update verification: real Qt mouse events in axial/coronal/sagittal panels, right-drag pointer-centred zoom, middle-drag pan, preserved transforms across slice/style changes, aligned CT/mask/error layers, heatmap-only visibility and reset. Checked physical positions against SimpleITK voxel-centre transforms, including a flipped source direction and anisotropic spacing. Confirmed independent 2D/3D/comparison sidebar offsets, collapsed-page return, rapid switches and Home/resume. Frozen-inference GUI integration and scroll-safe controls remained functional.

Scene verification: background save/load round-trips preserve exact native and display voxels, geometry, mask/error/reconstruction, heatmap/CT controls, slice transforms, all panel states and offsets, and 3D camera/clipping. Tested deletion of original generated files, re-saving/reopening an already-loaded scene, CT-only scenes, corrupt/unsafe scene rejection without replacing the case, and atomic-write failure preserving an existing scene. Imaging/model preprocessing remains unchanged.

Mask-conditioned inference update: checked 4³ occupancy pooling against independent
torch average pooling, exact channel order and preserved vessel occupancy outside
the pericardium. Numerical inference with real CPU tensors, MONAI DDIM and small
model doubles matches an independent reference chain, including scaling, seeds,
MAE/std and native output geometry. Tested old/wrong checkpoint, AE checksum,
scale/signature/order mismatches, missing/empty/nonbinary/misaligned masks, native
preparation/folder imports, overlay independence, new-case reset, scene roundtrip
and old-scene fallback, model-setting migration, worker dispatch of seven exact
native masks, map switching, real subprocess progress and cancellation. Existing
batch-preparation regression passed. Trained checkpoint/CUDA execution still needs
a run in the existing workstation training environment.

Case-run history verification: checked case/loose CT destinations, exact CT identity
and grid matching (including same-patient different scans), old global runs,
failed/incomplete/missing outputs, read-only saved-run viewing without model files,
history View/New actions, background discovery/loading, all map choices, timestep
and AE baseline labels, moved run folders, portable scene metadata, new-case
reset and unchanged source CT. Existing conditioned-inference numerical/GUI checks
remain in place; trained checkpoint/CUDA execution is still workstation-only.

Layers/palette redesign verification: real Qt interaction for layer selection and
view-specific eye controls, editable percent values, wheel-safe controls, exact
numeric focus/save behavior, custom stop editing/presets, pinned 3D actions, view
tools, independent per-layer scroll and scene state, shortened titles with original
filenames retained, and 1440/1024-pixel layouts. Scientific palette parity and real
VTK volume transfer/cut-slice lookup colors were checked against the same 2D sampler,
including gamma, reverse colors, low-error opacity and 3D brightness. New scenes and
old Magma scenes round-trip; invalid gradients are rejected. Source image/error
values remain unchanged. Trained CUDA inference is not available in this environment.

Holographic waiting-screen verification: real CPU extraction and Qt raster drawing
of seven synthetic masks, physical-coordinate projection, turntable/scan motion,
structured backend phase/seed/timestep/epoch events, real-step percentage and
elapsed timer, normal/1024×720 layout, Hide/Show, completion/failure/cancellation,
nonfatal preview failure, cached-result bypass, cleanup and unchanged model inputs.
Model execution in this lifecycle test is simulated; conditioned inference's
independent CPU DDIM numerical comparison passed with the new progress events.


## Model selection update validation

Validated the conditioned export schemas and checkpoint channel/provenance rejection,
mask presence/binary/grid checks (including a valid empty effusion), exact channel
order/pooling, isolated model paths and model-name history labels. Synthetic CPU
inference exercises the real MONAI U-Net/DDIM branches with eleven and twelve
inputs, and a lightweight test AE adapter, plus actual frozen-AE/U-Net state-dict loading
with synthetic checkpoints, output geometry/history reload and
worker input/command dispatch. Actual trained checkpoints and RTX 4090 inference
must be checked on the workstation; they are not bundled with this interface.


## Run-history boolean fix and v1/v2 correction

The normalized CT eligibility flag is stored as a built-in Python bool, and the
history dialog converts any incoming NumPy boolean before calling Qt.setEnabled.
This fixes the numpy.bool TypeError when Run anomaly detection opens saved runs.
Both v1 and v2 now use seven-mask conditioning, their respective matching exports
and frozen AEs, and the short v1/v2 names in selection and saved-run history.
Regression checks exercise both NumPy boolean values, the actual viewer-to-history
path, model selection/mask gating and old-report naming. These do not require the
user's checkpoints or a CUDA run.


## Separate effusion layer and default result

Pericardial effusion is a dedicated row in Layers, with its own eye toggle and
contextual 2D/3D inspector. Effusion opacity and overall visibility are independent
of Heart parts. Heart-part Show all / Hide all and opacity controls affect only the
seven structures. Pericardial effusion no longer appears as a child of Heart parts.
The effusion inspector can import a prepared binary NIfTI or remove just effusion;
importing either mask group preserves the other group on the loaded CT. Empty
predictions remain valid and are identified as empty. Display settings never
remove or modify the native masks used for anomaly inference.

Scenes save separate effusion opacity/visibility and the selected effusion page.
Older scenes inherit their previous combined anatomy settings for effusion, so
their initial appearance is preserved. Explicit generated-map choices in a saved
scene are still restored. A newly completed or opened anomaly run defaults to the
actual pericardium error image, not just the selector text; full-map inspection
remains available.

Checks cover separate 2D rendering and actual VTK surface styles, independent
visibility/opacity, heart-only bulk controls, effusion import/remove/empty handling,
scene roundtrip and older-scene loading, and loading the correct default error
volume while retaining the explicit full-map option. Native OpenGL window embedding
is excluded from headless QA.


## Full reconstruction + effusion inpainting

The effusion run type now runs two passes per seed using the same newest
`combined_mask_effusion_2014_2019_v1/best.pt` and matching frozen AE/export:

1. Reconstruct the entire original prepared CT using the standard partial-noising
   DDIM anomaly method. The selected noise timestep (1–999) controls this pass.
   All eight supplied conditioning masks and training occupancy pooling are used.
2. Generate replacement tissue with the existing 10b effusion algorithm: erase
   the original edit region before encoding context; zero the effusion condition;
   run masked DDIM from t999 to zero. Heart occupancy, edit margin, latent halo,
   blending width and optional resample rounds keep their previous definitions.
3. Insert the generated tissue into the full reconstruction. The usable effusion
   has full replacement weight. Only the added edit margin is feathered; its
   other input is the full reconstruction, never the original CT. Every voxel
   outside the edit is copied exactly from that seed's full reconstruction.
4. Compare each combined reconstruction against the original prepared CT.
   As in standard runs, save mean absolute per-seed residuals, the mean combined
   reconstruction, and population seed standard deviation. With one seed this
   is exactly abs(combined - original). With multiple seeds the residual average
   differs from abs(mean combined - original), which could cancel differences.

An empty effusion mask skips only the replacement pass: full reconstruction and
its error maps still run. This mode requires the seven heart masks and effusion
mask, and locks the model selection to Heart + effusion masks. The full-pass
noise timestep remains editable. Total progress counts actual calls across both
passes: `(t + 1 + 999 * resample_rounds + 1) * number_of_seeds` for nonempty edits.
Runtime increases by the added full reconstruction pass; models load only once.
Both passes run sequentially rather than duplicating GPU models.

Eight final NIfTI volumes are saved: mean combined reconstruction, full and
pericardium diffusion errors, edit-region error, AE reconstruction, AE full and
pericardium errors, and pericardium seed variability. There are no per-seed or
intermediate full/inpainted volumes. Results default to **Combined diffusion
error · pericardium**. Existing files and scene formats remain readable. Reports
record composition_version=2, separate timesteps, condition hashes, both pass
call counts, model provenance and the changed surrounding-CT policy. New folders
use `heart_effusion_combined_inpaint_t<full timestep>_<timestamp>_<id>`.
Old runs retain their original outputs and are labelled as legacy input-surround
inpainting, so they are distinguishable from the new combined method.

These remain exploratory reconstruction errors, not disease probabilities.
Calcifications and other abnormalities outside effusion can contribute to the
error again; their detection is not guaranteed by this compositing change.

### Combined-mode validation

CPU checks verified bitwise standard-sampler parity at t1/t250/t999, actual
208³ input validation and pooling, synthetic two-seed replacement/feathering,
retained surrounding residuals, mean/MAE/std aggregation, empty-effusion fallback,
native output geometry, lean outputs and monotonic two-pass model-call progress.
Qt checks covered editable reconstruction timestep, model locking, default
pericardium results, legacy labels and scene compatibility. These are software
checks using lightweight model adapters, not validation of trained-model quality
or a CUDA run on the user’s GPU.

## Display performance update

Display-only changes separate 2D/3D appearance notifications, combine rapid
slider updates into a single queued render, and defer hidden-view drawing until
the view is shown. Small LRU caches retain at most six slice overlays / 16 MiB
per shared overlay state. Palette tables, gradient previews and SVG icons are
cached; data/ROI changes and relevant style changes invalidate their results.
Legacy scene style notifications remain supported. Scene save/restore flushes
pending 3D properties without painting hidden OpenGL windows.

Validation: overlay and palette equality, VTK transfer-function equivalence,
cache bounds/invalidation, latest-value slider bursts, hidden-tab refresh, full
scene round-trip, and Qt startup smoke checks. A synthetic 208-cubed CPU callback
benchmark (seven masks, no GPU rendering) measured median opacity-update work
of 123.4 ms before versus 1.63 ms after, including deferred property application.
This is not a measured FPS improvement on the user's GPU. Initial 3D geometry
building and the existing waiting animation are unchanged in this update.


## 2D and comparison viewport painting

The 2D canvases retain their existing Matplotlib axes, artists and mouse
coordinates for physical aspect, orientation, limits, navigation and scene
compatibility. Screen painting now uses cached, source-sized, owned Qt images
instead of Agg resampling and compositing every layer at viewport resolution.
This also applies to linked reconstruction-comparison panels. Layer order,
nearest-neighbour mask display, per-layer alpha and the existing display
windows are preserved. QImages own their pixel buffers and are refreshed when
the slice, window/level, opacity or palette data changes. Model inputs, scores
and saved CT/mask/error arrays are unchanged.

Validation covered previous overlay/cache/scene checks, three orientations,
nonuniform spacing, reversed axes, wheel scrolling, right-drag zoom, middle
pan, navigation reset, linked comparison, PNG export and 150%/200% DPI input
coordinates. Sampled viewport colors matched the reference within 2/255 RGB
levels (8-bit painting/compositing rounding). Local synthetic per-panel drawing
benchmarks: 650x850 pixels, 81.5 ms -> 11.9 ms; 1300x1700, 295.6 ms -> 20.4 ms.
The new measurements include Qt painting into an image. These are not FPS
measurements on the user's Ubuntu hardware.


## Restored unconditioned combined_ldm_v1 model

Standard reconstruction now also offers **No masks · combined_ldm_v1**. Its
default diffusion checkpoint is `data/diffusion_training/combined_ldm_v1/best.pt`.
This is a separate choice from the seven-mask v1 and v2 models; their existing
paths and saved settings are preserved. Inpainting still uses the effusion model.

No heart-part or effusion masks are sent to this model, even if they are loaded
for visualization. The UNet receives the four latent channels only. The normal
prepared CT and pericardium scoring workflow stays the same: pericardium is used
to restrict error maps, not as a model input.

The model must use its matching frozen AE, `latent_manifest.json` and
`latent_scaling.json`. Defaults read `latent_dir` from the training folder's
`run_config.json` when available; otherwise they start at
`data/diffusion_inputs/combined_ldm_v1` (including a `latents` subfolder when
needed). The AE path is resolved from that export. Advanced settings allow
selecting a relocated export and AE. Checkpoint input channels, AE checksum,
latent export signature and training scale remain validated before inference;
a conditioned checkpoint cannot silently run as the unconditioned model.
Saved runs display **No masks · combined_ldm_v1** in the Model column.
