#!/usr/bin/env python3
"""Explore known abnormalities with the frozen combined AutoencoderKL + diffusion.

Run from Semesterarbeit_DiffusionModelling with the existing training environment:
  python -u Scripts/10_evaluate_pathological_cases.py --check-inputs
  python -u Scripts/10_evaluate_pathological_cases.py
Uses the NEW mask-conditioned best.pt (epoch 160 for your completed run).
Each external case needs the seven prepared-grid heart masks from script 3b
or the viewer, beside the CT or in a heart_masks/ subfolder.
Viewer names such as heart_myocardium_prepared_IRM_17-0555_OVERVIEW_1_5_B31S.nii.gz
are supported alongside the original script-3b filenames.
Optional reference maps from 9b (all 19 validation cases):
  --validation-dir data/anomaly_development/mask_conditioned_validation
Optional lesion annotations: put lesion_mask.nii.gz in each prepared case folder,
or use --lesion-dir containing IRM_17-0601.nii.gz etc. Annotations must be binary
and already on the prepared CT grid; do not draw them from the error maps.

No training, augmentation, posterior sampling, or automatic disease diagnosis.
Prepared normalized CT -> frozen AE mean -> scale ONCE -> add noise -> full
reverse DDIM to zero with frozen EMA UNet -> unscale ONCE -> frozen AE decode.
The full pericardium, INCLUDING its boundary, is the primary evaluation region.
An eroded 2-mm core is a secondary diagnostic, not a replacement for that region.
Residuals and optional reference exceedances are exploratory anomaly scores,
not disease probabilities. Lesion masks enable localisation measurements.

Dependencies: the existing numpy, SimpleITK, torch CUDA, monai-generative, tqdm.
Keep mask_conditioning_common.py from scripts 7d/8b beside this script.
It does not import 9b or change any source CT/masks. No training is performed.
The seven mask channels stay clean and unscaled at every denoising step.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from mask_conditioning_common import read_prepared, STRUCTURES, MASK_SUFFIX, pool_masks

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
EXPERIMENT = 'combined_mask_conditioned_v1'
# Keep these inference settings comparable with the completed validation run.
NOISE_LEVELS = [50, 150, 250]
SEEDS = [42, 123, 456]
REFERENCE_PERCENTILE = 99.5
KNOWN_FINDINGS = {
    'IRM_14-1215': 'Reported calcified pericardial plaques; confirm with source report.',
    'IRM_16-0756': 'Reported hemopericardium; confirm location with source report.',
    'IRM_17-0601': 'Reported hemopericardium; confirm location with source report.',
    'IRM_17-0555': 'Reported lipomatous hypertrophy of the interatrial septum.',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', type=Path, default=PROJECT / 'Pathological_Prepared')
    parser.add_argument('--latent-dir', type=Path, default=PROJECT / 'data/diffusion_inputs' / EXPERIMENT)
    parser.add_argument('--run-dir', type=Path, default=PROJECT / 'data/diffusion_training' / EXPERIMENT)
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'data/anomaly_evaluation' / f'{EXPERIMENT}_pathological')
    parser.add_argument('--diffusion-checkpoint', type=Path, help='Default: run-dir/best.pt (saved inference/EMA weights).')
    parser.add_argument('--autoencoder', type=Path, help='Override location only; frozen checkpoint hash must match.')
    parser.add_argument('--validation-dir', type=Path, help='Optional COMPLETE all-19-case output from NEW script 9b for reference thresholds; do not use the old model reference.')
    parser.add_argument('--lesion-dir', type=Path, help='Optional prepared-grid binary lesion masks named PATIENT.nii.gz.')
    parser.add_argument('--patient', action='append', help='Only this patient; repeat for several. Default: every case folder.')
    parser.add_argument('--noise-levels', type=int, nargs='+', default=NOISE_LEVELS)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--reference-percentile', type=float, default=REFERENCE_PERCENTILE)
    parser.add_argument('--check-inputs', action='store_true', help='Check all CT/mask/annotation grids and patient overlap, without GPU inference or outputs.')
    args = parser.parse_args(argv)
    if any(not 1 <= t <= 999 for t in args.noise_levels):
        parser.error('Noise timesteps must be between 1 and 999.')
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error('Seeds must be between 0 and 2**32-1.')
    if not 90 <= args.reference_percentile < 100:
        parser.error('Reference percentile must be >=90 and <100.')
    args.noise_levels = list(dict.fromkeys(args.noise_levels))
    args.seeds = list(dict.fromkeys(args.seeds))
    return args


def same_grid(first, second):
    import numpy as np
    return all(np.allclose(getattr(first, key)(), getattr(second, key)(), rtol=0, atol=1e-5)
               for key in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'))


def read_volume(path, reference=None, binary=False):
    import numpy as np
    import SimpleITK as sitk
    image = sitk.ReadImage(str(path))
    if (image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1
            or image.GetSize() != (208, 208, 208)
            or not np.allclose(image.GetSpacing(), (1, 1, 1), rtol=0, atol=1e-5)):
        raise ValueError(f'Expected scalar 208^3, 1-mm volume: {path}')
    if reference is not None and not same_grid(image, reference):
        raise ValueError(f'Geometry differs from prepared CT: {path}; resample the annotation correctly first.')
    values = sitk.GetArrayFromImage(image)
    if not np.isfinite(values).all():
        raise ValueError(f'Non-finite voxels: {path}')
    if binary and (not np.isin(values, (0, 1)).all() or not values.any()):
        raise ValueError(f'Expected nonempty binary 0/1 mask: {path}')
    return image, values


def unique_file(paths, role, folder):
    if len(paths) != 1:
        raise ValueError(f'{folder}: expected ONE {role}, found {[p.name for p in paths]}')
    return paths[0]


def discover(args):
    root = args.input_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Prepared input folder not found: {root}')
    records = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        match = re.search(r'IRM[_-](\d{2})-(\d{4})(?!\d)', folder.name, flags=re.I)
        if not match:
            continue
        patient = f'IRM_{match[1]}-{match[2]}'
        if args.patient and patient not in args.patient:
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(('.nii', '.nii.gz')))
        ct = unique_file([p for p in files if p.name.lower().startswith('ct') and 'normalized' in p.name.lower()], 'normalized CT', folder)
        mask = unique_file([p for p in files if not p.name.lower().startswith('ct')
                            and ('pericardium' in p.name.lower() or p.name.lower() in ('mask.nii', 'mask.nii.gz'))
                            and 'core' not in p.name.lower() and 'lesion' not in p.name.lower()], 'pericardium mask', folder)
        lesions = [p for p in files if p.name.lower() in ('lesion_mask.nii', 'lesion_mask.nii.gz')]
        if args.lesion_dir:
            lesions += [p for p in (args.lesion_dir / f'{patient}.nii.gz', args.lesion_dir / f'{patient}.nii') if p.is_file()]
        if len(lesions) > 1:
            raise ValueError(f'{patient}: multiple lesion masks; choose one annotation source.')
        heart_masks = []
        # Match the scan suffix exactly so another patient's mask cannot be selected.
        scan_stem = re.sub(r'\.nii(?:\.gz)?$', '', ct.name, flags=re.I)
        scan_stem = re.sub(r'^CT_', '', scan_stem, flags=re.I)
        scan_stem = re.sub(r'_cardiac_208x208x208_1p0mm_masked_normalized$', '',
                           scan_stem, flags=re.I)
        for structure in STRUCTURES:
            names = {structure + MASK_SUFFIX, (structure + MASK_SUFFIX)[:-3],
                     structure + '.nii.gz', structure + '.nii'}
            names.update(f'{structure}_prepared_{scan_stem}{ext}'
                         for ext in ('.nii.gz', '.nii'))
            candidates = [base / name for base in (folder, folder / 'heart_masks')
                          for name in sorted(names) if (base / name).is_file()]
            heart_masks.append(unique_file(candidates, structure + ' mask on the prepared CT grid', folder).resolve())
        records.append(dict(patient=patient, ct=ct.resolve(), mask=mask.resolve(),
                            heart_masks=heart_masks, lesion=lesions[0].resolve() if lesions else None))
    ids = [r['patient'] for r in records]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('No prepared cases found, or duplicate patient IDs.')
    if args.patient and set(args.patient) - set(ids):
        raise ValueError(f'Requested patients not found: {set(args.patient) - set(ids)}')
    return records


def reject_overlap(records, splits, label):
    enrolled = {r['patient'] for group in splits.values() if isinstance(group, list) for r in group}
    overlap = enrolled & {r['patient'] for r in records}
    if overlap:
        raise ValueError(f'External evaluation overlaps {label}: {sorted(overlap)}. Keep these patients separate.')


def inspect_case(record):
    import numpy as np
    import SimpleITK as sitk
    ct, x = read_volume(record['ct'])
    _, labels = read_volume(record['mask'], ct, binary=True)
    if x.min() < 0 or x.max() > 1 or x.max() == x.min():
        raise ValueError(f'{record["patient"]}: expected nonconstant normalized CT in [0,1], not HU CT.')
    fg = labels > 0
    binary = sitk.GetImageFromArray(fg.astype(np.uint8))
    binary.CopyInformation(ct)
    core = sitk.GetArrayFromImage(sitk.BinaryErode(binary, [2, 2, 2])) > 0
    if not core.any():
        raise ValueError(f'{record["patient"]}: empty mask core.')
    lesion = read_volume(record['lesion'], ct, binary=True)[1] > 0 if record['lesion'] else None
    warnings = []
    if any(np.take(fg, i, axis=axis).any() for axis in range(3) for i in (0, -1)):
        warnings.append('Pericardium touches crop edge: inspect for truncated anatomy before interpreting scores.')
    if lesion is not None and (lesion & ~fg).any():
        warnings.append(f'{100 * (lesion & ~fg).sum() / lesion.sum():.2f}% of lesion annotation lies outside the scoring mask. Masked-out pathology cannot be evaluated there.')
    heart_images = [read_volume(path, ct, binary=True)[0] for path in record['heart_masks']]
    condition = pool_masks(heart_images).astype(np.float32)
    return ct, x.astype(np.float32), fg, core, condition, lesion, warnings


def localisation_metrics(scores, labels):
    """Exact voxel ROC AUC and threshold-grouped average precision, including ties."""
    import numpy as np
    labels = np.asarray(labels, dtype=bool).ravel()
    scores = np.asarray(scores).ravel()
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        return dict(voxel_roc_auc=None, voxel_average_precision=None)
    order = np.argsort(-scores, kind='stable')
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    tp = np.cumsum(sorted_labels, dtype=np.int64)[ends]
    fp = (ends + 1) - tp
    tpr, fpr = np.r_[0., tp / positives], np.r_[0., fp / negatives]
    auc = np.sum((tpr[1:] + tpr[:-1]) * np.diff(fpr) / 2)
    ap = np.sum(np.diff(tpr) * tp / (tp + fp))
    return dict(voxel_roc_auc=float(auc), voxel_average_precision=float(ap))


def score_measures(error, squared_error, fg, core, lesion=None, threshold=None):
    import numpy as np
    result = {}
    for name, region in [('cardiac', fg), ('core', core)]:
        result[f'{name}_mae'] = float(error[region].mean())
        result[f'{name}_rmse'] = float(np.sqrt(squared_error[region].mean()))
    result['cardiac_error_p99'] = float(np.percentile(error[fg], 99))
    if threshold is not None:
        result['reference_threshold'] = float(threshold)
        result['fraction_above_reference'] = float((error[fg] > threshold).mean())
    if lesion is not None:
        inside, outside = lesion & fg, ~lesion & fg
        result.update(lesion_voxels_total=int(lesion.sum()), lesion_voxels_scored=int(inside.sum()),
                      lesion_mask_coverage=float(inside.sum() / lesion.sum()),
                      lesion_mae=float(error[inside].mean()) if inside.any() else None,
                      nonlesion_mae=float(error[outside].mean()) if outside.any() else None)
        result.update(localisation_metrics(error[fg], lesion[fg]))
        if threshold is not None:
            result['lesion_fraction_above_reference'] = float((error[inside] > threshold).mean()) if inside.any() else None
            result['nonlesion_fraction_above_reference'] = float((error[outside] > threshold).mean()) if outside.any() else None
    return result


def reference_thresholds(args, manifest, model_info):
    """Same descriptive percentile as before, now from the NEW 9b results."""
    import numpy as np
    if not args.validation_dir:
        return {}, None
    root = args.validation_dir.expanduser().resolve()
    report = json.loads((root / 'run_report.json').read_text())
    reference_hash = report.get('checkpoint_sha256', report.get('diffusion_sha256'))
    if (reference_hash != model_info['diffusion_sha256']
            or report.get('autoencoder_sha256') != model_info['autoencoder_sha256']):
        raise ValueError('Validation reference uses different models. Supply the NEW 9b output directory.')
    if (report.get('status') != 'complete' or report.get('test_patients_evaluated') is not False
            or report.get('sampling_grid_steps') != 1000 or report.get('ddim_eta') != 0
            or report.get('mask_core_erosion_mm', 2) != 2
            or set(report['seeds']) != set(args.seeds)
            or not set(args.noise_levels).issubset(report['noise_levels'])
            or not math.isclose(report['scale_factor'], model_info['scale_factor'], rel_tol=1e-7)):
        raise ValueError('Validation reference is incomplete or uses different inference settings.')
    expected = {r['patient']: r for r in manifest['splits']['validation']}
    completed = report['completed_cases']
    if len(completed) != len(set(completed)) or set(completed) != set(expected):
        raise ValueError('Supply the completed NEW 9b evaluation of ALL validation patients, not the one-case preview.')
    seen, samples = set(), {key: [] for key in ['autoencoder'] + [f'noise_{t:04d}' for t in args.noise_levels]}
    for patient in completed:
        r = expected[patient]
        key = hashlib.sha256(r['ct'].encode()).hexdigest()[:8]
        folder = root / f'{patient}_{key}'
        image, mask = read_volume(folder / 'pericardium.nii.gz', binary=True)
        # 9b saves no case.json: verify its copied original CT and mask against
        # the actual original validation source rather than guessing a folder.
        source_ct, source_values = read_volume(Path(manifest['data_root']) / r['ct'])
        _, copied_values = read_volume(folder / 'original_normalized.nii.gz', source_ct)
        _, source_mask = read_volume(Path(manifest['data_root']) / r['mask'], source_ct, binary=True)
        if not same_grid(image, source_ct) or not np.array_equal(copied_values, source_values) or not np.array_equal(mask, source_mask):
            raise ValueError(f'{patient}: validation CT/mask differs from its original source.')
        seen.add(patient)
        fg = mask > 0
        rng = np.random.default_rng(int(hashlib.sha256(patient.encode()).hexdigest()[:8], 16))
        indices = np.flatnonzero(fg)
        chosen = rng.choice(indices, size=100_000, replace=len(indices) < 100_000)
        for method in samples:
            path = (folder / 'autoencoder_only_error_pericardium.nii.gz' if method == 'autoencoder'
                    else folder / method / 'mean_absolute_error_pericardium.nii.gz')
            _, scores = read_volume(path, image)
            if scores.min() < 0:
                raise ValueError('Validation residual maps must be nonnegative.')
            samples[method].append(scores.ravel()[chosen])
    thresholds = {key: float(np.percentile(np.concatenate(values), args.reference_percentile)) for key, values in samples.items()}
    return thresholds, dict(source=str(root), patients=len(seen), cohort='original healthy + semi-healthy validation split',
                            percentile=args.reference_percentile, samples_per_patient=100_000, seed='patient SHA256',
                            region='full pericardium including boundary', thresholds=thresholds,
                            note='Approximate equally patient-weighted voxel percentiles, not disease thresholds or patient specificity.')


def main():
    args = arguments()
    import numpy as np
    import SimpleITK as sitk
    records = discover(args)
    root = args.latent_dir.expanduser().resolve()
    manifest, scaling, factor, latent_shape, signature = read_prepared(root)
    reject_overlap(records, manifest['splits'], 'original exported train/validation/test patients')
    for record in records:
        *_, lesion, warnings = inspect_case(record)
        print(f'INPUT OK: {record["patient"]}; lesion annotation: {"yes" if lesion is not None else "no"}', flush=True)
        for warning in warnings:
            print(f'  WARNING: {warning}', flush=True)
    if args.check_inputs:
        print(f'Checked {len(records)} cases. Input grids, intensities and original split separation passed. No GPU/model inference was performed.')
        return

    import torch
    from tqdm import tqdm
    from generative.networks.nets import AutoencoderKL, DiffusionModelUNet
    from generative.networks.schedulers import DDIMScheduler
    if not torch.cuda.is_available():
        raise RuntimeError('Activate the existing CUDA training environment; an NVIDIA GPU is required.')
    ckpt = (args.diffusion_checkpoint or args.run_dir / 'best.pt').expanduser().resolve()
    # Load only your own trusted training checkpoints (they contain optimizer/RNG objects).
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    if (saved['autoencoder_sha256'] != manifest['checkpoint_sha256']
            or saved['core_config']['latent_export_signature'] != signature
            or not math.isclose(saved['scale_factor'], factor, rel_tol=1e-7)
            or tuple(saved['latent_shape']) != tuple(manifest['latent_shape_czyx'])):
        raise ValueError('Diffusion checkpoint, frozen AE export, and scale factor do not match.')
    if (saved['model_config']['in_channels'] != 11 or saved['model_config']['out_channels'] != 4
            or saved.get('structures') != list(STRUCTURES)
            or saved.get('conditioning_method') != 'channel_concatenation'):
        raise ValueError('Expected the new 11-input, four-output model with the saved seven-mask channel order.')
    reject_overlap(records, saved['splits'], 'diffusion checkpoint patients')
    scheduler_config = saved['scheduler_config']
    if (scheduler_config.get('prediction_type') != 'epsilon' or scheduler_config.get('clip_sample') is not False
            or scheduler_config.get('num_train_timesteps') != 1000):
        raise ValueError('Expected existing 1000-step epsilon/unclipped diffusion schedule.')
    ae_path = (args.autoencoder or Path(manifest['checkpoint'])).expanduser().resolve()
    if sha(ae_path) != manifest['checkpoint_sha256']:
        raise ValueError('Frozen AE checkpoint hash mismatch.')
    ae_saved = torch.load(ae_path, map_location='cpu', weights_only=False)
    reject_overlap(records, ae_saved['splits'], 'autoencoder checkpoint patients')
    # JSON export turns configuration tuples into lists; compare canonical JSON.
    if ('model_config' in manifest and json.dumps(ae_saved['model_config'], sort_keys=True) != json.dumps(manifest['model_config'], sort_keys=True)):
        raise ValueError('Frozen AE configuration mismatch.')
    ae = AutoencoderKL(**ae_saved['model_config']).to('cuda').eval().requires_grad_(False)
    ae.load_state_dict(ae_saved['model_state_dict'], strict=True)
    model = DiffusionModelUNet(**saved['model_config']).to('cuda').eval().requires_grad_(False)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    use_amp = bool(saved['core_config']['amp'])
    info = dict(diffusion_checkpoint=str(ckpt), diffusion_sha256=sha(ckpt),
                epoch=saved['training_state']['completed_epochs'], weights=saved.get('weights_for_inference', 'checkpoint_model_state_dict'),
                autoencoder=str(ae_path), autoencoder_sha256=manifest['checkpoint_sha256'], scale_factor=factor,
                autoencoder_model_config=ae_saved['model_config'], diffusion_model_config=saved['model_config'],
                scheduler_config=scheduler_config, amp=use_amp, structures=list(STRUCTURES),
                conditioning_method='channel_concatenation')
    del ae_saved, saved
    thresholds, reference = reference_thresholds(args, manifest, info)
    output = args.output_dir.expanduser().resolve()
    input_root = args.input_dir.expanduser().resolve()
    if output == input_root or input_root in output.parents or output in input_root.parents:
        raise ValueError('Choose an output directory separate from the prepared input tree.')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is not empty. Choose a new --output-dir; existing results will not be overwritten.')
    output.mkdir(parents=True, exist_ok=True)
    started, rows, summaries = time.monotonic(), [], []
    report = dict(status='in_progress', purpose='exploratory_external_pathology_reconstruction_comparison', **info,
                  noise_levels=args.noise_levels, seeds=args.seeds, sampling_grid_steps=1000, ddim_eta=0.,
                  mask_core_erosion_mm=2, original_test_patients_evaluated=False,
                  input_dir=str(input_root), validation_reference=reference, completed_cases=[],
                  interpretation='Reconstruction errors are not disease probabilities. Four cases do not establish detection accuracy.')
    write_json(output / 'run_report.json', report)
    print(f'Frozen models: diffusion epoch {info["epoch"]} ({info["weights"]}); scale={factor:.6f}; {len(records)} external cases.', flush=True)

    def decode(z):
        with torch.amp.autocast('cuda', enabled=use_amp):
            values = ae.decode(z / factor)[0, 0].float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('Non-finite reconstructed volume.')
        return values

    try:
        with torch.inference_mode():
            for record in records:
                ct, x, fg, core, condition, lesion, warnings = inspect_case(record)
                condition_tensor = torch.from_numpy(condition)[None].to('cuda')
                folder = output / record['patient']
                folder.mkdir()

                def write(values, path, binary=False):
                    if values.shape != x.shape or not np.isfinite(values).all():
                        raise ValueError('Invalid output volume.')
                    image = sitk.GetImageFromArray(values.astype(np.uint8 if binary else np.float32))
                    image.CopyInformation(ct)
                    sitk.WriteImage(image, str(path), True)

                write(x, folder / 'original_normalized.nii.gz')
                write(fg, folder / 'pericardium.nii.gz', True)
                write(core, folder / 'pericardium_core_2mm.nii.gz', True)
                if lesion is not None:
                    write(lesion, folder / 'lesion_mask.nii.gz', True)
                tensor = torch.from_numpy(np.ascontiguousarray(x))[None, None].to('cuda')
                with torch.amp.autocast('cuda', enabled=bool(manifest.get('configuration', {}).get('amp', use_amp))):
                    raw, _ = ae.encode(tensor)  # deterministic mean; never sample the posterior
                z = raw.float() * factor
                if tuple(z.shape[1:]) != tuple(manifest['latent_shape_czyx']) or not torch.isfinite(z).all():
                    raise ValueError('Unexpected/non-finite encoded latent.')
                np.save(folder / 'latent_mean_raw.npy', raw[0].float().cpu().numpy(), allow_pickle=False)
                del tensor, raw
                baseline = decode(z)
                baseline_error = np.abs(baseline - x)
                write(baseline, folder / 'autoencoder_only_reconstruction.nii.gz')
                write(baseline_error * fg, folder / 'autoencoder_only_error_pericardium.nii.gz')
                write(baseline_error * core, folder / 'autoencoder_only_error_core_2mm.nii.gz')
                base = dict(patient=record['patient'], ct=str(record['ct']), cohort='external_pathological')

                def add_row(method, kind, error, squared, level=0, seed='', reverse_steps=0):
                    threshold = thresholds.get('autoencoder' if method == 'autoencoder' else f'noise_{level:04d}') if kind in ('autoencoder', 'seed_average') else None
                    row = dict(**base, method=method, score_type=kind, requested_timestep=level, actual_timestep=level,
                               seed=seed, reverse_steps=reverse_steps,
                               **score_measures(error, squared, fg, core, lesion, threshold))
                    rows.append(row)
                    if kind in ('autoencoder', 'seed_average'):
                        summaries.append(row)
                    return row

                ae_row = add_row('autoencoder', 'autoencoder', baseline_error, baseline_error**2)
                if 'autoencoder' in thresholds:
                    write((baseline_error > thresholds['autoencoder']) & fg, folder / 'autoencoder_above_validation_reference.nii.gz', True)
                case = dict(**base, known_finding=KNOWN_FINDINGS.get(record['patient'], 'Unconfirmed: check source case/report.'),
                            warnings=warnings, source_mask=str(record['mask']),
                            heart_masks={name: dict(path=str(path), sha256=sha(path)) for name,path in zip(STRUCTURES,record['heart_masks'])},
                            lesion_annotation=str(record['lesion']) if record['lesion'] else None,
                            ct_sha256=sha(record['ct']), mask_sha256=sha(record['mask']),
                            lesion_sha256=sha(record['lesion']) if record['lesion'] else None,
                            lesion_annotation_provided=lesion is not None, baseline_metrics=ae_row,
                            input_size_xyz=list(ct.GetSize()), spacing_xyz=list(ct.GetSpacing()),
                            origin_xyz=list(ct.GetOrigin()), direction=list(ct.GetDirection()))
                write_json(folder / 'case.json', case)
                for level in args.noise_levels:
                    sampler = DDIMScheduler(**scheduler_config)
                    sampler.set_timesteps(num_inference_steps=1000)
                    chain = [int(t) for t in sampler.timesteps if int(t) <= level]
                    if chain != list(range(level, -1, -1)):
                        raise ValueError('Expected exact consecutive timesteps from selected noise level to zero.')
                    destination = folder / f'noise_{level:04d}'
                    destination.mkdir()
                    mean, m2, mean_error, mean_squared_error = (np.zeros_like(x) for _ in range(4))
                    for n, seed in enumerate(args.seeds, 1):
                        patient_seed = int(hashlib.sha256(record['patient'].encode()).hexdigest()[:8], 16)
                        generator = torch.Generator(device='cuda').manual_seed((patient_seed + seed) % 2**32)
                        noise = torch.randn(z.shape, device='cuda', generator=generator)
                        timestep = torch.full((1,), level, device='cuda', dtype=torch.long)
                        current = sampler.add_noise(original_samples=z, noise=noise, timesteps=timestep)
                        for step in tqdm(chain, desc=f'{record["patient"]} t={level} seed={seed}'):
                            timestep = torch.full((1,), step, device='cuda', dtype=torch.long)
                            with torch.amp.autocast('cuda', enabled=use_amp):
                                prediction = model(torch.cat((current, condition_tensor), dim=1), timesteps=timestep)
                            current, _ = sampler.step(prediction.float(), step, current.float(), eta=0.)
                        decoded = decode(current)
                        error = np.abs(decoded - x)
                        write(decoded, destination / f'seed_{seed}_reconstruction.nii.gz')
                        write(error * fg, destination / f'seed_{seed}_error_pericardium.nii.gz')
                        delta = decoded - mean
                        mean += delta / n
                        m2 += delta * (decoded - mean)
                        mean_error += (error - mean_error) / n
                        mean_squared_error += (error**2 - mean_squared_error) / n
                        add_row('diffusion', 'individual_seed', error, error**2, level, seed, len(chain))
                        del current, prediction, noise
                    write(mean, destination / 'mean_reconstruction.nii.gz')
                    write(mean_error * fg, destination / 'mean_absolute_error_pericardium.nii.gz')
                    write(mean_error * core, destination / 'mean_absolute_error_core_2mm.nii.gz')
                    write(np.sqrt(np.maximum(m2 / len(args.seeds), 0)) * fg, destination / 'seed_variability_std_pericardium.nii.gz')
                    write(np.abs(mean - baseline) * fg, destination / 'change_from_autoencoder_pericardium.nii.gz')
                    summary = add_row('diffusion', 'seed_average', mean_error, mean_squared_error, level, reverse_steps=len(chain))
                    ensemble_error = np.abs(mean - x)
                    add_row('diffusion', 'mean_reconstruction', ensemble_error, ensemble_error**2, level, reverse_steps=len(chain))
                    threshold = thresholds.get(f'noise_{level:04d}')
                    if threshold is not None:
                        write((mean_error > threshold) & fg, destination / 'above_validation_reference.nii.gz', True)
                    write_json(destination / 'settings.json', dict(actual_timestep=level, reverse_steps=len(chain), seeds=args.seeds,
                               sampling_grid_steps=1000, ddim_eta=0., reference_threshold=threshold,
                               definitions={'mean_absolute_error': 'average of absolute residuals across seeds',
                                            'seed_average_rmse': 'sqrt of average squared residual across seeds and ROI voxels',
                                            'mean_reconstruction': 'error of the averaged reconstruction, reported separately',
                                            'seed_std': 'population standard deviation, not calibrated uncertainty'}, metrics=summary))
                    print(f'{record["patient"]} noise {level}: MAE={summary["cardiac_mae"]:.6f}; AE={ae_row["cardiac_mae"]:.6f}', flush=True)
                report['completed_cases'].append(record['patient'])
                write_csv(output / 'metrics.csv', rows)
                write_csv(output / 'case_summary.csv', summaries)
                report['runtime_minutes'] = (time.monotonic() - started) / 60
                write_json(output / 'run_report.json', report)
                del z, condition_tensor
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}', runtime_minutes=(time.monotonic() - started) / 60)
        write_json(output / 'run_report.json', report)
        raise
    report.update(status='complete', runtime_minutes=(time.monotonic() - started) / 60,
                  cases_with_lesion_annotations=sum(r['lesion'] is not None for r in records))
    write_json(output / 'run_report.json', report)
    torch.cuda.synchronize()
    print(f'Finished: {len(records)} external cases; {report["runtime_minutes"]:.1f} min.\nOutputs: {output}\n'
          'Compare lesion location with the full pericardium error maps and healthy reference false highlights.\n'
          'No lesion masks means localisation accuracy has NOT been measured. No automatic diagnosis is made.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Completed case outputs are retained; use a new output directory for another run.', file=sys.stderr)
        raise SystemExit(130)
