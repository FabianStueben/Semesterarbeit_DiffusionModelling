#!/usr/bin/env python3
"""Evaluate a trained AutoencoderKL on the ORIGINAL held-out test patients.

Run from the project: python -u Scripts/6_evaluate_autoencoder_test.py
Requires the same CUDA PyTorch / monai-generative / NumPy / SimpleITK environment.
Reads best.pt + splits.json; never fits weights or selects another checkpoint.
Uses latent means and CUDA float16 AMP, matching training-time validation.
Metrics and NIfTI exports use RAW decoded intensities, without clipping.
This tests healthy-scan reconstruction, not anomaly-detection sensitivity.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
RUN = PROJECT / 'data/autoencoder_training/healthy_1000epochs'
METRICS = ('foreground_mae', 'foreground_rmse', 'foreground_bias',
           'foreground_p95_absolute_error', 'background_mae', 'whole_volume_mae')
FIELDS = ('patient', 'ct_source', 'mask_source', 'foreground_voxels', *METRICS,
          'reconstruction_file', 'error_file')


def read_splits(manifest):
    splits = manifest.get('splits', {})
    if set(splits) != {'train', 'validation', 'test'} or not splits['test']:
        raise ValueError('splits.json must contain nonempty test, validation and train lists.')
    patient_groups, seen_paths = [], set()
    for group in ('train', 'validation', 'test'):
        if not splits[group]:
            raise ValueError(f'Empty {group} list.')
        patients = set()
        for record in splits[group]:
            if not all(record.get(key) for key in ('patient', 'ct', 'mask')):
                raise ValueError(f'Incomplete {group} record.')
            if record['ct'] in seen_paths:
                raise ValueError('One scan appears more than once across the split lists.')
            seen_paths.add(record['ct'])
            patients.add(record['patient'])
        patient_groups.append(patients)
    if any(patient_groups[i] & patient_groups[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError('Patient overlap between train/validation/test groups.')
    return splits


def source_path(root, relative):
    path = (root / relative).resolve()
    if path == root or root not in path.parents:
        raise ValueError(f'Expected a relative file path inside Healthy_Prepared: {relative}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def verify_dataset(root, splits, expected_fingerprint):
    # Match the training manifest's ordering and size/mtime fingerprint.
    # Never create a new split during evaluation.
    records = sorted((r for group in splits.values() for r in group), key=lambda r: r['ct'])
    current = []
    for record in records:
        ct, mask = source_path(root, record['ct']), source_path(root, record['mask'])
        current.append(dict(patient=record['patient'], ct=record['ct'], mask=record['mask'],
                            ct_size=ct.stat().st_size, mask_size=mask.stat().st_size,
                            ct_mtime_ns=ct.stat().st_mtime_ns, mask_mtime_ns=mask.stat().st_mtime_ns))
    actual = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
    if actual != expected_fingerprint:
        raise ValueError('Prepared file sizes/timestamps differ from the training dataset. '
                         'Use the unchanged Healthy_Prepared folder used for this run.')


def geometry_equal(a, b):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=0, atol=1e-5)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=0, atol=1e-5)
            and np.allclose(a.GetDirection(), b.GetDirection(), rtol=0, atol=1e-5))


def read_case(root, record, size, spacing):
    ct = sitk.ReadImage(str(source_path(root, record['ct'])))
    mask = sitk.ReadImage(str(source_path(root, record['mask'])))
    if any(im.GetDimension() != 3 or im.GetNumberOfComponentsPerPixel() != 1 for im in (ct, mask)):
        raise ValueError('Expected scalar 3D CT and mask.')
    if ct.GetSize() != size or not np.allclose(ct.GetSpacing(), spacing, rtol=0, atol=1e-5):
        raise ValueError(f'{record["ct"]}: grid differs from training grid.')
    if not geometry_equal(ct, mask):
        raise ValueError(f'{record["ct"]}: CT and mask geometries differ.')
    array = sitk.GetArrayFromImage(ct).astype(np.float32)
    labels = sitk.GetArrayFromImage(mask)
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError('Input CT is not finite and normalized to [0, 1].')
    if not np.isin(labels, (0, 1)).all() or not np.any(labels):
        raise ValueError('Expected a nonempty binary pericardium mask.')
    return array, labels.astype(bool), ct


def error_metrics(original, reconstruction, mask):
    # Float64 accumulation improves precision; units remain normalized intensity.
    difference = reconstruction.astype(np.float64) - original.astype(np.float64)
    fg = difference[mask]
    bg = difference[~mask]
    return dict(foreground_voxels=int(mask.sum()), foreground_mae=float(np.abs(fg).mean()),
                foreground_rmse=float(np.sqrt(np.square(fg).mean())),
                foreground_bias=float(fg.mean()),
                foreground_p95_absolute_error=float(np.percentile(np.abs(fg), 95)),
                background_mae=float(np.abs(bg).mean()) if bg.size else None,
                whole_volume_mae=float(np.abs(difference).mean()))


def summarize(rows):
    result = {}
    for key in METRICS:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = dict(mean=statistics.mean(values),
                           sample_std=statistics.stdev(values) if len(values) > 1 else None,
                           median=statistics.median(values), min=min(values), max=max(values)) if values else None
    return result


def write_nifti(values, reference, path):
    image = sitk.GetImageFromArray(values.astype(np.float32))
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path), True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=PROJECT / 'Healthy_Prepared')
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--checkpoint', type=Path, help='Defaults to run-dir/best.pt; use checkpoints from this trainer.')
    parser.add_argument('--output-dir', type=Path, help='Defaults to run-dir/test_evaluation.')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--fp32', action='store_true', help='Disable AMP; default matches CUDA validation precision.')
    args = parser.parse_args(argv)
    started = time.perf_counter()
    root, run = args.data_dir.expanduser().resolve(), args.run_dir.expanduser().resolve()
    checkpoint_path = (args.checkpoint or run / 'best.pt').expanduser().resolve()
    output = (args.output_dir or run / 'test_evaluation').expanduser().resolve()
    manifest = json.loads((run / 'splits.json').read_text())
    splits = read_splits(manifest)
    verify_dataset(root, splits, manifest['fingerprint'])
    if output.exists() and any(output.iterdir()):
        raise ValueError('Evaluation output folder is not empty. Choose a new --output-dir for another evaluation.')
    global np, sitk
    import numpy as np
    import SimpleITK as sitk
    import torch
    from generative.networks.nets import AutoencoderKL
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Activate the CUDA training environment.')
    # Full trusted local checkpoint produced by our training script.
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if saved.get('dataset_fingerprint') != manifest['fingerprint'] or saved.get('splits') != splits:
        raise ValueError('Checkpoint and splits.json do not belong to the same training experiment.')
    size, spacing = tuple(saved['training_size']), tuple(saved['spacing'])
    print(f'Held-out test: {len(splits["test"])} scans / {len({r["patient"] for r in splits["test"]})} patients')
    print(f'Checkpoint: {checkpoint_path}\nSaved epoch: {saved["training_state"]["completed_epochs"]}')
    # Verify all held-out images before publishing any evaluation files.
    for record in splits['test']:
        read_case(root, record, size, spacing)
    device = torch.device(args.device)
    model = AutoencoderKL(**saved['model_config'])
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    use_amp = args.device == 'cuda' and not args.fp32
    torch.backends.cudnn.benchmark = False
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    # eval() + inference_mode(); no optimizer, backward pass or parameter updates.
    with torch.inference_mode():
        for index, record in enumerate(splits['test'], 1):
            original, mask, reference = read_case(root, record, size, spacing)
            x = torch.from_numpy(np.ascontiguousarray(original))[None, None].to(device)
            with torch.amp.autocast(device_type=args.device, enabled=use_amp, dtype=torch.float16):
                mu, _ = model.encode(x)
                decoded = model.decode(mu)
            reconstruction = decoded[0, 0].float().cpu().numpy()
            if reconstruction.shape != original.shape or not np.isfinite(reconstruction).all():
                raise ValueError('Invalid reconstruction shape or nonfinite intensities.')
            metrics = error_metrics(original, reconstruction, mask)
            name = Path(record['ct']).name[:-len('.nii.gz')]
            folder = output / name
            folder.mkdir()
            reconstruction_path = folder / 'reconstruction.nii.gz'
            error_path = folder / 'absolute_error.nii.gz'
            write_nifti(reconstruction, reference, reconstruction_path)
            write_nifti(np.abs(reconstruction - original), reference, error_path)
            row = dict(patient=record['patient'], ct_source=str(root / record['ct']),
                       mask_source=str(root / record['mask']), **metrics,
                       reconstruction_file=str(reconstruction_path), error_file=str(error_path))
            rows.append(row)
            print(f'[{index}/{len(splits["test"])}] {record["patient"]}: '
                  f'cardiac MAE={metrics["foreground_mae"]:.6f}; RMSE={metrics["foreground_rmse"]:.6f}', flush=True)
            del x, mu, decoded
    csv_path = output / 'test_metrics.csv'
    with csv_path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    # If a patient has multiple series, first average within patient, then across patients.
    patient_rows = []
    for patient in sorted({r['patient'] for r in rows}):
        group = [r for r in rows if r['patient'] == patient]
        patient_rows.append({key: statistics.mean(r[key] for r in group if r[key] is not None)
                             if any(r[key] is not None for r in group) else None for key in METRICS})
    summary = dict(status='complete', checkpoint=str(checkpoint_path), checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                   checkpoint_epoch=saved['training_state']['completed_epochs'],
                   n_test_scans=len(rows), n_test_patients=len(patient_rows),
                   dataset_fingerprint=manifest['fingerprint'], model_config=saved['model_config'],
                   grid_size=size, spacing_mm=spacing, device=args.device, amp=use_amp,
                   inference='decode_latent_mean; full_volume; raw outputs without clipping',
                   metric_units='normalized intensity units; target range 0 to 1',
                   bias_definition='reconstruction minus input; negative means darker',
                   metric_region='unbuffered pericardium mask; background and whole-volume are secondary',
                   per_scan_statistics=summarize(rows), per_patient_statistics=summarize(patient_rows),
                   best_validation_foreground_mae=saved['training_state']['best_score'],
                   runtime_seconds=time.perf_counter()-started,
                   peak_allocated_vram_gib=torch.cuda.max_memory_allocated()/1024**3 if args.device=='cuda' else None,
                   purpose='Healthy held-out reconstruction benchmark; no anomaly labels or detection scores evaluated.')
    summary_path = output / 'test_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    fg = summary['per_patient_statistics']['foreground_mae']
    rmse = summary['per_patient_statistics']['foreground_rmse']
    print(f'\nPatient-average cardiac MAE: {fg["mean"]:.6f}; RMSE: {rmse["mean"]:.6f}')
    print(f'Finished in {time.perf_counter()-started:.1f} seconds.\nResults: {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
