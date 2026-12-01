#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 7_export_healthy_latents.py
"""Export deterministic latent means from the frozen healthy-heart AutoencoderKL.

Run: python -u Scripts/04a_export_latents.py
Defaults: Healthy_Prepared + healthy_1000epochs/best.pt -> Healthy_Latents.
Uses original splits.json, same CUDA AMP precision as validation, one scan at
a time. Expected latent shape is (4, 52, 52, 52), with no batch dimension.

Outputs:
- train/, validation/, test/: raw, UNSCALED latent means as float32 .npy arrays.
- latent_manifest.json: checkpoint hash, patient splits, geometry and file paths.
- latent_scaling.json: one global factor derived ONLY from all training latents.

Diffusion input: raw_latent * scale_factor (same factor for every split).
Before decoding: diffusion_latent / scale_factor, then decoder(...).
No mean subtraction, channel-wise scaling, clipping, or 0-1 normalization.
Test/validation latents are kept separate and must never enter training.
The autoencoder is frozen; no training or weight updates occur here.
Dependencies: CUDA torch, monai-generative, numpy, SimpleITK, as in training.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
RUN = PROJECT / 'data/autoencoder_training/healthy_1000epochs'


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


class RunningMoments:
    """Merge per-volume moments in float64 without loading the dataset into RAM."""
    def __init__(self):
        self.count, self.mean, self.m2 = 0, 0., 0.
        self.minimum, self.maximum = math.inf, -math.inf

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        if not values.size or not np.isfinite(values).all():
            raise ValueError('Latent values must be nonempty and finite.')
        n, mean = int(values.size), float(values.mean())
        m2 = float(np.square(values - mean).sum(dtype=np.float64))
        total = self.count + n
        delta = mean - self.mean
        self.m2 += m2 + delta * delta * self.count * n / total
        self.mean += delta * n / total
        self.count = total
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))

    def stats(self):
        if not self.count:
            raise ValueError('No training latent elements accumulated.')
        return dict(element_count=self.count, mean=self.mean,
                    std=math.sqrt(max(self.m2 / self.count, 0.)),
                    min=self.minimum, max=self.maximum, std_definition='population; ddof=0')


def atomic_json(payload, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_latent(values, path, expected_shape):
    if values.shape != expected_shape or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f'Invalid latent array: expected finite float32 {expected_shape}, got {values.shape}/{values.dtype}')
    temporary = path.with_suffix('.npy.tmp')
    try:
        with temporary.open('wb') as handle:
            np.save(handle, values, allow_pickle=False)
        check = np.load(temporary, allow_pickle=False)
        if check.dtype != np.float32 or not np.array_equal(check, values):
            raise ValueError('Saved latent does not match encoded values.')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=PROJECT / 'Healthy_Prepared')
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--checkpoint', type=Path, help='Default: run-dir/best.pt.')
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'Healthy_Latents')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--fp32', action='store_true', help='Disable AMP; default matches CUDA validation precision.')
    args = parser.parse_args(argv)
    root, run = args.data_dir.expanduser().resolve(), args.run_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    checkpoint_path = (args.checkpoint or run / 'best.pt').expanduser().resolve()
    started = time.perf_counter()
    split_manifest = json.loads((run / 'splits.json').read_text())
    splits = read_splits(split_manifest)
    verify_dataset(root, splits, split_manifest['fingerprint'])
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output folder is not empty. To re-export, choose a new --output-dir; existing latents are preserved.')
    global np, sitk
    import numpy as np
    import SimpleITK as sitk
    import torch
    from generative.networks.nets import AutoencoderKL
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Activate the same CUDA environment used for training.')
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if saved.get('dataset_fingerprint') != split_manifest['fingerprint'] or saved.get('splits') != splits:
        raise ValueError('Checkpoint and splits.json do not belong to the same experiment.')
    size, spacing = tuple(saved['training_size']), tuple(saved['spacing'])
    channels = int(saved['model_config']['latent_channels'])
    downsampling = 2 ** (len(saved['model_config']['num_channels']) - 1)
    if any(length % downsampling for length in size):
        raise ValueError('Input dimensions must divide evenly by the encoder downsampling factor.')
    latent_shape = (channels, *(length // downsampling for length in reversed(size)))
    all_records = [record for group in ('train', 'validation', 'test') for record in splits[group]]
    print(f'Checkpoint: {checkpoint_path}\nEpoch: {saved["training_state"]["completed_epochs"]}\nExpected latent [C,Z,Y,X]: {latent_shape}', flush=True)
    for group in ('train', 'validation', 'test'):
        print(f'{group}: {len(splits[group])} scans / {len({r["patient"] for r in splits[group]})} patients')
    print('Checking all CT/mask pairs before export...', flush=True)
    for number, record in enumerate(all_records, 1):
        read_case(root, record, size, spacing)
        print(f'\rChecked {number}/{len(all_records)}', end='', flush=True)
    print()
    device = torch.device(args.device)
    model = AutoencoderKL(**saved['model_config'])
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.backends.cudnn.benchmark = False
    use_amp = args.device == 'cuda' and not args.fp32
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    output.mkdir(parents=True, exist_ok=True)
    for group in ('train', 'validation', 'test'):
        (output / group).mkdir()
    manifest = dict(format_version=1, status='in_progress', checkpoint=str(checkpoint_path),
                    checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                    checkpoint_epoch=saved['training_state']['completed_epochs'],
                    dataset_fingerprint=split_manifest['fingerprint'], data_root=str(root),
                    model_config=saved['model_config'], input_size_xyz=size, spacing_mm=spacing,
                    latent_shape_czyx=latent_shape, encoding='latent_mean', storage_dtype='float32',
                    stored_values='raw_unscaled', device=args.device, amp=use_amp,
                    latent_scaling_file='latent_scaling.json',
                    diffusion_input_rule='np.load(latent_file, allow_pickle=False) * scale_factor',
                    decoder_input_rule='diffusion_latent / scale_factor',
                    splits={group: [] for group in ('train', 'validation', 'test')})
    manifest_path = output / 'latent_manifest.json'
    atomic_json(manifest, manifest_path)
    moments = RunningMoments()
    channel_moments = [RunningMoments() for _ in range(channels)]
    completed = 0
    try:
        with torch.inference_mode():
            for group in ('train', 'validation', 'test'):
                for record in splits[group]:
                    array, _, reference = read_case(root, record, size, spacing)
                    x = torch.from_numpy(np.ascontiguousarray(array))[None, None].to(device)
                    with torch.amp.autocast(device_type=args.device, enabled=use_amp, dtype=torch.float16):
                        mu, _ = model.encode(x)
                    latent = np.ascontiguousarray(mu[0].float().cpu().numpy())
                    if latent.shape != latent_shape or not np.isfinite(latent).all():
                        raise ValueError(f'{record["ct"]}: invalid latent shape or nonfinite values.')
                    stem = Path(record['ct']).name[:-len('.nii.gz')]
                    latent_path = output / group / f'{stem}_latent_mu.npy'
                    save_latent(latent, latent_path, latent_shape)
                    if group == 'train':
                        moments.update(latent)
                        for channel in range(channels):
                            channel_moments[channel].update(latent[channel])
                    exported = dict(patient=record['patient'], ct=record['ct'], mask=record['mask'],
                                    latent=str(latent_path.relative_to(output)), shape_czyx=list(latent_shape),
                                    latent_sha256=hashlib.sha256(latent_path.read_bytes()).hexdigest(),
                                    ct_origin_xyz=list(reference.GetOrigin()), ct_direction=list(reference.GetDirection()),
                                    ct_spacing_xyz=list(reference.GetSpacing()), ct_size_xyz=list(reference.GetSize()))
                    manifest['splits'][group].append(exported)
                    completed += 1
                    manifest['completed_scans'] = completed
                    atomic_json(manifest, manifest_path)
                    print(f'[{completed}/{len(all_records)}] {group}: {record["patient"]} -> {latent_path.name}', flush=True)
                    del x, mu
        training_stats = moments.stats()
        if training_stats['std'] <= 1e-8:
            raise ValueError('Training latent standard deviation is effectively zero; scaling is undefined.')
        scale = 1 / training_stats['std']
        scaling = dict(format_version=1, scale_factor=scale, scope='training_split_only',
                       estimation='All elements of all training latent means; global population standard deviation',
                       training_scans=len(splits['train']), training_patients=len({r['patient'] for r in splits['train']}),
                       training_statistics=training_stats,
                       training_channel_statistics=[m.stats() for m in channel_moments],
                       scale_applied_to_saved_arrays=False, mean_subtracted=False,
                       scaled_training_std=training_stats['std'] * scale,
                       diffusion_input_rule='raw_latent * scale_factor', decoder_input_rule='diffusion_latent / scale_factor',
                       checkpoint_sha256=manifest['checkpoint_sha256'], dataset_fingerprint=manifest['dataset_fingerprint'])
        atomic_json(scaling, output / 'latent_scaling.json')
        manifest.update(status='complete', completed_scans=completed,
                        runtime_seconds=time.perf_counter()-started,
                        peak_allocated_vram_gib=torch.cuda.max_memory_allocated()/1024**3 if args.device=='cuda' else None)
        atomic_json(manifest, manifest_path)
    except BaseException as exc:
        manifest.update(status='incomplete', completed_scans=completed,
                        error_type=type(exc).__name__, error=str(exc), runtime_seconds=time.perf_counter()-started)
        atomic_json(manifest, manifest_path)
        raise
    print(f'\nFinished: {completed} latent files.\nTraining latent std: {training_stats["std"]:.6f}\n'
          f'Scale factor: {scale:.6f}\nRuntime: {time.perf_counter()-started:.1f} seconds.\nOutput: {output}')
    print('Arrays are RAW and UNSCALED. Multiply by the saved scale factor once during diffusion training; divide before decoding.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
