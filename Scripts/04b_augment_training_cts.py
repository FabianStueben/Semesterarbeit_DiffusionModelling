#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 7a_augment_training_cts.py
"""Create mild spatial variations of TRAINING CT/mask pairs only.

Uses the existing Healthy_Latents manifest to preserve patient splits.
Writes normalized CT + binary mask + transform JSON per augmented case, and
augmentation_manifest.json. Originals and validation/test files are unchanged.
These CTs must be encoded with the frozen autoencoder before diffusion can use
them. Do NOT discover a new split by scanning the augmented output folder.
Dependencies: numpy and SimpleITK (existing preparation environment); no GPU.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')

# EDIT THESE DEFAULTS. CLI options override them.
VARIANTS_PER_SCAN = 5      # 52 original training CTs -> 260 additional CTs.
MAX_ROTATION_DEG = 5.0    # Independently sampled around each physical axis.
MAX_SHIFT_MM = 3.0        # Each physical axis, positive or negative.
MAX_SCALE_CHANGE = 0.03   # Isotropic enlargement/shrinkage up to 3%.
BUFFER_MM = 3.0           # Protect the tissue buffer around the pericardium.
EDGE_CLEARANCE_MM = 1.0
SEED = 42

def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--latent-dir', type=Path, default=PROJECT / 'Healthy_Latents')
    p.add_argument('--data-dir', type=Path, help='Default: original CT root recorded in latent manifest.')
    p.add_argument('--output-dir', type=Path, default=PROJECT / 'Healthy_Augmented_Train')
    p.add_argument('--variants', type=int, default=VARIANTS_PER_SCAN)
    p.add_argument('--rotation-deg', type=float, default=MAX_ROTATION_DEG)
    p.add_argument('--shift-mm', type=float, default=MAX_SHIFT_MM)
    p.add_argument('--scale-change', type=float, default=MAX_SCALE_CHANGE)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--limit', type=int, help='Process only first N training scans for a smoke test.')
    a = p.parse_args(argv)
    if a.variants < 1 or (a.limit is not None and a.limit < 1):
        p.error('Variants and limit must be positive.')
    if any(not math.isfinite(v) or v < 0 for v in (a.rotation_deg, a.shift_mm, a.scale_change)) or a.scale_change >= 1:
        p.error('Transform ranges must be finite and nonnegative; scale-change must be below 1.')
    if a.seed < 0:
        p.error('Seed must be nonnegative.')
    return a

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, obj):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)

def child(root, relative):
    p = (root / relative).resolve()
    if root not in p.parents or not p.is_file():
        raise ValueError(f'Missing or unsafe source path: {relative}')
    return p

def check_splits(manifest):
    splits = manifest['splits']
    if manifest.get('status') != 'complete' or set(splits) != {'train', 'validation', 'test'}:
        raise ValueError('Expected a completed latent export with existing patient splits.')
    groups, seen = [], set()
    for name in ('train', 'validation', 'test'):
        if not splits[name]:
            raise ValueError(f'Empty split: {name}')
        patients = set()
        for r in splits[name]:
            if not all(r.get(k) for k in ('patient', 'ct', 'mask')) or r['ct'] in seen:
                raise ValueError('Incomplete or duplicate source record.')
            patients.add(r['patient'])
            seen.add(r['ct'])
        groups.append(patients)
    if any(groups[i] & groups[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError('Patient leakage between the original splits.')
    return splits

def touches_edge(a):
    return any(face.any() for face in (a[0], a[-1], a[:,0], a[:,-1], a[:,:,0], a[:,:,-1]))

def validate_output_location(data, output, splits):
    """Protect image folders while allowing outputs under a project-level root.

    Combined manifests use PROJECT as data_root, with CTs under
    Healthy_Prepared/ and Semi_Healthy_Prepared/. Outputs under PROJECT/data/
    are separate from those image folders and must be allowed.
    """
    data, output = data.resolve(), output.resolve()
    if output == data or output in data.parents:
        raise ValueError('Output must not be the source root or one of its parent folders.')
    source_folders = set()
    for records in splits.values():
        for record in records:
            for key in ('ct','mask'):
                relative = Path(record[key])
                source = (data / relative).resolve()
                if relative.is_absolute() or data not in source.parents:
                    raise ValueError(f'Unsafe source path: {relative}')
                # Protect each top-level source image folder. Flat source files
                # protect their parent instead.
                folder = (data/relative.parts[0]).resolve() if len(relative.parts)>1 else data
                source_folders.add(folder)
    for folder in source_folders:
        if output == folder or folder in output.parents or output in folder.parents:
            raise ValueError(f'Choose an output folder separate from source image folder: {folder}')

def main():
    args = arguments()
    import numpy as np
    import SimpleITK as sitk
    root = args.latent_dir.expanduser().resolve()
    source_manifest = root / 'latent_manifest.json'
    source = json.loads(source_manifest.read_text())
    splits = check_splits(source)
    data = (args.data_dir or Path(source['data_root'])).expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    validate_output_location(data, output, splits)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is not empty. Use a NEW --output-dir to avoid mixing runs.')
    output.mkdir(parents=True, exist_ok=True)
    records = splits['train'][:args.limit] if args.limit else splits['train']
    config = dict(variants_per_scan=args.variants, max_rotation_deg=args.rotation_deg,
                  max_shift_mm=args.shift_mm, max_scale_change=args.scale_change,
                  buffer_mm=BUFFER_MM, edge_clearance_mm=EDGE_CLEARANCE_MM, seed=args.seed,
                  interpolation_ct='linear', interpolation_mask='nearest_neighbor',
                  flips=False, intensity_augmentation=False)
    report = dict(format_version=1, status='in_progress', source_manifest=str(source_manifest),
                  source_manifest_sha256=sha(source_manifest), data_root=str(data),
                  checkpoint=source['checkpoint'], checkpoint_sha256=source['checkpoint_sha256'],
                  dataset_fingerprint=source['dataset_fingerprint'],
                  scope='training_patients_only', configuration=config,
                  original_splits=splits, augmented_train=[], smoke_test=args.limit is not None,
                  next_step='Encode originals and augmented training CTs with the SAME frozen autoencoder. '
                            'Keep original training-only scaling and original patient splits. '
                            'The existing diffusion trainer does not automatically load these CTs.')
    report_path = output / 'augmentation_manifest.json'
    write_json(report_path, report)
    start = time.monotonic()
    total = len(records) * args.variants
    print(f'{len(records)} training scans; {args.variants} variations each = {total} new CT/mask pairs.', flush=True)
    print(f'Output: {output}\nValidation/test patients are excluded.', flush=True)
    for record in records:
        ct_path, mask_path = (child(data, record[k]) for k in ('ct', 'mask'))
        ct = sitk.ReadImage(str(ct_path), sitk.sitkFloat32)
        mask = sitk.ReadImage(str(mask_path))
        if any(im.GetDimension() != 3 or im.GetNumberOfComponentsPerPixel() != 1 for im in (ct, mask)):
            raise ValueError('Expected scalar 3D images.')
        if tuple(ct.GetSize()) != (208,208,208) or not np.allclose(ct.GetSpacing(), (1,1,1)):
            raise ValueError(f'Unexpected grid: {ct_path}')
        for getter in ('GetSize','GetSpacing','GetOrigin','GetDirection'):
            if not np.allclose(getattr(ct,getter)(),getattr(mask,getter)(), rtol=0, atol=1e-5):
                raise ValueError(f'CT/mask geometry mismatch: {ct_path}')
        values, labels = sitk.GetArrayFromImage(ct), sitk.GetArrayFromImage(mask)
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError(f'CT must be normalized to [0,1]: {ct_path}')
        if not np.isin(labels,(0,1)).all() or not labels.any() or touches_edge(labels):
            raise ValueError(f'Mask is empty, nonbinary or clipped: {mask_path}')
        mask = sitk.Cast(mask, sitk.sitkUInt8)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(mask)
        center = stats.GetCentroid(1)
        bbox = stats.GetBoundingBox(1)
        # Conservatively protect the mask bounding box plus its existing buffer.
        lo = np.asarray(bbox[:3],float) - BUFFER_MM / np.asarray(ct.GetSpacing()) - 0.5
        hi = np.asarray(bbox[:3],float) + np.asarray(bbox[3:]) - 0.5 + BUFFER_MM / np.asarray(ct.GetSpacing())
        corners = [ct.TransformContinuousIndexToPhysicalPoint(tuple(v)) for v in itertools.product(*zip(lo,hi))]
        source_hashes = dict(ct=sha(ct_path), mask=sha(mask_path))
        source_key = hashlib.sha256(record['ct'].encode()).hexdigest()[:12]
        for variant in range(1,args.variants+1):
            # Independent deterministic seed: reruns/--limit preserve each variant.
            variant_seed = int.from_bytes(hashlib.sha256(f'{args.seed}|{record["ct"]}|{variant}'.encode()).digest()[:8],'little')
            rng = np.random.default_rng(variant_seed)
            for attempt in range(200):
                angles = rng.uniform(-args.rotation_deg,args.rotation_deg,3)
                shift = rng.uniform(-args.shift_mm,args.shift_mm,3)
                scale = float(rng.uniform(1-args.scale_change,1+args.scale_change))
                rotation = sitk.Euler3DTransform()
                rotation.SetRotation(*np.deg2rad(angles).tolist())
                forward = sitk.AffineTransform(3)
                forward.SetCenter(center)
                forward.SetMatrix((np.asarray(rotation.GetMatrix())*scale).tolist())
                forward.SetTranslation(shift.tolist())
                indices = np.asarray([ct.TransformPhysicalPointToContinuousIndex(forward.TransformPoint(c)) for c in corners])
                margin = EDGE_CLEARANCE_MM / np.asarray(ct.GetSpacing())
                if np.all(indices >= margin) and np.all(indices <= np.asarray(ct.GetSize())-1-margin):
                    break
            else:
                raise RuntimeError(f'Cannot safely transform {record["patient"]}; reduce ranges. No crop was accepted.')
            # SimpleITK resampling maps OUTPUT points back to INPUT points.
            inverse = forward.GetInverse()
            transformed_ct = sitk.Resample(ct,ct,inverse,sitk.sitkLinear,0.,sitk.sitkFloat32)
            transformed_mask = sitk.Resample(mask,ct,inverse,sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
            out_values = sitk.GetArrayFromImage(transformed_ct)
            out_mask = sitk.GetArrayFromImage(transformed_mask)
            if not np.isfinite(out_values).all() or out_values.min() < -1e-6 or out_values.max() > 1.000001:
                raise RuntimeError('Invalid augmented intensity values.')
            if not out_mask.any() or touches_edge(out_mask):
                raise RuntimeError('Empty/clipped augmented mask; output refused.')
            # Rough consistency check; expected volume changes with scale cubed.
            volume_ratio = float(out_mask.sum() / labels.sum())
            if abs(volume_ratio / scale**3 - 1) > 0.05:
                raise RuntimeError('Unexpected mask volume change; output refused.')
            case = output / f'{record["patient"]}_{source_key}_aug_{variant:02d}'
            case.mkdir()
            new_ct = case / 'CT_masked_normalized.nii.gz'
            new_mask = case / 'pericardium.nii.gz'
            sitk.WriteImage(transformed_ct,str(new_ct),True)
            sitk.WriteImage(transformed_mask,str(new_mask),True)
            item = dict(patient=record['patient'], split='train', variant=variant,
                        source_ct=record['ct'], source_mask=record['mask'], source_sha256=source_hashes,
                        ct=str(new_ct.relative_to(output)), mask=str(new_mask.relative_to(output)),
                        ct_sha256=sha(new_ct), mask_sha256=sha(new_mask), seed=variant_seed,
                        rotation_degrees=angles.tolist(), translation_mm=shift.tolist(), scale=scale,
                        center_physical_xyz=list(center), forward_matrix=list(forward.GetMatrix()),
                        transform_convention='forward: output = center + scale*rotation*(input-center) + translation; '
                                             'resampling uses its inverse',
                        mask_volume_ratio=volume_ratio, attempts=attempt+1)
            write_json(case / 'augmentation.json',item)
            report['augmented_train'].append(item)
            write_json(report_path,report)
            print(f'[{len(report["augmented_train"])}/{total}] {case.name}',flush=True)
    report.update(status='complete', new_ct_count=len(report['augmented_train']),
                  original_training_ct_count=len(splits['train']),
                  combined_training_ct_count=len(splits['train'])+len(report['augmented_train']),
                  runtime_minutes=(time.monotonic()-start)/60)
    write_json(report_path,report)
    print(f'Finished: {report["new_ct_count"]} additional training CTs. Manifest: {report_path}',flush=True)

if __name__ == '__main__':
    main()
