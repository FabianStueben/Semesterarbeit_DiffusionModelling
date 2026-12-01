# Retained semester thesis implementation. Original file: mask_effusion_conditioning_common.py
"""Separate eight-mask I/O for 7f and 8c; leaves the seven-mask pipeline untouched."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
EXPERIMENT = 'combined_mask_effusion_2014_2019_v1'
STRUCTURES = ('heart_myocardium', 'heart_atrium_left', 'heart_ventricle_left',
              'heart_atrium_right', 'heart_ventricle_right', 'aorta', 'pulmonary_artery', 'pericardial_effusion')
MASK_SUFFIX = '_cardiac_208x208x208_1p0mm.nii.gz'
GROUPS = ('train', 'validation', 'test')
LATENT_SHAPE = (4, 52, 52, 52)
CONDITION_SHAPE = (8, 52, 52, 52)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def child(root, name):
    root = Path(root).resolve(); name = Path(name)
    result = (root / name).resolve()
    if name.is_absolute() or root not in result.parents:
        raise ValueError(f'Expected a relative file beneath {root}: {name}')
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


def check_splits(splits):
    if set(splits) != set(GROUPS) or any(not splits[g] for g in GROUPS):
        raise ValueError('Nonempty original train, validation and test groups are required.')
    patients, scans = {}, set()
    for group in GROUPS:
        for record in splits[group]:
            patient = record['patient']
            if not re.fullmatch(r'IRM_\d{2}-\d{4}', patient):
                raise ValueError(f'Unexpected patient ID: {patient}')
            if patient in patients and patients[patient] != group:
                raise ValueError(f'Patient crosses split boundaries: {patient}')
            patients[patient] = group
            if record['ct'] in scans:
                raise ValueError('Duplicate original CT in splits.')
            scans.add(record['ct'])


def exclusions(paths, manual=()):
    result = set(manual)
    for path in paths:
        text = Path(path).read_text(encoding='utf-8-sig')
        for line in text.splitlines():
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            ids = re.findall(r'IRM[_-]\d{2}-\d{4}', line, re.I)
            if not ids:
                raise ValueError(f'Exclusion file line has no IRM patient ID: {line!r}')
            result.update(v.upper().replace('IRM-', 'IRM_') for v in ids)
    if any(not re.fullmatch(r'IRM_\d{2}-\d{4}', v) for v in result):
        raise ValueError('Use complete IDs such as IRM_14-1298 in exclusions.')
    return result


def same_grid(a, b):
    return all(np.allclose(getattr(a, key)(), getattr(b, key)(), rtol=0, atol=1e-4)
               for key in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'))


def structure_paths(ct_path):
    """Accept legacy 3b filenames and the viewer/3e prepared_<scan> names."""
    ct_path = Path(ct_path)
    name = ct_path.name
    stem = name[:-7] if name.endswith('.nii.gz') else ct_path.stem
    suffix = '_cardiac_208x208x208_1p0mm_masked_normalized'
    if not stem.startswith('CT_') or not stem.endswith(suffix):
        raise ValueError(f'Unexpected prepared CT name: {ct_path.name}')
    scan = stem[3:-len(suffix)]
    result = []
    for structure in STRUCTURES:
        candidates = {ct_path.parent / (structure + tail + ext)
                      for tail in ('_cardiac_208x208x208_1p0mm', '_prepared_' + scan, '')
                      for ext in ('.nii.gz', '.nii')}
        found = sorted(p for p in candidates if p.is_file())
        if len(found) != 1:
            raise ValueError(f'{ct_path.parent}: expected ONE {structure} mask, found {[p.name for p in found]}')
        result.append(found[0])
    return result


def read_case(project, record):
    """Validate CT, pericardium and eight conditions; only effusion may be empty."""
    import SimpleITK as sitk
    ct_path = child(project, record['ct'])
    ct = sitk.ReadImage(str(ct_path), sitk.sitkFloat32)
    if (ct.GetDimension() != 3 or ct.GetNumberOfComponentsPerPixel() != 1
            or ct.GetSize() != (208, 208, 208)
            or not np.allclose(ct.GetSpacing(), (1, 1, 1), rtol=0, atol=1e-5)):
        raise ValueError('CT must be scalar 208^3 at 1 mm.')
    values = sitk.GetArrayViewFromImage(ct)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError('Expected a prepared CT normalized to [0,1].')
    paths = [child(project, record['mask']), *structure_paths(ct_path)]
    masks = []
    for index, path in enumerate(paths):
        image = sitk.ReadImage(str(path))
        if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1 or not same_grid(ct, image):
            raise ValueError(f'Mask geometry differs from prepared CT: {path.name}')
        labels = sitk.GetArrayViewFromImage(image)
        if not np.isin(labels, (0, 1)).all() or (index < 8 and not labels.any()):
            raise ValueError(f'Expected binary mask; only effusion can be empty: {path.name}')
        masks.append(sitk.Cast(image, sitk.sitkUInt8))
    return ct, masks[0], masks[1:], [ct_path, *paths]


def pool_masks(masks):
    """Mean occupancy in each 4^3 block preserves thin structures; C,Z,Y,X."""
    import SimpleITK as sitk
    result = []
    for image in masks:
        values = sitk.GetArrayViewFromImage(image)
        if values.shape != (208, 208, 208):
            raise ValueError('Unexpected mask dimensions before pooling.')
        result.append(values.reshape(52, 4, 52, 4, 52, 4).mean(axis=(1, 3, 5), dtype=np.float32))
    return np.ascontiguousarray(result, dtype=np.float16)


def augment_case(ct, pericardium, masks, seed, degrees, scale_change, shift_mm):
    """Joint physical transform; protect pericardium + existing 3-mm buffer.

    Aorta/pulmonary artery can reach the cube boundary already and are cropped
    with the CT. Rejection sampling avoids clipping the protected heart ROI.
    """
    import SimpleITK as sitk
    stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(pericardium)
    center, box = stats.GetCentroid(1), stats.GetBoundingBox(1)
    lo = np.asarray(box[:3], float) - 3.5
    hi = np.asarray(box[:3], float) + np.asarray(box[3:]) + 2.5
    corners = [ct.TransformContinuousIndexToPhysicalPoint(tuple(v)) for v in itertools.product(*zip(lo, hi))]
    rng = np.random.default_rng(seed)
    for attempt in range(200):
        angles = rng.uniform(-degrees, degrees, 3)
        shift = rng.uniform(-shift_mm, shift_mm, 3)
        scale = float(rng.uniform(1-scale_change, 1+scale_change))
        rotation = sitk.Euler3DTransform(); rotation.SetRotation(*np.deg2rad(angles).tolist())
        forward = sitk.AffineTransform(3); forward.SetCenter(center)
        forward.SetMatrix((np.asarray(rotation.GetMatrix()) * scale).tolist())
        forward.SetTranslation(shift.tolist())
        indices = np.array([ct.TransformPhysicalPointToContinuousIndex(forward.TransformPoint(c)) for c in corners])
        if np.all(indices >= 1) and np.all(indices <= 206):
            break
    else:
        raise ValueError('No safe augmentation after 200 attempts; reduce ranges or inspect the crop.')
    inverse = forward.GetInverse()
    result_ct = sitk.Resample(ct, ct, inverse, sitk.sitkLinear, 0., sitk.sitkFloat32)
    result_p = sitk.Resample(pericardium, ct, inverse, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    result_masks = [sitk.Resample(mask, ct, inverse, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8) for mask in masks]
    p = sitk.GetArrayViewFromImage(result_p)
    original_count = np.count_nonzero(sitk.GetArrayViewFromImage(pericardium))
    ratio = float(np.count_nonzero(p) / original_count)
    if not p.any() or abs(ratio / scale**3 - 1) > .05:
        raise ValueError('Augmentation failed pericardium volume/truncation check.')
    if any(not sitk.GetArrayViewFromImage(mask).any() for mask in result_masks[:7]):
        raise ValueError('Augmentation emptied an anatomical mask.')
    return result_ct, result_masks, dict(seed=seed, rotation_degrees=angles.tolist(),
        translation_mm=shift.tolist(), scale=scale, center_physical_xyz=list(center),
        forward_matrix=list(forward.GetMatrix()), attempts=attempt+1,
        transform_convention='output=center+scale*rotation*(input-center)+translation; resample uses inverse')


def save_pair(path, latent, condition):
    if (latent.shape != LATENT_SHAPE or latent.dtype != np.float32 or not np.isfinite(latent).all()
            or condition.shape != CONDITION_SHAPE or not np.isfinite(condition).all()
            or condition.min() < 0 or condition.max() > 1):
        raise ValueError('Invalid latent/condition arrays.')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as handle:
        np.savez_compressed(handle, z=latent, condition=condition.astype(np.float16))
    temp.replace(path)


def load_pair(path):
    with np.load(path, allow_pickle=False) as data:
        z, c = data['z'], data['condition']
    if (z.shape != LATENT_SHAPE or z.dtype != np.float32 or c.shape != CONDITION_SHAPE
            or c.dtype != np.float16 or not np.isfinite(z).all() or not np.isfinite(c).all()
            or c.min() < 0 or c.max() > 1 or any(not channel.any() for channel in c[:7])):
        raise ValueError(f'Invalid latent/condition pair: {path}')
    return z, c


def read_prepared(root):
    root = Path(root).resolve()
    manifest_path = root / 'conditioned_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('status') != 'complete' or manifest.get('format') != 'heart_effusion_mask_conditioning_v1'
            or manifest.get('structures') != list(STRUCTURES)
            or manifest.get('stored_values') != 'raw_unscaled'
            or manifest.get('encoding') != 'latent_mean'
            or manifest.get('condition_shape_czyx') != list(CONDITION_SHAPE)):
        raise ValueError('Expected a complete 7f export with the fixed eight-channel order (effusion last).')
    scale = json.loads((root / 'latent_scaling.json').read_text())
    if (scale.get('scope') != 'eligible_original_training_patients_only'
            or scale.get('scale_applied_to_saved_arrays') is not False
            or scale.get('mean_subtracted') is not False
            or scale.get('checkpoint_sha256') != manifest['checkpoint_sha256']
            or scale.get('preparation_signature') != manifest['preparation_signature']):
        raise ValueError('Invalid scaling provenance.')
    factor = float(scale['scale_factor'])
    if not math.isfinite(factor) or factor <= 0 or not math.isclose(factor*scale['training_std'], 1., rel_tol=1e-5):
        raise ValueError('Invalid training-only scale factor.')
    originals = {g: [r for r in manifest['splits'][g] if r['variant'] == 0] for g in GROUPS}
    check_splits(originals)
    seen = set(); patients = {g: {r['patient'] for r in originals[g]} for g in GROUPS}
    for group in GROUPS:
        for r in manifest['splits'][group]:
            if (r['sample_id'] in seen or r['patient'] not in patients[group]
                    or r['split'] != group or (group != 'train' and r['variant'] != 0)):
                raise ValueError('Duplicate sample, held-out augmentation, or changed patient split.')
            seen.add(r['sample_id'])
    if scale['original_training_scans'] != len(originals['train']):
        raise ValueError('Scaling counts differ from original training scans.')
    checkpoint = child(root, manifest['checkpoint_relative'])
    if sha(checkpoint) != manifest['checkpoint_sha256']:
        raise ValueError('Frozen autoencoder checkpoint checksum differs.')
    manifest['checkpoint'] = str(checkpoint)
    signature = hashlib.sha256(manifest_path.read_bytes() + (root/'latent_scaling.json').read_bytes()).hexdigest()
    return manifest, scale, factor, LATENT_SHAPE, signature
