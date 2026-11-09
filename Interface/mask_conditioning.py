"""Native-grid seven-mask conditioning, matching training scripts 7d/8b and 10.

No Qt or PyTorch imports: input checks also run in the GUI's worker process.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# Default training run. Change only this name to switch both the diffusion
# checkpoint and its matching conditioned export/scaling folder in the GUI.
# A checkpoint file can also be selected in the anomaly dialog without editing code.
EXPERIMENT = 'combined_mask_conditioned_2020_2021_v2'
STRUCTURES = ('heart_myocardium', 'heart_atrium_left', 'heart_ventricle_left',
              'heart_atrium_right', 'heart_ventricle_right', 'aorta', 'pulmonary_artery')
PART_KEYS = ('myocardium', 'atrium_left', 'ventricle_left',
             'atrium_right', 'ventricle_right', 'aorta', 'pulmonary_artery')
LATENT_SHAPE = (4, 52, 52, 52)
CONDITION_SHAPE = (7, 52, 52, 52)


def same_grid(first, second):
    return (first.GetDimension() == second.GetDimension() == 3
            and all(np.allclose(getattr(first, key)(), getattr(second, key)(), rtol=0, atol=1e-5)
                    for key in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection')))


def validate_heart_images(images, reference):
    missing = [name for key, name in zip(PART_KEYS, STRUCTURES) if key not in images]
    if missing:
        raise ValueError('Missing heart masks: ' + ', '.join(missing) + '. Prepare with heart parts or import their prepared masks folder.')
    for key, name in zip(PART_KEYS, STRUCTURES):
        image = images[key]
        if image.GetNumberOfComponentsPerPixel() != 1 or not same_grid(image, reference):
            raise ValueError(name + ': mask must match the native prepared CT grid exactly. Import the prepared 208³ masks, not the original-resolution segmentation.')
        values = sitk.GetArrayViewFromImage(image)  # image owns this buffer throughout validation.
        if not np.isin(values, (0, 1)).all() or not values.any():
            raise ValueError(name + ': expected a nonempty binary 0/1 mask on the prepared CT grid.')


def read_heart_images(paths, reference):
    if len(paths) != len(STRUCTURES):
        raise ValueError('All seven heart-mask paths are required in the fixed training channel order.')
    images = {key: sitk.ReadImage(str(path)) for key, path in zip(PART_KEYS, paths)}
    validate_heart_images(images, reference)
    return images


def pool_masks(images):
    """Training protocol: 4³ block occupancy, CZYX, float16 storage then float32.

    This is not nearest-neighbor downsampling or a pericardium intersection.
    The float16 round trip matches the saved training pairs and script 10.
    """
    result = []
    for key in PART_KEYS:
        image = images[key]
        values = sitk.GetArrayViewFromImage(image)
        if values.shape != (208, 208, 208):
            raise ValueError('Heart masks must be 208³ before pooling.')
        result.append(values.reshape(52, 4, 52, 4, 52, 4).mean(axis=(1, 3, 5), dtype=np.float32))
    return np.ascontiguousarray(result, dtype=np.float16).astype(np.float32)


def autoencoder_path(root, manifest):
    root = Path(root).resolve()
    relative = Path(manifest['checkpoint_relative'])
    path = (root / relative).resolve()
    if relative.is_absolute() or root not in path.parents:
        raise ValueError('Expected a relative frozen autoencoder path inside the conditioned export folder.')
    return path


def read_export(root):
    """Validate metadata exactly as read_prepared in mask_conditioning_common.

    Only metadata is needed at inference; training latent NPZ files are not read.
    AE bytes are checked separately, allowing an explicitly relocated frozen AE.
    """
    root = Path(root)
    manifest_path = root / 'conditioned_manifest.json'
    scale_path = root / 'latent_scaling.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    scale = json.loads(scale_path.read_text(encoding='utf-8'))
    if (manifest.get('status') != 'complete' or manifest.get('format') != 'heart_mask_conditioning_v1'
            or manifest.get('structures') != list(STRUCTURES)
            or manifest.get('stored_values') != 'raw_unscaled' or manifest.get('encoding') != 'latent_mean'
            or tuple(manifest.get('latent_shape_czyx', ())) != LATENT_SHAPE):
        raise ValueError('Select the NEW complete conditioned export with the fixed seven-mask channel order (conditioned_manifest.json).')
    if (scale.get('scope') != 'eligible_original_training_patients_only'
            or scale.get('scale_applied_to_saved_arrays') is not False
            or scale.get('mean_subtracted') is not False
            or scale.get('checkpoint_sha256') != manifest['checkpoint_sha256']
            or scale.get('preparation_signature') != manifest['preparation_signature']):
        raise ValueError('Invalid conditioned export/scaling provenance.')
    factor = float(scale['scale_factor'])
    if (not math.isfinite(factor) or factor <= 0
            or not math.isclose(factor * scale['training_std'], 1., rel_tol=1e-5)):
        raise ValueError('Invalid training-only latent scale factor.')
    groups = ('train', 'validation', 'test')
    splits = manifest['splits']
    if set(splits) != set(groups):
        raise ValueError('Expected original train, validation and test splits.')
    originals = {g: [r for r in splits[g] if r['variant'] == 0] for g in groups}
    if any(not originals[g] for g in groups):
        raise ValueError('Original patient splits must be nonempty.')
    patients, scans = {}, set()
    for group in groups:
        for record in originals[group]:
            patient = record['patient']
            if not re.fullmatch(r'IRM_\d{2}-\d{4}', patient):
                raise ValueError('Unexpected patient ID in conditioned export: ' + str(patient))
            if patient in patients and patients[patient] != group:
                raise ValueError('Conditioned export patient crosses split boundaries.')
            patients[patient] = group
            if record['ct'] in scans:
                raise ValueError('Duplicate original CT in conditioned export.')
            scans.add(record['ct'])
    seen = set()
    for group in groups:
        for record in splits[group]:
            if (record['sample_id'] in seen or patients.get(record['patient']) != group
                    or record['split'] != group or (group != 'train' and record['variant'] != 0)):
                raise ValueError('Duplicate sample, held-out augmentation or changed patient split.')
            seen.add(record['sample_id'])
    if scale['original_training_scans'] != len(originals['train']):
        raise ValueError('Scaling count differs from original training scans.')
    signature = hashlib.sha256(manifest_path.read_bytes() + scale_path.read_bytes()).hexdigest()
    return manifest, factor, signature
