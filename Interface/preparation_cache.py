"""Validated reuse of per-case preparation outputs; independent of Qt."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import SimpleITK as sitk


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''): digest.update(chunk)
    return digest.hexdigest()


def read_manifest(folder):
    path = Path(folder) / 'run.json'
    if not path.is_file(): return {}
    try:
        result = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(result, dict): raise ValueError('Expected a JSON object.')
        return result
    except Exception as exc:
        raise ValueError(f'Cannot read existing run information in {folder}: {exc}') from exc


def case_directory(source, root, stem):
    """Prefer a stable case folder; reuse the newest matching legacy run if present."""
    source, root = Path(source).resolve(), Path(root).resolve()
    if (root / 'run.json').is_file():
        doc = read_manifest(root)
        if Path(doc.get('source_ct', '')).expanduser().resolve() == source:
            return root
    canonical = root / stem
    if canonical.exists():
        if not canonical.is_dir(): raise ValueError(f'Case destination is not a directory: {canonical}')
        return canonical
    candidates = []
    if root.is_dir():
        for path in root.iterdir():
            if not path.is_dir() or not path.name.startswith(stem + '_'): continue
            try: doc = read_manifest(path)
            except ValueError: continue
            if doc.get('source_ct') and Path(doc['source_ct']).expanduser().resolve() == source:
                candidates.append(path)
    return max(candidates, key=lambda p: p.stat().st_mtime_ns) if candidates else canonical


def atomic_json(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.run-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, indent=2)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def same_image(path, expected):
    """Compare physical geometry and values, preserving valid files byte for byte."""
    import training_preparation as prep
    try:
        actual = sitk.ReadImage(str(path))
        if not prep.same_geometry(actual, expected): return False
        return np.array_equal(sitk.GetArrayViewFromImage(actual), sitk.GetArrayViewFromImage(expected))
    except Exception:
        return False


def valid_binary(path, reference=None, nonempty=False):
    from anatomy_data import read_binary
    import training_preparation as prep
    try:
        image = read_binary(path)
        if reference is not None and not prep.same_geometry(image, reference): return False
        return not nonempty or bool(np.any(sitk.GetArrayViewFromImage(image)))
    except Exception:
        return False


def prepared_valid(paths, raw_mask, source_image):
    """Validate the crop and its dependency on the current native pericardium."""
    import training_preparation as prep
    try:
        prep.validate_outputs(paths)
        hu, normalized, mask = (sitk.ReadImage(str(p)) for p in paths)
        if not np.isfinite(sitk.GetArrayViewFromImage(hu)).all(): return False
        if not np.allclose(hu.GetDirection(), source_image.GetDirection(), atol=1e-5, rtol=0): return False
        expected_hu = sitk.Resample(sitk.Cast(source_image,sitk.sitkFloat32), hu,
                                    sitk.Transform(3,sitk.sitkIdentity),sitk.sitkLinear,-1000,sitk.sitkFloat32)
        # NIfTI stores its affine in float32; sub-voxel rounding can slightly
        # change interpolated HU when validating a previously saved crop.
        if not np.allclose(sitk.GetArrayViewFromImage(hu),sitk.GetArrayViewFromImage(expected_hu),atol=.02,rtol=0): return False
        if raw_mask is not None:
            raw = sitk.ReadImage(str(raw_mask))
            aligned = sitk.Resample(raw, source_image, sitk.Transform(3, sitk.sitkIdentity),
                                sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(aligned)
            if not stats.HasLabel(1): return False
            bbox = np.asarray(stats.GetBoundingBox(1))
            center = source_image.TransformContinuousIndexToPhysicalPoint(tuple((bbox[:3] + (bbox[3:] - 1) / 2).tolist()))
            half = (np.asarray(prep.TARGET_SIZE) - 1) * np.asarray(prep.TARGET_SPACING) / 2
            origin = np.asarray(center) - np.asarray(source_image.GetDirection()).reshape(3,3) @ half
            if not np.allclose(hu.GetOrigin(), origin, atol=1e-4, rtol=0): return False
            expected_mask = sitk.Resample(aligned, hu, sitk.Transform(3, sitk.sitkIdentity),
                                      sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            if not np.array_equal(sitk.GetArrayViewFromImage(mask), sitk.GetArrayViewFromImage(expected_mask)): return False
        buffered = sitk.BinaryDilate(mask, [prep.BUFFER_VOXELS]*3, sitk.sitkBall, backgroundValue=0, foregroundValue=1)
        values = np.clip(sitk.GetArrayFromImage(hu).astype(np.float32), prep.HU_MIN, prep.HU_MAX)
        values = (values - prep.HU_MIN) / (prep.HU_MAX - prep.HU_MIN)
        values[sitk.GetArrayViewFromImage(buffered) == 0] = 0
        return np.array_equal(values, sitk.GetArrayViewFromImage(normalized))
    except Exception:
        return False


def write_if_needed(image, target, overwrite=False):
    target = Path(target)
    if not overwrite and same_image(target, image): return 'reused'
    target.parent.mkdir(parents=True, exist_ok=True)
    compressed = target.name.endswith('.gz')
    fd, temporary = tempfile.mkstemp(prefix='.mask-', suffix='.nii.gz' if compressed else '.nii', dir=target.parent)
    os.close(fd)
    try:
        sitk.WriteImage(image, temporary, compressed)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return 'written'
