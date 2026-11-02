"""Heart-part definitions and physical binary-mask alignment, independent of Qt."""
from pathlib import Path
import numpy as np
import SimpleITK as sitk

HEART_PARTS = {
    'myocardium': ('Myocardium', '#E76573'),
    'atrium_left': ('Left atrium', '#D9A441'),
    'ventricle_left': ('Left ventricle', '#F18C45'),
    'atrium_right': ('Right atrium', '#6599ED'),
    'ventricle_right': ('Right ventricle', '#58C7CF'),
    'aorta': ('Aorta', '#C07EE2'),
    'pulmonary_artery': ('Pulmonary artery', '#77BD76'),
}
PARTS = {**HEART_PARTS, 'pericardial_effusion': ('Pericardial effusion', '#E4D154')}
HEART_PREFIXED = {'myocardium', 'atrium_left', 'ventricle_left', 'atrium_right', 'ventricle_right'}


def mask_filename(key, scan_stem, prepared=False):
    """Every published mask carries its source CT stem; grids remain distinguishable."""
    name = 'heart_' + key if key in HEART_PREFIXED else key
    return name + ('_prepared_' if prepared else '_') + scan_stem + '.nii.gz'


def mask_path(folder, key, scan_stem=None, prepared=None, allow_legacy=True):
    """Resolve scan-specific names plus both legacy TotalSegmentator conventions.

    Never wildcard-match another scan. Shared-folder imports select a scan first.
    """
    stems = (key, 'heart_' + key) if key in HEART_PREFIXED else (key,)
    folder = Path(folder)
    names = []
    if scan_stem:
        canonical = 'heart_' + key if key in HEART_PREFIXED else key
        variants = [canonical] + [s for s in stems if s != canonical]
        grids = (True, False) if prepared is None else (prepared,)
        for is_prepared in grids:
            names.extend(s + ('_prepared_' if is_prepared else '_') + scan_stem for s in variants)
    if allow_legacy:
        names.extend(stems)
    for stem in names:
        for suffix in ('.nii.gz', '.nii'):
            path = folder / (stem + suffix)
            if path.is_file():
                return path
    return folder / (mask_filename(key, scan_stem, bool(prepared)) if scan_stem else key + '.nii.gz')


def mask_cases(folder):
    """List explicit case suffixes for a folder import without loading image data."""
    prefixes = set()
    for key in PARTS:
        aliases = (key, 'heart_' + key) if key in HEART_PREFIXED else (key,)
        for alias in aliases:
            prefixes.update((alias + '_prepared_', alias + '_'))
    cases = set()
    for file in Path(folder).iterdir():
        name = file.name
        if name.endswith('.nii.gz'): name = name[:-7]
        elif name.endswith('.nii'): name = name[:-4]
        else: continue
        for prefix in sorted(prefixes, key=len, reverse=True):
            if name.startswith(prefix) and name[len(prefix):]:
                cases.add(name[len(prefix):])
                break
    return sorted(cases)


def adopt_mask_name(folder, key, scan_stem, prepared=False, legacy_paths=(), report=lambda text: None):
    """Rename a legacy mask within its known case folder without rewriting pixels."""
    target = Path(folder) / mask_filename(key, scan_stem, prepared)
    if target.is_file(): return target
    source = mask_path(folder, key, scan_stem, prepared)
    if not source.is_file():
        source = next((Path(p) for p in legacy_paths if Path(p).is_file()), source)
    if source.is_file() and source.name.endswith('.nii'):
        target = target.with_name(target.name[:-3])
    if source.is_file() and source != target:
        source.replace(target)
        report('Renamed mask: ' + source.name + ' → ' + target.name)
    return target


def reference_scan_stem(path):
    """Infer the original name from this application's prepared CT filenames."""
    name = Path(path).name
    name = name[:-7] if name.endswith('.nii.gz') else name[:-4] if name.endswith('.nii') else Path(name).stem
    if name.startswith('CT_') and '_cardiac_' in name:
        return name[3:].rsplit('_cardiac_', 1)[0]
    return name


def read_binary(path):
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f'{Path(path).name}: expected a scalar 3D binary mask.')
    values = sitk.GetArrayViewFromImage(image)
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f'{Path(path).name}: expected binary labels 0/1.')
    return sitk.Cast(image, sitk.sitkUInt8)


def binary_has_foreground(path):
    """Keep the owning image alive until NumPy finishes reading its buffer.

    GetArrayViewFromImage(read_binary(path)) would leave a dangling view:
    the temporary image can be destroyed before the NumPy reduction starts.
    """
    image = read_binary(path)
    values = sitk.GetArrayViewFromImage(image)
    return bool(np.any(values))


def align_binary(image, reference, allow_empty=False):
    """Keep empty predictions valid; reject a nonempty mask wholly outside the CT."""
    aligned = sitk.Resample(image, reference, sitk.Transform(3, sitk.sitkIdentity),
                            sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    if not allow_empty and np.any(sitk.GetArrayViewFromImage(image)) and not np.any(sitk.GetArrayViewFromImage(aligned)):
        raise ValueError('A nonempty heart-part mask has no foreground on this CT grid. '
                         'Check that the masks belong to the same scan.')
    return aligned


def prepare_heart_parts(segmentation_dir, prepared_dir, reference_path, cancel_check=lambda: None, scan_stem=None):
    """Save independent binary labels; never clip them against the pericardium."""
    reference = sitk.ReadImage(str(reference_path))
    scan_stem = scan_stem or reference_scan_stem(reference_path)
    prepared_dir = Path(prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for key in HEART_PARTS:
        cancel_check()
        source = mask_path(segmentation_dir, key, scan_stem, prepared=False)
        if not source.is_file():
            raise RuntimeError(f'heartchambers_highres did not produce a mask for {key} '
                               '(with or without the heart_ prefix). '
                               'Check heartchambers_segmentation.log and the TotalSegmentator license.')
        image = read_binary(source)
        # An empty prepared label is possible when a vessel is outside the crop.
        aligned = sitk.Resample(image, reference, sitk.Transform(3, sitk.sitkIdentity),
                                sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        target = prepared_dir / mask_filename(key, scan_stem, prepared=True)
        sitk.WriteImage(aligned, str(target), True)
        raw_count = int(np.count_nonzero(sitk.GetArrayViewFromImage(image)))
        count = int(np.count_nonzero(sitk.GetArrayViewFromImage(aligned)))
        records[key] = dict(raw_output=str(source), prepared_output=str(target),
                            raw_voxels=raw_count, prepared_voxels=count,
                            raw_volume_ml=raw_count * float(np.prod(image.GetSpacing())) / 1000,
                            prepared_volume_ml=count * float(np.prod(reference.GetSpacing())) / 1000)
    if not any(r['raw_voxels'] for r in records.values()):
        raise ValueError('All heartchambers_highres masks are empty. Inspect this segmentation before use.')
    return records
