#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 3_prepare_heart.py
"""Prepare all matching CT/pericardium pairs from Semi_Healthy_Images.

Defaults: project/Semi_Healthy_Images -> project/Semi_Healthy_Prepared/<CT filename stem>/.
Outputs per scan: HU crop, masked normalized CT, original unbuffered mask.
Each output is 208^3 at 1 mm. Native CT orientation is retained.
Unmatched or ambiguous files are skipped and logged; valid pairs continue.
Use --strict-pairing to stop the batch on any pairing issue.
Dependencies: numpy, SimpleITK. Run from the project with:
    python Scripts/02a_prepare_heart.py
"""
import argparse
import csv
from pathlib import Path
import tempfile
import time

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
PROJECT = (SCRIPT_DIRECTORY.parent
           if SCRIPT_DIRECTORY.name.lower() == 'scripts' else SCRIPT_DIRECTORY)
TARGET_SIZE = (208, 208, 208)
TARGET_SPACING = (1.0, 1.0, 1.0)
MARGIN_MM = 15.0
BUFFER_VOXELS = 3
HU_MIN, HU_MAX = -200.0, 150.0
SUFFIX = '_cardiac_208x208x208_1p0mm'
REPORT_FIELDS = ('scan', 'ct_source', 'mask_source', 'status', 'note',
                 'bbox_x_mm', 'bbox_y_mm', 'bbox_z_mm', 'mask_resampled_to_ct',
                 'prepared_mask_voxels', 'hu_output', 'normalized_output', 'mask_output')


def nifti_stem(path):
    name = path.name
    if name.lower().endswith('.nii.gz'):
        return name[:-7]
    if name.lower().endswith('.nii'):
        return name[:-4]
    return None


def discover_pairs(folder, strict=False):
    """Match full filename prefixes, not just patient IDs; refuse ambiguity."""
    index = {}
    for path in sorted(folder.rglob('*')):
        if path.is_file():
            stem = nifti_stem(path)
            if stem is not None:
                index.setdefault(stem, []).append(path)
    pairs, errors, used = [], [], set()
    for stem, masks in sorted(index.items()):
        if not stem.lower().endswith('_pericardium'):
            continue
        prefix = stem[:-len('_pericardium')]
        cts = index.get(prefix, [])
        if len(masks) != 1 or len(cts) != 1:
            errors.append(f'{prefix}: found {len(cts)} matching CTs and {len(masks)} masks.')
            continue
        pairs.append((prefix, cts[0], masks[0]))
        used.update((cts[0], masks[0]))
    for paths in index.values():
        for path in paths:
            if path not in used and not nifti_stem(path).lower().endswith('_pericardium'):
                errors.append(f'Unmatched NIfTI: {path}')
    if not pairs:
        errors.append('No CT/pericardium pairs found. Masks must be named <CT stem>_pericardium.nii[.gz].')
    if not pairs or (strict and errors):
        raise ValueError('Pairing check failed; no scans prepared:\n' + '\n'.join(errors))
    return pairs, errors


def same_geometry(a, b):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=0, atol=1e-5)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=0, atol=1e-5)
            and np.allclose(a.GetDirection(), b.GetDirection(), rtol=0, atol=1e-5))


def output_names(stem):
    base = stem + SUFFIX
    return (f'CT_{base}_HU.nii.gz', f'CT_{base}_masked_normalized.nii.gz',
            f'pericardium_{base}.nii.gz')


def validate_outputs(paths):
    hu, normalized, mask = (sitk.ReadImage(str(path)) for path in paths)
    for image in (hu, normalized, mask):
        if (image.GetSize() != TARGET_SIZE
                or not np.allclose(image.GetSpacing(), TARGET_SPACING, rtol=0, atol=1e-5)):
            raise ValueError('Saved output dimensions or spacing are incorrect.')
    if not same_geometry(hu, normalized) or not same_geometry(hu, mask):
        raise ValueError('Saved CT and mask geometries differ.')
    values = sitk.GetArrayViewFromImage(normalized)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError('Saved normalized CT is outside [0, 1] or nonfinite.')
    labels = sitk.GetArrayViewFromImage(mask)
    if not np.isin(labels, (0, 1)).all() or not np.any(labels):
        raise ValueError('Saved mask is empty or not binary.')


def prepare_pair(stem, ct_path, mask_path, output_root, overwrite=False):
    record = dict.fromkeys(REPORT_FIELDS, '')
    record.update(scan=stem, ct_source=str(ct_path), mask_source=str(mask_path))
    destination = output_root / stem
    names = output_names(stem)
    paths = [destination / name for name in names]
    record.update(hu_output=str(paths[0]), normalized_output=str(paths[1]), mask_output=str(paths[2]))
    # Default reruns do not overwrite results; validate existing completed cases.
    if destination.exists() and not overwrite:
        if not all(path.is_file() for path in paths):
            raise ValueError(f'Incomplete output folder: {destination}. Rerun with --overwrite.')
        validate_outputs(paths)
        record.update(status='skipped', note='Existing outputs validated; use --overwrite to regenerate.')
        return record

    ct = sitk.ReadImage(str(ct_path), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(mask_path))
    if any(im.GetDimension() != 3 or im.GetNumberOfComponentsPerPixel() != 1 for im in (ct, mask)):
        raise ValueError('CT and mask must be scalar 3D images.')
    if not np.isin(sitk.GetArrayViewFromImage(mask), (0, 1)).all():
        raise ValueError('Expected a binary pericardium-only mask with labels 0/1.')
    resampled = not same_geometry(ct, mask)
    if resampled:
        mask = sitk.Resample(mask, ct, sitk.Transform(3, sitk.sitkIdentity),
                             sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    mask = sitk.Cast(mask > 0, sitk.sitkUInt8)
    statistics = sitk.LabelShapeStatisticsImageFilter()
    statistics.Execute(mask)
    if not statistics.HasLabel(1):
        raise ValueError('Pericardium mask is empty after alignment to CT.')
    bbox = statistics.GetBoundingBox(1)  # x, y, z, size_x, size_y, size_z
    start = np.asarray(bbox[:3], dtype=float)
    size = np.asarray(bbox[3:], dtype=float)
    bbox_mm = size * np.asarray(ct.GetSpacing())
    needed = bbox_mm + 2 * MARGIN_MM
    available = np.asarray(TARGET_SIZE) * np.asarray(TARGET_SPACING)
    if np.any(needed > available + 1e-6):
        raise ValueError(f'Mask plus {MARGIN_MM:g} mm margin needs {needed.round(2).tolist()} mm; '
                         f'available {available.tolist()} mm. Crop refused.')
    center = ct.TransformContinuousIndexToPhysicalPoint(tuple((start + (size - 1) / 2).tolist()))
    direction = np.asarray(ct.GetDirection()).reshape(3, 3)
    half_extent = (np.asarray(TARGET_SIZE) - 1) * np.asarray(TARGET_SPACING) / 2
    origin = tuple((np.asarray(center) - direction @ half_extent).tolist())

    def resample(image, interpolation, outside, pixel_type):
        return sitk.Resample(image, list(TARGET_SIZE), sitk.Transform(3, sitk.sitkIdentity),
                             interpolation, origin, TARGET_SPACING, ct.GetDirection(), outside, pixel_type)

    cropped_ct = resample(ct, sitk.sitkLinear, -1000, sitk.sitkFloat32)
    cropped_mask = resample(mask, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    mask_values = sitk.GetArrayViewFromImage(cropped_mask)
    if not np.any(mask_values):
        raise ValueError('Prepared mask is empty.')
    if any(np.any(face) for face in (mask_values[0], mask_values[-1], mask_values[:, 0],
                                    mask_values[:, -1], mask_values[:, :, 0], mask_values[:, :, -1])):
        raise ValueError('Prepared pericardium touches a crop boundary; inspect this case.')
    buffered_mask = sitk.BinaryDilate(cropped_mask, [BUFFER_VOXELS] * 3, sitk.sitkBall,
                                     backgroundValue=0, foregroundValue=1)
    values = sitk.GetArrayFromImage(cropped_ct)
    if not np.isfinite(values).all():
        raise ValueError('CT crop contains nonfinite intensities.')
    normalized_values = ((np.clip(values, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32)
    normalized_values[sitk.GetArrayViewFromImage(buffered_mask) == 0] = 0
    normalized_ct = sitk.GetImageFromArray(normalized_values)
    normalized_ct.CopyInformation(cropped_ct)

    # Validate all three temporary files before publishing this case's results.
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=output_root) as temporary:
        temporary_paths = [Path(temporary) / name for name in names]
        for image, path in zip((cropped_ct, normalized_ct, cropped_mask), temporary_paths):
            sitk.WriteImage(image, str(path), True)
        validate_outputs(temporary_paths)
        if not destination.exists():
            Path(temporary).rename(destination)
        else:
            for temporary_path, final_path in zip(temporary_paths, paths):
                temporary_path.replace(final_path)
    record.update(status='prepared', bbox_x_mm=float(bbox_mm[0]), bbox_y_mm=float(bbox_mm[1]),
                  bbox_z_mm=float(bbox_mm[2]), mask_resampled_to_ct=resampled,
                  prepared_mask_voxels=int(np.count_nonzero(mask_values)), note='Native CT orientation retained.')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', '--folder', type=Path, default=PROJECT / 'Semi_Healthy_Images')
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'Semi_Healthy_Prepared')
    parser.add_argument('--strict-pairing', action='store_true',
                        help='Stop before processing if any NIfTI is unmatched or ambiguous.')
    parser.add_argument('--overwrite', action='store_true', help='Regenerate existing case outputs.')
    parser.add_argument('--dry-run', action='store_true', help='Check filename pairing only; write nothing.')
    args = parser.parse_args()
    source, output = args.input_dir.expanduser().resolve(), args.output_dir.expanduser().resolve()
    if not source.is_dir():
        parser.error(f'Input folder not found: {source}. Use --input-dir /path/to/Semi_Healthy_Images')
    if output == source or source in output.parents or output in source.parents:
        parser.error('Input and output must be separate folders, neither inside the other.')
    try:
        pairs, pairing_issues = discover_pairs(source, strict=args.strict_pairing)
    except ValueError as exc:
        parser.error(str(exc))
    for issue in pairing_issues:
        print(f'PAIRING WARNING (skipped): {issue}', flush=True)
    print(f'Input: {source}\nOutput: {output}\nMatched CT/mask pairs: {len(pairs)}', flush=True)
    print(f'Grid: {TARGET_SIZE}; spacing: {TARGET_SPACING} mm; margin: {MARGIN_MM:g} mm; '
          f'buffer: {BUFFER_VOXELS} mm; HU range: [{HU_MIN:g}, {HU_MAX:g}]', flush=True)
    if args.dry_run:
        for stem, ct, mask in pairs:
            print(f'{ct.name} -> {mask.name} -> {output / stem}')
        print('Filename pairing checked only. No images loaded or files written.')
        return 0
    global np, sitk
    import numpy as np
    import SimpleITK as sitk
    output.mkdir(parents=True, exist_ok=True)
    records, errors = [], 0
    for issue in pairing_issues:
        record = dict.fromkeys(REPORT_FIELDS, '')
        record.update(status='pairing_issue', note=issue)
        records.append(record)
    started = time.perf_counter()
    for number, (stem, ct, mask) in enumerate(pairs, 1):
        print(f'[{number}/{len(pairs)}] {stem}', flush=True)
        try:
            record = prepare_pair(stem, ct, mask, output, args.overwrite)
            print(f'  {record["status"].upper()}', flush=True)
        except (ValueError, RuntimeError, OSError) as exc:
            errors += 1
            record = dict.fromkeys(REPORT_FIELDS, '')
            record.update(scan=stem, ct_source=str(ct), mask_source=str(mask), status='error', note=str(exc))
            print(f'  ERROR: {exc}', flush=True)
        records.append(record)
    report = output / 'preparation_report.csv'
    with report.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    prepared = sum(r['status'] == 'prepared' for r in records)
    skipped = sum(r['status'] == 'skipped' for r in records)
    print(f'Finished in {time.perf_counter() - started:.1f} s: '
          f'{prepared} prepared, {skipped} existing, {errors} errors, {len(pairing_issues)} pairing warnings.\nReport: {report}', flush=True)
    return 2 if errors or pairing_issues else 0


if __name__ == '__main__':
    raise SystemExit(main())
