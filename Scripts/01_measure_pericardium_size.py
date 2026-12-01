#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 2.5_measure_pericardium_size.py
"""Measure all pericardium masks; estimate crop sizes at 1 mm spacing.

Place in the project root or Scripts/. Run:
    python3 01_measure_pericardium_size.py
    python3 01_measure_pericardium_size.py --margin-mm 10

Measurements do not modify or resample the masks. Bounding boxes follow
native image axes, as in the original script. Different reconstructions of
one case are measured separately.
"""
import argparse
import csv
import math
from pathlib import Path


def default_folder():
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent if script_dir.name.lower() == 'scripts' else script_dir
    return project_dir / 'Healthy_Images'


def crop_dimensions(bbox_mm, margin_mm, spacing_mm):
    return tuple(math.ceil((v + 2 * margin_mm) / spacing_mm) for v in bbox_mm)


def measure(path, margin_mm, spacing_mm, sitk):
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Expected a scalar 3D mask')
    spacing = image.GetSpacing()
    if any(not math.isfinite(s) or s <= 0 for s in spacing):
        raise ValueError('Invalid voxel spacing')
    # A binary pericardium mask: all positive voxels belong to the mask.
    binary = sitk.Cast(image > 0, sitk.sitkUInt8)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(binary)
    if not stats.HasLabel(1):
        raise ValueError('Empty mask')
    bbox = stats.GetBoundingBox(1)  # x, y, z, size_x, size_y, size_z
    extent = tuple(bbox[3 + i] * spacing[i] for i in range(3))
    required = crop_dimensions(extent, margin_mm, spacing_mm)
    count = int(stats.GetNumberOfPixels(1))
    result = {
        'file': path.name, 'status': 'OK', 'error': '',
        'mask_voxels': count,
        'volume_ml': count * math.prod(spacing) / 1000.0,
        'target_spacing_mm': spacing_mm, 'margin_per_side_mm': margin_mm,
        'cubic_crop_voxels': max(required),
        'fits_144_cube': max(required) <= 144,
    }
    for i, axis in enumerate('xyz'):
        result[f'spacing_{axis}_mm'] = spacing[i]
        result[f'bbox_{axis}_voxels'] = bbox[3 + i]
        result[f'bbox_{axis}_mm'] = extent[i]
        result[f'crop_{axis}_voxels'] = required[i]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--folder', type=Path, default=default_folder(), help='Default: project/Healthy_Images')
    parser.add_argument('--margin-mm', type=float, default=15.0, help='Margin on EACH side (default: 15 mm)')
    parser.add_argument('--spacing-mm', type=float, default=1.0, help='Target isotropic spacing (default: 1 mm)')
    parser.add_argument('--report', type=Path, help='CSV path; default: Healthy_Images/pericardium_size_report.csv')
    args = parser.parse_args()
    if not math.isfinite(args.margin_mm) or args.margin_mm < 0:
        parser.error('--margin-mm must be finite and nonnegative')
    if not math.isfinite(args.spacing_mm) or args.spacing_mm <= 0:
        parser.error('--spacing-mm must be finite and positive')
    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f'Folder not found: {folder}. Use --folder /path/to/Healthy_Images')
    paths = sorted(p for p in folder.iterdir() if p.is_file() and
                   p.name.lower().endswith(('_pericardium.nii.gz', '_pericardium.nii', 'pericardium.nii.gz', 'pericardium.nii')))
    if not paths:
        parser.error(f'No pericardium NIfTI masks found in {folder}')
    try:
        import SimpleITK as sitk
    except ImportError:
        parser.error('SimpleITK is missing. Activate your environment or run: python3 -m pip install SimpleITK')
    print(f'Folder: {folder}\nMasks: {len(paths)}')
    print(f'Target spacing: {args.spacing_mm:g} mm; margin per side: {args.margin_mm:g} mm')
    rows = []
    for index, path in enumerate(paths, 1):
        try:
            row = measure(path, args.margin_mm, args.spacing_mm, sitk)
            dims = tuple(row[f'crop_{a}_voxels'] for a in 'xyz')
            print(f'[{index}/{len(paths)}] {path.name}: {row["volume_ml"]:.1f} mL; crop {dims} voxels (X, Y, Z)')
        except Exception as exc:
            row = {'file': path.name, 'status': 'ERROR', 'error': str(exc)}
            print(f'[{index}/{len(paths)}] ERROR: {path.name}: {exc}')
        rows.append(row)
    valid = [r for r in rows if r['status'] == 'OK']
    valid.sort(key=lambda r: r['volume_ml'], reverse=True)
    report = args.report.expanduser().resolve() if args.report else folder / 'pericardium_size_report.csv'
    fields = list(dict.fromkeys(key for row in rows for key in row))
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(valid + [r for r in rows if r['status'] != 'OK'])
    print(f'\nMeasured: {len(valid)}; errors/empty masks: {len(rows) - len(valid)}\nCSV: {report}')
    if not valid:
        return 1
    largest = valid[0]
    biggest_crop = max(valid, key=lambda r: r['cubic_crop_voxels'])
    maxima = tuple(max(r[f'crop_{a}_voxels'] for r in valid) for a in 'xyz')
    side = max(maxima)
    rounded = math.ceil(side / 16) * 16
    print(f'\nLargest mask by physical volume: {largest["file"]} ({largest["volume_ml"]:.1f} mL)')
    print(f'Largest required cubic crop: {biggest_crop["file"]} ({biggest_crop["cubic_crop_voxels"]} voxels per side)')
    print(f'Crop covering every measured bounding box (X, Y, Z): {maxima} voxels')
    print(f'Minimum shared cube at {args.spacing_mm:g} mm: {side} x {side} x {side}')
    print(f'Same cube rounded up to a multiple of 16: {rounded} x {rounded} x {rounded}')
    too_large = [r for r in valid if not r['fits_144_cube']]
    print(f'144 x 144 x 144 at {args.spacing_mm:g} mm: {len(too_large)} of {len(valid)} masks do not fit with the margin.')
    print('These sizes include all positive mask voxels. Inspect outliers before choosing your training crop.')
    print('No masks were resampled or modified. Crop sizes refer to native image axes.')
    return 1 if len(valid) != len(rows) else 0


if __name__ == '__main__':
    raise SystemExit(main())
