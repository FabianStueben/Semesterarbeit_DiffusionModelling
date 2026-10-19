#!/usr/bin/env python3
"""Replace combined trunk_cavities files with pericardium-only binary masks.

Put this script in the project's Scripts folder (or beside Semi_Healthy_Images),
then run:
    python3 2_extract_pericardium_masks.py

Optional preview, with no changes:
    python3 2_extract_pericardium_masks.py --dry-run

From Scripts, the default input is ../Semi_Healthy_Images. All remaining combined
masks are processed, including the copied 2014-2019 reserve cases. Previously
extracted *_pericardium files are skipped. Original filename prefixes and
extensions are retained; no subfolders are created.

Dependencies: numpy and SimpleITK (same as the supplied preparation script).
Official labels checked 2026-10-06:
https://github.com/wasserth/TotalSegmentator/blob/master/totalsegmentator/map_to_binary.py
0 = background; 1 = abdominal_cavity; 2 = thoracic_cavity;
3 = pericardium; 4 = mediastinum.

This script does not crop, resample, dilate, normalize, or modify CT files.
It processes only *_trunk_cavities.nii and *_trunk_cavities.nii.gz directly
inside the specified folder. Each source is deleted only after the saved
pericardium mask has been reopened and verified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import SimpleITK as sitk

PERICARDIUM_LABEL = 3
ALLOWED_LABELS = (0, 1, 2, 3, 4)
NAME_PATTERN = re.compile(r'^(?P<prefix>.+)_trunk_cavities(?P<extension>\.nii(?:\.gz)?)$', re.I)
SCRIPT_DIRECTORY = Path(__file__).resolve().parent
PROJECT_DIRECTORY = (SCRIPT_DIRECTORY.parent
                     if SCRIPT_DIRECTORY.name.lower() == 'scripts'
                     else SCRIPT_DIRECTORY)
DEFAULT_FOLDER = PROJECT_DIRECTORY / 'Semi_Healthy_Images'
REPORT_FIELDS = ('source', 'pericardium_file', 'status', 'pericardium_voxels', 'note')


def digest(path: Path) -> bytes:
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.digest()


def same_geometry(a, b) -> bool:
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=0, atol=1e-5)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=0, atol=1e-5)
            and np.allclose(a.GetDirection(), b.GetDirection(), rtol=0, atol=1e-5))


def validate_saved_mask(path: Path, expected) -> None:
    saved = sitk.ReadImage(str(path))
    if (saved.GetDimension() != 3 or saved.GetNumberOfComponentsPerPixel() != 1
            or saved.GetPixelID() != sitk.sitkUInt8):
        raise ValueError(f'Saved file is not a 3D uint8 binary mask: {path.name}')
    if not same_geometry(saved, expected):
        raise ValueError(f'Saved mask geometry differs from its source: {path.name}')
    if not np.array_equal(sitk.GetArrayViewFromImage(saved), sitk.GetArrayViewFromImage(expected)):
        raise ValueError(f'Saved mask voxels differ from the extracted pericardium: {path.name}')


def sync_directory(folder: Path) -> None:
    """Persist the published filename before removing the source (Ubuntu)."""
    fd = os.open(folder, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def extract_one(source: Path, dry_run: bool = False) -> dict:
    match = NAME_PATTERN.fullmatch(source.name)
    if not match:
        raise ValueError(f'Unsupported input filename: {source.name}')
    target = source.with_name(match['prefix'] + '_pericardium' + match['extension'])
    if source.is_symlink() or target.is_symlink():
        raise ValueError('Symlinks are not processed; use ordinary files in Semi_Healthy_Images.')
    original_digest = None if dry_run else digest(source)
    combined = sitk.ReadImage(str(source))
    if combined.GetDimension() != 3 or combined.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Input must be a scalar 3D TotalSegmentator label map.')
    labels = np.unique(sitk.GetArrayViewFromImage(combined))
    if not np.all(np.isin(labels, ALLOWED_LABELS)):
        raise ValueError(f'Unexpected labels {labels.tolist()}; expected only 0–4. Source retained.')
    if PERICARDIUM_LABEL not in labels:
        raise ValueError('Label 3 (pericardium) is absent. Source retained.')
    # Equality to 3 is essential: combined > 0 would retain all structures.
    mask = sitk.Cast(combined == PERICARDIUM_LABEL, sitk.sitkUInt8)
    voxels = int(np.count_nonzero(sitk.GetArrayViewFromImage(mask)))
    if not same_geometry(mask, combined):
        raise ValueError('Extraction changed the image geometry. Source retained.')
    del combined
    if target.exists():
        # Never overwrite an existing differing mask. A verified identical mask
        # also lets an interrupted run safely complete its pending source deletion.
        validate_saved_mask(target, mask)
    if dry_run:
        return {'source': str(source), 'pericardium_file': str(target), 'status': 'preview',
                'pericardium_voxels': voxels, 'note': 'Would save/verify mask, then delete combined source.'}
    reused = target.exists()
    if not reused:
        fd, name = tempfile.mkstemp(prefix='.pericardium-', suffix=match['extension'], dir=source.parent)
        os.close(fd)
        temporary = Path(name)
        try:
            sitk.WriteImage(mask, str(temporary), True)
            validate_saved_mask(temporary, mask)
            with temporary.open('rb') as handle:
                os.fsync(handle.fileno())
            try:
                # Publishing with a hard link refuses to replace existing files.
                os.link(temporary, target)
            except FileExistsError:
                validate_saved_mask(target, mask)
                reused = True
        finally:
            temporary.unlink(missing_ok=True)
    # Verify the actual final filename, not just the temporary file.
    validate_saved_mask(target, mask)
    with target.open('rb') as handle:
        os.fsync(handle.fileno())
    sync_directory(source.parent)
    if digest(source) != original_digest:
        raise RuntimeError('Source changed during extraction. It has NOT been deleted.')
    source.unlink()
    return {'source': str(source), 'pericardium_file': str(target), 'status': 'replaced',
            'pericardium_voxels': voxels,
            'note': ('Reused verified existing pericardium mask; ' if reused else '')
                    + 'Saved mask verified; combined source deleted.'}


def save_report(path: Path, records: list[dict]) -> None:
    fd, name = tempfile.mkstemp(prefix='.pericardium-report-', suffix='.csv', dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--folder', type=Path, default=DEFAULT_FOLDER,
                        help='Flat image folder; default: project/Semi_Healthy_Images (parent of Scripts, or beside the script).')
    parser.add_argument('--dry-run', action='store_true', help='Inspect and preview; create/delete nothing.')
    args = parser.parse_args(argv)
    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f'Folder not found: {folder}\nUse --folder /path/to/Semi_Healthy_Images')
    files = sorted(p for p in folder.iterdir() if p.is_file() and NAME_PATTERN.fullmatch(p.name))
    print(f'Folder: {folder}\nCombined trunk_cavities files: {len(files)}', flush=True)
    if not files:
        print('Nothing to replace. Existing pericardium masks and CT files are unchanged.')
        return 0
    print('PREVIEW: no changes.' if args.dry_run else
          'Saving verified pericardium masks, then deleting their combined trunk_cavities files.', flush=True)
    start = time.monotonic()
    records = []
    errors = 0
    for number, source in enumerate(files, 1):
        try:
            record = extract_one(source, args.dry_run)
            print(f'[{number}/{len(files)}] {record["status"].upper()}: '
                  f'{Path(record["pericardium_file"]).name} ({record["pericardium_voxels"]:,} voxels)', flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            errors += 1
            record = {'source': str(source), 'pericardium_file': '', 'status': 'error',
                      'pericardium_voxels': '', 'note': str(exc)}
            print(f'[{number}/{len(files)}] ERROR: {source.name}: {exc}', flush=True)
        records.append(record)
    if not args.dry_run:
        report = folder / 'pericardium_extraction_report.csv'
        try:
            save_report(report, records)
        except OSError as exc:
            print(f'Could not save report: {exc}', flush=True)
            return 2
        print(f'Report: {report}')
    print(f'Finished in {time.monotonic() - start:.1f} seconds: '
          f'{len(files) - errors} successful, {errors} errors.')
    return 2 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
