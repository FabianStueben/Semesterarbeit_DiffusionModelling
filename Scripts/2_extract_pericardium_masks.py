#!/usr/bin/env python3
"""Extract pericardium masks into the 2020/2021 year folders.

Install in Scripts, then run from the project root:
    python3 Scripts/2_extract_pericardium_masks.py
    python3 Scripts/2_extract_pericardium_masks.py --dry-run

Defaults: data/2020 and data/2021. Override with --folder YEAR_FOLDER
(repeatable). Searches recursively, including <CT stem>_seg directories.
Accepts <CT stem>_trunk_cavities.nii[.gz], or trunk_cavities.nii[.gz]
inside a <CT stem>_seg directory. Saves <CT stem>_pericardium.nii.gz
at the year folder's top level. No CT resampling or preparation is performed.

Extracts label 3 as uint8, preserving the source geometry. Reopens and
verifies the final output before deleting the combined source. Removes empty
_seg directories afterward; folders containing other files are retained.
Existing differing outputs are never overwritten. Dependencies: numpy, SimpleITK.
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
DEFAULT_FOLDERS = [PROJECT_DIRECTORY / 'data' / year for year in ('2020', '2021')]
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


def output_path(source: Path, folder: Path) -> Path:
    match = NAME_PATTERN.fullmatch(source.name)
    seg_dirs = [p for p in source.relative_to(folder).parents
                if p.name.lower().endswith('_seg')]
    # Use the closest case directory for generic TotalSegmentator filenames.
    case_prefix = seg_dirs[0].name[:-4] if seg_dirs else None
    if match:
        prefix = match['prefix']
        if case_prefix and prefix != case_prefix:
            raise ValueError(f'Filename/case folder mismatch: {source}')
    elif source.name.lower() in ('trunk_cavities.nii', 'trunk_cavities.nii.gz') and case_prefix:
        prefix = case_prefix
    else:
        raise ValueError(f'Cannot identify CT filename prefix: {source}')
    return folder / (prefix + '_pericardium.nii.gz')


def discover_sources(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob('*')
                  if p.is_file() and (NAME_PATTERN.fullmatch(p.name)
                  or p.name.lower() in ('trunk_cavities.nii', 'trunk_cavities.nii.gz')))


def extract_one(source: Path, folder: Path, dry_run: bool = False) -> dict:
    target = output_path(source, folder)
    if source.is_symlink() or target.is_symlink() or any(
            p.is_symlink() for p in source.parents if p != folder):
        raise ValueError('Symlinks are not processed.')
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
                'pericardium_voxels': voxels, 'note': 'Would save/verify mask in year folder, delete combined source, and remove empty _seg folder.'}
    reused = target.exists()
    if not reused:
        fd, name = tempfile.mkstemp(prefix='.pericardium-', suffix='.nii.gz', dir=target.parent)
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
    sync_directory(target.parent)
    if digest(source) != original_digest:
        raise RuntimeError('Source changed during extraction. It has NOT been deleted.')
    source.unlink()
    cleanup_note = ''
    # Only remove empty segmentation folders; do not delete unrelated contents.
    for parent in source.parents:
        if parent == folder:
            break
        if parent.name.lower().endswith('_seg'):
            try:
                parent.rmdir()
                cleanup_note += f' Removed empty folder {parent.name}.'
            except OSError:
                cleanup_note += f' Retained nonempty folder {parent.name}.'
    return {'source': str(source), 'pericardium_file': str(target), 'status': 'replaced',
            'pericardium_voxels': voxels,
            'note': ('Reused verified existing pericardium mask; ' if reused else '')
                    + 'Saved mask verified; combined source deleted.' + cleanup_note}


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
    parser.add_argument('--folder', type=Path, action='append',
                        help='Year folder to search recursively; repeatable. Default: data/2020 and data/2021.')
    parser.add_argument('--dry-run', action='store_true', help='Inspect and preview; create/delete nothing.')
    args = parser.parse_args(argv)
    folders = list(dict.fromkeys(p.expanduser().resolve() for p in (args.folder or DEFAULT_FOLDERS)))
    for folder in folders:
        if not folder.is_dir():
            parser.error(f'Folder not found: {folder}. Use --folder /path/to/year')
    jobs = [(folder, source) for folder in folders for source in discover_sources(folder)]
    targets = {}
    for folder, source in jobs:
        try:
            target = output_path(source, folder)
        except ValueError as exc:
            parser.error(str(exc))
        if target in targets:
            parser.error(f'Multiple combined masks map to {target}: {targets[target]} and {source}. Nothing changed.')
        targets[target] = source
    print(f'Combined masks found: {len(jobs)}', flush=True)
    if not jobs:
        print('No combined masks found. Existing pericardium masks are unchanged.')
        return 0
    print('PREVIEW: no changes.' if args.dry_run else
          'Saving verified masks in year folders, deleting combined sources and removing empty _seg folders.', flush=True)
    start = time.monotonic()
    records = []
    errors = 0
    for number, (folder, source) in enumerate(jobs, 1):
        try:
            record = extract_one(source, folder, args.dry_run)
            print(f'[{number}/{len(jobs)}] {record["status"].upper()}: '
                  f'{Path(record["pericardium_file"]).name} ({record["pericardium_voxels"]:,} voxels)', flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            errors += 1
            record = {'source': str(source), 'pericardium_file': '', 'status': 'error',
                      'pericardium_voxels': '', 'note': str(exc)}
            print(f'[{number}/{len(jobs)}] ERROR: {source.name}: {exc}', flush=True)
        records.append(record)
    if not args.dry_run:
        for folder in folders:
            report = folder / 'pericardium_extraction_report.csv'
            year_records = [r for r in records if Path(r['source']).is_relative_to(folder)]
            if not year_records:
                continue
            try:
                save_report(report, year_records)
            except OSError as exc:
                print(f'Could not save report: {exc}', flush=True)
                return 2
            print(f'Report: {report}')
    print(f'Finished in {time.monotonic() - start:.1f} seconds: '
          f'{len(jobs) - errors} successful, {errors} errors.')
    return 2 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
