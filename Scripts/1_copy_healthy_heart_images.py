#!/usr/bin/env python3
"""Copy green-listed 2018/2019 heart CTs and matching trunk_cavities segmentations.

Place this script next to your data directory or in the project's Scripts
folder, then run:
    python3 1_copy_healthy_heart_images.py

All CT and segmentation files go directly into Healthy_Images, with their
original filenames. No year, case, or source subfolders are created.

The default selection is the 38 green 2018/2019 IRM numbers from
Herz_CT_2018_2024_Zusammengefuehrt.xlsx, updated on 12 October 2026.
These are CT-review candidates, not a new medical assessment. Other years
are never copied, including when --excel contains green cases from 2020-2024.
No packages are required unless you use --excel for a newer merged workbook.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

# Current green selection, deduplicated by case (duplicate reports are not cases).
GREEN_IRM_NUMBERS = (
    '18-0069', '18-0135', '18-0172', '18-0174', '18-0419', '18-0597',
    '18-0998', '18-1050', '18-1219', '18-1560', '18-1800', '18-1958',
    '18-2324', '18-2349', '18-2441', '18-2442', '18-2443', '18-2526',
    '18-2527', '18-2633',
    '19-0360', '19-0424', '19-0455', '19-0492', '19-0824', '19-0895',
    '19-0946', '19-1077', '19-1199', '19-1497', '19-1533', '19-1674',
    '19-1932', '19-2061', '19-2304', '19-2379', '19-2421', '19-2500',
)
YEARS_TO_COPY = (2018, 2019)
SEGMENTATION_SUFFIX = '_trunk_cavities'
SCRIPT_DIRECTORY = Path(__file__).resolve().parent
PROJECT_DIRECTORY = (SCRIPT_DIRECTORY.parent
                     if SCRIPT_DIRECTORY.name.lower() == 'scripts'
                     else SCRIPT_DIRECTORY)
IRM_PATTERN = re.compile(
    r'(?:^|[^a-z0-9])(?:IRM[_\s-]*)?'
    r'(?P<year>20\d{2}|\d{2})[-_](?P<number>\d+)(?!\d)', re.I
)
REPORT_FIELDS = ('IRM-Nr.', 'status', 'CT_source', 'segmentation_source',
                 'CT_destination', 'segmentation_destination', 'note')


def case_id(value: str) -> str | None:
    match = IRM_PATTERN.search(value)
    if match is None:
        return None
    return f"{int(match['year']) % 100:02d}-{int(match['number']):04d}"


def nifti_stem(path: Path) -> str | None:
    name = path.name
    if name.lower().endswith('.nii.gz'):
        return name[:-7]
    if name.lower().endswith('.nii'):
        return name[:-4]
    return None


def green_cases_from_excel(path: Path) -> list[str]:
    """Read the green rows of the merged workbook; never use old source columns."""
    try:
        import openpyxl
    except ImportError as exc:
        raise ValueError('For --excel, install openpyxl: python3 -m pip install openpyxl') from exc
    workbook = openpyxl.load_workbook(path, data_only=True)
    try:
        for sheet in workbook:
            for cells in sheet.iter_rows(min_row=1, max_row=min(15, sheet.max_row)):
                labels = [str(cell.value or '') for cell in cells]
                if 'IRM-Nr. (Abgleichschlüssel)' not in labels:
                    continue
                id_column = labels.index('IRM-Nr. (Abgleichschlüssel)') + 1
                header_row = cells[0].row
                selected = set()
                for row in sheet.iter_rows(min_row=header_row + 1):
                    cell = row[id_column - 1]
                    fill = cell.fill
                    if (fill.patternType == 'solid' and fill.fgColor.type == 'rgb'
                            and str(fill.fgColor.rgb)[-6:].upper() == 'C6EFCE'):
                        cid = case_id(str(cell.value or ''))
                        if cid is None:
                            raise ValueError(f'Invalid green IRM number: {cell.value!r}')
                        if 2000 + int(cid[:2]) in YEARS_TO_COPY:
                            selected.add(cid)
                if not selected:
                    raise ValueError('No green 2018/2019 rows found in the merged workbook.')
                return sorted(selected)
        raise ValueError('Use Herz_CT_2018_2024_Zusammengefuehrt.xlsx with its current green markings.')
    finally:
        workbook.close()


def file_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.digest()


def same_file_contents(source: Path, destination: Path) -> bool:
    return (destination.is_file() and source.stat().st_size == destination.stat().st_size
            and file_digest(source) == file_digest(destination))


def copy_without_overwrite(source: Path, destination: Path) -> bool:
    """Publish a complete copy; leave existing destination files unchanged."""
    if destination.exists():
        if same_file_contents(source, destination):
            return False
        raise FileExistsError(f'Destination already exists with different content: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The temporary file is on the same filesystem as the destination.
    fd, name = tempfile.mkstemp(prefix='.heart-copy-', dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        shutil.copy2(source, temporary)
        # Hard-link creation fails if another process created the destination.
        # Thus an existing file is never replaced, even during concurrent runs.
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if same_file_contents(source, destination):
                return False
            raise
        return True
    finally:
        temporary.unlink(missing_ok=True)


def write_report(path: Path, records: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.heart-report-', dir=path.parent)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=PROJECT_DIRECTORY / 'data',
                        help='Folder containing 2018 and 2019; default: project/data (parent of Scripts, or beside the script).')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_DIRECTORY / 'Healthy_Images',
                        help='One flat destination folder; default: project/Healthy_Images (parent of Scripts, or beside the script).')
    parser.add_argument('--dry-run', action='store_true', help='Preview matches; create no files or folders.')
    parser.add_argument('--excel', type=Path, help='Optional newer merged workbook; only green 2018/2019 rows are used. Default: embedded 38 green cases.')
    parser.add_argument('--ct-pattern', default='*OVERVIEW*',
                        help='CT filename filter (case insensitive); default: *OVERVIEW*, as in your screenshot.')
    args = parser.parse_args(argv)
    data_root = args.data_dir.expanduser().resolve()
    output_root = args.output_dir.expanduser().resolve()
    if not data_root.is_dir():
        parser.error(f'Data folder not found: {data_root}\nPass --data-dir /path/to/data')
    if output_root == data_root or data_root in output_root.parents or output_root in data_root.parents:
        parser.error('The destination must be separate from the source data tree.')
    try:
        cases = green_cases_from_excel(args.excel.expanduser()) if args.excel else list(GREEN_IRM_NUMBERS)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    wanted = set(cases)
    case_files: dict[str, list[Path]] = {cid: [] for cid in cases}
    print(f'Selected green cases: {len(cases)}\nSource: {data_root}\nDestination: {output_root}', flush=True)
    if args.dry_run:
        print('DRY RUN: no files or directories will be created.', flush=True)
    try:
        for year in YEARS_TO_COPY:
            year_folder = data_root / str(year)
            if not year_folder.is_dir():
                print(f'WARNING: missing year folder {year_folder}', flush=True)
                continue
            for path in year_folder.rglob('*'):
                if not path.is_file() or nifti_stem(path) is None:
                    continue
                cid = case_id(path.name)
                if cid in wanted and 2000 + int(cid[:2]) == year:
                    case_files[cid].append(path)
    except OSError as exc:
        print(f'Cannot scan the source folders: {exc}', file=sys.stderr)
        return 2
    records = []
    completed_cases = set()
    issues = set()
    total_pairs = 0
    copied_files = 0
    for index, cid in enumerate(cases, 1):
        paths = sorted(case_files[cid])
        segmentations = [p for p in paths if nifti_stem(p).lower().endswith(SEGMENTATION_SUFFIX)]
        ct_scans = [p for p in paths if not nifti_stem(p).lower().endswith(SEGMENTATION_SUFFIX)
                    and fnmatch.fnmatch(p.name.lower(), args.ct_pattern.lower())
                    and not any(tag in nifti_stem(p).lower() for tag in
                                ('_mask', '_segmentation', '_reconstruction', '_pericardium', '_heart'))]
        prefix = f'[{index:02d}/{len(cases)}] {cid}'
        if not ct_scans:
            issues.add(cid)
            note = f'No matching CT filename (filter: {args.ct_pattern}). Found {len(segmentations)} segmentation file(s).'
            records.append(dict(zip(REPORT_FIELDS, (cid, 'missing_ct', '', '', '', '', note))))
            print(f'{prefix}: MISSING CT', flush=True)
            continue
        for ct in ct_scans:
            expected_stem = nifti_stem(ct).lower() + SEGMENTATION_SUFFIX
            possible = [p for p in segmentations if nifti_stem(p).lower() == expected_stem]
            nearby = [p for p in possible if p.parent == ct.parent]
            choices = nearby if nearby else possible
            if len(choices) != 1:
                issues.add(cid)
                status = 'missing_segmentation' if not choices else 'ambiguous_segmentation'
                note = (f'Expected {nifti_stem(ct)}{SEGMENTATION_SUFFIX}.nii[.gz]; '
                        f'found {len(choices)} candidates. ' + '; '.join(str(p) for p in choices))
                records.append(dict(zip(REPORT_FIELDS, (cid, status, str(ct), '', '', '', note))))
                print(f'{prefix}: {status.upper()} for {ct.name}', flush=True)
                continue
            seg = choices[0]
            # Keep every image directly in the one output folder. Existing
            # different files with the same name are reported, never replaced.
            ct_destination = output_root / ct.name
            seg_destination = output_root / seg.name
            status = 'planned'
            note = ''
            try:
                # Preflight both files before copying either member of the pair.
                for src, dst in ((ct, ct_destination), (seg, seg_destination)):
                    if dst.exists() and not same_file_contents(src, dst):
                        raise FileExistsError(f'Different existing file; nothing overwritten: {dst}')
                if not args.dry_run:
                    copied_now = sum(copy_without_overwrite(src, dst)
                                     for src, dst in ((ct, ct_destination), (seg, seg_destination)))
                    copied_files += copied_now
                    status = 'copied' if copied_now else 'already_present'
                completed_cases.add(cid)
                total_pairs += 1
                print(f'{prefix}: {status.upper()} — {ct.name}', flush=True)
            except OSError as exc:
                status = 'copy_error'
                note = f'{exc}. A successfully copied member of this pair may remain; rerun after fixing the issue.'
                issues.add(cid)
                print(f'{prefix}: COPY ERROR — {exc}', flush=True)
            records.append(dict(zip(REPORT_FIELDS, (cid, status, str(ct), str(seg),
                                                    str(ct_destination), str(seg_destination), note))))
    if not args.dry_run:
        report_path = output_root / 'copy_report.csv'
        try:
            write_report(report_path, records)
        except OSError as exc:
            print(f'Could not write the copy report: {exc}', file=sys.stderr)
            return 2
        print(f'\nReport: {report_path}')
    print(f'\nComplete CT/segmentation pairs: {total_pairs}')
    print(f'Cases with at least one complete pair: {len(completed_cases)}/{len(cases)}')
    print(f'Cases with all matched CTs paired successfully: {len(completed_cases - issues)}/{len(cases)}')
    print(f'Cases needing attention: {len(issues)}')
    if not args.dry_run:
        print(f'New files copied: {copied_files}')
    return 2 if issues else 0


if __name__ == '__main__':
    raise SystemExit(main())
