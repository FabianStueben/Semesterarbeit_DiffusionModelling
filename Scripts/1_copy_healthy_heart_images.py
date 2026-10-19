#!/usr/bin/env python3
"""Copy light-orange reserve CT cases from 2014-2019 into Semi_Healthy_Images.

Place this script in Scripts/ or beside data/, then run:
    python3 1_copy_healthy_heart_images.py --dry-run
    python3 1_copy_healthy_heart_images.py

The embedded selection comes from the current light-orange rows in both
merged workbooks (2014-2017 and 2018-2024). Only 2014-2019 are copied.
Semi-healthy means reserve/review candidate, not confirmed healthy.
CTs and matching trunk_cavities segmentations are copied into one flat
folder with original filenames. Existing different files are never overwritten.
Sources are not modified. No packages are needed for the embedded selection.
Optionally use --excel OLD.xlsx NEW.xlsx to read newer orange selections
(requires openpyxl). Only light-orange FCE4D6 rows are selected.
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

# Light-orange reserve cases from the two merged workbooks; unique IRM IDs.
SEMI_HEALTHY_IRM_NUMBERS = (
    '14-0173', '14-0201', '14-0457', '14-0630', '14-0642', '14-0773',
    '14-0805', '14-0948', '14-0992', '14-1052', '14-1084', '14-1244',
    '14-1254', '14-1296', '14-1297', '14-1307', '14-1345', '14-1347',
    '14-1392', '14-1419', '14-1514', '14-1614', '14-2035', '14-2049',
    '14-2096', '14-2213', '14-2330', '14-2331', '14-2386', '14-2455',
    '14-2505', '14-2506', '14-2658', '15-0216', '15-0346', '15-0349',
    '15-0489', '15-0640', '15-0676', '15-0713', '15-0756', '15-0798',
    '15-1259', '15-1371', '15-1489', '15-1529', '15-1536', '15-1571',
    '15-1614', '15-1658', '15-1894', '15-1998', '15-2057', '15-2118',
    '15-2161', '15-2166', '15-2237', '15-2278', '15-2368', '15-2376',
    '15-2400', '15-2443', '15-2501', '15-2510', '15-2540', '15-2625',
    '16-0145', '16-0291', '16-0361', '16-0373', '16-0385', '16-0387',
    '16-0464', '16-0465', '16-0488', '16-0511', '16-0642', '16-0763',
    '16-0823', '16-0836', '16-0858', '16-0910', '16-0922', '16-0968',
    '16-0996', '16-1012', '16-1020', '16-1032', '16-1063', '16-1097',
    '16-1354', '16-1388', '16-1482', '16-1522', '16-1590', '16-1637',
    '16-1645', '16-1708', '16-1709', '16-1729', '16-1770', '16-1783',
    '16-1998', '16-2117', '16-2212', '16-2326', '16-2417', '16-2419',
    '16-2444', '16-2510', '16-2632', '16-2661', '16-2662', '16-2678',
    '16-2694', '16-2717', '16-2788', '16-2814', '16-2889', '16-2906',
    '16-2929', '16-2944', '16-2963', '17-0001', '17-0118', '17-0123',
    '17-0280', '17-0281', '17-0366', '17-0415', '17-0421', '17-0428',
    '17-0433', '17-0559', '17-0560', '17-0579', '17-0714', '17-0777',
    '17-0926', '17-0960', '17-0961', '17-1137', '17-1223', '17-1288',
    '17-1313', '17-1320', '17-1343', '17-1427', '17-1431', '17-1535',
    '17-1551', '17-1631', '17-1632', '17-1645', '17-1704', '17-1771',
    '17-1794', '17-1826', '17-1865', '17-1875', '17-1903', '17-1918',
    '17-1927', '17-2210', '17-2215', '17-2216', '17-2244', '17-2267',
    '17-2365', '17-2371', '17-2609', '18-0031', '18-0108', '18-0232',
    '18-0317', '18-0343', '18-0508', '18-0564', '18-0591', '18-0600',
    '18-0666', '18-0742', '18-0765', '18-0858', '18-0879', '18-0888',
    '18-0932', '18-0994', '18-1126', '18-1169', '18-1194', '18-1362',
    '18-1414', '18-1434', '18-1445', '18-1504', '18-1672', '18-1721',
    '18-1801', '18-2003', '18-2028', '18-2048', '18-2186', '18-2274',
    '18-2316', '18-2352', '18-2391', '18-2433', '19-0053', '19-0125',
    '19-0145', '19-0192', '19-0371', '19-0405', '19-0514', '19-0573',
    '19-0643', '19-0655', '19-0747', '19-0825', '19-1109', '19-1118',
    '19-1121', '19-1362', '19-1388', '19-1389', '19-1483', '19-1495',
    '19-1496', '19-2004', '19-2118', '19-2202', '19-2260', '19-2315',
)
YEARS_TO_COPY = tuple(range(2014, 2020))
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


def semi_healthy_cases_from_excel(path: Path) -> list[str]:
    """Read the light-orange rows of the merged workbook; never use old source columns."""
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
                            and str(fill.fgColor.rgb)[-6:].upper() == 'FCE4D6'):
                        cid = case_id(str(cell.value or ''))
                        if cid is None:
                            raise ValueError(f'Invalid light-orange IRM number: {cell.value!r}')
                        if 2000 + int(cid[:2]) in YEARS_TO_COPY:
                            selected.add(cid)
                return sorted(selected)
        raise ValueError('No merged IRM header found in this workbook.')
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
                        help='Folder containing year folders 2014 through 2019; default: project/data (parent of Scripts, or beside the script).')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_DIRECTORY / 'Semi_Healthy_Images',
                        help='One flat destination folder; default: project/Semi_Healthy_Images (parent of Scripts, or beside the script).')
    parser.add_argument('--dry-run', action='store_true', help='Preview matches; create no files or folders.')
    parser.add_argument('--excel', type=Path, nargs='+', help='Merged workbook(s); select light-orange 2014-2019 rows instead of embedded cases.')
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
        cases = (sorted({cid for path in args.excel for cid in semi_healthy_cases_from_excel(path.expanduser())})
                 if args.excel else list(SEMI_HEALTHY_IRM_NUMBERS))
        if not cases:
            raise ValueError('No light-orange 2014-2019 cases selected.')
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    wanted = set(cases)
    case_files: dict[str, list[Path]] = {cid: [] for cid in cases}
    print(f'Selected light-orange reserve cases: {len(cases)}\nSource: {data_root}\nDestination: {output_root}', flush=True)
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
