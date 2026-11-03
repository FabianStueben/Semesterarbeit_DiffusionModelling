#!/usr/bin/env python3
"""Prepare new 2020/2021 CTs AND seven heart masks into Healthy_Prepared.

Run: /home/fabianst/.venv/bin/python -u Scripts/3d_prepare_2020_2021_with_heart_masks.py
Sources: PROJECT/data/2020 and PROJECT/data/2021 (recursive).
Pairs: SCAN.nii[.gz] + SCAN_pericardium.nii[.gz].
Outputs: PROJECT/Healthy_Prepared/SCAN/ with HU CT, normalized CT,
pericardium and seven aligned heart/vessel masks (10 NIfTIs in total).
Exact existing preparation: 208 cubed, 1 mm, HU [-200,150], margin15mm,
3mm buffer, native CT axes; refuses crops too small for pericardium+margin.
Requires numpy/SimpleITK, sibling 3b_prepare_heart_structure_masks.py, and
an existing licensed heartchambers_highres TotalSegmentator installation.
Segmentation uses the RAW HU CT, then nearest-neighbour resamples masks to
THE prepared CT grid. No guessed registration or sform header rewriting.
Problematic sform scales are excluded. Failures are listed; other cases continue.
Completed cases are validated/skipped on reruns; --overwrite recomputes CTs
and all seven masks for SELECTED cases only. Original files are never changed.
Reports: PROJECT/data/preparation_2020_2021. No patient splits are modified.
Only put cases accepted for your healthy cohort in these source folders, or
select accepted patients using repeated --patient options.
"""
import argparse
import csv
import importlib.util
import json
import re
import signal
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import time

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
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


def discover_pairs(folder):
    index = {}
    for path in sorted(folder.rglob('*')):
        stem = nifti_stem(path) if path.is_file() else None
        if stem is not None:
            index.setdefault(stem, []).append(path.resolve())
    raw_stems = [stem for stem in index
                 if re.fullmatch(r'IRM_(?:20|21)-\d{4}_OVERVIEW.*_B31S', stem, re.I)]
    pairs, errors = [], []
    for stem in sorted(raw_stems):
        cts, masks = index[stem], index.get(stem + '_pericardium', [])
        if len(cts) != 1 or len(masks) != 1:
            errors.append(f'{stem}: found {len(cts)} CTs and {len(masks)} matching pericardium masks.')
        else:
            pairs.append((stem, cts[0], masks[0]))
    orphan_masks = [stem for stem in index
                    if re.fullmatch(r'IRM_(?:20|21)-\d{4}_OVERVIEW.*_B31S_pericardium', stem, re.I)
                    and stem[:-len('_pericardium')] not in index]
    errors.extend(f'Pericardium mask without matching CT: {stem}' for stem in orphan_masks)
    if not pairs and not errors:
        errors.append(f'No IRM_20/21 OVERVIEW B31S CT/pericardium pairs found in {folder}.')
    if errors:
        raise ValueError('Pairing failed before any processing:\n' + '\n'.join(errors))
    return pairs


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



def load_mask_helper():
    path = Path(__file__).resolve().with_name('3b_prepare_heart_structure_masks.py')
    if not path.is_file():
        raise FileNotFoundError(f'Keep 3b_prepare_heart_structure_masks.py beside this script: {path}')
    spec = importlib.util.spec_from_file_location('heart_masks_preparation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, 'VERSION', 0) < 3:
        raise RuntimeError('Use the updated script 3b (VERSION >=3) that skips unexpected sform scales.')
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-dir', type=Path, default=PROJECT)
    parser.add_argument('--input-dirs', type=Path, nargs='+', help='Default: PROJECT/data/2020 PROJECT/data/2021.')
    parser.add_argument('--output-dir', type=Path, help='Default: PROJECT/Healthy_Prepared.')
    parser.add_argument('--report-dir', type=Path, help='Default: PROJECT/data/preparation_2020_2021.')
    parser.add_argument('--patient', action='append', help='Only this accepted patient, e.g. IRM_20-0088; repeat as needed.')
    parser.add_argument('--limit', type=int, default=0, help='0 means all matched scans.')
    parser.add_argument('--totalsegmentator', help='Optional executable override; defaults to existing installation.')
    parser.add_argument('--device', default='gpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--temp-dir', type=Path)
    parser.add_argument('--overwrite', action='store_true', help='Recompute selected CTs and seven heart masks.')
    parser.add_argument('--dry-run', action='store_true', help='Filename checks only; no image loading or writes.')
    args = parser.parse_args()
    project = args.project_dir.expanduser().resolve()
    def resolve(value, default):
        p = Path(default) if value is None else Path(value).expanduser()
        return (p if p.is_absolute() else project / p).resolve()
    output = resolve(args.output_dir, 'Healthy_Prepared')
    reports = resolve(args.report_dir, 'data/preparation_2020_2021')
    sources = [resolve(p, '') for p in (args.input_dirs or [Path('data/2020'), Path('data/2021')])]
    if args.limit < 0 or args.threads < 1 or not re.fullmatch(r'(gpu(?::\d+)?|cpu|mps)', args.device):
        parser.error('Use --limit >=0, --threads >=1 and --device gpu, gpu:0, cpu or mps.')
    for source in sources:
        if not source.is_dir():
            parser.error(f'Input folder missing: {source}. Override with --input-dirs if needed.')
        if output == source or source in output.parents or output in source.parents:
            parser.error('Raw input and prepared output folders must be separate.')
    if reports == output or output in reports.parents or any(reports == p or p in reports.parents for p in sources):
        parser.error('Reports must be outside source and prepared folders.')
    try:
        pairs = [pair for source in sources for pair in discover_pairs(source)]
        names = [p[0] for p in pairs]
        patients = [re.search(r'IRM_(?:20|21)-\d{4}', n, re.I)[0].upper() for n in names]
        if len(set(names)) != len(names) or len(set(patients)) != len(patients):
            raise ValueError('Duplicate scan/patient across inputs. Select one CT per patient first.')
        selected = {p.upper() for p in args.patient or []}
        if selected - set(patients):
            raise ValueError(f'Requested patients not found: {sorted(selected - set(patients))}')
        pairs = [p for p, patient in zip(pairs, patients) if not selected or patient in selected]
        if args.limit:
            pairs = pairs[:args.limit]
        if output.is_dir():
            for stem, _, _ in pairs:
                patient = re.search(r'IRM_(?:20|21)-\d{4}', stem, re.I)[0]
                collisions = [p for p in output.iterdir() if p.is_dir() and p.name != stem
                              and re.search(re.escape(patient) + r'(?!\d)', p.name, re.I)]
                if collisions:
                    raise ValueError(f'{patient} already has a different prepared folder: {collisions}')
    except ValueError as exc:
        parser.error(str(exc))
    print(f'Matched: {len(pairs)} scans\nSources: {sources}\nOutput: {output}', flush=True)
    print('208^3 at 1 mm; HU [-200,150]; margin 15 mm; buffer 3 mm; seven heart/vessel masks.', flush=True)
    if args.dry_run:
        for stem, ct, mask in pairs:
            print(f'{ct}\n  pericardium: {mask}\n  destination: {output / stem}')
        print('Filename checks only; no files written.')
        return 0
    global np, sitk
    import numpy as np
    import SimpleITK as sitk
    helper = load_mask_helper()
    mask_args = argparse.Namespace(project_dir=project, report_dir=reports / 'heart_masks',
                                   totalsegmentator=args.totalsegmentator, device=args.device,
                                   threads=args.threads, overwrite=args.overwrite,
                                   temp_dir=resolve(args.temp_dir, '') if args.temp_dir else None)
    command = helper.executable(mask_args)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    if mask_args.temp_dir:
        mask_args.temp_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    report_path = reports / f'run_{stamp}.json'
    report = dict(status='running', inputs=list(map(str, sources)), output=str(output),
                  task=helper.TASK, structures=list(helper.STRUCTURES), records=[])
    print(f'TotalSegmentator: {command}\nReport: {report_path}', flush=True)
    print('Unexpected sform scales: skip without repair. No training splits changed.', flush=True)
    started, interrupted = time.monotonic(), False
    def stop(_signal, _frame):
        raise KeyboardInterrupt
    old_term = signal.signal(signal.SIGTERM, stop)
    try:
        for index, (stem, ct, mask) in enumerate(pairs, 1):
            patient = re.search(r'IRM_(?:20|21)-\d{4}', stem, re.I)[0].upper()
            row = dict(patient=patient, scan=stem, ct=str(ct), pericardium=str(mask),
                       folder=str(output / stem), status='running')
            report['records'].append(row)
            print(f'\n[{index}/{len(pairs)}] {patient}: {stem}', flush=True)
            try:
                # Validate headers before creating ANY prepared output for a new case.
                helper.image_header(ct)
                helper.image_header(mask)
                helper.check_raw_hu(ct)
                state_path = reports / 'inputs' / f'{stem}.json'
                fingerprint = dict(ct=helper.signature(ct), pericardium=helper.signature(mask))
                if state_path.is_file() and not args.overwrite:
                    previous = json.loads(state_path.read_text())
                    if previous != fingerprint:
                        raise ValueError('Inputs changed since preparation; inspect and use --overwrite to recompute CT and heart masks together.')
                row['preparation'] = prepare_pair(stem, ct, mask, output, args.overwrite)
                helper.atomic_json(state_path, fingerprint)
                reference = output / stem / output_names(stem)[1]
                record = dict(cohort='healthy', patient=patient, raw=ct,
                              reference=reference, folder=output / stem)
                result = helper.process_case(record, mask_args, command)
                row.update(status='needs_review' if result['needs_review'] else 'complete',
                           segmentation=result)
                print('  ' + row['status'].upper(), flush=True)
                for warning in result.get('warnings', []):
                    print('  WARNING: ' + warning, flush=True)
            except KeyboardInterrupt:
                row.update(status='interrupted', error='Interrupted; rerun the same command to continue.')
                raise
            except helper.SformScaleWarning as exc:
                row.update(status='excluded_header', error=str(exc))
                print(f'  SKIPPED (sform): {exc}', flush=True)
            except Exception as exc:
                row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                print(f'  FAILED: {exc}', flush=True)
            helper.atomic_json(report_path, report)
    except KeyboardInterrupt:
        interrupted = True
        print('\nInterrupted. Completed cases are retained; rerun the same command.', flush=True)
    finally:
        signal.signal(signal.SIGTERM, old_term)
        failed = [r for r in report['records'] if r['status'] in ('failed', 'excluded_header', 'interrupted')]
        review = [r for r in report['records'] if r['status'] == 'needs_review']
        failed_ids = sorted({r['patient'] for r in failed})
        review_ids = sorted({r['patient'] for r in review})
        report.update(status='interrupted' if interrupted else 'complete_with_errors' if failed else 'complete',
                      runtime_minutes=(time.monotonic()-started)/60, planned=len(pairs),
                      complete=sum(r['status']=='complete' for r in report['records']),
                      failed_patient_ids=failed_ids, needs_review_patient_ids=review_ids)
        helper.atomic_json(report_path, report)
        for filename, ids in [('failed_patient_ids.txt', failed_ids), ('needs_review_patient_ids.txt', review_ids)]:
            (reports / filename).write_text(''.join(p+'\n' for p in ids))
        fields = ['patient', 'scan', 'status', 'folder', 'error']
        for name, rows in [('failed_cases.csv', failed), ('cases.csv', report['records'])]:
            with (reports / name).open('w', newline='') as f:
                writer=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
                writer.writeheader(); writer.writerows(rows)
        print(f'\nComplete: {report["complete"]}; needs review: {len(review)}; failed/skipped: {len(failed)}.', flush=True)
        print('Failed/skipped patient IDs: ' + (', '.join(failed_ids) or 'none'), flush=True)
        print('Needs review patient IDs: ' + (', '.join(review_ids) or 'none'), flush=True)
        print(f'Reports: {reports}\nRuntime: {report["runtime_minutes"]:.1f} min.', flush=True)
    return 130 if interrupted else 2 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
