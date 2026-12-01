#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 3b_prepare_heart_structure_masks.py
"""Generate seven TotalSegmentator heart masks on EXISTING prepared CT grids.

Default project: /home/fabianst/Documents/Semesterarbeit_DiffusionModelling
  Healthy_Images      -> Healthy_Prepared/<matching scan folder>/
  Semi_Healthy_Images -> Semi_Healthy_Prepared/<matching scan folder>/

Examples (from the project directory, using the existing Python environment):
  python -u Scripts/02b_prepare_heart_structure_masks.py --dry-run
  python -u Scripts/02b_prepare_heart_structure_masks.py --limit 1
  python -u Scripts/02b_prepare_heart_structure_masks.py
  python -u Scripts/02b_prepare_heart_structure_masks.py --cohort semi
  python -u Scripts/02b_prepare_heart_structure_masks.py --patient IRM_15-1148
  python -u Scripts/02b_prepare_heart_structure_masks.py --totalsegmentator /path/to/TotalSegmentator

Requirements: numpy + SimpleITK in this Python environment. TotalSegmentator
may run in a DIFFERENT environment via its executable. The high-resolution
cardiac task requires an activated TotalSegmentator license (academic licenses
are available). Model weights may be downloaded automatically on first use.
Task: heartchambers_highres. No --fast mode; all seven classes are requested.

Only these NEW binary uint8 NIfTIs are saved inside each prepared scan folder:
  heart_myocardium_cardiac_208x208x208_1p0mm.nii.gz
  heart_atrium_left_cardiac_208x208x208_1p0mm.nii.gz
  heart_ventricle_left_cardiac_208x208x208_1p0mm.nii.gz
  heart_atrium_right_cardiac_208x208x208_1p0mm.nii.gz
  heart_ventricle_right_cardiac_208x208x208_1p0mm.nii.gz
  aorta_cardiac_208x208x208_1p0mm.nii.gz
  pulmonary_artery_cardiac_208x208x208_1p0mm.nii.gz

CTs, existing pericardium/effusion masks, and training splits are never written.
Nearest-neighbour resampling uses physical coordinates and the existing CT
as reference; no independent crop/centering/registration is calculated.
Vessels are cropped to the reference cube, not clipped to the pericardium.
CTs reporting "unexpected scales in sform" are excluded before segmentation,
including previously processed cases. No CT header rewriting is attempted.
Other per-case failures are recorded and processing continues by default.
A final failed_patient_ids.txt and failed_cases.csv list rejected/failed cases.
Existing masks from older runs are left in place, even for excluded patients.
Logs, resumability records, voxel counts and warnings go under
data/heart_structure_masks, NOT inside the patient folders. Empty masks are
explicitly flagged; a saved mask is not a guarantee of anatomical accuracy.
--overwrite only permits replacement of the seven filenames listed above.
"""
import argparse
from contextlib import contextmanager
import csv
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

VERSION = 3
TASK = 'heartchambers_highres'
STRUCTURES = ('heart_myocardium', 'heart_atrium_left', 'heart_ventricle_left',
              'heart_atrium_right', 'heart_ventricle_right', 'aorta', 'pulmonary_artery')
SUFFIX = '_cardiac_208x208x208_1p0mm.nii.gz'
PROJECT = (Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == 'Scripts'
           else Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling'))


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--healthy-images', type=Path)
    p.add_argument('--semi-healthy-images', type=Path)
    p.add_argument('--healthy-prepared', type=Path)
    p.add_argument('--semi-healthy-prepared', type=Path)
    p.add_argument('--report-dir', type=Path, help='Default: PROJECT/data/heart_structure_masks.')
    p.add_argument('--cohort', choices=['all', 'healthy', 'semi'], default='all')
    p.add_argument('--patient', action='append', help='Patient ID; repeat to select several.')
    p.add_argument('--limit', type=int, default=0, help='Maximum matching scans to visit; 0 means all.')
    p.add_argument('--totalsegmentator', help='Path to executable; otherwise auto-discover existing installations.')
    p.add_argument('--device', default='gpu', help='TotalSegmentator device: gpu, gpu:0, cpu, or mps.')
    p.add_argument('--threads', type=int, default=4, help='Resampling threads; only one scan is segmented at a time.')
    p.add_argument('--temp-dir', type=Path, help='Optional disk location for temporary native masks.')
    p.add_argument('--dry-run', action='store_true', help='Check filename matching only; no imports of imaging libraries, no segmentation or writes.')
    p.add_argument('--overwrite', action='store_true', help='Recompute and replace ONLY this script\'s seven mask filenames.')
    p.add_argument('--continue-on-error', action='store_true', default=True, help=argparse.SUPPRESS)
    p.add_argument('--stop-on-error', dest='continue_on_error', action='store_false', help='Optional: stop on the first non-header failure; default continues.')
    a = p.parse_args(argv)
    if a.limit < 0 or a.threads < 1:
        p.error('--limit must be >=0 and --threads >=1.')
    if not re.fullmatch(r'(gpu(?::\d+)?|cpu|mps)', a.device):
        p.error('Invalid --device. Use gpu, gpu:0, cpu, or mps.')
    a.project_dir = a.project_dir.expanduser().resolve()
    for key, default in [('healthy_images', 'Healthy_Images'), ('semi_healthy_images', 'Semi_Healthy_Images'),
                         ('healthy_prepared', 'Healthy_Prepared'), ('semi_healthy_prepared', 'Semi_Healthy_Prepared'),
                         ('report_dir', 'data/heart_structure_masks')]:
        value = getattr(a, key)
        value = Path(default) if value is None else value.expanduser()
        setattr(a, key, (value if value.is_absolute() else a.project_dir / value).resolve())
    if a.temp_dir:
        a.temp_dir = a.temp_dir.expanduser().resolve()
    if a.patient:
        a.patient = [canonical_patient(v) for v in a.patient]
    return a


def canonical_patient(text):
    match = re.search(r'IRM[_-](\d{2})-(\d{4})(?!\d)', text, re.I)
    if not match:
        raise ValueError(f'Cannot identify patient in {text!r}; expected IRM_YY-NNNN.')
    return f'IRM_{match[1]}-{match[2]}'


def stem(path):
    name = path.name[:-7] if path.name.lower().endswith('.nii.gz') else path.stem
    return name[3:] if name.lower().startswith('ct_') else name


def raw_candidate(path):
    name = path.name.lower()
    if not path.is_file() or not name.endswith(('.nii', '.nii.gz')):
        return False
    if any(token in name for token in ('mask', 'pericard', 'trunk_cav', 'heart_', 'aorta',
                                      'pulmonary', 'segment', 'normalized', 'reconstruction', '_error', 'label')):
        return False
    return bool(re.search(r'irm[_-]\d{2}-\d{4}(?!\d)', name))


def discover(a):
    records, issues = [], []
    cohorts = [('healthy', a.healthy_images, a.healthy_prepared),
               ('semi', a.semi_healthy_images, a.semi_healthy_prepared)]
    for cohort, source, prepared in cohorts:
        if a.cohort != 'all' and a.cohort != cohort:
            continue
        if not source.is_dir() or not prepared.is_dir():
            issues.append(f'{cohort}: source/prepared directory missing: {source} / {prepared}')
            continue
        if source == prepared or source in prepared.parents or prepared in source.parents:
            issues.append(f'{cohort}: raw and prepared directories must be separate.')
            continue
        by_stem, by_patient = defaultdict(list), defaultdict(list)
        for path in sorted(source.rglob('*')):
            if raw_candidate(path):
                by_stem[stem(path).lower()].append(path.resolve())
                by_patient[canonical_patient(path.name)].append(path.resolve())
        folders = [f for f in sorted(prepared.iterdir()) if f.is_dir() and re.search(r'IRM[_-]\d{2}-\d{4}', f.name, re.I)]
        patient_counts = Counter(canonical_patient(f.name) for f in folders)
        used = set()
        for folder in folders:
            patient = canonical_patient(folder.name)
            if a.patient and patient not in a.patient:
                continue
            candidates = by_stem[stem(folder).lower()] if folder.name.lower().endswith(('.nii', '.nii.gz')) else by_stem[folder.name.lower()]
            if not candidates and patient_counts[patient] == 1 and len(by_patient[patient]) == 1:
                candidates = by_patient[patient]
            if len(candidates) != 1:
                issues.append(f'{folder}: expected ONE corresponding raw CT; found {len(candidates)}. '
                              f'Patient candidates: {[str(p) for p in by_patient[patient]]}')
                continue
            refs = [p.resolve() for p in folder.iterdir() if p.is_file() and p.name.lower().startswith('ct')
                    and p.name.lower().endswith(('_masked_normalized.nii', '_masked_normalized.nii.gz'))]
            if len(refs) != 1:
                issues.append(f'{folder}: expected ONE original prepared normalized CT; found {[p.name for p in refs]}')
                continue
            if canonical_patient(refs[0].name) != patient:
                issues.append(f'{folder}: patient ID in reference CT differs from folder.')
                continue
            if candidates[0] in used:
                issues.append(f'One raw CT matched multiple prepared folders: {candidates[0]}')
                continue
            used.add(candidates[0])
            records.append(dict(cohort=cohort, patient=patient, raw=candidates[0], reference=refs[0], folder=folder.resolve()))
        unmatched = [p for paths in by_patient.values() for p in paths if p not in used
                     and (not a.patient or canonical_patient(p.name) in a.patient)]
        if unmatched:
            print(f'NOTE: {len(unmatched)} raw CT(s) in {source.name} have no selected prepared match; no new preparation folders will be created.', flush=True)
    if issues:
        raise ValueError('Resolve matching errors before segmentation:\n' + '\n'.join(issues))
    if not records:
        raise ValueError('No matching existing prepared scans found.')
    if a.patient and set(a.patient) - {r['patient'] for r in records}:
        raise ValueError(f'Requested patients not found: {set(a.patient) - {r["patient"] for r in records}}')
    groups = defaultdict(set)
    for r in records:
        groups[r['patient']].add(r['cohort'])
    repeated = [p for p, cohorts in groups.items() if len(cohorts) > 1]
    if repeated:
        raise ValueError(f'Patient IDs occur in both cohorts: {repeated}. Resolve duplicates first.')
    return records[:a.limit] if a.limit else records


def executable(a):
    if a.totalsegmentator:
        path = Path(a.totalsegmentator).expanduser()
        found = str(path.resolve()) if path.is_file() else shutil.which(a.totalsegmentator)
        if not found or not os.access(found, os.X_OK):
            raise FileNotFoundError(f'TotalSegmentator executable is not runnable: {a.totalsegmentator}')
        return found
    candidates = [Path(sys.executable).parent / 'TotalSegmentator']
    found = shutil.which('TotalSegmentator')
    if found:
        candidates.append(Path(found))
    candidates += [a.project_dir / '.venv-totalseg/bin/TotalSegmentator',
                   a.project_dir / '.venv-interface/bin/TotalSegmentator',
                   a.project_dir / '.venv/bin/TotalSegmentator', Path.home() / '.venv/bin/TotalSegmentator']
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.absolute())  # preserve the executable's virtualenv shebang
    raise FileNotFoundError('TotalSegmentator not found. Use --totalsegmentator /path/to/venv/bin/TotalSegmentator '
                            '(for example the executable used by your viewer).')


def signature(path):
    stat = path.stat()
    return dict(path=str(path), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def image_header(path):
    import SimpleITK as sitk
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    with reject_sform_warnings(path):
        reader.ReadImageInformation()
    if reader.GetDimension() != 3 or reader.GetNumberOfComponents() != 1:
        raise ValueError(f'Expected scalar 3D NIfTI: {path}')
    image = sitk.Image(reader.GetSize(), sitk.sitkUInt8)
    image.SetSpacing(reader.GetSpacing()); image.SetOrigin(reader.GetOrigin()); image.SetDirection(reader.GetDirection())
    return image


def same_grid(first, second, atol=1e-4):
    import numpy as np
    return all(np.allclose(getattr(first, key)(), getattr(second, key)(), rtol=0, atol=atol)
               for key in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'))


def reference_grid(path):
    import numpy as np
    image = image_header(path)
    if image.GetSize() != (208, 208, 208) or not np.allclose(image.GetSpacing(), (1, 1, 1), rtol=0, atol=1e-5):
        raise ValueError(f'Prepared reference is not 208^3 at 1 mm: {path}')
    return image


class SformScaleWarning(ValueError):
    """Exclude this case rather than attempting a header correction."""


@contextmanager
def reject_sform_warnings(path):
    """Capture ITK warnings, which do not use Python's warnings module.

    Read-only and scoped: restore the previous logger and warning setting even
    on failure. Only the target warning is consolidated; other messages pass on.
    """
    import SimpleITK as sitk

    class Detector(sitk.LoggerBase):
        def __init__(self):
            super().__init__()
            self.previous = sitk.LoggerBase.GetGlobalITKLogger()
            self.found = False

        def forward(self, method, message):
            if 'unexpected scales in sform' in message.lower():
                self.found = True
            else:
                getattr(self.previous, method)(message)

        def DisplayText(self, message): self.forward('DisplayText', message)
        def DisplayWarningText(self, message): self.forward('DisplayWarningText', message)
        def DisplayErrorText(self, message): self.forward('DisplayErrorText', message)
        def DisplayGenericOutputText(self, message): self.forward('DisplayGenericOutputText', message)
        def DisplayDebugText(self, message): self.forward('DisplayDebugText', message)

    detector = Detector()
    old_display = sitk.ProcessObject.GetGlobalWarningDisplay()
    old_logger = detector.SetAsGlobalITKLogger()
    sitk.ProcessObject.SetGlobalWarningDisplay(True)
    try:
        yield
    finally:
        old_logger.SetAsGlobalITKLogger()
        sitk.ProcessObject.SetGlobalWarningDisplay(old_display)
    if detector.found:
        raise SformScaleWarning(f'Unexpected scales in sform: {path}. Segmentation excluded; no header repair attempted.')


def check_raw_hu(path):
    import numpy as np
    import SimpleITK as sitk
    with reject_sform_warnings(path):
        reader = sitk.ImageFileReader(); reader.SetFileName(str(path)); reader.ReadImageInformation()
        size = list(reader.GetSize())
        reader.SetExtractIndex([0, 0, size[2] // 2]); reader.SetExtractSize([size[0], size[1], 1])
        values = sitk.GetArrayFromImage(reader.Execute())
    if not np.isfinite(values).all() or (values.min() >= 0 and values.max() <= 1):
        raise ValueError(f'Raw CT appears non-finite or normalized/binary, not an original HU CT: {path}')


def resample_mask(native_path, raw_grid, reference):
    import numpy as np
    import SimpleITK as sitk
    with reject_sform_warnings(native_path):
        image = sitk.ReadImage(str(native_path))
    if not same_grid(image, raw_grid):
        raise ValueError(f'TotalSegmentator output does not match the raw CT physical grid: {native_path}. '
                         'Check orientation/header handling; no guessed registration will be applied.')
    values = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(values).all() or not np.isin(values, (0, 1)).all():
        raise ValueError(f'Expected a binary 0/1 structure mask: {native_path}')
    native_voxels = int(np.count_nonzero(values))
    result = sitk.Resample(sitk.Cast(image, sitk.sitkUInt8), reference, sitk.Transform(3, sitk.sitkIdentity),
                           sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    values = sitk.GetArrayViewFromImage(result)
    if not same_grid(result, reference) or not np.isin(values, (0, 1)).all():
        raise ValueError('Resampled mask failed geometry/binary validation.')
    count = int(np.count_nonzero(values))
    touches = any(np.take(values, i, axis=axis).any() for axis in range(3) for i in (0, -1))
    return result, dict(native_voxels=native_voxels, prepared_voxels=count,
                        prepared_volume_ml=float(count * np.prod(result.GetSpacing()) / 1000), touches_crop_boundary=bool(touches))


def run_segmentation(command, log_path):
    env = os.environ.copy(); env['PYTHONUNBUFFERED'] = '1'
    tail = deque(maxlen=20)
    with log_path.open('w', encoding='utf-8') as log:
        log.write(shlex.join(command) + '\n'); log.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, errors='replace', bufsize=1, env=env, start_new_session=(os.name == 'posix'))
        try:
            for line in process.stdout:
                print(line, end='', flush=True); log.write(line); log.flush(); tail.append(line)
                if 'unexpected scales in sform' in line.lower():
                    raise SformScaleWarning('TotalSegmentator reported unexpected scales in sform; case excluded. '
                                            f'No new masks committed. Log: {log_path}')
            code = process.wait()
            if code:
                raise RuntimeError(f'TotalSegmentator exited with code {code}. Log: {log_path}\n' + ''.join(tail))
        except BaseException:
            if process.poll() is None:
                if os.name == 'posix':
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name == 'posix': os.killpg(process.pid, signal.SIGKILL)
                    else: process.kill()
                    process.wait()
            raise


def process_case(record, a, command_path):
    import SimpleITK as sitk
    # This must precede the resume shortcut: problematic old results must also
    # appear on the exclusion list, even if seven masks already exist.
    raw_grid = image_header(record['raw'])
    reference = reference_grid(record['reference'])
    state_path = a.report_dir / 'state' / record['cohort'] / f'{record["folder"].name}.json'
    desired = dict(script_version=VERSION, task=TASK, structures=list(STRUCTURES), device=a.device,
                   executable=command_path, raw=signature(record['raw']), reference=signature(record['reference']),
                   reference_sha256=sha(record['reference']))
    outputs = {name: record['folder'] / (name + SUFFIX) for name in STRUCTURES}
    previous = json.loads(state_path.read_text()) if state_path.exists() else None
    inputs_match = bool(previous and previous.get('inputs') in
                        tuple(dict(desired, script_version=v) for v in (1, 2, VERSION)))
    if not a.overwrite and inputs_match and previous.get('status') in ('complete', 'needs_review'):
        if all(path.is_file() and sha(path) == previous['masks'][name]['sha256'] for name, path in outputs.items()):
            return dict(patient=record['patient'], cohort=record['cohort'], status='skipped',
                        needs_review=previous.get('status') == 'needs_review', state=str(state_path), warnings=previous.get('warnings', []))
    existing = [str(path) for path in outputs.values() if path.exists()]
    recover_partial = bool(inputs_match and previous.get('status') in ('in_progress', 'failed', 'interrupted'))
    if existing and not a.overwrite and not recover_partial:
        raise ValueError(f'Existing masks are untracked, modified, or based on different inputs: {existing}. '
                         'Inspect them; use --overwrite to explicitly recompute these seven mask files.')
    check_raw_hu(record['raw'])
    state = dict(status='in_progress', inputs=desired, patient=record['patient'], cohort=record['cohort'],
                 output_folder=str(record['folder']), masks={}, warnings=[])
    atomic_json(state_path, state)
    log_path = state_path.with_suffix('.log')
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='heart_native_', dir=a.temp_dir) as work:
            work = Path(work)
            native = work / 'masks'; native.mkdir()
            # The prepared cube must overlap the raw CT in physical space.
            import numpy as np
            corners = np.array([raw_grid.TransformPhysicalPointToContinuousIndex(reference.TransformIndexToPhysicalPoint((x, y, z)))
                                for x in (0, 207) for y in (0, 207) for z in (0, 207)])
            if any(corners[:, axis].max() < 0 or corners[:, axis].min() > raw_grid.GetSize()[axis] - 1 for axis in range(3)):
                raise ValueError('Prepared CT cube does not overlap the original CT physical frame.')
            command = [command_path, '-i', str(record['raw']), '-o', str(native), '--task', TASK,
                       '--device', a.device, '--nr_thr_resamp', str(a.threads), '--nr_thr_saving', '1']
            run_segmentation(command, log_path)
            missing = [name for name in STRUCTURES if not (native / f'{name}.nii.gz').is_file()]
            if missing:
                raise RuntimeError(f'TotalSegmentator did not produce {missing}. Check license/task support and {log_path}.')
            # Stage every validated mask before touching any final output name.
            with tempfile.TemporaryDirectory(prefix='.heart_masks_stage_', dir=record['folder']) as stage:
                stage = Path(stage)
                for name, final in outputs.items():
                    result, stats = resample_mask(native / f'{name}.nii.gz', raw_grid, reference)
                    temporary = stage / final.name
                    sitk.WriteImage(result, str(temporary), True)
                    stats.update(path=str(final), sha256=sha(temporary))
                    state['masks'][name] = stats
                    if stats['native_voxels'] == 0:
                        state['warnings'].append(f'{name}: EMPTY in native segmentation; needs anatomical review.')
                    elif stats['prepared_voxels'] == 0:
                        state['warnings'].append(f'{name}: native mask is nonempty but EMPTY in prepared crop; inspect crop/alignment.')
                    if name.startswith('heart_') and stats['touches_crop_boundary']:
                        state['warnings'].append(f'{name}: touches prepared cube boundary; inspect truncation.')
                if signature(record['raw']) != desired['raw'] or signature(record['reference']) != desired['reference']:
                    raise RuntimeError('Source/reference changed while processing; final masks were not committed.')
                for name, final in outputs.items():
                    (stage / final.name).replace(final)
        state.update(status='needs_review' if state['warnings'] else 'complete', runtime_seconds=time.monotonic() - started,
                     reference_grid=dict(size_xyz=reference.GetSize(), spacing_xyz=reference.GetSpacing(),
                                         origin_xyz=reference.GetOrigin(), direction=reference.GetDirection()))
        atomic_json(state_path, state)
        return dict(patient=record['patient'], cohort=record['cohort'], status='prepared',
                    needs_review=bool(state['warnings']), warnings=state['warnings'], state=str(state_path))
    except BaseException as exc:
        state.update(status=('interrupted' if isinstance(exc, KeyboardInterrupt) else
                             'excluded_header' if isinstance(exc, SformScaleWarning) else 'failed'),
                     error=f'{type(exc).__name__}: {exc}', runtime_seconds=time.monotonic() - started)
        atomic_json(state_path, state)
        raise


def write_failure_lists(report, report_path):
    """Save both run-specific results and convenient latest-run lists."""
    rejected = [r for r in report['records'] if r['status'] in ('failed', 'excluded_header', 'interrupted')]
    patients = sorted({r['patient'] for r in rejected})
    ids_path = report_path.with_name(report_path.stem + '_failed_patient_ids.txt')
    details_path = report_path.with_name(report_path.stem + '_failed_cases.csv')
    text = ''.join(patient + '\n' for patient in patients)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=['patient', 'cohort', 'status', 'reason', 'output_folder', 'existing_mask_files'])
    writer.writeheader()
    for r in rejected:
        writer.writerow(dict(patient=r['patient'], cohort=r['cohort'], status=r['status'], reason=r.get('error', ''),
                             output_folder=r.get('output_folder', ''), existing_mask_files=';'.join(r.get('existing_mask_files', []))))
    for path, content in [(ids_path, text), (details_path, buffer.getvalue()),
                          (report_path.parent / 'failed_patient_ids.txt', text),
                          (report_path.parent / 'failed_cases.csv', buffer.getvalue())]:
        temp = path.with_name(path.name + '.tmp')
        temp.write_text(content, encoding='utf-8'); temp.replace(path)
    report.update(failed_patient_ids=patients, failed_patient_ids_file=str(ids_path), failed_cases_file=str(details_path))


def main():
    a = arguments()
    records = discover(a)
    print(f'Matched existing prepared scans: {len(records)}; task: {TASK}; structures: {len(STRUCTURES)}', flush=True)
    for cohort in ('healthy', 'semi'):
        print(f'  {cohort}: {sum(r["cohort"] == cohort for r in records)}', flush=True)
    if a.dry_run:
        for r in records:
            print(f'{r["patient"]}: {r["raw"]}\n  reference: {r["reference"]}\n  masks into: {r["folder"]}')
        print('Filename matching passed. No segmentation, image-grid validation or files written.')
        return 0
    try:
        import SimpleITK as sitk
        import numpy
    except ImportError as exc:
        raise RuntimeError('This Python environment needs numpy and SimpleITK. Activate your existing preparation/training environment.') from exc
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(a.threads)
    command_path = executable(a)
    print(f'TotalSegmentator: {command_path}\nDevice: {a.device}\nReports: {a.report_dir}', flush=True)
    print('heartchambers_highres requires an activated TotalSegmentator license. Model downloads may occur on first use.', flush=True)
    print('Policy: exclude unexpected sform scales; use original CTs directly; continue after case failures.', flush=True)
    for r in records:
        # Ensure reporting/temp files cannot be placed in source or patient trees.
        for path in (r['folder'], r['raw'].parent):
            if a.report_dir == path or path in a.report_dir.parents:
                raise ValueError('Report directory must be outside raw/prepared patient folders.')
    a.report_dir.mkdir(parents=True, exist_ok=True)
    if a.temp_dir:
        a.temp_dir.mkdir(parents=True, exist_ok=True)
    report_path = a.report_dir / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'_{os.getpid()}.json')
    report = dict(status='in_progress', script_version=VERSION, task=TASK, structures=list(STRUCTURES),
                  project=str(a.project_dir), device=a.device, executable=command_path,
                  planned_cases=len(records), records=[])
    atomic_json(report_path, report)
    started = time.monotonic()
    def stop(_sig, _frame): raise KeyboardInterrupt
    old_term = signal.signal(signal.SIGTERM, stop)
    try:
        for index, r in enumerate(records, 1):
            print(f'\n[{index}/{len(records)}] {r["cohort"]}: {r["patient"]} ({r["folder"].name})', flush=True)
            try:
                result = process_case(r, a, command_path)
            except SformScaleWarning as exc:
                existing = [str(r['folder'] / (name + SUFFIX)) for name in STRUCTURES
                            if (r['folder'] / (name + SUFFIX)).exists()]
                result = dict(patient=r['patient'], cohort=r['cohort'], status='excluded_header',
                              error=str(exc), output_folder=str(r['folder']), existing_mask_files=existing)
                report['records'].append(result); atomic_json(report_path, report)
                print(f'EXCLUDED: {exc}', flush=True)
                if existing:
                    print('  Existing masks from an older run remain on disk; this patient is on the exclusion list.', flush=True)
                continue
            except Exception as exc:
                result = dict(patient=r['patient'], cohort=r['cohort'], status='failed', error=f'{type(exc).__name__}: {exc}',
                              output_folder=str(r['folder']), existing_mask_files=[str(r['folder'] / (name + SUFFIX))
                              for name in STRUCTURES if (r['folder'] / (name + SUFFIX)).exists()])
                report['records'].append(result); atomic_json(report_path, report)
                print(f'FAILED: {exc}', flush=True)
                if not a.continue_on_error: raise
                continue
            report['records'].append(result)
            print(result['status'].upper() + (' — NEEDS REVIEW' if result['needs_review'] else ''), flush=True)
            for warning in result.get('warnings', []): print('  WARNING: ' + warning, flush=True)
            atomic_json(report_path, report)
        report['status'] = 'complete_with_errors' if any(r['status'] in ('failed', 'excluded_header') for r in report['records']) else 'complete'
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        signal.signal(signal.SIGTERM, old_term)
        report.update(runtime_minutes=(time.monotonic() - started) / 60,
                      prepared=sum(r['status'] == 'prepared' for r in report['records']),
                      skipped=sum(r['status'] == 'skipped' for r in report['records']),
                      failed=sum(r['status'] == 'failed' for r in report['records']),
                      excluded_header=sum(r['status'] == 'excluded_header' for r in report['records']),
                      needs_review=sum(r.get('needs_review', False) for r in report['records']))
        write_failure_lists(report, report_path)
        atomic_json(report_path, report)
        print(f'\nPrepared: {report["prepared"]}; skipped: {report["skipped"]}; failed: {report["failed"]}; '
              f'excluded (sform): {report["excluded_header"]}; '
              f'needs review: {report["needs_review"]}. Runtime: {report["runtime_minutes"]:.1f} min.\nReport: {report_path}', flush=True)
        print('Failed/excluded patient IDs: ' + (', '.join(report['failed_patient_ids']) or 'none'), flush=True)
        print(f'Latest list: {a.report_dir / "failed_patient_ids.txt"}\nReasons: {a.report_dir / "failed_cases.csv"}', flush=True)
    return 2 if report['failed'] or report['excluded_header'] else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Stopped. Rerun the same command to skip completed cases and retry interrupted work.', file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(1)
