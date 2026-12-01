#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 3e_prepare_pericardial_effusion_masks.py
"""Add pericardial-effusion masks to EXISTING prepared patient folders.

Defaults (run from the project directory):
  Healthy_Images/*.nii[.gz] -> Healthy_Prepared/<patient folder>/
  pericardial_effusion_prepared_<original scan stem>.nii.gz

Examples:
  python -u Scripts/02c_prepare_effusion_masks_experimental.py --dry-run
  python -u Scripts/02c_prepare_effusion_masks_experimental.py --limit 1
  python -u Scripts/02c_prepare_effusion_masks_experimental.py
  python -u Scripts/02c_prepare_effusion_masks_experimental.py --patient IRM_17-0601 \
      --images-dir Pathological_Images --prepared-dir Pathological_Prepared \
      --report-dir data/pericardial_effusion_masks_pathological

Requirements: numpy and SimpleITK in the Python environment running this script.
TotalSegmentator can be installed in a separate environment; its executable is
auto-discovered (prefers PROJECT/.venv-totalseg/bin/TotalSegmentator).
Only the pleural_pericard_effusion task is run, at its normal model resolution.
Both native masks may be generated temporarily; only pericardial_effusion is
retained. Model weights may download on first use. No license is required for
this task in the currently documented TotalSegmentator release.

The existing normalized CT supplies the EXACT 208^3 / 1 mm physical grid.
Masks are resampled with nearest-neighbour interpolation and an identity
physical transform: there is no new centering, registration, CT preprocessing,
mask dilation, or clipping to the pericardium. Inputs, other masks, splits,
latents, and model checkpoints are never modified.

Empty predictions are valid outputs, not segmentation failures. A nonempty mask
is NOT a diagnosis, and an empty prediction does NOT prove absence of effusion.
Masks touching the crop boundary, or positive native masks becoming empty, are
reported for review. Header scale warnings cause a case to be skipped/failed;
headers are never repaired. Failures do not stop the remaining cases.

Rerun the same command to skip completed, unchanged outputs. Untracked or changed
outputs/inputs require --overwrite; ONLY this script's effusion filename is
replaced. Ctrl+C / SIGTERM stop the active subprocess and write the reports.
Reports: data/pericardial_effusion_masks/{cases.csv,run_report.json,
failed_patient_ids.txt,needs_review_patient_ids.txt,state/,logs/,runs/}.
Summary lists describe the SELECTED cases in this run (so --limit narrows them).
Only temporary files created by this script are cleaned up automatically.

References:
  https://github.com/wasserth/TotalSegmentator
  https://doi.org/10.1148/ryai.230024
  https://doi.org/10.3390/diagnostics12051045
"""

import argparse
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

VERSION = 1
TASK = 'pleural_pericard_effusion'
STRUCTURE = 'pericardial_effusion'
PROJECT = (Path(__file__).resolve().parent.parent
           if Path(__file__).resolve().parent.name == 'Scripts'
           else Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling'))
PATIENT = re.compile(r'IRM[_-](\d{2})-(\d{4})(?!\d)', re.I)


def patient_id(text):
    match = PATIENT.search(str(text))
    if not match:
        raise ValueError(f'Expected patient ID IRM_YY-NNNN in {text!r}')
    return f'IRM_{match[1]}-{match[2]}'


def nifti_stem(path):
    name = Path(path).name
    return name[:-7] if name.lower().endswith('.nii.gz') else Path(name).stem


def ct_stem(path):
    name = nifti_stem(path)
    return name[3:] if name.lower().startswith('ct_') else name


def raw_candidate(path):
    name = path.name.lower()
    return (path.is_file() and name.endswith(('.nii', '.nii.gz'))
            and PATIENT.search(name) is not None
            and not any(x in name for x in (
                'mask', 'pericard', 'effusion', 'trunk_cav', 'heart_', 'aorta',
                'pulmonary', 'segment', 'normalized', 'reconstruction', '_error',
                'label', '_cardiac_', '_hu.')))


def args_parser(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--images-dir', type=Path, default=Path('Healthy_Images'))
    p.add_argument('--prepared-dir', type=Path, default=Path('Healthy_Prepared'))
    p.add_argument('--report-dir', type=Path, default=Path('data/pericardial_effusion_masks'))
    p.add_argument('--totalsegmentator', help='Executable in the environment that already runs TotalSegmentator.')
    p.add_argument('--device', default='gpu', help='gpu, gpu:0, cpu, or mps (default: gpu).')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--patient', action='append', help='Select patient ID; repeat for multiple patients.')
    p.add_argument('--limit', type=int, default=0, help='First N selected cases, including matching failures; 0 means all.')
    p.add_argument('--temp-dir', type=Path, help='Optional parent directory for temporary native segmentations.')
    p.add_argument('--overwrite', action='store_true', help='Recompute and replace only this script\'s effusion outputs.')
    p.add_argument('--dry-run', action='store_true', help='Check filename matching only; no writes, imaging imports, or inference.')
    a = p.parse_args(argv)
    if a.threads < 1 or a.limit < 0:
        p.error('--threads must be >=1 and --limit >=0.')
    if not re.fullmatch(r'(gpu(?::\d+)?|cpu|mps)', a.device):
        p.error('--device must be gpu, gpu:N, cpu, or mps.')
    a.project_dir = a.project_dir.expanduser().resolve()
    for key in ('images_dir', 'prepared_dir', 'report_dir', 'temp_dir'):
        value = getattr(a, key)
        if value is not None:
            value = value.expanduser()
            setattr(a, key, (value if value.is_absolute() else a.project_dir / value).resolve())
    a.patient = set(map(patient_id, a.patient or []))
    return a


def discover(a):
    for path in (a.images_dir, a.prepared_dir):
        if not path.is_dir():
            raise FileNotFoundError(f'Directory not found: {path}')
    if a.images_dir == a.prepared_dir or a.images_dir in a.prepared_dir.parents or a.prepared_dir in a.images_dir.parents:
        raise ValueError('Original and prepared CT directories must be separate.')
    raw = defaultdict(list)
    for path in sorted(a.images_dir.rglob('*')):
        if raw_candidate(path):
            raw[patient_id(path.name)].append(path.resolve())
    folders = defaultdict(list)
    for path in sorted(a.prepared_dir.iterdir()):
        if path.is_dir() and PATIENT.search(path.name):
            folders[patient_id(path.name)].append(path.resolve())
    selected = a.patient or (set(raw) | set(folders))
    records = []
    for patient in sorted(selected):
        record = dict(patient=patient, raw=None, reference=None, folder=None, status='pending', error='')
        try:
            if len(raw[patient]) != 1:
                raise ValueError(f'Expected ONE raw CT, found {len(raw[patient])}: {[str(p) for p in raw[patient]]}')
            record['raw'] = str(raw[patient][0])
            if len(folders[patient]) != 1:
                raise ValueError(f'Expected ONE prepared patient folder, found {len(folders[patient])}: {[str(p) for p in folders[patient]]}')
            folder = folders[patient][0]
            record['folder'] = str(folder)
            refs = [p for p in folder.iterdir() if p.is_file() and p.name.lower().startswith('ct_')
                    and p.name.lower().endswith(('_masked_normalized.nii.gz', '_masked_normalized.nii'))]
            if len(refs) != 1:
                raise ValueError(f'Expected ONE prepared normalized CT, found {[p.name for p in refs]}')
            ref = refs[0].resolve()
            if patient_id(ref.name) != patient:
                raise ValueError('Patient ID in prepared CT does not match its folder.')
            expected = ct_stem(raw[patient][0]) + '_cardiac_208x208x208_1p0mm_masked_normalized'
            if ct_stem(ref).lower() != expected.lower():
                raise ValueError(f'Raw/prepared scan names differ: {raw[patient][0].name} / {ref.name}. '
                                 'No match based only on a similar patient name is assumed.')
            record['reference'] = str(ref)
            record['output'] = str(folder / f'{STRUCTURE}_prepared_{ct_stem(raw[patient][0])}.nii.gz')
        except Exception as exc:
            record.update(status='failed_matching', error=str(exc))
        records.append(record)
    if not records:
        raise ValueError('No raw CTs or prepared patient folders were found.')
    return records[:a.limit] if a.limit else records


def executable(a):
    if a.totalsegmentator:
        supplied = Path(a.totalsegmentator).expanduser()
        found = str(supplied.absolute()) if supplied.is_file() else shutil.which(a.totalsegmentator)
        if not found or not os.access(found, os.X_OK):
            raise FileNotFoundError(f'TotalSegmentator executable not runnable: {a.totalsegmentator}')
        return found
    paths = [a.project_dir / '.venv-totalseg/bin/TotalSegmentator', Path(sys.executable).parent / 'TotalSegmentator']
    found = shutil.which('TotalSegmentator')
    if found:
        paths.append(Path(found))
    paths += [a.project_dir / '.venv-interface/bin/TotalSegmentator',
              a.project_dir / '.venv/bin/TotalSegmentator', Path.home() / '.venv/bin/TotalSegmentator']
    for path in paths:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.absolute())  # retain its virtualenv entry-point path
    raise FileNotFoundError('Use --totalsegmentator /path/to/TotalSegmentator; no existing installation found.')


def signature(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path.resolve()), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


class HeaderProblem(ValueError):
    pass


@contextmanager
def reject_scale_warnings(path):
    """Same policy as the previous mask script: reject, do not repair sform."""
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
    previous = detector.SetAsGlobalITKLogger()
    sitk.ProcessObject.SetGlobalWarningDisplay(True)
    try:
        yield
    finally:
        previous.SetAsGlobalITKLogger()
        sitk.ProcessObject.SetGlobalWarningDisplay(old_display)
    if detector.found:
        raise HeaderProblem(f'Unexpected scales in sform: {path}. Skipped without modifying the header.')


def grid(path):
    import numpy as np
    import SimpleITK as sitk
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    with reject_scale_warnings(path):
        reader.ReadImageInformation()
    if reader.GetDimension() != 3 or reader.GetNumberOfComponents() != 1:
        raise ValueError(f'Expected a scalar 3D NIfTI: {path}')
    result = sitk.Image(reader.GetSize(), sitk.sitkUInt8)
    result.SetSpacing(reader.GetSpacing())
    result.SetOrigin(reader.GetOrigin())
    result.SetDirection(reader.GetDirection())
    numbers = [*result.GetSpacing(), *result.GetOrigin(), *result.GetDirection()]
    if not np.isfinite(numbers).all() or min(result.GetSpacing()) <= 0:
        raise ValueError(f'Invalid image geometry: {path}')
    return result


def same_grid(first, second):
    import numpy as np
    return first.GetSize() == second.GetSize() and all(
        np.allclose(getattr(first, key)(), getattr(second, key)(), rtol=0, atol=1e-4)
        for key in ('GetSpacing', 'GetOrigin', 'GetDirection'))


def read_binary(path, reference):
    import numpy as np
    import SimpleITK as sitk
    with reject_scale_warnings(path):
        mask = sitk.ReadImage(str(path))
    if not same_grid(mask, reference):
        raise ValueError(f'Mask geometry does not match its CT: {path}')
    values = sitk.GetArrayViewFromImage(mask)
    if not np.isfinite(values).all() or not np.isin(values, (0, 1)).all():
        raise ValueError(f'Expected a binary 0/1 effusion mask: {path}')
    return mask


def stop_child(process):
    if process.poll() is None:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if os.name == 'posix':
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait()


def run_segmentation(command, log_path):
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    tail = deque(maxlen=15)
    with log_path.open('w', encoding='utf-8') as log:
        log.write(shlex.join(command) + '\n')
        log.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, errors='replace', bufsize=1, env=env,
                                   start_new_session=(os.name == 'posix'))
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
                tail.append(line)
                if 'unexpected scales in sform' in line.lower():
                    raise HeaderProblem(f'TotalSegmentator reported an sform scale problem. See {log_path}')
            code = process.wait()
            if code:
                raise RuntimeError(f'TotalSegmentator exit {code}. Log: {log_path}\n' + ''.join(tail))
        except BaseException:
            stop_child(process)
            raise
        finally:
            process.stdout.close()


def process_case(record, a, exe, run_id):
    import numpy as np
    import SimpleITK as sitk
    raw, ref, output = map(Path, (record['raw'], record['reference'], record['output']))
    state_path = a.report_dir / 'state' / (record['patient'] + '.json')
    reference, raw_grid = grid(ref), grid(raw)
    if reference.GetSize() != (208, 208, 208) or not np.allclose(reference.GetSpacing(), (1, 1, 1), rtol=0, atol=1e-5):
        raise ValueError('Prepared CT must be exactly 208 x 208 x 208 with 1 mm spacing.')
    # A quick physical overlap check catches obvious wrong coordinate systems.
    corners = [raw_grid.TransformPhysicalPointToContinuousIndex(reference.TransformIndexToPhysicalPoint(tuple(c)))
               for c in product(*[(0, n - 1) for n in reference.GetSize()])]
    low, high = np.min(corners, axis=0), np.max(corners, axis=0)
    if np.any(high < -0.5) or np.any(low > np.array(raw_grid.GetSize()) - 0.5):
        raise ValueError('Prepared CT does not overlap raw CT in physical coordinates.')
    source = dict(script_version=VERSION, task=TASK, raw=signature(raw), reference=signature(ref),
                  executable=signature(exe), interpolation='nearest_neighbor', clip_to_pericardium=False)
    if output.exists() and not a.overwrite:
        if not state_path.exists():
            raise ValueError(f'Output exists without this script\'s provenance. Inspect it; use --overwrite to recompute: {output}')
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('source') != source or state.get('status') not in ('prepared', 'skipped'):
            raise ValueError('Inputs, executable, or previous state changed. Use --overwrite to recompute this case.')
        if state.get('output_sha256') != sha256(output):
            raise ValueError('Existing effusion mask changed since export. Use --overwrite to recompute.')
        read_binary(output, reference)
        return dict(state, status='skipped')
    # Check only one raw slice; do not load another full whole-body CT in RAM.
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(raw))
    with reject_scale_warnings(raw):
        reader.ReadImageInformation()
        size = list(reader.GetSize())
        reader.SetExtractIndex([0, 0, size[2] // 2])
        reader.SetExtractSize([size[0], size[1], 1])
        values = sitk.GetArrayFromImage(reader.Execute())
    if not np.isfinite(values).all() or (values.min() >= 0 and values.max() <= 1):
        raise ValueError('Input appears normalized/binary or nonfinite; an original CT in HU is required.')
    log_path = a.report_dir / 'logs' / f'{record["patient"]}_{run_id}.log'
    with tempfile.TemporaryDirectory(prefix='effusion_native_', dir=a.temp_dir) as temporary:
        native_dir = Path(temporary) / 'segmentations'
        command = [exe, '-i', str(raw), '-o', str(native_dir), '-ta', TASK,
                   '--device', a.device, '--nr_thr_resamp', str(a.threads), '--nr_thr_saving', '1']
        # Request the complete task for compatibility; discard pleural outputs.
        run_segmentation(command, log_path)
        native_path = native_dir / (STRUCTURE + '.nii.gz')
        if not native_path.is_file():
            raise FileNotFoundError(f'TotalSegmentator did not create {native_path.name}. Log: {log_path}')
        native = read_binary(native_path, raw_grid)
        native_count = int(np.count_nonzero(sitk.GetArrayViewFromImage(native)))
        prepared = sitk.Resample(sitk.Cast(native, sitk.sitkUInt8), reference,
                                 sitk.Transform(3, sitk.sitkIdentity), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        values = sitk.GetArrayViewFromImage(prepared)
        count = int(np.count_nonzero(values))
        touches = any(np.take(values, i, axis=axis).any() for axis in range(3) for i in (0, -1))
        warnings = []
        if touches:
            warnings.append('Effusion touches the 208^3 crop boundary; inspect possible truncation.')
        if native_count > 0 and count == 0:
            warnings.append('Native effusion is nonempty but prepared mask is empty; inspect coverage/alignment.')
        # Write in the patient folder, validate the temporary output, then atomically commit.
        temp_output = output.with_name(f'.effusion_{uuid.uuid4().hex}.nii.gz')
        try:
            sitk.WriteImage(prepared, str(temp_output), True)
            read_binary(temp_output, reference)
            os.replace(temp_output, output)
        finally:
            temp_output.unlink(missing_ok=True)
    return dict(record, status='prepared', error='', source=source, output_sha256=sha256(output),
                native_voxels=native_count, native_volume_ml=float(native_count * np.prod(raw_grid.GetSpacing()) / 1000),
                prepared_voxels=count, prepared_volume_ml=float(count * np.prod(reference.GetSpacing()) / 1000),
                empty=(count == 0), touches_crop_boundary=bool(touches), needs_review=bool(warnings),
                warnings=warnings, log=str(log_path), prepared_at=datetime.now(timezone.utc).isoformat())


def write_reports(a, report):
    records = report['records']
    failed = [r for r in records if r['status'].startswith(('failed', 'excluded')) or r['status'] == 'interrupted']
    review = [r for r in records if r.get('needs_review')]
    report['counts'] = {s: sum(r['status'] == s for r in records) for s in sorted({r['status'] for r in records})}
    report['empty_successes'] = sum(r.get('empty', False) and r['status'] in ('prepared', 'skipped') for r in records)
    for filename, rows in (('failed_patient_ids.txt', failed), ('needs_review_patient_ids.txt', review)):
        (a.report_dir / filename).write_text(''.join(p + '\n' for p in sorted({r['patient'] for r in rows})), encoding='utf-8')
    fields = ['patient', 'status', 'prepared_volume_ml', 'native_volume_ml', 'empty', 'needs_review',
              'touches_crop_boundary', 'raw', 'reference', 'output', 'error']
    for filename, rows in (('cases.csv', records), ('failed_cases.csv', failed)):
        with (a.report_dir / filename).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    atomic_json(a.report_dir / 'run_report.json', report)
    atomic_json(a.report_dir / 'runs' / (report['run_id'] + '.json'), report)


def main(argv=None):
    a = args_parser(argv)
    records = discover(a)
    print(f'Original CTs: {a.images_dir}\nPrepared folders: {a.prepared_dir}\nTask: {TASK}\n'
          f'Selected patients: {len(records)}; exact matches: {sum(r["status"] == "pending" for r in records)}', flush=True)
    if a.dry_run:
        for r in records:
            print(f'{r["patient"]}: ' + (f'{r["raw"]} -> {r["output"]}' if r['status'] == 'pending' else r['error']))
        print('Dry run only: geometry and image contents have not been checked.')
        return 2 if any(r['status'] != 'pending' for r in records) else 0
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(a.threads)
    exe = executable(a) if any(r['status'] == 'pending' for r in records) else None
    for subdir in ('', 'state', 'logs', 'runs'):
        (a.report_dir / subdir).mkdir(parents=True, exist_ok=True)
    if a.temp_dir:
        a.temp_dir.mkdir(parents=True, exist_ok=True)
    # Prevent simultaneous runs sharing the same report/state directory on Ubuntu.
    import fcntl
    lock = (a.report_dir / '.prepare.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another preparation process is already using this report directory.')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
    started = time.monotonic()
    report = dict(version=VERSION, run_id=run_id, task=TASK, status='running',
                  images_dir=str(a.images_dir), prepared_dir=str(a.prepared_dir),
                  selected_only=True, executable=exe, records=records)
    def terminate(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    previous_term = signal.signal(signal.SIGTERM, terminate)
    interrupted = False
    try:
        write_reports(a, report)
        for index, record in enumerate(records):
            print(f'\n[{index + 1}/{len(records)}] {record["patient"]}', flush=True)
            if record['status'] != 'pending':
                print('  FAILED MATCHING: ' + record['error'], flush=True)
                continue
            try:
                result = process_case(record, a, exe, run_id)
            except KeyboardInterrupt as exc:
                result = dict(record, status='interrupted', error=str(exc) or 'Interrupted by user.')
                interrupted = True
            except Exception as exc:
                result = dict(record, status='excluded_header' if isinstance(exc, HeaderProblem) else 'failed',
                              error=f'{type(exc).__name__}: {exc}')
            report['records'][index] = result
            # On a failed rerun retain earlier successful provenance for inspection/resume.
            state_file = a.report_dir / 'state' / (record['patient'] + '.json')
            if result['status'] in ('prepared', 'skipped'):
                atomic_json(state_file, result)
            else:
                atomic_json(a.report_dir / 'runs' / f'{run_id}_{record["patient"]}_failure.json', result)
            volume = f'; volume {result["prepared_volume_ml"]:.3f} mL' if 'prepared_volume_ml' in result else ''
            print('  ' + result['status'].upper() + volume + (' (empty is valid)' if result.get('empty') else ''), flush=True)
            if result.get('error'):
                print('  ' + result['error'], flush=True)
            for warning in result.get('warnings', []):
                print('  REVIEW: ' + warning, flush=True)
            write_reports(a, report)
            if interrupted:
                break
        report['status'] = ('interrupted' if interrupted else 'complete_with_errors'
                            if any(r['status'].startswith(('failed', 'excluded')) for r in records) else 'complete')
    except KeyboardInterrupt:
        interrupted = True
        report['status'] = 'interrupted'
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        report['runtime_minutes'] = (time.monotonic() - started) / 60
        write_reports(a, report)
        lock.close()
        print(f'\nFinished: {report["status"]}; counts: {report["counts"]}; '
              f'empty successful masks: {report["empty_successes"]}; runtime {report["runtime_minutes"]:.1f} min.', flush=True)
        failed = sorted({r['patient'] for r in records if r['status'].startswith(('failed', 'excluded')) or r['status'] == 'interrupted'})
        print('Failed/skipped for errors: ' + (', '.join(failed) or 'none'), flush=True)
        print(f'Reports: {a.report_dir}\nRerun the same command to skip unchanged completed cases.', flush=True)
    return 130 if interrupted else 2 if failed else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(1)
