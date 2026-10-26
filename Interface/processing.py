"""Local segmentation and preparation. No dependency on the viewer or Qt."""
import json
import os
import shutil
import signal
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import SimpleITK as sitk
import training_preparation as prep

# The uploaded script imports these only inside main(); supply them when imported.
# The numerical preprocessing functions and all their parameters are unchanged.
prep.np, prep.sitk = np, sitk


class Cancelled(RuntimeError):
    pass


def resolve_executable(value):
    value = os.path.expanduser(value.strip())
    resolved = shutil.which(value)
    if not resolved:
        raise ValueError('TotalSegmentator executable not found. Select the TotalSegmentator file '
                         'inside the bin folder of the environment where it is installed.')
    return str(Path(resolved).absolute())  # Do not resolve venv symlinks.


def stop_process(process):
    if process.poll() is not None:
        return
    # TotalSegmentator can spawn workers: stop its dedicated process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    except ProcessLookupError:
        pass


def run_segmentator(command, log_path, cancel, report):
    # File-backed output avoids deadlocks and allows cancellation even during silence.
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['PATH'] = str(Path(command[0]).parent) + os.pathsep + env.get('PATH', '')
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    with log_path.open('wb') as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        try:
            with log_path.open('rb') as tail:
                pending = b''
                while True:
                    chunk = tail.read(65536)
                    if chunk:
                        pending += chunk.replace(b'\r', b'\n')
                        lines = pending.split(b'\n')
                        pending = lines.pop()
                        for line in lines:
                            if line.strip():
                                report(line.decode('utf-8', errors='replace'))
                    if cancel.is_set():
                        raise Cancelled('Segmentation cancelled. Partial results are retained in the run folder.')
                    code = process.poll()
                    if code is not None and not chunk:
                        if pending:
                            report(pending.decode('utf-8', errors='replace'))
                        break
                    cancel.wait(0.2)
            if code != 0:
                raise RuntimeError(f'TotalSegmentator exited with code {code}. See {log_path}')
        finally:
            stop_process(process)


def extract_pericardium(segmentation_dir, output_path):
    direct = segmentation_dir / 'pericardium.nii.gz'
    if direct.exists():
        mask = sitk.ReadImage(str(direct))
        values = sitk.GetArrayViewFromImage(mask)
        if not np.isin(values, (0, 1)).all():
            raise ValueError('TotalSegmentator pericardium output is not binary 0/1.')
        mask = sitk.Cast(mask, sitk.sitkUInt8)
    else:
        combined = segmentation_dir / 'trunk_cavities.nii.gz'
        if not combined.exists():
            raise RuntimeError('TotalSegmentator did not produce pericardium.nii.gz or trunk_cavities.nii.gz.')
        # Official trunk_cavities class map: label 3 is pericardium.
        labels = sitk.ReadImage(str(combined))
        mask = sitk.Cast(labels == 3, sitk.sitkUInt8)
    if not np.any(sitk.GetArrayViewFromImage(mask)):
        raise ValueError('TotalSegmentator produced an empty pericardium mask.')
    sitk.WriteImage(mask, str(output_path), True)


def extract_effusion(segmentation_dir, output_path, reference_path, prepared_path):
    """Save this independent label on both grids, without dilation or ROI filtering."""
    direct = segmentation_dir / 'pericardial_effusion.nii.gz'
    if not direct.is_file():
        raise RuntimeError('TotalSegmentator did not produce pericardial_effusion.nii.gz. '
                           'Check effusion_segmentation.log and the installed TotalSegmentator version.')
    mask = sitk.ReadImage(str(direct))
    if mask.GetDimension() != 3 or mask.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Pericardial effusion output must be a scalar 3D mask.')
    if not np.isin(sitk.GetArrayViewFromImage(mask), (0, 1)).all():
        raise ValueError('TotalSegmentator pericardial effusion output is not binary 0/1.')
    mask = sitk.Cast(mask, sitk.sitkUInt8)
    sitk.WriteImage(mask, str(output_path), True)
    reference = sitk.ReadImage(str(reference_path))
    aligned = sitk.Resample(mask, reference, sitk.Transform(3, sitk.sitkIdentity),
                            sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    sitk.WriteImage(aligned, str(prepared_path), True)
    return {'raw_output': str(output_path), 'prepared_output': str(prepared_path),
            'raw_voxels': int(np.count_nonzero(sitk.GetArrayViewFromImage(mask))),
            'prepared_voxels': int(np.count_nonzero(sitk.GetArrayViewFromImage(aligned))),
            'interpolation': 'nearest neighbor', 'dilation_voxels': 0}


def run_pipeline(source, output_root, executable, device='gpu', cancel=None,
                 report=lambda text: None, stage=lambda text: None, preview=None,
                 extract_pericardial_effusion=False):
    cancel = cancel if cancel is not None else threading.Event()
    source = Path(source).expanduser().resolve()
    root = Path(output_root).expanduser().resolve()
    executable = resolve_executable(executable)
    stem = prep.nifti_stem(source)
    if not source.is_file() or stem is None:
        raise ValueError('Select an existing raw CT NIfTI file (.nii or .nii.gz).')
    if device not in ('gpu', 'cpu'):
        raise ValueError('Device must be gpu or cpu.')
    if cancel.is_set():
        raise Cancelled('Cancelled before starting.')
    steps = 6 if extract_pericardial_effusion else 4
    stage(f'1/{steps} — Checking raw CT')
    image = sitk.ReadImage(str(source))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Input must be a scalar 3D CT volume in HU.')
    values = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(values).all():
        raise ValueError('Input CT contains nonfinite intensities.')
    if values.min() >= 0 and values.max() <= 1.01:
        raise ValueError('This appears to be normalized 0–1 data. Select the original, unprepared CT in HU.')
    if preview is not None:
        try:
            preview(image)
        except Exception as exc:
            report('Loading preview skipped: '+str(exc))
    del values, image
    # Fresh run folder: existing scans and results are never overwritten.
    run_dir = root / (stem + '_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    segmentation_dir = run_dir / 'segmentation'
    segmentation_dir.mkdir()
    prepared_root = run_dir / 'prepared'
    prepared_root.mkdir()
    raw_mask = run_dir / (stem + '_pericardium.nii.gz')
    manifest_path = run_dir / 'run.json'
    manifest = {
        'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'source_ct': str(source), 'total_segmentator_executable': executable,
        'task': 'trunk_cavities', 'device': device,
        'extract_pericardial_effusion': bool(extract_pericardial_effusion),
        'preprocessing': {'size': prep.TARGET_SIZE, 'spacing_mm': prep.TARGET_SPACING,
                          'margin_mm': prep.MARGIN_MM, 'buffer_voxels': prep.BUFFER_VOXELS,
                          'hu_min': prep.HU_MIN, 'hu_max': prep.HU_MAX,
                          'orientation': 'native CT orientation retained'},
        'raw_mask': str(raw_mask),
    }
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save_manifest()
    report(f'Run folder: {run_dir}')
    try:
        stage(f'2/{steps} — TotalSegmentator: trunk_cavities')
        command = [executable, '-i', str(source), '-o', str(segmentation_dir),
                   '--task', 'trunk_cavities', '--device', device]
        manifest['command'] = command
        save_manifest()
        run_segmentator(command, run_dir / 'segmentation.log', cancel, report)
        if cancel.is_set():
            raise Cancelled('Cancelled before extraction.')
        stage(f'3/{steps} — Extracting pericardium')
        extract_pericardium(segmentation_dir, raw_mask)
        report(f'Binary pericardium saved: {raw_mask}')
        if cancel.is_set():
            raise Cancelled('Cancelled before preparation. Raw mask was saved.')
        stage(f'4/{steps} — Preparing 208³ volume at 1 mm')
        record = prep.prepare_pair(stem, source, raw_mask, prepared_root)
        manifest['outputs'] = record
        save_manifest()
        effusion = None
        if extract_pericardial_effusion:
            if cancel.is_set():
                raise Cancelled('Cancelled before effusion extraction. Prepared CT and pericardium were saved.')
            stage('5/6 — TotalSegmentator: pericardial effusion')
            effusion_dir = run_dir / 'effusion_segmentation'
            effusion_dir.mkdir()
            command = [executable, '-i', str(source), '-o', str(effusion_dir),
                       '--task', 'pleural_pericard_effusion', '--device', device]
            manifest['effusion_command'] = command
            save_manifest()
            run_segmentator(command, run_dir / 'effusion_segmentation.log', cancel, report)
            if cancel.is_set():
                raise Cancelled('Cancelled before saving effusion masks. Prepared CT and pericardium were saved.')
            stage('6/6 — Saving separate effusion masks')
            effusion = extract_effusion(effusion_dir,
                run_dir / (stem + '_pericardial_effusion.nii.gz'), record['normalized_output'],
                Path(record['normalized_output']).parent / (stem + '_pericardial_effusion_prepared.nii.gz'))
            manifest['pericardial_effusion'] = effusion
            report('Pericardial effusion: ' + (
                f"{effusion['raw_voxels']} original-grid voxels; {effusion['prepared_voxels']} prepared-grid voxels."
                if effusion['raw_voxels'] else 'no effusion voxels predicted; empty masks saved.'))
            report(f"Separate effusion mask: {effusion['prepared_output']}")
        manifest.update(status='completed', outputs=record,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        save_manifest()
        report('Preparation complete: -200 to 150 HU, 0–1 normalization, 3 mm mask buffer.')
        report(f'Saved results: {run_dir}')
        return {'run_dir': str(run_dir), 'raw_mask': str(raw_mask),
                'pericardial_effusion': effusion, **record}
    except Exception as exc:
        manifest.update(status='cancelled' if isinstance(exc, Cancelled) else 'failed', error=str(exc),
                        finished_utc=datetime.now(timezone.utc).isoformat())
        save_manifest()
        error_type = Cancelled if isinstance(exc, Cancelled) else RuntimeError
        raise error_type(f'{exc}\nRun folder: {run_dir}') from exc
