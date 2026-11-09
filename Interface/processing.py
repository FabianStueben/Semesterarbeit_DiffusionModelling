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


def extract_pericardium(segmentation_dir, output_path, scan_stem=None):
    from anatomy_data import mask_path
    direct = mask_path(segmentation_dir, 'pericardium', scan_stem, prepared=False)
    if direct.exists():
        mask = sitk.ReadImage(str(direct))
        values = sitk.GetArrayViewFromImage(mask)
        if not np.isin(values, (0, 1)).all():
            raise ValueError('TotalSegmentator pericardium output is not binary 0/1.')
        mask = sitk.Cast(mask, sitk.sitkUInt8)
    else:
        combined = mask_path(segmentation_dir, 'trunk_cavities', scan_stem, prepared=False)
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
                 extract_pericardial_effusion=False, extract_heartchambers=False,
                 existing_policy='skip', require_heart_masks=False, require_effusion_mask=False):
    if require_heart_masks and not extract_heartchambers:
        raise ValueError('Heart-part masks are required when preparing for anomaly detection. '
                         'Enable heart segmentation or choose preparation/visualization only.')
    if require_effusion_mask and not extract_pericardial_effusion:
        raise ValueError('Pericardial effusion masks are required when preparing for anomaly detection. '
                         'Enable effusion segmentation or choose preparation/visualization only.')
    import fcntl
    import tempfile
    from anatomy_data import (HEART_PARTS, read_binary, mask_path, binary_has_foreground,
                              mask_filename, adopt_mask_name)
    from preparation_cache import (case_directory, read_manifest, sha256, atomic_json,
                                   prepared_valid, valid_binary, write_if_needed)
    cancel = cancel if cancel is not None else threading.Event()
    source = Path(source).expanduser().resolve()
    root = Path(output_root).expanduser().resolve()
    stem = prep.nifti_stem(source)
    if not source.is_file() or stem is None:
        raise ValueError('Select an existing raw CT NIfTI file (.nii or .nii.gz).')
    if device not in ('gpu', 'cpu') or existing_policy not in ('skip', 'overwrite'):
        raise ValueError('Invalid device or existing-output policy.')
    overwrite = existing_policy == 'overwrite'
    def check_cancel():
        if cancel.is_set(): raise Cancelled('Cancelled. Completed outputs are retained.')
    check_cancel()
    stage('Checking CT and existing outputs…')
    image = sitk.ReadImage(str(source))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Input must be a scalar 3D CT volume in HU.')
    values = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(values).all(): raise ValueError('Input CT contains nonfinite intensities.')
    if values.min() >= 0 and values.max() <= 1.01:
        raise ValueError('This appears to be normalized 0–1 data. Select the original, unprepared CT in HU.')
    del values
    if preview is not None:
        try: preview(image)
        except Exception as exc: report('Loading preview skipped: ' + str(exc))
    run_dir = case_directory(source, root, stem)
    run_dir.mkdir(parents=True, exist_ok=True)
    # Prevent two viewers from modifying the same case at once.
    with (run_dir / '.preparation.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This case is already being prepared by another process: ' + str(run_dir))
        old = read_manifest(run_dir)
        fingerprint = sha256(source)
        if old.get('source_sha256') and old['source_sha256'] != fingerprint:
            raise ValueError('The existing case folder belongs to different CT contents. '
                             'Choose another results directory: ' + str(run_dir))
        old_source = old.get('source_ct')
        if old_source and not old.get('source_sha256') and Path(old_source).resolve() != source:
            if not Path(old_source).is_file() or sha256(old_source) != fingerprint:
                raise ValueError('The existing case folder belongs to a different source CT: ' + str(run_dir))
        manifest_path = run_dir / 'run.json'
        attempt = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8]
        if old:
            history = run_dir / 'history'; history.mkdir(exist_ok=True)
            atomic_json(history / (attempt + '.json'), old)
        prepared_root = run_dir / 'prepared'
        prepared_root.mkdir(exist_ok=True)
        destination = prepared_root / stem
        paths = [destination / name for name in prep.output_names(stem)]
        raw_mask = adopt_mask_name(run_dir, 'pericardium', stem,
            legacy_paths=[run_dir / (stem + '_pericardium.nii.gz')], report=report)
        effusion_native = adopt_mask_name(run_dir, 'pericardial_effusion', stem,
            legacy_paths=[run_dir / (stem + '_pericardial_effusion.nii.gz')], report=report)
        effusion_prepared = adopt_mask_name(destination, 'pericardial_effusion', stem, prepared=True,
            legacy_paths=[destination / (stem + '_pericardial_effusion_prepared.nii.gz')], report=report)
        # The owning case/source identity was checked above, so legacy unscoped
        # masks in these per-case directories can be renamed without guessing.
        for key in ('pericardium', 'trunk_cavities'):
            adopt_mask_name(run_dir / 'segmentation', key, stem, report=report)
        adopt_mask_name(run_dir / 'effusion_segmentation', 'pericardial_effusion', stem, report=report)
        heart_prepared_targets = {}
        for key in HEART_PARTS:
            native = adopt_mask_name(run_dir / 'heartchambers_segmentation', key, stem, report=report)
            aligned = adopt_mask_name(destination / 'heartchambers_highres', key, stem, prepared=True, report=report)
            heart_prepared_targets[key] = aligned
            previous = (old.get('heartchambers_highres') or {}).get(key)
            if isinstance(previous, dict):
                if native.is_file(): previous['raw_output'] = str(native)
                if aligned.is_file(): previous['prepared_output'] = str(aligned)
        previous = old.get('pericardial_effusion')
        if isinstance(previous, dict):
            if effusion_native.is_file(): previous['raw_output'] = str(effusion_native)
            if effusion_prepared.is_file(): previous['prepared_output'] = str(effusion_prepared)
        manifest = dict(old)
        manifest.update(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
            source_ct=str(source), source_sha256=fingerprint, existing_policy=existing_policy,
            task='trunk_cavities', device=device, steps={},
            total_segmentator_executable=str(executable),
            extract_pericardial_effusion=bool(extract_pericardial_effusion),
            extract_heartchambers=bool(extract_heartchambers), raw_mask=str(raw_mask),
            require_heart_masks=bool(require_heart_masks),
            require_effusion_mask=bool(require_effusion_mask),
            preprocessing=dict(size=prep.TARGET_SIZE, spacing_mm=prep.TARGET_SPACING,
                margin_mm=prep.MARGIN_MM, buffer_voxels=prep.BUFFER_VOXELS,
                hu_min=prep.HU_MIN, hu_max=prep.HU_MAX, orientation='native CT orientation retained'))
        manifest.pop('error', None); manifest.pop('finished_utc', None)
        def save_manifest(): atomic_json(manifest_path, manifest)
        def note(key, action, message):
            manifest['steps'][key] = action
            report(('SKIP: ' if action == 'reused' else '') + message)
            save_manifest()
        save_manifest()
        report('Case folder: ' + str(run_dir))
        report('Existing outputs: ' + ('overwrite selected steps' if overwrite else 'reuse validated outputs'))
        resolved_executable = None
        def segment(task, folder, keys, log_name, command_key, require_foreground=False):
            nonlocal resolved_executable
            check_cancel()
            folder = Path(folder)
            existing = {key: mask_path(folder, key, stem, prepared=False) for key in keys}
            valid = {key: valid_binary(existing[key], image) for key in keys}
            if all(valid.values()) and require_foreground:
                valid_set = any(binary_has_foreground(existing[key]) for key in keys)
            else: valid_set = all(valid.values())
            if not overwrite and all(valid.values()) and valid_set:
                note(task, 'reused', task + ' segmentation already complete.')
                return existing
            if resolved_executable is None: resolved_executable = resolve_executable(executable)
            manifest['total_segmentator_executable'] = resolved_executable
            stage('TotalSegmentator: ' + task)
            # Fresh task output prevents TotalSegmentator's own file skipping and
            # leaves the previous complete prediction intact on failure/cancel.
            with tempfile.TemporaryDirectory(prefix='.segment-', dir=run_dir) as temporary:
                command = [resolved_executable, '-i', str(source), '-o', temporary,
                           '--task', task, '--device', device]
                manifest[command_key] = command; save_manifest()
                run_segmentator(command, run_dir / log_name, cancel, report)
                check_cancel()
                produced = {key: mask_path(temporary, key) for key in keys}
                for key in keys:
                    if not valid_binary(produced[key], image):
                        raise ValueError(task + ': missing, invalid or misaligned output for ' + key +
                                         ' (accepts heart_ names for chambers/myocardium).')
                if require_foreground and not any(binary_has_foreground(produced[key]) for key in keys):
                    raise ValueError(task + ': all predicted masks are empty.')
                folder.mkdir(exist_ok=True)
                for key in keys:
                    # A task may need to run for one missing part; preserve its
                    # other already-valid predictions in Skip mode.
                    if overwrite or not valid[key] or (all(valid.values()) and not valid_set):
                        target = existing[key] if existing[key].is_file() else folder / mask_filename(key, stem)
                        output = produced[key]
                        if target.name.endswith('.gz') != output.name.endswith('.gz'):
                            output = Path(temporary) / ('converted_' + target.name)
                            sitk.WriteImage(read_binary(produced[key]), str(output), target.name.endswith('.gz'))
                        os.replace(output, target)
            note(task, 'generated', task + ' segmentation completed; existing valid parts retained in Skip mode.')
            return {key: mask_path(folder, key, stem, prepared=False) for key in keys}
        try:
            check_cancel()
            raw_valid = valid_binary(raw_mask, image, nonempty=True)
            base_valid = (not overwrite and (raw_valid or not raw_mask.exists())
                          and prepared_valid(paths, raw_mask if raw_valid else None, image))
            if base_valid:
                note('trunk_cavities', 'reused', 'Prepared CT and pericardium are complete; no base segmentation needed.')
                record = dict(scan=stem, ct_source=str(source), mask_source=str(raw_mask) if raw_valid else str(paths[2]),
                    hu_output=str(paths[0]), normalized_output=str(paths[1]), mask_output=str(paths[2]),
                    status='skipped', note='Existing prepared CT and pericardium validated.')
                manifest['prepared_files'] = dict.fromkeys(('hu_output','normalized_output','mask_output'),'reused')
                manifest['raw_mask'] = str(raw_mask) if raw_valid else None
                note('preparation', 'reused', '208³ CT, normalized CT and pericardium mask already prepared.')
            else:
                if not overwrite and raw_valid:
                    note('trunk_cavities', 'reused', 'Original pericardium mask already exists.')
                else:
                    folder = run_dir / 'segmentation'
                    # Accept legacy combined trunk_cavities output without rerunning the model.
                    if not overwrite and not valid_binary(mask_path(folder, 'pericardium', stem, prepared=False), image, nonempty=True):
                        if mask_path(folder, 'trunk_cavities', stem, prepared=False).is_file():
                            with tempfile.TemporaryDirectory(prefix='.extract-', dir=run_dir) as temp:
                                candidate = Path(temp) / 'pericardium.nii.gz'
                                try:
                                    extract_pericardium(folder, candidate, stem)
                                    if valid_binary(candidate, image, nonempty=True):
                                        os.replace(candidate, folder / mask_filename('pericardium', stem))
                                except Exception: pass
                    native_masks = segment('trunk_cavities', folder, ['pericardium'], 'segmentation.log', 'command', True)
                    write_if_needed(read_binary(native_masks['pericardium']), raw_mask, overwrite)
                check_cancel(); stage('Preparing missing or outdated CT outputs…')
                with tempfile.TemporaryDirectory(prefix='.prepare-run-', dir=run_dir) as temporary:
                    record = prep.prepare_pair(stem, source, raw_mask, Path(temporary))
                    actions = {}
                    for key, path in zip(('hu_output','normalized_output','mask_output'), paths):
                        actions[key] = write_if_needed(sitk.ReadImage(record[key]), path, overwrite)
                        record[key] = str(path)
                    manifest['prepared_files'] = actions
                note('preparation', 'generated', 'Prepared CT files checked; only missing/outdated files written in Skip mode.')
            manifest['outputs'] = record; save_manifest()
            reference = sitk.ReadImage(record['normalized_output'])
            def aligned_record(key, native_path, target):
                check_cancel()
                native = read_binary(native_path)
                aligned = sitk.Resample(native, reference, sitk.Transform(3,sitk.sitkIdentity),
                                        sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
                action = write_if_needed(aligned, target, overwrite)
                raw_count = int(np.count_nonzero(sitk.GetArrayViewFromImage(native)))
                count = int(np.count_nonzero(sitk.GetArrayViewFromImage(aligned)))
                note('align_' + key, action, key + ': ' + ('prepared mask reused.' if action == 'reused' else 'prepared mask saved.'))
                return dict(raw_output=str(native_path), prepared_output=str(target), raw_voxels=raw_count,
                            prepared_voxels=count, raw_volume_ml=raw_count*float(np.prod(native.GetSpacing()))/1000,
                            prepared_volume_ml=count*float(np.prod(reference.GetSpacing()))/1000,
                            interpolation='nearest neighbor', dilation_voxels=0)
            effusion = None
            if extract_pericardial_effusion:
                native_path = effusion_native
                if not overwrite and valid_binary(native_path, image):
                    note('pleural_pericard_effusion', 'reused', 'Original effusion mask already exists.')
                else:
                    folder = run_dir / 'effusion_segmentation'
                    native_masks = segment('pleural_pericard_effusion', folder, ['pericardial_effusion'],
                            'effusion_segmentation.log', 'effusion_command')
                    write_if_needed(read_binary(native_masks['pericardial_effusion']), native_path, overwrite)
                stage('Checking prepared effusion mask…')
                effusion = aligned_record('pericardial_effusion', native_path,
                    effusion_prepared)
                manifest['pericardial_effusion'] = effusion; save_manifest()
                if not effusion['raw_voxels']: report('No effusion voxels predicted; empty masks saved/reused.')
            heart_parts = None
            if extract_heartchambers:
                folder = run_dir / 'heartchambers_segmentation'
                native_masks = segment('heartchambers_highres', folder, list(HEART_PARTS),
                        'heartchambers_segmentation.log', 'heartchambers_command', True)
                stage('Checking prepared heart-part masks…')
                heart_parts = {key: aligned_record(key, native_masks[key],
                    heart_prepared_targets[key]) for key in HEART_PARTS}
                manifest['heartchambers_highres'] = heart_parts; save_manifest()
            check_cancel()
            manifest.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat())
            save_manifest()
            report('Preparation complete. Results: ' + str(run_dir))
            return dict(record, run_dir=str(run_dir), raw_mask=str(raw_mask) if raw_mask.is_file() else None,
                        pericardial_effusion=effusion, heartchambers_highres=heart_parts,
                        steps=dict(manifest['steps']))
        except Exception as exc:
            manifest.update(status='cancelled' if isinstance(exc, Cancelled) else 'failed', error=str(exc),
                            finished_utc=datetime.now(timezone.utc).isoformat())
            save_manifest()
            error_type = Cancelled if isinstance(exc, Cancelled) else RuntimeError
            raise error_type(str(exc) + '\nRun folder: ' + str(run_dir)) from exc
