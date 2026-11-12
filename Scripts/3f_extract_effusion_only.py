#!/usr/bin/env python3
"""Extract pericardial-fluid CT intensities for manual alignment in 3D Slicer.

Use the ORIGINAL NIfTI CT in HU, not the normalized [0,1] diffusion input.
Either supply a matching binary effusion mask, or let this script call the
existing TotalSegmentator executable using task pleural_pericard_effusion.
Only pericardial_effusion is retained; pleural effusion is not included.

Examples (run from the project directory in the normal .venv):
  python -u Scripts/3f_extract_effusion_only.py \
      --ct Pathological_Images/IRM_17-0601_OVERVIEW_1_5_B31S.nii.gz
  python -u Scripts/3f_extract_effusion_only.py --ct /path/to/original_CT.nii.gz \
      --mask /path/to/pericardial_effusion.nii.gz

Outputs by default: PROJECT/data/effusion_donors/<CT stem>/
  <CT stem>_effusion_only_HU.nii.gz
  <CT stem>_effusion_mask.nii.gz
  extraction_report.json
  segmentation.log (if segmentation was run)

By default both outputs are cropped around the fluid with a 10-mm margin,
keeping original spacing/direction and the CORRECT physical origin. The same
crop is applied to CT and binary mask. Use --full-volume to keep the native
whole-body grid. No 208^3/1-mm preparation, normalization, dilation or smoothing
is performed. CT intensities inside the mask are preserved in float32; outside
is -1000 HU (air/black at usual soft-tissue windows). The background may be
changed with --background-hu; use the BINARY MASK for pasting, not a threshold
on the extracted CT, because actual fluid voxels can be 0 HU.

A supplied mask must normally be on the original CT grid. To reuse a prepared
mask from the SAME CT and physical coordinate system, add --resample-mask;
nearest-neighbour resampling changes its grid, not its anatomical alignment.
A prepared/cropped mask cannot recover fluid outside its original coverage.

No fluid predicted: valid empty outputs/report, full grid retained because no
fluid bounding box exists. This is not proof of absence of effusion. Inspect
all automated predictions before using them as synthetic-training donors.
Unexpected sform scale warnings are rejected, never repaired. Original CTs,
supplied masks and existing preparation/training outputs are not modified.
Existing extraction outputs require --overwrite.

Requirements here: numpy, SimpleITK. TotalSegmentator can run in the separate
PROJECT/.venv-totalseg environment (auto-discovered), or --totalsegmentator.
References: https://github.com/wasserth/TotalSegmentator
https://doi.org/10.1148/ryai.230024
https://doi.org/10.3390/diagnostics12051045
"""
import argparse
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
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

import numpy as np

PROJECT = (Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == 'Scripts'
           else Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling'))
TASK = 'pleural_pericard_effusion'


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ct', type=Path, required=True, help='Original scalar CT NIfTI in HU.')
    p.add_argument('--mask', type=Path, help='Optional binary pericardial-effusion mask from this same CT.')
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--output-dir', type=Path, help='Default: PROJECT/data/effusion_donors/<CT stem>.')
    p.add_argument('--full-volume', action='store_true', help='Keep whole native CT grid instead of cropping around fluid.')
    p.add_argument('--margin-mm', type=float, default=10., help='Padding around fluid when cropping (default: 10 mm).')
    p.add_argument('--background-hu', type=float, default=-1000., help='Outside-mask intensity (default: -1000 HU).')
    p.add_argument('--resample-mask', action='store_true', help='Explicitly permit identity physical resampling of a supplied mask from the SAME scan.')
    p.add_argument('--totalsegmentator', help='Existing TotalSegmentator executable; otherwise auto-discovered.')
    p.add_argument('--device', default='gpu', help='gpu, gpu:0, cpu, or mps (default: gpu).')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args(argv)
    if a.threads < 1 or not math.isfinite(a.margin_mm) or a.margin_mm < 0 or not math.isfinite(a.background_hu):
        p.error('Threads must be positive; margin >=0 and background must be finite.')
    if not re.fullmatch(r'(gpu(?::\d+)?|cpu|mps)', a.device):
        p.error('Use --device gpu, gpu:N, cpu, or mps.')
    if not np.isfinite(np.float32(a.background_hu)):
        p.error('--background-hu must fit in float32.')
    a.project_dir = a.project_dir.expanduser().resolve()
    def absolute(path):
        path = path.expanduser()
        return (path if path.is_absolute() else a.project_dir / path).resolve()
    a.ct = absolute(a.ct)
    if not a.ct.is_file() or not a.ct.name.lower().endswith(('.nii', '.nii.gz')):
        p.error('--ct must be an existing .nii or .nii.gz file.')
    a.stem = a.ct.name[:-7] if a.ct.name.lower().endswith('.nii.gz') else a.ct.stem
    a.output_dir = absolute(a.output_dir or Path('data/effusion_donors') / a.stem)
    if a.mask:
        a.mask = absolute(a.mask)
        if not a.mask.is_file():
            p.error('Supplied mask does not exist.')
        ids = [re.search(r'IRM[_-](\d{2}-\d{4})(?!\d)', path.name, re.I) for path in (a.ct, a.mask)]
        if all(ids) and ids[0][1] != ids[1][1]:
            p.error('Patient IDs in CT and supplied mask differ.')
        if 'pericardium' in a.mask.name.lower() and 'effusion' not in a.mask.name.lower():
            p.error('Supply the EFFUSION mask, not the whole pericardium mask.')
    return a


def find_executable(a):
    if a.totalsegmentator:
        path = Path(a.totalsegmentator).expanduser()
        found = str(path.absolute()) if path.is_file() else shutil.which(a.totalsegmentator)
        if not found or not os.access(found, os.X_OK):
            raise FileNotFoundError('The supplied TotalSegmentator executable is not runnable.')
        return found
    candidates = [a.project_dir / '.venv-totalseg/bin/TotalSegmentator',
                  Path(sys.executable).parent / 'TotalSegmentator']
    found = shutil.which('TotalSegmentator')
    if found:
        candidates.append(Path(found))
    candidates += [a.project_dir / '.venv-interface/bin/TotalSegmentator', Path.home() / '.venv/bin/TotalSegmentator']
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.absolute())
    raise FileNotFoundError('TotalSegmentator not found. Supply --totalsegmentator /path/to/TotalSegmentator or --mask EXISTING_MASK.')


@contextmanager
def strict_header(path):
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
    display = sitk.ProcessObject.GetGlobalWarningDisplay()
    previous = detector.SetAsGlobalITKLogger()
    sitk.ProcessObject.SetGlobalWarningDisplay(True)
    try:
        yield
    finally:
        previous.SetAsGlobalITKLogger()
        sitk.ProcessObject.SetGlobalWarningDisplay(display)
    if detector.found:
        raise ValueError(f'Unexpected scales in sform: {path}. No header repair attempted.')


def same_grid(a, b):
    return a.GetSize() == b.GetSize() and all(
        np.allclose(getattr(a, k)(), getattr(b, k)(), rtol=0, atol=1e-4)
        for k in ('GetSpacing', 'GetOrigin', 'GetDirection'))


def scalar_3d(image):
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Expected a scalar 3D image.')
    if not np.isfinite([*image.GetSpacing(), *image.GetOrigin(), *image.GetDirection()]).all() or min(image.GetSpacing()) <= 0:
        raise ValueError('Invalid image geometry.')


def run_segmentation(command, log_path):
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    tail = deque(maxlen=15)
    with log_path.open('w', encoding='utf-8') as log:
        log.write(shlex.join(command) + '\n')
        log.flush()
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 errors='replace', bufsize=1, env=env, start_new_session=(os.name == 'posix'))
        try:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
                tail.append(line)
                if 'unexpected scales in sform' in line.lower():
                    raise ValueError('TotalSegmentator reported an sform scale problem; no extracted volumes saved.')
            code = child.wait()
            if code:
                raise RuntimeError(f'TotalSegmentator failed ({code}).\n' + ''.join(tail))
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM) if os.name == 'posix' else child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL) if os.name == 'posix' else child.kill()
                    child.wait()
            raise
        finally:
            child.stdout.close()


def prepare_mask(mask, ct, allow_resampling):
    import SimpleITK as sitk
    scalar_3d(mask)
    values = sitk.GetArrayViewFromImage(mask)
    if not np.isin(values, (0, 1)).all():
        raise ValueError('Effusion mask must contain ONLY binary labels 0 and 1.')
    native_count = int(np.count_nonzero(values))
    native_volume = float(native_count * np.prod(mask.GetSpacing()) / 1000)
    resampled = not same_grid(mask, ct)
    if resampled:
        if not allow_resampling:
            raise ValueError('Mask is not on the CT grid. For a mask from this SAME scan, use --resample-mask; otherwise correct its registration first.')
        mask = sitk.Resample(sitk.Cast(mask, sitk.sitkUInt8), ct, sitk.Transform(3, sitk.sitkIdentity),
                             sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        if native_count and not sitk.GetArrayViewFromImage(mask).any():
            raise ValueError('Nonempty mask became empty on the CT grid. Check patient, orientation and physical alignment.')
    else:
        mask = sitk.Cast(mask, sitk.sitkUInt8)
    return mask, resampled, native_volume


def extract(ct, mask, background_hu=-1000., full_volume=False, margin_mm=10.):
    """Preserve HU, geometry and a shared crop; also usable with tiny test images."""
    import SimpleITK as sitk
    if not same_grid(ct, mask):
        raise ValueError('Extraction requires matching CT/mask geometry.')
    count = int(np.count_nonzero(sitk.GetArrayViewFromImage(mask)))
    index = [0, 0, 0]
    size = list(ct.GetSize())
    if count and not full_volume:
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(mask)
        box = stats.GetBoundingBox(1)
        pad = np.ceil(margin_mm / np.asarray(ct.GetSpacing())).astype(int)
        low = np.maximum(np.asarray(box[:3]) - pad, 0)
        high = np.minimum(np.asarray(box[:3]) + np.asarray(box[3:]) + pad, np.asarray(ct.GetSize()))
        index, size = low.tolist(), (high - low).tolist()
        ct = sitk.RegionOfInterest(ct, size=size, index=index)
        mask = sitk.RegionOfInterest(mask, size=size, index=index)
    values = sitk.GetArrayFromImage(ct).astype(np.float32, copy=False)
    inside = sitk.GetArrayViewFromImage(mask) > 0
    selected_values = values[inside]
    stats_hu = dict(min=float(selected_values.min()), max=float(selected_values.max()),
                    mean=float(selected_values.mean()), median=float(np.median(selected_values))) if count else None
    values[~inside] = np.float32(background_hu)
    output = sitk.GetImageFromArray(values)
    output.CopyInformation(ct)
    # A useful soft-tissue display preset; stored HU are not windowed/clipped.
    output.SetMetaData('ITK_FileNotes', 'Effusion donor: use accompanying binary mask for compositing.')
    return output, mask, dict(voxel_count=count, volume_ml=float(count * np.prod(mask.GetSpacing()) / 1000),
                             crop_index_xyz=index, output_size_xyz=size, hu_inside_mask=stats_hu)


def main(argv=None):
    a = arguments(argv)
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(a.threads)
    output_names = [a.stem + '_effusion_only_HU.nii.gz', a.stem + '_effusion_mask.nii.gz', 'extraction_report.json']
    for name in output_names:
        path = a.output_dir / name
        if path.resolve() in {a.ct, a.mask}:
            raise ValueError('An output would overwrite an input. Choose another --output-dir.')
        if path.exists() and not a.overwrite:
            raise FileExistsError(f'Output exists: {path}. Use --overwrite to replace extraction outputs.')
    started = time.monotonic()
    print(f'CT: {a.ct}\nOutput: {a.output_dir}', flush=True)
    with strict_header(a.ct):
        ct = sitk.ReadImage(str(a.ct), sitk.sitkFloat32)
    scalar_3d(ct)
    values = sitk.GetArrayViewFromImage(ct)
    if not np.isfinite(values).all() or (values.min() >= 0 and values.max() <= 1):
        raise ValueError('Use the original HU CT, not a normalized/binary image.')
    original_grid = dict(size_xyz=list(ct.GetSize()), spacing_xyz=list(ct.GetSpacing()),
                         origin_xyz=list(ct.GetOrigin()), direction=list(ct.GetDirection()))
    del values
    a.output_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (a.output_dir / '.extract.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another extraction is already using this output directory.')
        # Recheck after locking so simultaneous launches cannot overwrite each other.
        if not a.overwrite and any((a.output_dir / n).exists() for n in output_names):
            raise FileExistsError('Extraction outputs already exist; use --overwrite.')
        def stop(signum, frame):
            raise KeyboardInterrupt
        previous = signal.signal(signal.SIGTERM, stop)
        try:
            with tempfile.TemporaryDirectory(prefix='.effusion_extract_', dir=a.output_dir) as temporary:
                stage = Path(temporary)
                command = None
                if a.mask:
                    mask_path = a.mask
                else:
                    exe = find_executable(a)
                    command = [exe, '-i', str(a.ct), '-o', str(stage / 'native'), '-ta', TASK,
                               '--device', a.device, '--nr_thr_resamp', str(a.threads), '--nr_thr_saving', '1']
                    # Keep failure logs, while temporary image files are cleaned up.
                    run_segmentation(command, a.output_dir / 'segmentation.log')
                    mask_path = stage / 'native/pericardial_effusion.nii.gz'
                    if not mask_path.is_file():
                        raise FileNotFoundError('TotalSegmentator did not produce pericardial_effusion.nii.gz.')
                with strict_header(mask_path):
                    raw_mask = sitk.ReadImage(str(mask_path))
                mask, resampled, native_volume = prepare_mask(raw_mask, ct, a.resample_mask if a.mask else False)
                output, final_mask, info = extract(ct, mask, a.background_hu, a.full_volume, a.margin_mm)
                sitk.WriteImage(output, str(stage / output_names[0]), True)
                sitk.WriteImage(final_mask, str(stage / output_names[1]), True)
                report = dict(status='complete' if info['voxel_count'] else 'empty_prediction',
                              source_ct=str(a.ct), source_mask=str(a.mask) if a.mask else 'TotalSegmentator pericardial_effusion',
                              segmentation_command=command, created_at=datetime.now(timezone.utc).isoformat(),
                              original_ct_grid=original_grid, resampled_mask=resampled,
                              supplied_or_native_mask_volume_ml=native_volume,
                              background_hu=a.background_hu, normalized=False, stored_intensities='HU float32',
                              requested_full_volume=a.full_volume, margin_mm=a.margin_mm,
                              output_origin_xyz=list(output.GetOrigin()), output_spacing_xyz=list(output.GetSpacing()),
                              output_direction=list(output.GetDirection()), outputs=output_names[:2], **info)
                warnings = []
                if a.mask and resampled:
                    warnings.append('A supplied mask was resampled by physical identity, not registered; inspect alignment and original coverage.')
                if resampled and native_volume and info['volume_ml'] < native_volume * .9:
                    warnings.append('Mask volume decreased by more than 10% when mapped to CT; inspect incomplete overlap.')
                if not info['voxel_count']:
                    warnings.append('No effusion voxels: outputs are empty and retain the full native grid. This does not establish absence of disease.')
                report['warnings'] = warnings
                report['runtime_seconds'] = time.monotonic() - started
                (stage / output_names[2]).write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
                for name in output_names:
                    os.replace(stage / name, a.output_dir / name)
        finally:
            signal.signal(signal.SIGTERM, previous)
    print(f'Finished: {info["volume_ml"]:.3f} mL; size {info["output_size_xyz"]}; spacing {output.GetSpacing()}.', flush=True)
    for warning in warnings:
        print('NOTE: ' + warning, flush=True)
    for name in output_names:
        print(a.output_dir / name, flush=True)
    print('In Slicer: load the HU volume plus the binary mask. Try window=350, level=50. Move both together.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Stopped. No original CT or supplied mask was modified.', file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(1)
