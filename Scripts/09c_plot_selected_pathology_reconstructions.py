#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 20_plot_selected_pathology_reconstructions.py
"""Create one original/reconstruction comparison figure per pathological case.

Uses saved script-18 volumes only. No model loading, training or inference.
Default native, zero-based Z indices match the contact-sheet labels:
  IRM_14-1215: 127, IRM_17-0555: 122, IRM_17-0601: 103.
Uses every timestep in the saved protocol, including t900 after its extension.

Run from the project root in the existing training .venv:
  python -u Scripts/09c_plot_selected_pathology_reconstructions.py

Default: saved mean reconstruction across the three diffusion seeds.
Optional: --seed 42 for an individual saved diffusion reconstruction.
The AE reference is always its single reconstruction without added noise.

The full local cases folder from script 18 is required. The smaller results ZIP
uploaded for review contains figures but does not contain those source volumes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import SimpleITK as sitk

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
SLICES_Z = {'IRM_14-1215': 127, 'IRM_17-0555': 122, 'IRM_17-0601': 103}
METHODS = ('autoencoder', 'baseline', 'heart_v1', 'heart')
TITLES = ('Original CT', 'Autoencoder', 'Baseline LDM', 'Heart masks v1', 'Heart masks v2')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify_file(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f'Missing saved volume: {path}. Keep the full local cases folder from script 18.')
    if not expected or sha(path) != expected:
        raise ValueError(f'Saved file differs from its completion record: {path}')


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir', type=Path,
                   default=PROJECT / 'data/pathology_visual_evaluation/three_cases_four_methods_v1')
    p.add_argument('--output-dir', type=Path, help='Default: INPUT/selected_reconstruction_figures.')
    p.add_argument('--timesteps', type=int, nargs='+', help='Optional subset. Default: all timesteps in protocol.json.')
    p.add_argument('--slice-z', action='append', default=[], metavar='PATIENT:INDEX',
                   help='Override a selected native Z index, for example IRM_14-1215:127.')
    p.add_argument('--seed', type=int, choices=(42,123,456),
                   help='Show this individual saved diffusion seed instead of the saved mean.')
    p.add_argument('--intensity-min', type=float, default=0., help='Shared grayscale display minimum.')
    p.add_argument('--intensity-max', type=float, default=1., help='Shared grayscale display maximum.')
    p.add_argument('--dpi', type=int, default=300)
    a = p.parse_args(argv)
    a.input_dir = a.input_dir.expanduser().resolve()
    a.output_dir = (a.output_dir or a.input_dir / 'selected_reconstruction_figures').expanduser().resolve()
    if a.output_dir == a.input_dir or a.output_dir == a.input_dir / 'cases' or a.input_dir / 'cases' in a.output_dir.parents:
        p.error('Choose a separate figure folder outside the cases folder.')
    if (not math.isfinite(a.intensity_min) or not math.isfinite(a.intensity_max)
            or a.intensity_min >= a.intensity_max or not 100 <= a.dpi <= 600):
        p.error('Require finite intensity-min < intensity-max and dpi from 100 to 600.')
    if a.timesteps is not None and (len(set(a.timesteps)) != len(a.timesteps) or any(not 1 <= t <= 999 for t in a.timesteps)):
        p.error('Timesteps must be unique integers from 1 to 999.')
    a.slices_z = dict(SLICES_Z)
    for value in a.slice_z:
        try:
            patient, index = value.split(':')
            index = int(index)
            if patient not in SLICES_Z or not 0 <= index < 208:
                raise ValueError()
            a.slices_z[patient] = index
        except ValueError:
            p.error('--slice-z must look like IRM_14-1215:127, with a native index from 0 to 207.')
    return a


def same_grid(first, second):
    return first.GetDimension() == second.GetDimension() == 3 and all(
        np.allclose(getattr(first, key)(), getattr(second, key)(), atol=1e-5, rtol=0)
        for key in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'))


def prepare_case(a, protocol, patient, z):
    case = a.input_dir / 'cases' / patient
    copies = read_json(case / 'input_copy_sha256.json')
    for name in ('original_normalized.nii.gz', 'pericardium.nii.gz'):
        verify_file(case / name, copies.get(name))
    reference = sitk.ReadImage(str(case / 'original_normalized.nii.gz'))
    mask_image = sitk.ReadImage(str(case / 'pericardium.nii.gz'))
    if reference.GetSize() != (208, 208, 208) or not np.allclose(reference.GetSpacing(), (1, 1, 1), atol=1e-5, rtol=0):
        raise ValueError(f'{patient}: expected the prepared 208-cubed, 1-mm grid.')
    if reference.GetNumberOfComponentsPerPixel() != 1 or mask_image.GetNumberOfComponentsPerPixel() != 1 or not same_grid(reference, mask_image):
        raise ValueError(f'{patient}: original CT and pericardium grids differ.')
    x = sitk.GetArrayFromImage(reference)
    labels = sitk.GetArrayFromImage(mask_image)
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError(f'{patient}: expected finite normalized CT values in [0,1].')
    if not np.isin(labels, (0, 1)).all() or not labels.any():
        raise ValueError(f'{patient}: expected a nonempty binary pericardium.')
    mask = labels > 0
    if not mask[z].any():
        raise ValueError(f'{patient}: selected native Z slice {z} does not intersect the pericardium.')
    # Same whole-pericardium XY bounds plus five pixels as script 18.
    positions = np.argwhere(mask)
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    y0, y1 = max(0, int(lower[1]) - 5), min(208, int(upper[1]) + 6)
    x0, x1 = max(0, int(lower[2]) - 5), min(208, int(upper[2]) + 6)
    original = x[z, y0:y1, x0:x1].astype(np.float32, copy=True)
    selected_mask = mask[z, y0:y1, x0:x1].copy()
    reconstructions = np.empty((len(a.timesteps), len(METHODS), *original.shape), dtype=np.float32)
    sources = {}
    cached_ae = None
    for i, t in enumerate(a.timesteps):
        for j, method in enumerate(METHODS):
            if method == 'autoencoder' and cached_ae is not None:
                reconstructions[i, j] = cached_ae
                continue
            folder = case / method
            if method != 'autoencoder':
                folder /= f't{t:04d}'
            result_path = folder / 'result.json'
            if not result_path.is_file():
                raise FileNotFoundError(f'Missing {patient}, {method}, t{t}. Complete or resume script 18 first.')
            r = read_json(result_path)
            if (r.get('status') != 'complete' or r.get('patient') != patient or r.get('method') != method
                    or r.get('timestep') != (0 if method == 'autoencoder' else t)):
                raise ValueError(f'Incomplete or mismatched result record: {result_path}')
            if method != 'autoencoder' and r.get('seeds') != protocol['seeds']:
                raise ValueError(f'Mismatched seeds: {result_path}')
            filename = 'mean_reconstruction.nii.gz' if method == 'autoencoder' or a.seed is None else f'seed_{a.seed}_reconstruction.nii.gz'
            path = folder / filename
            expected = r['saved_file_sha256'].get(filename)
            if not path.is_file() and a.seed is not None and method != 'autoencoder':
                raise FileNotFoundError(f'{path}: this seed was not saved. Run without --seed to use the mean.')
            verify_file(path, expected)
            image = sitk.ReadImage(str(path))
            if image.GetNumberOfComponentsPerPixel() != 1 or not same_grid(reference, image):
                raise ValueError(f'Reconstruction grid differs from the original CT: {path}')
            values = sitk.GetArrayFromImage(image)
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite saved reconstruction: {path}')
            selected = values[z, y0:y1, x0:x1].astype(np.float32, copy=True)
            reconstructions[i, j] = selected
            if method == 'autoencoder':
                cached_ae = selected
            sources[str(path)] = expected
    sources.update({str(case / name): copies[name] for name in ('original_normalized.nii.gz', 'pericardium.nii.gz')})
    return dict(patient=patient, z=z, original=original, mask=selected_mask, reconstructions=reconstructions,
                crop_yx=[[y0, y1], [x0, x1]], source_sha256=sources)


def render_case(a, protocol, item):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = len(a.timesteps)
    fig, axes = plt.subplots(rows, 5, figsize=(12.6, 2.12 * rows + .9), squeeze=False)
    fig.subplots_adjust(left=.065, right=.99, bottom=.065, top=.91, hspace=.045, wspace=.035)
    for i, t in enumerate(a.timesteps):
        for j in range(5):
            ax = axes[i, j]
            ax.set_facecolor('black')
            displayed = item['original'] if j == 0 else item['reconstructions'][i, j-1]
            ax.imshow(displayed, cmap='gray', vmin=a.intensity_min, vmax=a.intensity_max,
                      origin='lower', interpolation='nearest')
            if i == 0:
                ax.set_title(TITLES[j], fontsize=10.5, pad=10)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.text(-.07, .5, f't = {t}', transform=ax.transAxes,
                        ha='right', va='center', fontsize=11)
    mode = f'seed {a.seed}' if a.seed is not None else f'mean of {len(protocol["seeds"])} seeds'
    fig.suptitle(f"{item['patient']} | Native Z slice {item['z']} | {mode}", fontsize=15, y=.974)
    fig.text(.065, .016,
             f"Shared grayscale display: [{a.intensity_min:g}, {a.intensity_max:g}]. Diffusion: {mode}. No error overlay or threshold.\n"
             'The original CT and AE reference are repeated for comparison. The AE reference has no added diffusion noise.',
             ha='left', va='bottom', fontsize=8)
    tag = f'seed{a.seed}' if a.seed is not None else 'mean'
    stem = a.output_dir / f"{item['patient']}_Z{item['z']:03d}_{tag}_reconstruction_comparison"
    for ext in ('png', 'pdf'):
        fig.savefig(stem.with_suffix('.' + ext), dpi=a.dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    # Compact selected-slice data can be shared without uploading the full 3D cases.
    np.savez_compressed(stem.with_suffix('.npz'), original=item['original'], pericardium=item['mask'],
                        reconstructions=item['reconstructions'], methods=np.array(METHODS),
                        timesteps=np.array(a.timesteps), native_z_index=np.array(item['z']),
                        crop_yx=np.array(item['crop_yx']), reconstruction_view=np.array(tag),
                        display_window=np.array([a.intensity_min,a.intensity_max]))
    print(f"SAVED {item['patient']}, native Z {item['z']}: PNG, PDF and compact slice data", flush=True)


def main(argv=None):
    a = arguments(argv)
    if not (a.input_dir / 'cases').is_dir():
        raise FileNotFoundError('Use the original local script-18 output with its full cases folder. The figures-only upload is insufficient.')
    import fcntl
    with (a.input_dir / '.pathology.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Script 18 is using this result folder. Wait until it stops before plotting.')
        protocol = read_json(a.input_dir / 'protocol.json')
        signed = {k: v for k, v in protocol.items() if k != 'signature'}
        if hashlib.sha256(json.dumps(signed, sort_keys=True, allow_nan=False).encode()).hexdigest() != protocol.get('signature'):
            raise ValueError('Invalid saved protocol signature.')
        if not set(METHODS[1:]).issubset(protocol['models']) or not set(SLICES_Z).issubset(protocol['patients']):
            raise ValueError('Expected all three cases and all three diffusion models from script 18.')
        a.timesteps = sorted(a.timesteps if a.timesteps is not None else protocol['timesteps'])
        if not a.timesteps or not set(a.timesteps).issubset(protocol['timesteps']):
            raise ValueError('Requested timesteps are absent from this run. Finish the script-18 extension first.')
        if a.seed is not None and a.seed not in protocol['seeds']:
            raise ValueError('Requested seed was not part of the saved run.')
        print('Plotting saved results only. Timesteps:', a.timesteps, flush=True)
        if 900 not in a.timesteps:
            print('t900 is not included in this selection. Rerun after its extension to include it.', flush=True)
        # Validate all cases before writing any figure.
        items = [prepare_case(a, protocol, patient, z) for patient, z in a.slices_z.items()]
        a.output_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            render_case(a, protocol, item)
        settings = dict(source_directory=str(a.input_dir), source_protocol_signature=protocol['signature'],
                        selected_native_z_indices=a.slices_z, timesteps=a.timesteps,
                        columns=list(TITLES), threshold_applied=False,
                        reconstruction_view='mean' if a.seed is None else f'seed{a.seed}',
                        ct_display=[a.intensity_min,a.intensity_max], colormap='gray',
                        saved_intensities_clipped=False, pericardium_applied_to_reconstructions=False,
                        display_orientation='Native Z plane with origin lower, matching script-18 contacts',
                        new_inference=False,
                        sources={item['patient']: item['source_sha256'] for item in items})
        tag = 'mean' if a.seed is None else f'seed{a.seed}'
        (a.output_dir / f'figure_settings_{tag}.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print('Finished. Three figures are in:', a.output_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
