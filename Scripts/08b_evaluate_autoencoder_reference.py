#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 17_evaluate_autoencoder_reference.py
"""Evaluate the original frozen AutoencoderKL and compare it with all three LDMs.

Uses the exact shared held-out patients and CT/mask hashes from script 13.
Requires the adjacent 08a_analyze_healthy_results.py supplied in this package.
Run in the existing CUDA training venv with PyTorch, MONAI Generative Models,
SimpleITK, numpy, scipy and matplotlib. No diffusion inference or training.
Only load your own trusted checkpoint: torch.load uses weights_only=False.
"""
import argparse
import hashlib
import importlib.util
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
STOP = False


def reporter():
    path = Path(__file__).resolve().with_name('08a_analyze_healthy_results.py')
    if not path.is_file():
        raise FileNotFoundError('Keep script 16 beside script 17. Extract the complete package into the project root.')
    spec = importlib.util.spec_from_file_location('ae_final_reporter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--diffusion-results', type=Path, help='Completed script-13 output, not script-16 summary output.')
    p.add_argument('--prepared-dir', type=Path)
    p.add_argument('--autoencoder', type=Path, help='Optional relocated frozen AE. Its SHA256 must match all three models.')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--comparison-dir', type=Path)
    p.add_argument('--save-volumes', choices=('none', 'preview', 'test', 'all'), default='preview',
                   help='preview saves originals, AE reconstruction/error/mask NIfTI for the first two test IDs.')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-inputs', action='store_true', help='CPU checkpoint, split, source hash and grid checks only.')
    p.add_argument('--skip-comparison', action='store_true', help='Run only the AE evaluation. Default also builds the combined report.')
    a = p.parse_args(argv)
    a.project_dir = a.project_dir.expanduser().resolve()
    a.diffusion_results = (a.diffusion_results or a.project_dir / 'data/healthy_evaluation/baseline_v1_v2_noise_sweep_v1').expanduser().resolve()
    a.prepared_dir = (a.prepared_dir or a.project_dir / 'Healthy_Prepared').expanduser().resolve()
    a.output_dir = (a.output_dir or a.project_dir / 'data/healthy_evaluation/autoencoder_reference_v1').expanduser().resolve()
    a.comparison_dir = (a.comparison_dir or a.project_dir / 'data/healthy_evaluation/ae_three_model_final_results_v1').expanduser().resolve()
    if a.autoencoder:
        a.autoencoder = a.autoencoder.expanduser().resolve()
    for output in (a.output_dir, a.comparison_dir):
        for source in (a.prepared_dir, a.diffusion_results):
            if output == source or output in source.parents or source in output.parents:
                p.error('Output directories must be separate from CT and diffusion source directories.')
    if a.output_dir == a.comparison_dir or a.output_dir in a.comparison_dir.parents or a.comparison_dir in a.output_dir.parents:
        p.error('Use separate AE and comparison output folders.')
    return a


def split_sets(splits):
    result = {}
    for group in ('train', 'validation', 'test'):
        rows = splits.get(group)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'AE checkpoint lacks a nonempty {group} split.')
        ids = [r['patient'] if isinstance(r, dict) else r for r in rows]
        result[group] = set(ids)
    if any(result[a] & result[b] for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('AE checkpoint patients cross split boundaries.')
    return result


def read_inputs(ct_path, mask_path):
    import SimpleITK as sitk
    ct = sitk.ReadImage(str(ct_path))
    mask = sitk.ReadImage(str(mask_path))
    for image in (ct, mask):
        if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1 or image.GetSize() != (208, 208, 208):
            raise ValueError('Expected prepared scalar 208x208x208 CT and pericardium mask.')
        if not np.allclose(image.GetSpacing(), (1, 1, 1), rtol=0, atol=1e-5):
            raise ValueError('Expected isotropic 1-mm spacing.')
    for key in ('GetOrigin', 'GetDirection'):
        if not np.allclose(getattr(ct, key)(), getattr(mask, key)(), rtol=0, atol=1e-5):
            raise ValueError('CT and mask physical grids differ.')
    x = sitk.GetArrayFromImage(ct).astype(np.float32)
    labels = sitk.GetArrayFromImage(mask)
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 or x.min() == x.max():
        raise ValueError('CT must be nonconstant and normalized to [0,1], not the HU crop.')
    if not np.isin(labels, (0, 1)).all() or not labels.any():
        raise ValueError('Pericardium must be a nonempty binary 0/1 mask.')
    return ct, x, labels > 0


def matching_export(a, meta, model, api):
    name = meta['experiment']
    root = a.project_dir / 'data/diffusion_inputs' / name
    filename = 'latent_manifest.json' if model == 'baseline' else 'conditioned_manifest.json'
    candidates = [Path(meta['export']), root, root / 'latents']
    for directory in dict.fromkeys(candidates):
        manifest_path, scale_path = directory / filename, directory / 'latent_scaling.json'
        if not manifest_path.is_file() or not scale_path.is_file():
            continue
        signature = hashlib.sha256(manifest_path.read_bytes() + scale_path.read_bytes()).hexdigest()
        if signature == meta['export_signature']:
            return directory, api.read_json(manifest_path)
    raise ValueError(f'Cannot find the unchanged {model} export/scaling metadata. Keep the JSON files in diffusion_inputs. Training latent arrays are not needed.')


def preflight(a, api):
    # The same strict protocol checks used in the final analysis, without AE data
    # because those are what this script is about to generate.
    source = api.verify_protocol(SimpleNamespace(input_dir=a.diffusion_results,
                                ae_dir=None, timesteps=api.TIMESTEPS))
    expected = source['models']['baseline']['autoencoder_sha256']
    precision, exports, checkpoint_candidates = [], {}, []
    for model in api.MODELS:
        meta = source['models'][model]
        root, manifest = matching_export(a, meta, model, api)
        if manifest.get('checkpoint_sha256') != expected or manifest.get('encoding') != 'latent_mean':
            raise ValueError(f'{model}: AE checkpoint or latent encoding differs.')
        encode_amp = bool(manifest.get('configuration', {}).get('amp', manifest.get('amp', meta['amp'])))
        precision.append((encode_amp, bool(meta['amp'])))
        exports[model] = dict(directory=str(root), signature=meta['export_signature'],
                              encode_amp=encode_amp, decode_amp=bool(meta['amp']))
        checkpoint_candidates += [Path(meta['autoencoder']), root / 'frozen_autoencoder/best.pt',
                                  root / 'frozen_autoencoder_run/best.pt',
                                  root.parent / 'frozen_autoencoder/best.pt',
                                  root.parent / 'frozen_autoencoder_run/best.pt']
    if len(set(precision)) != 1:
        raise ValueError('The source models used different encode/decode precision. A single matched AE reference cannot be assumed.')
    if a.autoencoder:
        checkpoint_candidates = [a.autoencoder]
    ae_path = next((p.resolve() for p in dict.fromkeys(checkpoint_candidates)
                    if p.is_file() and api.sha(p) == expected), None)
    if ae_path is None:
        raise ValueError('Matching frozen AE checkpoint not found. Use --autoencoder /path/to/the/original/best.pt. Do not use an unrelated newer AE.')
    import torch
    saved = torch.load(ae_path, map_location='cpu', weights_only=False)
    memberships = split_sets(saved['splits'])
    for group in ('validation', 'test'):
        if not set(source['cohort'][group]) <= memberships[group]:
            raise ValueError(f'Source {group} patients were not held out in the frozen AE checkpoint.')
    config = saved['model_config']
    if config.get('spatial_dims') != 3 or config.get('in_channels') != 1 or config.get('out_channels') != 1 or config.get('latent_channels') != 4:
        raise ValueError('Expected the original 3D, one-input/one-output, four-latent-channel AE.')
    if 'model_state_dict' not in saved:
        raise ValueError('AE checkpoint does not contain model_state_dict.')
    if not a.prepared_dir.is_dir():
        raise FileNotFoundError(f'Prepared CT directory missing: {a.prepared_dir}')
    index = {}
    for path in a.prepared_dir.rglob('CT_*masked_normalized.nii*'):
        if path.is_file() and path.name.endswith(('.nii', '.nii.gz')):
            index.setdefault(path.name, []).append(path.resolve())
    records, inputs = {}, {}
    for group in ('validation', 'test'):
        records[group] = {}
        for patient in source['cohort'][group]:
            hashes = source['input_sha256'][patient]
            ct_names = [Path(n).name for n in hashes if Path(n).name.startswith('CT_')]
            mask_names = [Path(n).name for n in hashes if Path(n).name.startswith('pericardium_')]
            if len(ct_names) != 1 or len(mask_names) != 1:
                raise ValueError(f'{patient}: original CT/pericardium identity is ambiguous.')
            found = index.get(ct_names[0], [])
            if len(found) != 1:
                raise ValueError(f'{patient}: expected ONE normalized CT named {ct_names[0]}, found {found}.')
            ct_path, mask_path = found[0], found[0].parent / mask_names[0]
            actual = {}
            for path in (ct_path, mask_path):
                previous = {v for k, v in hashes.items() if Path(k).name == path.name}
                if not path.is_file() or len(previous) != 1:
                    raise ValueError(f'{patient}: missing or ambiguous input {path}')
                actual[str(path)] = api.sha(path)
                if actual[str(path)] not in previous:
                    raise ValueError(f'{patient}: prepared CT or mask changed since diffusion evaluation: {path}')
            ct, x, mask = read_inputs(ct_path, mask_path)
            records[group][patient] = dict(ct=ct_path, mask=mask_path)
            inputs[patient] = actual
            del ct, x, mask
            print(f'Checked {group}: {patient}', flush=True)
    if not a.skip_comparison:
        missing = []
        for group in ('validation', 'test'):
            for model in api.MODELS:
                for patient in source['cohort'][group]:
                    for t in api.TIMESTEPS:
                        loc = a.diffusion_results / 'cases' / group / model / patient / f't{t:04d}'
                        if not (loc / 'result.json').is_file() or not (loc / 'residuals.npz').is_file():
                            missing.append(str(loc))
        if missing:
            raise ValueError(f'{len(missing)} diffusion caches are missing. Complete/resume script 13 first. First missing: {missing[0]}')
    protocol = dict(version=1, purpose='deterministic frozen autoencoder reference',
                    models={'autoencoder_reference': dict(autoencoder=str(ae_path), autoencoder_sha256=expected,
                              model_config=config, encode_amp=precision[0][0], decode_amp=precision[0][1])},
                    cohort=source['cohort'], inputs=inputs,
                    threshold_region='full pericardium including boundary',
                    encoding='latent_mean', latent_noise_added=False, reconstruction_clipped=False,
                    matched_diffusion_protocol_signature=source['signature'], matched_exports=exports,
                    save_volumes=a.save_volumes, preview_ids=sorted(source['cohort']['test'])[:2],
                    script_sha256=api.sha(__file__))
    return source, records, saved, protocol, ae_path, precision[0]


def paths(a, group, patient):
    root = a.output_dir / 'cases' / group / 'autoencoder' / patient
    return root, root / 'result.json', root / 'cardiac_residuals.npz'


def completed(a, group, patient, api):
    folder, meta, cache = paths(a, group, patient)
    if not meta.is_file():
        return None
    r = api.read_json(meta)
    if r.get('status') != 'complete' or not cache.is_file() or api.sha(cache) != r.get('residual_cache_sha256'):
        raise ValueError(f'Damaged AE result: {folder}')
    if any(r.get(k) != v for k, v in dict(split=group, method='autoencoder', patient=patient).items()):
        raise ValueError(f'AE cache labels differ: {meta}')
    return r


def statistics(x, reconstruction, mask):
    if reconstruction.shape != x.shape or not np.isfinite(reconstruction).all():
        raise ValueError('Unexpected or non-finite AE reconstruction.')
    error = np.abs(reconstruction - x).astype(np.float32)
    roi = error[mask]
    return error, dict(cardiac_mae=float(roi.mean(dtype=np.float64)),
                       cardiac_rmse=float(np.sqrt(np.mean(roi.astype(np.float64)**2))),
                       mae_of_mean_reconstruction=float(roi.mean(dtype=np.float64)),
                       error_p99=float(np.percentile(roi, 99)), mean_seed_std=0., cardiac_voxels=int(mask.sum()))


def write_volume(sitk, array, reference, path):
    image = sitk.GetImageFromArray(array.astype(np.float32))
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path), True)


def preview(a, group, patient, ct, x, reconstruction, mask, error, folder, protocol):
    import SimpleITK as sitk
    centroid = np.rint(np.argwhere(mask).mean(axis=0)).astype(int)
    def slices(v):
        return np.stack([v[centroid[0]], v[:, centroid[1]], v[:, :, centroid[2]]])
    if group == 'test' and patient in protocol['preview_ids']:
        with (folder / 'ae_slices.npz').open('wb') as f:
            np.savez_compressed(f, original=slices(x), reconstruction=slices(reconstruction),
                                mask=slices(mask), error=slices(error), centroid_zyx=centroid)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 3, figsize=(8, 8), constrained_layout=True)
        for i, plane in enumerate(('native Z', 'native Y', 'native X')):
            axes[i, 0].imshow(slices(x)[i], cmap='gray', vmin=0, vmax=1, origin='lower')
            axes[i, 1].imshow(slices(reconstruction)[i], cmap='gray', vmin=0, vmax=1, origin='lower')
            roi_error = np.ma.masked_where(slices(mask)[i] == 0, slices(error)[i])
            im = axes[i, 2].imshow(roi_error, cmap='magma', vmin=0, vmax=.15, origin='lower')
            for j, label in enumerate(('Original', 'AE reconstruction', 'Absolute error in ROI')):
                axes[i, j].set_title(f'{label}\n{plane}', fontsize=8)
                axes[i, j].axis('off')
        fig.colorbar(im, ax=axes[:, 2], shrink=.65, label='Absolute normalized-intensity error')
        fig.suptitle(f'{patient} | deterministic autoencoder reference | no added noise')
        figures = a.output_dir / 'figures'
        figures.mkdir(exist_ok=True)
        for extension in ('png', 'pdf'):
            fig.savefig(figures / f'{patient}_autoencoder_reconstruction.{extension}', dpi=200, bbox_inches='tight')
        plt.close(fig)
    save = (a.save_volumes == 'all' or (a.save_volumes == 'test' and group == 'test')
            or (a.save_volumes == 'preview' and group == 'test' and patient in protocol['preview_ids']))
    if save:
        for name, array in [('original_normalized.nii.gz', x), ('mean_reconstruction.nii.gz', reconstruction),
                            ('mean_absolute_error_pericardium.nii.gz', error * mask), ('pericardium.nii.gz', mask)]:
            write_volume(sitk, array, ct, folder / name)


def summarize(a, source, api):
    rows = []
    for group in ('validation', 'test'):
        for patient in source['cohort'][group]:
            r = completed(a, group, patient, api)
            if r is None:
                raise ValueError('AE cohort incomplete.')
            rows.append({k: v for k, v in r.items() if k not in ('status', 'residual_cache_sha256')})
    api.write_csv(a.output_dir / 'per_patient_metrics.csv', rows)
    summaries = []
    rng = np.random.default_rng(20261123)
    for group in ('validation', 'test'):
        selected = sorted([r for r in rows if r['split'] == group], key=lambda r: r['patient'])
        indices = rng.integers(0, len(selected), size=(2000, len(selected)))
        for metric in ('cardiac_mae', 'cardiac_rmse', 'error_p99', 'runtime_seconds'):
            v = np.array([r[metric] for r in selected])
            mean, lo, hi = api.bootstrap(v, indices)
            q1, median, q3 = np.percentile(v, [25, 50, 75])
            summaries.append(dict(split=group, method='autoencoder', metric=metric, patients=len(v),
                                  mean=mean, mean_ci95_low=lo, mean_ci95_high=hi,
                                  median=float(median), q25=float(q1), q75=float(q3)))
    api.write_csv(a.output_dir / 'summary.csv', summaries)
    lines = ['# Frozen autoencoder reconstruction reference', '',
             'One latent-mean encode/decode per original held-out scan, without added noise or output clipping.', '',
             '| Split | Patients | MAE, mean [95% CI] | RMSE, mean [95% CI] |', '|---|---|---|---|']
    for group in ('validation', 'test'):
        values = {r['metric']: r for r in summaries if r['split'] == group}
        def fmt(k):
            r = values[k]
            return f"{r['mean']:.6f} [{r['mean_ci95_low']:.6f}, {r['mean_ci95_high']:.6f}]"
        lines.append(f"| {group} | {values['cardiac_mae']['patients']} | {fmt('cardiac_mae')} | {fmt('cardiac_rmse')} |")
    lines += ['', 'The mean seed SD is zero because the AE reference is deterministic and is not sampled three times.',
              'AE runtime covers one encode/decode pass. Diffusion runtime in the combined report covers three denoising/decoding passes.',
              'These healthy-reference reconstruction errors do not establish diagnostic performance.', '']
    (a.output_dir / 'autoencoder_results_overview.md').write_text('\n'.join(lines), encoding='utf-8')


def stop_check():
    if STOP:
        raise KeyboardInterrupt('Stop requested. Completed cases are retained.')


def main(argv=None):
    a = arguments(argv)
    api = reporter()
    source, records, saved, protocol, ae_path, precision = preflight(a, api)
    signature = api.digest(protocol)
    print('Matched AE:', ae_path, flush=True)
    print('Held-out cohort:', {g: len(ids) for g, ids in source['cohort'].items()}, flush=True)
    print('Encoding AMP:', precision[0], 'decoding AMP:', precision[1], flush=True)
    if a.check_inputs:
        print('All inputs checked. No inference or output files written.', flush=True)
        return 0
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Use the CUDA training venv and NVIDIA GPU for the actual AE evaluation.')
    from generative.networks.nets import AutoencoderKL
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        previous = a.output_dir / 'protocol.json'
        if not a.resume or not previous.is_file() or api.read_json(previous).get('signature') != signature:
            raise ValueError('Existing AE output requires --resume with identical inputs/settings or a NEW --output-dir.')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (a.output_dir / '.ae_evaluation.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another AE evaluation is writing to this directory.')
    state = dict(status='running', protocol_signature=signature, completed_cases=0,
                 cohort_counts={g: len(v) for g, v in source['cohort'].items()},
                 source_images_modified=False, diffusion_inference_run=False)
    started = time.monotonic()
    global STOP
    STOP = False
    def request_stop(signum, frame):
        global STOP
        STOP = True
        print('Stop requested. The current case will finish before stopping.', flush=True)
    handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        api.write_json(a.output_dir / 'protocol.json', dict(signature=signature, **protocol))
        api.write_json(a.output_dir / 'run_report.json', state)
        model = AutoencoderKL(**saved['model_config']).to('cuda').eval().requires_grad_(False)
        model.load_state_dict(saved['model_state_dict'], strict=True)
        del saved
        total = sum(len(ids) for ids in source['cohort'].values())
        with torch.inference_mode():
            for group in ('validation', 'test'):
                for patient in source['cohort'][group]:
                    stop_check()
                    if completed(a, group, patient, api):
                        state['completed_cases'] += 1
                        print('RESUME complete:', group, patient, flush=True)
                        continue
                    paths_in = records[group][patient]
                    ct, x, mask = read_inputs(paths_in['ct'], paths_in['mask'])
                    tensor = torch.from_numpy(np.ascontiguousarray(x))[None, None].to('cuda')
                    torch.cuda.synchronize()
                    tick = time.monotonic()
                    with torch.amp.autocast(device_type='cuda', enabled=precision[0]):
                        mean, _ = model.encode(tensor)
                    if tuple(mean.shape) != (1, 4, 52, 52, 52) or not torch.isfinite(mean).all():
                        raise ValueError('Unexpected or non-finite AE latent mean.')
                    with torch.amp.autocast(device_type='cuda', enabled=precision[1]):
                        output = model.decode(mean.float())
                    reconstruction = output[0, 0].float().cpu().numpy()
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - tick
                    error, metrics = statistics(x, reconstruction, mask)
                    folder, meta, cache = paths(a, group, patient)
                    folder.mkdir(parents=True, exist_ok=True)
                    temporary = cache.with_name(cache.name + '.tmp')
                    with temporary.open('wb') as f:
                        np.savez_compressed(f, error=error[mask])
                    temporary.replace(cache)
                    preview(a, group, patient, ct, x, reconstruction, mask, error, folder, protocol)
                    result = dict(status='complete', split=group, method='autoencoder', patient=patient,
                                  runtime_seconds=elapsed, voxel_volume_ml=float(np.prod(ct.GetSpacing()) / 1000),
                                  **metrics, residual_cache_sha256=api.sha(cache))
                    api.write_json(meta, result)
                    state['completed_cases'] += 1
                    api.write_json(a.output_dir / 'run_report.json', state)
                    print(f"SAVED {state['completed_cases']}/{total} {group} {patient}: MAE={metrics['cardiac_mae']:.6f}, RMSE={metrics['cardiac_rmse']:.6f}", flush=True)
                    del tensor, mean, output, reconstruction, error, x, mask, ct
        summarize(a, source, api)
        state['status'] = 'complete'
    except KeyboardInterrupt:
        state['status'] = 'interrupted'
        print('Stopped safely. Use the same command with --resume to continue.', flush=True)
    except BaseException as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['this_session_runtime_seconds'] = time.monotonic() - started
        state['peak_allocated_vram_gib'] = torch.cuda.max_memory_allocated() / 1024**3
        api.write_json(a.output_dir / 'run_report.json', state)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        lock.close()
    if state['status'] != 'complete':
        return 1
    print('AE evaluation complete:', a.output_dir, flush=True)
    if not a.skip_comparison:
        # Free GPU resources before CPU-only cache analysis. No diffusion weights
        # or neural inference are loaded by script 16.
        del model
        torch.cuda.empty_cache()
        command = [sys.executable, str(Path(__file__).with_name('08a_analyze_healthy_results.py')),
                   '--project-dir', str(a.project_dir), '--input-dir', str(a.diffusion_results),
                   '--ae-dir', str(a.output_dir), '--output-dir', str(a.comparison_dir)]
        if a.resume:
            command.append('--resume')
        print('Building AE + three-model comparison from cached results...', flush=True)
        subprocess.run(command, check=True)
        print('Combined results:', a.comparison_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
