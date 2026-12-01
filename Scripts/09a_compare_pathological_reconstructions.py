#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 18_compare_pathological_reconstructions.py
"""Matched qualitative pathology comparison: AE, baseline LDM, mask v1 and v2.

Three prepared cases. Noise timesteps 150, 300, 500, 700, 900. Three matched seeds.
No training, inpainting, lesion erasing, threshold fitting or diagnostic claims.
Keep the supplied _pathology_visual_backend folder beside this script.
Only your trusted training .pt checkpoints are loaded with weights_only=False.
"""
import argparse
import csv
import hashlib
import json
import math
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
TIMESTEPS = [150, 300, 500, 700, 900]
SEEDS = [42, 123, 456]
MODELS = {'baseline': 'combined_ldm_v1', 'heart_v1': 'combined_mask_conditioned_v1',
          'heart': 'combined_mask_conditioned_2020_2021_v2'}
LABELS = {'autoencoder': 'Autoencoder', 'baseline': 'No-mask LDM',
          'heart_v1': 'Heart masks v1', 'heart': 'Expanded v2'}
CASES = {
    'IRM_14-1215': {'finding': 'Reported calcified pericardial changes',
                    'report_context': 'Anterior pericardial calcified plaques reported as 6 x 4 cm and 4.8 x 5.3 cm.'},
    'IRM_17-0601': {'finding': 'Reported hemopericardium / cardiac tamponade',
                    'report_context': 'Reported blood accumulation in the pericardium. The extent is not annotated in this experiment.'},
    'IRM_17-0555': {'finding': 'Reported lipomatous hypertrophy of the interatrial septum',
                    'report_context': 'Reported autopsy measurement 5 x 3 cm, with an alternative cited measurement of 4 x 3.5 x 2.2 cm.'},
}
BACKEND = Path(__file__).resolve().parent
STOP = False
# Exact original release. This update preserves its neural inference functions.
# Only this known predecessor or this exact script can extend an existing run.
COMPATIBLE_PREDECESSOR_SHA256 = {'4ee9be2f33a0f32b948b811cc25b091f4a4ce0fb03879b6aea5b2331a4eb8669'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = Path(str(path) + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def signed_json(path):
    p = read_json(path)
    if digest({k: v for k, v in p.items() if k != 'signature'}) != p.get('signature'):
        raise ValueError(f'Invalid protocol signature: {path}')
    return p


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--prepared-dir', type=Path)
    p.add_argument('--healthy-results', type=Path, help='Final script-16 report containing common_threshold.json and analysis_protocol.json.')
    p.add_argument('--diffusion-results', type=Path, help='Optional relocated script-13 source metadata directory.')
    p.add_argument('--autoencoder', type=Path, help='Optional relocated frozen AE, subject to the original SHA256 check.')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--patients', nargs='+', choices=list(CASES), default=list(CASES))
    p.add_argument('--timesteps', type=int, nargs='+', default=TIMESTEPS)
    p.add_argument('--save-seeds', choices=('all', '42', 'none'), default='all', help='NIfTI seed reconstructions to retain. All three seeds are always evaluated.')
    p.add_argument('--check-inputs', action='store_true', help='CPU provenance/grid checks, no network inference or output files.')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--extend-timesteps', type=int, nargs='+', metavar='T',
                   help='With --resume, add these timesteps to a compatible existing run and reuse its completed results.')
    p.add_argument('--render-only', action='store_true', help='Regenerate views using saved NIfTI only. Does not load any model or change measurements.')
    p.add_argument('--slice-zyx', action='append', default=[], metavar='PATIENT:Z,Y,X', help='Optional display slice indices. Repeat for each case. Default: pericardium centroid.')
    p.add_argument('--contact-slices', type=int, default=5, help='Number of native-Z slices per through-volume contact sheet. 0 disables contact sheets.')
    p.add_argument('--error-max', type=float, default=.15, help='Shared error display maximum, not a scoring threshold.')
    a = p.parse_args(argv)
    if len(set(a.patients)) != len(a.patients) or len(set(a.timesteps)) != len(a.timesteps) or any(not 1 <= t <= 999 for t in a.timesteps):
        p.error('Patients/timesteps must be unique and timesteps in 1-999.')
    if a.extend_timesteps is not None:
        if (not a.resume or a.render_only or len(set(a.extend_timesteps)) != len(a.extend_timesteps)
                or any(not 1 <= t <= 999 for t in a.extend_timesteps)):
            p.error('--extend-timesteps requires --resume, unique values in 1-999 and no --render-only.')
    if not 0 <= a.contact_slices <= 20 or not math.isfinite(a.error_max) or a.error_max <= 0:
        p.error('Require contact-slices 0-20 and a finite positive error display maximum.')
    a.project_dir = a.project_dir.expanduser().resolve()
    a.prepared_dir = (a.prepared_dir or a.project_dir / 'Pathological_Prepared').expanduser().resolve()
    if not a.healthy_results:
        roots = [a.project_dir / 'data/healthy_evaluation' / n for n in ('ae_three_model_final_results_v1', 'three_model_final_results_v2')]
        a.healthy_results = next((r for r in roots if (r / 'common_threshold.json').is_file()), roots[0])
    a.healthy_results = a.healthy_results.expanduser().resolve()
    a.output_dir = (a.output_dir or a.project_dir / 'data/pathology_visual_evaluation/three_cases_four_methods_v1').expanduser().resolve()
    a.diffusion_results = a.diffusion_results.expanduser().resolve() if a.diffusion_results else None
    a.autoencoder = a.autoencoder.expanduser().resolve() if a.autoencoder else None
    for root in (a.prepared_dir, a.healthy_results, *([a.diffusion_results] if a.diffusion_results else [])):
        if a.output_dir == root or a.output_dir in root.parents or root in a.output_dir.parents:
            p.error('Use an output folder separate from input/reference results.')
    a.timesteps = sorted(a.timesteps)
    a.views = {}
    for value in a.slice_zyx:
        try:
            patient, triple = value.split(':')
            indices = tuple(int(v) for v in triple.split(','))
            if patient not in CASES or len(indices) != 3 or any(not 0 <= v < 208 for v in indices):
                raise ValueError()
            a.views[patient] = indices
        except ValueError:
            p.error('--slice-zyx example: IRM_14-1215:101,100,110 with indices 0-207.')
    return a


def unique(paths, role):
    found = sorted({p.resolve() for p in paths if p.is_file()})
    if len(found) != 1:
        raise ValueError(f'Expected ONE {role}, found {[str(p) for p in found]}')
    return found[0]


def discover_case(root, patient, structures):
    folders = sorted({p.parent for p in root.rglob('CT_*masked_normalized.nii*')
                      if p.is_file() and p.name.startswith('CT_' + patient + '_')
                      and p.name.endswith(('.nii', '.nii.gz'))})
    if len(folders) != 1:
        raise ValueError(f'{patient}: expected one prepared case folder, found {folders}.')
    folder = folders[0]
    ct = unique(list(folder.glob(f'CT_{patient}_*masked_normalized.nii*')), patient + ' normalized CT')
    stem = ct.name[:-7] if ct.name.endswith('.nii.gz') else ct.name[:-4]
    suffix = '_cardiac_208x208x208_1p0mm_masked_normalized'
    if not stem.endswith(suffix):
        raise ValueError(f'{patient}: unexpected normalized CT filename {ct.name}')
    scan = stem[3:-len(suffix)]
    exact = [folder / (f'pericardium_{scan}_cardiac_208x208x208_1p0mm' + ext) for ext in ('.nii.gz', '.nii')]
    mask = unique(exact if any(p.is_file() for p in exact) else list(folder.glob('pericardium_*.nii*')), patient + ' pericardium')
    anatomy = []
    for structure in structures:
        prepared = [base / (structure + tail + ext)
                    for base in (folder, folder / 'heart_masks')
                    for tail in ('_prepared_' + scan, '_prepared_' + patient, '_cardiac_208x208x208_1p0mm', '_prepared')
                    for ext in ('.nii.gz', '.nii')]
        plain = [base / (structure + ext) for base in (folder, folder / 'heart_masks') for ext in ('.nii.gz', '.nii')]
        anatomy.append(unique(prepared if any(p.is_file() for p in prepared) else plain,
                              patient + ' ' + structure + ' on the prepared CT grid'))
    return dict(patient=patient, folder=str(folder), ct=str(ct), mask=str(mask), anatomy=[str(p) for p in anatomy])


def reject_known_patient(patient, splits, role):
    for group, rows in splits.items():
        if isinstance(rows, list) and any((r.get('patient') if isinstance(r, dict) else r) == patient for r in rows):
            raise ValueError(f'{patient} is already in the {role} {group} split. Resolve this cohort overlap before claiming an independent pathological example.')


def preflight(a):
    if not BACKEND.is_dir():
        raise FileNotFoundError('Extract the full ZIP. Keep _pathology_visual_backend beside script 18.')
    sys.path.insert(0, str(BACKEND))
    from anomaly_inference import read_inputs, validate_provenance
    from mask_conditioning import read_export, read_conditions, STRUCTURES
    import torch
    reference = signed_json(a.healthy_results / 'analysis_protocol.json')
    threshold = read_json(a.healthy_results / 'common_threshold.json')
    if (threshold.get('analysis_signature') != reference['signature']
            or set(threshold.get('models', [])) != set(MODELS)
            or threshold.get('reference_timestep') != 250 or threshold.get('percentile') != 99.5
            or threshold.get('validation_patient_ids') != reference['cohort']['validation']):
        raise ValueError('Expected the locked THREE-model validation-only t250 threshold from script 16.')
    cutoff = float(threshold['common_threshold'])
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError('Invalid healthy reference threshold.')
    source_candidates = [a.diffusion_results] if a.diffusion_results else [Path(reference['source_directory']), a.project_dir / 'data/healthy_evaluation/baseline_v1_v2_noise_sweep_v1']
    source_dir = next((p for p in source_candidates if p and (p / 'protocol.json').is_file()
                       and sha(p / 'protocol.json') == reference['source_protocol_sha256']), None)
    if source_dir is None:
        raise ValueError('Original script-13 protocol.json not found or changed. Use --diffusion-results for a relocated copy.')
    source = signed_json(source_dir / 'protocol.json')
    if source['signature'] != reference['source_protocol_signature'] or source.get('seeds') != SEEDS:
        raise ValueError('Healthy reference inference settings differ.')
    roots, factors, ae_candidates, precision = {}, {}, [], []
    for model, name in MODELS.items():
        meta = source['models'][model]
        filename = 'latent_manifest.json' if model == 'baseline' else 'conditioned_manifest.json'
        candidates = [a.project_dir / 'data/diffusion_inputs' / name,
                      a.project_dir / 'data/diffusion_inputs' / name / 'latents', Path(meta['export'])]
        root = next((p for p in dict.fromkeys(candidates) if (p / filename).is_file()
                     and (p / 'latent_scaling.json').is_file()
                     and hashlib.sha256((p / filename).read_bytes() + (p / 'latent_scaling.json').read_bytes()).hexdigest() == meta['export_signature']), None)
        if root is None:
            raise ValueError(f'{model}: unchanged latent-export JSON/scaling metadata not found.')
        manifest, factor, signature = read_export(root, model)
        roots[model] = dict(root=root, manifest=manifest, signature=signature)
        factors[model] = factor
        precision.append((bool(manifest.get('configuration', {}).get('amp', manifest.get('amp', meta['amp']))), bool(meta['amp'])))
        ae_candidates += [Path(meta['autoencoder']), root / 'frozen_autoencoder/best.pt', root / 'frozen_autoencoder_run/best.pt',
                          root.parent / 'frozen_autoencoder/best.pt', root.parent / 'frozen_autoencoder_run/best.pt']
        for patient in a.patients:
            reject_known_patient(patient, manifest['splits'], model + ' export')
    if len(set(precision)) != 1:
        raise ValueError('Shared encode/decode AMP settings differ between models. A single matched AE reference needs review.')
    expected_ae = {source['models'][m]['autoencoder_sha256'] for m in MODELS}
    if len(expected_ae) != 1:
        raise ValueError('The three source models use different AEs.')
    expected_ae = expected_ae.pop()
    ae_candidates = [a.autoencoder] if a.autoencoder else ae_candidates
    ae_path = next((p.resolve() for p in dict.fromkeys(ae_candidates) if p.is_file() and sha(p) == expected_ae), None)
    if ae_path is None:
        raise ValueError('Original matching frozen AE not found. Use --autoencoder with its saved best.pt.')
    ae_saved = torch.load(ae_path, map_location='cpu', weights_only=False)
    for patient in a.patients:
        reject_known_patient(patient, ae_saved['splits'], 'autoencoder')
    models = {}
    for model, name in MODELS.items():
        meta, export = source['models'][model], roots[model]
        candidates = [a.project_dir / 'data/diffusion_training' / name / 'best.pt', Path(meta['checkpoint'])]
        checkpoint = next((p.resolve() for p in dict.fromkeys(candidates) if p.is_file() and sha(p) == meta['checkpoint_sha256']), None)
        if checkpoint is None:
            raise ValueError(f'{model}: matching frozen diffusion best.pt not found. Do not substitute a different training run.')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        validate_provenance(export['root'] / ('latent_manifest.json' if model == 'baseline' else 'conditioned_manifest.json'),
                            export['root'] / 'latent_scaling.json', saved, ae_saved, ae_path, model)
        for field, actual in (('model_config', saved['model_config']), ('scheduler_config', saved['scheduler_config'])):
            if digest(actual) != digest(meta[field]):
                raise ValueError(f'{model}: {field} differs from the healthy comparison.')
        for patient in a.patients:
            reject_known_patient(patient, saved['splits'], model + ' checkpoint')
        models[model] = dict(checkpoint=str(checkpoint), checkpoint_sha256=meta['checkpoint_sha256'],
                            export=str(export['root']), export_signature=export['signature'],
                            scale_factor=factors[model], model_config=saved['model_config'],
                            scheduler_config=saved['scheduler_config'],
                            epoch=saved['training_state']['completed_epochs'],
                            weights=saved.get('weights_for_inference', 'checkpoint_model_state_dict'))
        del saved
    records = {}
    for patient in a.patients:
        r = discover_case(a.prepared_dir, patient, STRUCTURES)
        ct, x, mask = read_inputs(r['ct'], r['mask'])
        read_conditions('heart_v1', r['anatomy'], None, ct)
        r['sha256'] = {p: sha(p) for p in [r['ct'], r['mask'], *r['anatomy']]}
        r['size_xyz'] = list(ct.GetSize())
        r['spacing_xyz'] = list(ct.GetSpacing())
        records[patient] = r
        print(f'Checked pathological case: {patient}, {int(mask.sum())} scoring voxels, seven anatomical masks.', flush=True)
    protocol = dict(version=1, purpose='Matched qualitative pathological reconstruction comparison',
                    patients=a.patients, case_context={p: CASES[p] for p in a.patients},
                    timesteps=a.timesteps, seeds=SEEDS, records=records, models=models,
                    autoencoder=str(ae_path), autoencoder_sha256=expected_ae,
                    autoencoder_model_config=ae_saved['model_config'], encode_amp=precision[0][0], decode_amp=precision[0][1],
                    threshold=cutoff, threshold_reference='Three-model healthy validation at t250, never fitted to pathology',
                    healthy_analysis_signature=reference['signature'], healthy_threshold_sha256=sha(a.healthy_results / 'common_threshold.json'),
                    matched_healthy_protocol_signature=source['signature'], ddim_eta=0.,
                    reverse_chain='Consecutive selected timestep through zero', region='Original pericardium including boundary',
                    residual='Mean of per-seed absolute errors, not absolute error of mean reconstruction',
                    save_seeds=a.save_seeds, neural_script_sha256=sha(__file__),
                    backend_sha256={p.name: sha(p) for p in BACKEND.glob('*.py')})
    return protocol, ae_saved


def output_paths(output, patient, model, t=0):
    folder = output / 'cases' / patient / model
    if model != 'autoencoder':
        folder = folder / f't{t:04d}'
    return folder


def complete(output, patient, model, t=0):
    folder = output_paths(output, patient, model, t)
    meta = folder / 'result.json'
    if not meta.is_file():
        return None
    r = read_json(meta)
    if r.get('status') != 'complete' or any(r.get(k) != v for k, v in dict(patient=patient, method=model, timestep=t).items()):
        raise ValueError(f'Incomplete or mismatched result: {meta}')
    for name, expected in r['saved_file_sha256'].items():
        path = folder / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f'Damaged completed result: {path}')
    return r


def verify_extension(previous, current):
    """Allow only added timesteps and the known non-neural script update."""
    if previous.get('neural_script_sha256') not in COMPATIBLE_PREDECESSOR_SHA256 | {sha(__file__)}:
        raise ValueError('Cannot extend an unknown script version. Keep the original run and use a new output folder.')
    ignored = {'signature', 'timesteps', 'neural_script_sha256'}
    old = {k: v for k, v in previous.items() if k not in ignored}
    new = {k: v for k, v in current.items() if k not in ignored}
    if digest(old) != digest(new):
        raise ValueError('Extension requires identical patients, input files, checkpoints, backend, inference settings and threshold.')
    if not set(previous['timesteps']).issubset(current['timesteps']):
        raise ValueError('Extension must retain every original timestep.')


def archive_before_extension(output, previous):
    """Keep the previous protocol, status, table and manual notes without overwriting them."""
    history = output / 'extension_history' / previous['signature']
    history.mkdir(parents=True, exist_ok=True)
    for name in ('protocol.json', 'run_report.json', 'descriptive_metrics.csv', 'visual_review_template.csv', 'render_settings.json'):
        source, target = output / name, history / name
        if source.is_file() and not target.exists():
            target.write_bytes(source.read_bytes())
    write_json(history / 'extension.json', dict(previous_signature=previous['signature'],
               previous_timesteps=previous['timesteps'], previous_script_sha256=previous['neural_script_sha256'],
               compatible_script_sha256=sha(__file__), neural_inference_changed=False))


def write_volume(array, reference, path):
    import SimpleITK as sitk
    image = sitk.GetImageFromArray(array.astype(np.float32))
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path), True)


def verify_input_copies(case):
    record = read_json(case / 'input_copy_sha256.json')
    for name, expected in record.items():
        if not (case / name).is_file() or sha(case / name) != expected:
            raise ValueError(f'Damaged saved input: {case / name}')


def metrics(error, mask, squared_mean, std, voxel_ml, cutoff):
    roi = error[mask].astype(np.float64)
    if not np.isfinite(roi).all() or np.any(roi < 0):
        raise ValueError('Non-finite/negative ROI errors.')
    count = int(np.count_nonzero(roi > cutoff))
    return dict(cardiac_mae=float(roi.mean()), cardiac_rmse=float(np.sqrt(squared_mean)),
                highlighted_voxels=count, highlighted_percent=100 * count / roi.size,
                highlighted_volume_ml=count * voxel_ml, cardiac_voxels=int(roi.size),
                mean_seed_std=float(std[mask].mean(dtype=np.float64)), common_threshold=cutoff)


def stop_check(*unused):
    if STOP:
        raise KeyboardInterrupt('Stop requested, completed patient/model/timestep results retained.')


def save_result(folder, reference, patient, model, t, reconstruction, error, std, mask,
                squared_mean, seconds, cutoff, seed_metrics=None):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {'mean_reconstruction.nii.gz': reconstruction,
              'mean_absolute_error_pericardium.nii.gz': error * mask,
              'seed_variability_std_pericardium.nii.gz': std * mask,
              'above_reference_threshold.nii.gz': (error > cutoff) & mask}
    for name, array in arrays.items():
        write_volume(array, reference, folder / name)
    value = metrics(error, mask, squared_mean, std, float(np.prod(reference.GetSpacing())) / 1000, cutoff)
    value.update(status='complete', patient=patient, method=model, timestep=t,
                 reverse_steps=0 if model == 'autoencoder' else t + 1, seeds=[] if model == 'autoencoder' else SEEDS,
                 runtime_seconds=seconds, seed_metrics=seed_metrics or [],
                 mae_of_mean_reconstruction_note='Not used as the primary MAE',
                 saved_file_sha256={p.name: sha(p) for p in folder.glob('*.nii.gz')})
    write_json(folder / 'result.json', value)
    print(f"SAVED {patient} {model} t{t}: MAE={value['cardiac_mae']:.6f}, highlighted={value['highlighted_percent']:.3f}%", flush=True)


def evaluate(a, protocol, ae_saved):
    import torch
    from generative.networks.nets import AutoencoderKL
    from anomaly_inference import read_inputs, load_models, reconstruct_latent
    from mask_conditioning import read_conditions, pool_conditions
    if not torch.cuda.is_available():
        raise RuntimeError('Run in the CUDA training venv with your NVIDIA GPU.')
    for patient in a.patients:
        case = a.output_dir / 'cases' / patient
        case.mkdir(parents=True, exist_ok=True)
        ct, x, mask = read_inputs(protocol['records'][patient]['ct'], protocol['records'][patient]['mask'])
        if (case / 'input_copy_sha256.json').is_file():
            verify_input_copies(case)
        else:
            for name, array in [('original_normalized.nii.gz', x), ('pericardium.nii.gz', mask)]:
                write_volume(array, ct, case / name)
            write_json(case / 'input_copy_sha256.json', {
                name: sha(case / name) for name in ('original_normalized.nii.gz', 'pericardium.nii.gz')})
    pending_ae = [p for p in a.patients if not complete(a.output_dir, p, 'autoencoder')]
    if pending_ae:
        ae = AutoencoderKL(**ae_saved['model_config']).to('cuda').eval().requires_grad_(False)
        ae.load_state_dict(ae_saved['model_state_dict'], strict=True)
        with torch.inference_mode():
            for patient in pending_ae:
                stop_check()
                record = protocol['records'][patient]
                ct, x, mask = read_inputs(record['ct'], record['mask'])
                tensor = torch.from_numpy(np.ascontiguousarray(x))[None, None].to('cuda')
                torch.cuda.synchronize()
                started = time.monotonic()
                with torch.amp.autocast(device_type='cuda', enabled=protocol['encode_amp']):
                    mean, _ = ae.encode(tensor)
                with torch.amp.autocast(device_type='cuda', enabled=protocol['decode_amp']):
                    reconstruction = ae.decode(mean.float())[0, 0].float().cpu().numpy()
                torch.cuda.synchronize()
                if reconstruction.shape != x.shape or not np.isfinite(reconstruction).all():
                    raise ValueError('Invalid AE reconstruction.')
                elapsed = time.monotonic() - started
                error = np.abs(reconstruction - x)
                save_result(output_paths(a.output_dir, patient, 'autoencoder'), ct, patient, 'autoencoder', 0,
                            reconstruction, error, np.zeros_like(x), mask,
                            float(np.mean(error[mask].astype(np.float64)**2)), elapsed, protocol['threshold'])
                del tensor, mean, reconstruction, error
        del ae
        torch.cuda.empty_cache()
    del ae_saved
    for model in MODELS:
        if all(complete(a.output_dir, p, model, t) for p in a.patients for t in a.timesteps):
            print('RESUME complete model:', model, flush=True)
            continue
        stop_check()
        info = protocol['models'][model]
        context = load_models(SimpleNamespace(model_id=model, patient=a.patients[0],
                              latent_dir=info['export'], diffusion=info['checkpoint'], autoencoder=protocol['autoencoder']))
        ae, factor = context['ae'], context['factor']
        with torch.inference_mode():
            for patient in a.patients:
                pending = [t for t in a.timesteps if not complete(a.output_dir, patient, model, t)]
                if not pending:
                    continue
                record = protocol['records'][patient]
                ct, x, mask = read_inputs(record['ct'], record['mask'])
                inputs = [] if model == 'baseline' else record['anatomy']
                condition = pool_conditions(model, read_conditions(model, inputs, None, ct))
                condition_tensor = torch.from_numpy(np.ascontiguousarray(condition))[None].to('cuda')
                tensor = torch.from_numpy(np.ascontiguousarray(x))[None, None].to('cuda')
                with torch.amp.autocast(device_type='cuda', enabled=context['encode_amp']):
                    mean, _ = ae.encode(tensor)
                z = mean.float() * factor
                if tuple(z.shape) != (1, 4, 52, 52, 52) or not torch.isfinite(z).all():
                    raise ValueError('Unexpected latent mean shape/values.')
                for t in pending:
                    stop_check()
                    folder = output_paths(a.output_dir, patient, model, t)
                    folder.mkdir(parents=True, exist_ok=True)
                    mean_recon = np.zeros_like(x)
                    mean_error = np.zeros_like(x)
                    m2 = np.zeros_like(x)
                    squared, elapsed, seed_results = 0., 0., []
                    for n, seed in enumerate(SEEDS, 1):
                        actual = (seed + int(hashlib.sha256(patient.encode()).hexdigest()[:8], 16)) % 2**32
                        torch.cuda.synchronize()
                        started = time.monotonic()
                        current = reconstruct_latent(context, z, condition_tensor, t, actual, stop_check)
                        with torch.amp.autocast(device_type='cuda', enabled=context['amp']):
                            reconstruction = ae.decode(current / factor)[0, 0].float().cpu().numpy()
                        torch.cuda.synchronize()
                        elapsed += time.monotonic() - started
                        if reconstruction.shape != x.shape or not np.isfinite(reconstruction).all():
                            raise ValueError('Invalid diffusion reconstruction shape or values.')
                        residual = np.abs(reconstruction - x)
                        delta = reconstruction - mean_recon
                        mean_recon += delta / n
                        m2 += delta * (reconstruction - mean_recon)
                        mean_error += (residual - mean_error) / n
                        seed_squared = float(np.mean(residual[mask].astype(np.float64)**2))
                        squared += (seed_squared - squared) / n
                        seed_results.append(dict(seed=seed, actual_seed=actual,
                                            cardiac_mae=float(residual[mask].mean(dtype=np.float64)), cardiac_rmse=float(np.sqrt(seed_squared))))
                        if a.save_seeds == 'all' or (a.save_seeds == '42' and seed == 42):
                            write_volume(reconstruction, ct, folder / f'seed_{seed}_reconstruction.nii.gz')
                        print(f'{patient} {model} t{t}: seed {seed} complete', flush=True)
                        del current, reconstruction, residual, delta
                    std = np.sqrt(np.maximum(m2 / len(SEEDS), 0))
                    save_result(folder, ct, patient, model, t, mean_recon, mean_error, std, mask,
                                squared, elapsed, protocol['threshold'], seed_results)
                    del mean_recon, mean_error, m2, std
                del tensor, mean, z, condition_tensor
        del context, ae
        torch.cuda.empty_cache()


def load_volume(path):
    import SimpleITK as sitk
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def save_figure(fig, path):
    import matplotlib.pyplot as plt
    for ext in ('png', 'pdf'):
        fig.savefig(path.with_suffix('.' + ext), dpi=160, bbox_inches='tight')
    plt.close(fig)


def render(a, protocol):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = a.output_dir / 'figures'
    figures.mkdir(exist_ok=True)
    all_rows, review = [], []
    cutoff = protocol['threshold']
    for patient in protocol['patients']:
        case = a.output_dir / 'cases' / patient
        verify_input_copies(case)
        x = load_volume(case / 'original_normalized.nii.gz')
        mask = load_volume(case / 'pericardium.nii.gz') > 0
        positions = np.argwhere(mask)
        center = a.views.get(patient, tuple(np.rint(positions.mean(axis=0)).astype(int)))
        lower, upper = positions.min(axis=0), positions.max(axis=0)
        bounds = [(max(0, int(lo) - 5), min(208, int(hi) + 6)) for lo, hi in zip(lower, upper)]
        def plane(v, axis, index):
            section = np.take(v, index, axis=axis)
            remaining = [i for i in range(3) if i != axis]
            return section[tuple(slice(*bounds[i]) for i in remaining)]
        data = {}
        for model in ('autoencoder', *MODELS):
            for t in ([0] if model == 'autoencoder' else protocol['timesteps']):
                r = complete(a.output_dir, patient, model, t)
                if r is None:
                    raise ValueError('Results incomplete. Use --resume before --render-only.')
                folder = output_paths(a.output_dir, patient, model, t)
                # Read only one case's volumes into memory at a time.
                data[model, t] = dict(mean=load_volume(folder / 'mean_reconstruction.nii.gz'),
                                     error=load_volume(folder / 'mean_absolute_error_pericardium.nii.gz'))
                seed42 = folder / 'seed_42_reconstruction.nii.gz'
                if seed42.is_file():
                    data[model, t]['seed42'] = load_volume(seed42)
                flat = {k: v for k, v in r.items() if k not in ('status', 'saved_file_sha256', 'seed_metrics', 'mae_of_mean_reconstruction_note')}
                flat['seeds'] = ','.join(map(str, flat['seeds']))
                all_rows.append(flat)
        # Same physical index plane, crop and intensity scale in each panel.
        def grid(axis, indices, ts, mode, name):
            is_recon = mode in ('mean', 'seed42')
            columns = ['autoencoder', *MODELS] if mode == 'error' else ['original', 'autoencoder', *MODELS]
            fig, axes = plt.subplots(len(ts), len(columns), figsize=(2.35 * len(columns), 2.5 * len(ts)), squeeze=False, constrained_layout=True)
            for row, (t, index) in enumerate(zip(ts, indices)):
                for col, model in enumerate(columns):
                    ax = axes[row, col]
                    original_plane = plane(x, axis, index)
                    if model == 'original':
                        image = original_plane
                    else:
                        entry = data[model, 0 if model == 'autoencoder' else t]
                        field = ('mean' if model == 'autoencoder' else mode) if is_recon else 'error'
                        image = plane(entry[field], axis, index)
                    if is_recon or model == 'original':
                        ax.imshow(image, cmap='gray', vmin=0, vmax=1, origin='lower')
                    elif mode == 'error':
                        im = ax.imshow(image, cmap='magma', vmin=0, vmax=a.error_max, origin='lower')
                    else:
                        ax.imshow(original_plane, cmap='gray', vmin=0, vmax=1, origin='lower')
                        im = ax.imshow(np.ma.masked_where(image <= cutoff, image), cmap='magma', vmin=0, vmax=a.error_max, alpha=.85, origin='lower')
                    label = 'Original' if model == 'original' else LABELS[model]
                    ax.set_title(f'{label}\nt{t}, {"ZYX"[axis]} index {index}', fontsize=8)
                    ax.axis('off')
                    if mode == 'overlay' and model != 'original':
                        review.append(dict(patient=patient, finding=CASES[patient]['finding'], model=model,
                                           timestep=0 if model == 'autoencoder' else t,
                                           plane='native_' + 'ZYX'[axis], slice_index=int(index),
                                           preserves_normal_anatomy='', abnormality_preserved_reduced_or_changed='',
                                           overlap_with_reported_abnormality='', unrelated_highlighting='', comments=''))
            if not is_recon:
                fig.colorbar(im, ax=axes, shrink=.55, label='Mean absolute error over 3 seeds, AE one reconstruction')
            title = {'mean': 'Mean reconstruction, 3 seeds for diffusion', 'seed42': 'Fixed seed 42, AE without added noise',
                     'error': 'Unthresholded mean absolute error', 'overlay': f'Original + errors above fixed healthy cutoff {cutoff:.5f}'}[mode]
            fig.suptitle(f'{patient} | {title}\nShared CT display [0,1], error display [0,{a.error_max:g}]', fontsize=10)
            save_figure(fig, figures / name)
        for axis in range(3):
            indices = [center[axis]] * len(protocol['timesteps'])
            for kind in ('mean', 'error', 'overlay'):
                grid(axis, indices, protocol['timesteps'], kind, f'{patient}_native_{"ZYX"[axis]}_{kind}_comparison')
            if all('seed42' in data[model, t] for model in MODELS for t in protocol['timesteps']):
                grid(axis, indices, protocol['timesteps'], 'seed42', f'{patient}_native_{"ZYX"[axis]}_seed42_comparison')
        if a.contact_slices:
            indices = sorted(set(np.rint(np.linspace(lower[0] + .1 * (upper[0] - lower[0]), lower[0] + .9 * (upper[0] - lower[0]), a.contact_slices)).astype(int)))
            for t in protocol['timesteps']:
                for kind in ('mean', 'overlay'):
                    grid(0, indices, [t] * len(indices), kind, f'{patient}_t{t:04d}_native_Z_contacts_{kind}')
        del data
    write_csv(a.output_dir / 'descriptive_metrics.csv', all_rows)
    # Preserve existing manual notes while adding rows for newly rendered slices/timesteps.
    review_path = a.output_dir / 'visual_review_template.csv'
    fields = ('patient', 'model', 'timestep', 'plane', 'slice_index')
    def review_key(row):
        return tuple(str(row.get(k, '')) for k in fields)
    unique_review = {review_key(r): r for r in review}
    if review_path.exists():
        with review_path.open(newline='', encoding='utf-8') as handle:
            previous_rows = list(csv.DictReader(handle))
        previous_keys = {review_key(r) for r in previous_rows}
        added = [r for k, r in unique_review.items() if k not in previous_keys]
        if added:
            write_csv(review_path, previous_rows + added)
    else:
        write_csv(review_path, list(unique_review.values()))
    write_json(a.output_dir / 'render_settings.json', dict(views_zyx=a.views, contact_slices=a.contact_slices,
               ct_display=[0, 1], error_display=[0, a.error_max], threshold=cutoff,
               display_cropping='Same original pericardium bounding box plus 5 voxels for every panel',
               slice_convention='Native image index planes, no unverified radiological orientation labels'))
    overview = ['# Matched pathological reconstruction comparison', '',
                'This is a qualitative experiment using known reported findings, not a diagnostic accuracy study.', '',
                f"Patients: {', '.join(protocol['patients'])}.",
                f"Diffusion timesteps: {', '.join(map(str, protocol['timesteps']))}. Matched seeds: 42, 123, 456.",
                f'Fixed threshold from healthy validation at t250: {cutoff:.8f}. It was not fitted to these cases.', '',
                '## Case context', '']
    for patient in protocol['patients']:
        overview += [f"- {patient}: {CASES[patient]['finding']}. {CASES[patient]['report_context']}"]
    overview += ['', '## What to inspect', '',
                 '1. Use the seed42 comparison to inspect a fixed individual reconstruction without averaging blur.',
                 '2. Compare the mean reconstruction and mean absolute error. The latter is the mean of seed-wise absolute differences, not the difference of the mean reconstruction.',
                 '3. Check whether the reported abnormality survives in the AE and each diffusion reconstruction.',
                 '4. Check whether normal structures change at the same time. A large global error is not proof of useful localization.',
                 '5. Inspect the contact sheets and full NIfTI volumes because an automatically selected central slice may miss a lesion.',
                 '6. Use individual seed NIfTI volumes to check whether a finding is consistent across seeds.', '',
                 'The AE is repeated in some figure rows for alignment but was reconstructed only once per patient.',
                 'All primary error maps use the same error color scale and the same numerical threshold.',
                 'Colors saturate at the chosen display maximum. Saved reconstructed/error intensities are not clipped.',
                 'The anatomical conditioning masks may themselves retain abnormal anatomy. They are held fixed, not corrected.',
                 'Reported dimensions are user-provided context, not measurements or lesion annotations generated by the script.',
                 'The prepared CT inputs were clipped during preprocessing, so original high HU differences above the training window cannot be recovered here.',
                 'Descriptive global errors/highlighted volumes are not diagnostic probabilities or measured lesion volumes.',
                 'The existing healthy sweep does not include t300. This does not prevent the qualitative comparison, but a matched quantitative healthy reference at t300 would require that evaluation.',
                 'Do not select diagnostic thresholds from these three cases. No p-values, sensitivity, Dice or diagnostic AUC are calculated.', '',
                 '## Files', '',
                 '- figures: matched PDF/PNG views and native-Z contact sheets.',
                 '- cases/PATIENT/original_normalized.nii.gz and pericardium.nii.gz: shared input/scoring region.',
                 '- cases/PATIENT/autoencoder: deterministic AE reconstruction and error.',
                 '- cases/PATIENT/MODEL/tXXXX: mean reconstruction, mean absolute error, seed variability, above-reference mask, and saved seed reconstructions.',
                 '- descriptive_metrics.csv: whole-pericardium descriptive errors, not lesion accuracy.',
                 '- visual_review_template.csv: fill in your observations. Existing notes are never overwritten by rerendering.',
                 '- protocol.json: input/checkpoint hashes, scale factors, scheduler and case context.', '']
    (a.output_dir / 'visual_review_guide.md').write_text('\n'.join(overview), encoding='utf-8')


def main(argv=None):
    a = arguments(argv)
    if a.render_only:
        import fcntl
        with (a.output_dir / '.pathology.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Evaluation is writing this folder. Wait until it stops before rerendering.')
            protocol = signed_json(a.output_dir / 'protocol.json')
            render(a, protocol)
        print('Views regenerated without loading models or running inference:', a.output_dir, flush=True)
        return 0
    existing = None
    if a.extend_timesteps is not None:
        existing = signed_json(a.output_dir / 'protocol.json')
        a.timesteps = sorted(set(existing['timesteps']) | set(a.extend_timesteps))
    protocol, ae_saved = preflight(a)
    signature = digest(protocol)
    extension = False
    if existing is not None:
        verify_extension(existing, protocol)
        extension = existing['signature'] != signature
        new_steps = sorted(set(a.timesteps) - set(existing['timesteps']))
        print('Extending existing timesteps with:', new_steps or 'none, checking/resuming existing points', flush=True)
        print('Completed AE and diffusion results will be verified and reused.', flush=True)
    calls = len(a.patients) * len(MODELS) * len(SEEDS) * sum(t + 1 for t in a.timesteps)
    print(f'Matched three LDMs plus AE. Full design denoising model calls: {calls}. Completed points are skipped.', flush=True)
    if a.check_inputs:
        print('Input checks passed. No neural inference or outputs written.', flush=True)
        return 0
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        p = a.output_dir / 'protocol.json'
        if not a.resume or not p.is_file() or (read_json(p).get('signature') != signature and not extension):
            raise ValueError('Existing output requires --resume with identical inputs/settings or a NEW --output-dir.')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (a.output_dir / '.pathology.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another pathological evaluation uses this output folder.')
    global STOP
    STOP = False
    def request_stop(signum, frame):
        global STOP
        STOP = True
        print('Stop requested. Completed model/timestep results are retained.', flush=True)
    handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    status = dict(status='running', protocol_signature=signature, patients=a.patients, timesteps=a.timesteps,
                  models=['autoencoder', *MODELS], frozen_models=True, source_images_modified=False)
    started = time.monotonic()
    started_run = False
    try:
        if existing is not None and signed_json(a.output_dir / 'protocol.json')['signature'] != existing['signature']:
            raise ValueError('Output protocol changed during checks. Retry when no other process is using the folder.')
        if extension:
            # Verify completed volumes before changing any metadata.
            for patient in existing['patients']:
                verify_input_copies(a.output_dir / 'cases' / patient)
                complete(a.output_dir, patient, 'autoencoder')
                for model in MODELS:
                    for t in existing['timesteps']:
                        complete(a.output_dir, patient, model, t)
            archive_before_extension(a.output_dir, existing)
        write_json(a.output_dir / 'protocol.json', dict(signature=signature, **protocol))
        started_run = True
        write_json(a.output_dir / 'run_report.json', status)
        evaluate(a, protocol, ae_saved)
        render(a, protocol)
        status['status'] = 'complete'
    except KeyboardInterrupt:
        status['status'] = 'interrupted'
        print('Stopped safely. Add --resume to continue.', flush=True)
    except BaseException as exc:
        status.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        status['this_session_seconds'] = time.monotonic() - started
        if started_run:
            write_json(a.output_dir / 'run_report.json', status)
        for s, handler in handlers.items():
            signal.signal(s, handler)
        lock.close()
    print('Status:', status['status'], 'Outputs:', a.output_dir, flush=True)
    return 0 if status['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
