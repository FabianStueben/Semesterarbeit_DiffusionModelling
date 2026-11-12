#!/usr/bin/env python3
"""Masked effusion inpainting with an EXISTING frozen AE + conditional diffusion.

Run in the normal CUDA training venv, NOT in Slicer. No training is performed.
Defaults use the 2014-2019 eight-mask experiment from scripts 7f/8c.
Also accepts the previous seven-mask export/checkpoint when BOTH paths are set.

The effusion channel is zeroed (when present); its mask controls editing instead.
This is masked DDIM with known-context projection, inspired by diffusion
inpainting; it is not a reproduction of the complete AutoDDPM/RePaint method.
Outside-mask preservation in the composite is ENFORCED, not model performance.
The supplied effusion segmentation localises the edit: residuals do not prove
independent anomaly detection or that the generated anatomy is correct.

Example:
  python -u Scripts/10b_inpaint_pericardial_effusion.py --patient IRM_17-0601
"""
import argparse
import csv
import hashlib
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
EXPERIMENT = 'combined_mask_effusion_2014_2019_v1'
ANATOMY = ('heart_myocardium', 'heart_atrium_left', 'heart_ventricle_left',
           'heart_atrium_right', 'heart_ventricle_right', 'aorta', 'pulmonary_artery')
SEEDS = [42, 123, 456]
EDIT_MARGIN_MM = 3.0
LATENT_HALO_VOXELS = 1  # Additional 4-mm halo at the 52^3 latent resolution.
BLEND_MM = 2.0         # Feather INSIDE the edit margin; outside stays identical.


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_write(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temporary.replace(path)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', type=Path, default=PROJECT / 'Pathological_Prepared')
    parser.add_argument('--patient', nargs='+', default=['IRM_17-0601'], help='Patient IDs, or all.')
    parser.add_argument('--latent-dir', type=Path, default=PROJECT / 'data/diffusion_inputs' / EXPERIMENT,
                        help='Prepared export containing manifest, scaling, and frozen_autoencoder; arrays are not re-exported.')
    parser.add_argument('--run-dir', type=Path, default=PROJECT / 'data/diffusion_training' / EXPERIMENT)
    parser.add_argument('--diffusion-checkpoint', type=Path, help='Default run-dir/best.pt, using saved inference/EMA weights.')
    parser.add_argument('--output-dir', type=Path, help='Default: a fresh timestamped folder under data/anomaly_evaluation/effusion_inpainting.')
    parser.add_argument('--effusion-mask', type=Path, help='Override the prepared-grid binary mask for ONE selected case.')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--edit-margin-mm', type=float, default=EDIT_MARGIN_MM)
    parser.add_argument('--latent-halo', type=int, default=LATENT_HALO_VOXELS)
    parser.add_argument('--blend-mm', type=float, default=BLEND_MM)
    parser.add_argument('--resample-rounds', type=int, default=1,
                        help='1: ordinary masked DDIM. 2-5: reverse/forward repeats per timestep for extra boundary harmonisation.')
    parser.add_argument('--check-inputs', action='store_true', help='Check files and image grids without loading neural networks.')
    args = parser.parse_args(argv)
    if (not all(math.isfinite(v) and v >= 0 for v in (args.edit_margin_mm, args.blend_mm))
            or not 0 <= args.latent_halo <= 5 or not 1 <= args.resample_rounds <= 5):
        parser.error('Margins must be finite/nonnegative, latent halo 0-5, resample rounds 1-5.')
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error('Seeds must be between 0 and 2**32-1.')
    args.seeds = list(dict.fromkeys(args.seeds))
    return args


def unique(paths, role, folder):
    found = sorted(set(p.resolve() for p in paths if p.is_file()))
    if len(found) != 1:
        raise ValueError(f'{folder}: expected ONE {role}; found {[str(p) for p in found]}')
    return found[0]


def discover(args):
    root = args.input_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    folders = [root] if list(root.glob('CT_*masked_normalized.nii*')) else sorted(p for p in root.iterdir() if p.is_dir())
    records = []
    for folder in folders:
        match = re.search(r'IRM[_-]\d{2}-\d{4}(?!\d)', folder.name, re.I)
        if not match:
            continue
        patient = match[0].upper().replace('IRM-', 'IRM_')
        if 'all' not in args.patient and patient not in args.patient:
            continue
        ct = unique(folder.glob('CT_*masked_normalized.nii*'), 'prepared normalized CT', folder)
        suffix = '_cardiac_208x208x208_1p0mm_masked_normalized'
        stem = re.sub(r'\.nii(?:\.gz)?$', '', ct.name)
        if not stem.startswith('CT_') or not stem.endswith(suffix):
            raise ValueError(f'Unexpected prepared CT filename: {ct.name}')
        scan = stem[3:-len(suffix)]
        if not scan.startswith(patient + '_') and scan != patient:
            raise ValueError(f'CT and folder patient IDs differ: {folder}')
        pericardium = unique(folder.glob('pericardium*.nii*'), 'pericardium mask', folder)

        def structure_path(name):
            names = [name + tail + ext for tail in ('_prepared_' + scan, '_cardiac_208x208x208_1p0mm', '')
                     for ext in ('.nii.gz', '.nii')]
            return unique([base / n for base in (folder, folder / 'heart_masks') for n in names], name, folder)

        effusion = args.effusion_mask.expanduser().resolve() if args.effusion_mask else structure_path('pericardial_effusion')
        if not effusion.is_file():
            raise FileNotFoundError(effusion)
        records.append(dict(patient=patient, ct=ct, pericardium=pericardium, effusion=effusion,
                            anatomy=[structure_path(n) for n in ANATOMY]))
    ids = [r['patient'] for r in records]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('No selected cases found, or duplicate patient folders.')
    if 'all' not in args.patient and set(args.patient) - set(ids):
        raise ValueError(f'Requested cases not found: {set(args.patient) - set(ids)}')
    if args.effusion_mask and len(records) != 1:
        raise ValueError('--effusion-mask requires one selected case.')
    return records


def read_case(record, args):
    import numpy as np
    import SimpleITK as sitk
    reference = sitk.ReadImage(str(record['ct']), sitk.sitkFloat32)
    if (reference.GetDimension() != 3 or reference.GetNumberOfComponentsPerPixel() != 1
            or reference.GetSize() != (208, 208, 208)
            or not np.allclose(reference.GetSpacing(), (1, 1, 1), rtol=0, atol=1e-5)):
        raise ValueError('Expected scalar 208^3 CT at 1 mm.')
    x = sitk.GetArrayFromImage(reference)
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 or x.max() == x.min():
        raise ValueError('Use the prepared, nonconstant CT normalized to [0,1], not the HU CT.')

    def mask_array(path, allow_empty=False):
        image = sitk.ReadImage(str(path))
        if (image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1
                or image.GetSize() != reference.GetSize()
                or any(not np.allclose(getattr(image, key)(), getattr(reference, key)(), rtol=0, atol=1e-4)
                       for key in ('GetSpacing', 'GetOrigin', 'GetDirection'))):
            raise ValueError(f'Mask is not on the prepared CT grid: {path}')
        values = sitk.GetArrayFromImage(image)
        if not np.isin(values, [0, 1]).all() or (not allow_empty and not values.any()):
            raise ValueError(f'Expected a binary mask: {path}')
        return values.astype(bool)

    p = mask_array(record['pericardium'])
    e = mask_array(record['effusion'], allow_empty=True)
    anatomy = [mask_array(path) for path in record['anatomy']]
    pimage = sitk.GetImageFromArray(p.astype(np.uint8)); pimage.CopyInformation(reference)
    support = sitk.GetArrayFromImage(sitk.BinaryDilate(pimage, [3, 3, 3])) > 0
    usable = e & support
    if e.any() and not usable.any():
        raise ValueError('Effusion lies entirely outside the prepared pericardium + 3-mm buffer. Recheck preparation/mask.')
    eimage = sitk.GetImageFromArray(usable.astype(np.uint8)); eimage.CopyInformation(reference)
    if usable.any():
        distance = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(
            eimage, insideIsPositive=False, squaredDistance=False, useImageSpacing=True))
        edit = (distance <= args.edit_margin_mm) & support
    else:
        edit = np.zeros_like(e)
    fill_region = p & ~edit
    if not fill_region.any():
        raise ValueError('The edit covers the entire pericardium; no reliable local context remains.')
    # A neutral fill is ONLY used to erase pathology before encoding context.
    # The final edited CT comes from diffusion, not from this constant.
    fill = float(np.median(x[fill_region]))
    context = np.where(edit, fill, x).astype(np.float32)
    blend = edit.astype(np.float32)
    if args.blend_mm > 0 and edit.any():
        image = sitk.GetImageFromArray(edit.astype(np.uint8)); image.CopyInformation(reference)
        inside_distance = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(
            image, insideIsPositive=True, squaredDistance=False, useImageSpacing=True))
        blend = np.clip(inside_distance / args.blend_mm, 0, 1).astype(np.float32) * edit
        # Feather the added margin, never mix the original effusion back in.
        blend[usable] = 1.
    condition = np.stack([a.reshape(52, 4, 52, 4, 52, 4).mean(axis=(1, 3, 5), dtype=np.float32)
                          for a in anatomy])
    notes = dict(effusion_voxels=int(e.sum()), effusion_voxels_in_prepared_support=int(usable.sum()),
                 excluded_effusion_voxels=int((e & ~support).sum()), edit_voxels=int(edit.sum()),
                 neutral_context_fill=fill, effusion_volume_ml=float(e.sum() / 1000),
                 effusion_outside_pericardium_voxels=int((e & ~p).sum()))
    return reference, x, p, e, edit, blend, context, condition, notes


def load_models(args):
    import torch
    from generative.networks.nets import AutoencoderKL, DiffusionModelUNet
    root = args.latent_dir.expanduser().resolve()
    manifest_bytes = (root / 'conditioned_manifest.json').read_bytes()
    scaling_bytes = (root / 'latent_scaling.json').read_bytes()
    manifest, scaling = json.loads(manifest_bytes), json.loads(scaling_bytes)
    structures = manifest.get('structures')
    if (manifest.get('status') != 'complete' or manifest.get('stored_values') != 'raw_unscaled'
            or manifest.get('encoding') != 'latent_mean'
            or structures not in (list(ANATOMY), [*ANATOMY, 'pericardial_effusion'])):
        raise ValueError('Expected a complete seven/eight-mask latent export with the established channel order.')
    factor = float(scaling['scale_factor'])
    if (not math.isfinite(factor) or factor <= 0
            or scaling.get('scale_applied_to_saved_arrays') is not False
            or scaling.get('mean_subtracted') is not False
            or scaling.get('checkpoint_sha256') != manifest['checkpoint_sha256']
            or scaling.get('preparation_signature') != manifest['preparation_signature']
            or not math.isclose(factor * scaling['training_std'], 1, rel_tol=1e-5)):
        raise ValueError('Invalid latent scaling provenance.')
    ae_path = (root / manifest['checkpoint_relative']).resolve()
    if root not in ae_path.parents or sha(ae_path) != manifest['checkpoint_sha256']:
        raise ValueError('Frozen AE path/checksum differs from this export.')
    checkpoint = (args.diffusion_checkpoint or args.run_dir / 'best.pt').expanduser().resolve()
    # Only load your own trusted checkpoints: they contain Python training state.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    signature = hashlib.sha256(manifest_bytes + scaling_bytes).hexdigest()
    if (saved['autoencoder_sha256'] != manifest['checkpoint_sha256']
            or saved['core_config']['latent_export_signature'] != signature
            or not math.isclose(saved['scale_factor'], factor, rel_tol=1e-7)
            or saved.get('structures') != structures
            or tuple(saved['latent_shape']) != (4, 52, 52, 52)
            or saved.get('conditioning_method') != 'channel_concatenation'
            or saved['model_config']['in_channels'] != 4 + len(structures)
            or saved['model_config']['out_channels'] != 4):
        raise ValueError('Diffusion checkpoint, export, architecture, and scaling do not match.')
    schedule = saved['scheduler_config']
    if (schedule.get('num_train_timesteps') != 1000 or schedule.get('prediction_type') != 'epsilon'
            or schedule.get('clip_sample') is not False):
        raise ValueError('Expected the existing unclipped 1000-timestep epsilon schedule.')
    ae_saved = torch.load(ae_path, map_location='cpu', weights_only=False)
    ae = AutoencoderKL(**ae_saved['model_config'])
    ae.load_state_dict(ae_saved['model_state_dict'], strict=True)
    model = DiffusionModelUNet(**saved['model_config'])
    model.load_state_dict(saved['model_state_dict'], strict=True)
    info = dict(diffusion_checkpoint=str(checkpoint), diffusion_sha256=sha(checkpoint),
                autoencoder_checkpoint=str(ae_path), autoencoder_sha256=manifest['checkpoint_sha256'],
                epoch=saved['training_state']['completed_epochs'],
                weights=saved.get('weights_for_inference', 'model_state_dict'), scale_factor=factor,
                structures=structures, scheduler_config=schedule, amp=bool(saved['core_config']['amp']),
                latent_export_signature=signature)
    cohorts = {g: {r['patient'] for r in rows} for g, rows in manifest['splits'].items()}
    del saved, ae_saved
    return ae.to('cuda').eval().requires_grad_(False), model.to('cuda').eval().requires_grad_(False), info, cohorts


def inpaint_latent(model, sampler, context, condition, edit_mask, seed, amp, rounds=1, progress=True, step_callback=None):
    """Generate edited latent voxels; project known context at every noise level.

    context is the scaled AE mean of the CT with its edit region ERASED.
    edit_mask is binary [1,1,D,H,W]; condition contains clean anatomical masks.
    At t=999 the editable region starts from Gaussian noise, not the patient.
    """
    import torch
    device = context.device
    generator = torch.Generator(device=device).manual_seed(seed)
    def noise():
        return torch.randn(context.shape, device=device, dtype=torch.float32, generator=generator)
    known_noise = noise()
    chain = [int(t) for t in sampler.timesteps]
    if chain != list(range(999, -1, -1)):
        raise ValueError('Use the full consecutive 1000-step DDIM grid.')
    if float(sampler.alphas_cumprod[-1]) > 1e-3:
        raise ValueError('Terminal schedule is not close enough to Gaussian noise for this initialization.')
    def known(t):
        if t < 0:
            return context
        levels = torch.full((context.shape[0],), t, device=device, dtype=torch.long)
        return sampler.add_noise(original_samples=context, noise=known_noise, timesteps=levels).float()
    def project(value, t):
        return torch.where(edit_mask, value, known(t))
    current = project(noise(), 999)
    iterator = chain
    plain_progress = False
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(chain, desc=f'Inpainting seed {seed}')
        except ImportError:
            plain_progress = True
    for step in iterator:
        if plain_progress and (step == 999 or step % 100 == 0):
            print(f'Inpainting seed {seed}: timestep {step}/999', flush=True)
        level = torch.full((context.shape[0],), step, device=device, dtype=torch.long)
        for repeat in range(rounds if step > 0 else 1):
            current = project(current, step)
            with torch.amp.autocast(device.type, enabled=amp):
                prediction = model(torch.cat((current, condition), dim=1), timesteps=level)
            current, _ = sampler.step(prediction.float(), step, current.float(), eta=0.)
            current = project(current.float(), step - 1)
            if step > 0 and repeat + 1 < rounds:
                # Forward diffusion from t-1 back to t, before another reverse step.
                ratio = (sampler.alphas_cumprod[step] / sampler.alphas_cumprod[step - 1]).to(device)
                current = ratio.sqrt() * current + (1 - ratio).clamp_min(0).sqrt() * noise()
            if step_callback is not None:
                step_callback(step, repeat)
    if not torch.isfinite(current).all():
        raise ValueError('Non-finite generated latent.')
    return current


def main(argv=None):
    args = arguments(argv)
    import numpy as np
    import SimpleITK as sitk
    records = discover(args)
    for record in records:
        *_, notes = read_case(record, args)
        print(f"INPUT OK: {record['patient']}; effusion {notes['effusion_volume_ml']:.1f} mL; edit {notes['edit_voxels']} voxels", flush=True)
        if notes['excluded_effusion_voxels']:
            print(f"  WARNING: {notes['excluded_effusion_voxels']} effusion voxels lie outside prepared support and cannot be reconstructed here.", flush=True)
    if args.check_inputs:
        print('CT/mask input checks passed. No models loaded and no outputs written.')
        return
    import torch
    import torch.nn.functional as F
    from generative.networks.schedulers import DDIMScheduler
    if not torch.cuda.is_available():
        raise RuntimeError('Run in your CUDA training venv with the NVIDIA GPU available.')
    ae, model, info, cohorts = load_models(args)
    output = (args.output_dir or PROJECT / 'data/anomaly_evaluation/effusion_inpainting' /
              datetime.now().strftime('%Y%m%d_%H%M%S_%f')).expanduser().resolve()
    input_root = args.input_dir.expanduser().resolve()
    if output == input_root or input_root in output.parents or output in input_root.parents:
        raise ValueError('Choose an output directory separate from the prepared input tree.')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is not empty. Choose a new --output-dir.')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = dict(status='running', purpose='segmentation_guided_effusion_inpainting_experiment', **info,
                  input_dir=str(input_root), seeds=args.seeds, edit_margin_mm=args.edit_margin_mm,
                  latent_halo_voxels=args.latent_halo, blend_mm=args.blend_mm,
                  noise_start=999, reverse_steps_per_seed=1000, resample_rounds=args.resample_rounds,
                  effusion_condition='zero everywhere when channel exists',
                  context='encode CT after erasing edit region with median of unedited cardiac intensities',
                  outside_composite='copied exactly from input; preservation is enforced',
                  interpretation='Mask-guided editing, not independent detection; generated tissue is not healthy ground truth.',
                  completed_cases=[])
    json_write(output / 'run_report.json', report)
    print(f"Frozen diffusion epoch {info['epoch']} ({info['weights']}); {len(info['structures'])} conditioning masks; scale {info['scale_factor']:.6f}", flush=True)
    rows = []
    def encode(values):
        tensor = torch.from_numpy(np.ascontiguousarray(values))[None, None].to('cuda')
        with torch.amp.autocast('cuda', enabled=info['amp']):
            mean, _ = ae.encode(tensor)
        latent = mean.float() * info['scale_factor']
        if tuple(latent.shape) != (1, 4, 52, 52, 52) or not torch.isfinite(latent).all():
            raise ValueError('Unexpected/non-finite encoded latent.')
        return latent
    def decode(latent):
        with torch.amp.autocast('cuda', enabled=info['amp']):
            values = ae.decode(latent / info['scale_factor'])[0, 0].float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('Non-finite decoded CT.')
        return values
    try:
        with torch.inference_mode():
            for record in records:
                ct, x, p, effusion, edit, blend, context, condition, notes = read_case(record, args)
                folder = output / record['patient']; folder.mkdir()
                def write(values, name, binary=False):
                    image = sitk.GetImageFromArray(values.astype(np.uint8 if binary else np.float32))
                    image.CopyInformation(ct)
                    sitk.WriteImage(image, str(folder / name), True)
                write(x, 'original_normalized.nii.gz')
                write(p, 'pericardium.nii.gz', True)
                write(effusion, 'effusion_mask.nii.gz', True)
                write(edit, 'edit_mask_with_margin.nii.gz', True)
                write(blend, 'edit_blend_weight.nii.gz')
                write(context, 'context_input_mask_erased.nii.gz')
                baseline = decode(encode(x))
                write(baseline, 'autoencoder_only_reconstruction.nii.gz')
                write(np.abs(baseline - x) * p, 'autoencoder_only_error_pericardium.nii.gz')
                source_files = [record['ct'], record['pericardium'], record['effusion'], *record['anatomy']]
                case = dict(**notes, patient=record['patient'],
                            export_memberships=[g for g, ids in cohorts.items() if record['patient'] in ids],
                            sources=[dict(path=str(path), sha256=sha(path)) for path in source_files],
                            status='running')
                json_write(folder / 'case.json', case)
                if not edit.any():
                    # Empty effusion is valid; no invented region or unnecessary generation.
                    write(x, 'mean_reconstruction.nii.gz')
                    write(np.zeros_like(x), 'mean_absolute_error_pericardium.nii.gz')
                    case['status'] = 'skipped_empty_effusion'; json_write(folder / 'case.json', case)
                    report['completed_cases'].append(record['patient'])
                    json_write(output / 'run_report.json', report)
                    print(f"{record['patient']}: empty effusion mask; original copied unchanged.", flush=True)
                    continue
                z_context = encode(context)
                mask_tensor = torch.from_numpy(edit.astype(np.float32))[None, None].to('cuda')
                latent_edit = F.max_pool3d(mask_tensor, kernel_size=4, stride=4)
                if args.latent_halo:
                    halo = args.latent_halo
                    latent_edit = F.max_pool3d(latent_edit, kernel_size=2*halo+1, stride=1, padding=halo)
                latent_edit = latent_edit > 0
                case['edited_latent_fraction'] = float(latent_edit.float().mean())
                if len(info['structures']) == 8:
                    condition = np.concatenate((condition, np.zeros((1, 52, 52, 52), dtype=np.float32)))
                conditioning = torch.from_numpy(np.ascontiguousarray(condition))[None].to('cuda')
                mean, raw_mean, errors, m2 = [np.zeros_like(x) for _ in range(4)]
                for n, seed in enumerate(args.seeds, 1):
                    sampler = DDIMScheduler(**info['scheduler_config']); sampler.set_timesteps(1000)
                    actual_seed = (seed + int(hashlib.sha256(record['patient'].encode()).hexdigest()[:8], 16)) % 2**32
                    generated = inpaint_latent(model, sampler, z_context, conditioning, latent_edit,
                                               actual_seed, info['amp'], args.resample_rounds)
                    raw = decode(generated)
                    composite = x.copy()
                    composite[edit] = ((1 - blend[edit]) * x[edit] + blend[edit] * raw[edit])
                    if not np.array_equal(composite[~edit], x[~edit]):
                        raise AssertionError('Outside-mask composite preservation failed.')
                    error = np.abs(composite - x)
                    write(raw, f'seed_{seed}_raw_model_reconstruction.nii.gz')
                    write(composite, f'seed_{seed}_reconstruction.nii.gz')
                    write(error * p, f'seed_{seed}_error_pericardium.nii.gz')
                    delta = composite - mean
                    mean += delta / n; m2 += delta * (composite - mean)
                    raw_mean += (raw - raw_mean) / n
                    errors += (error - errors) / n
                    outside = p & ~edit
                    row = dict(patient=record['patient'], seed=seed, actual_seed=actual_seed,
                               effusion_volume_ml=notes['effusion_volume_ml'],
                               edited_latent_fraction=case['edited_latent_fraction'],
                               change_mae_effusion=float(error[effusion].mean()) if effusion.any() else None,
                               change_mae_edit=float(error[edit].mean()),
                               raw_model_mae_unedited_cardiac=float(np.abs(raw - x)[outside].mean()) if outside.any() else None,
                               composite_max_change_outside_edit=float(error[~edit].max()) if (~edit).any() else None)
                    rows.append(row)
                    print(f"{record['patient']} seed {seed}: change inside edit={row['change_mae_edit']:.6f}; outside composite=0 (enforced)", flush=True)
                # Write known pixels explicitly to avoid roundoff in accumulated averages.
                mean[~edit] = x[~edit]
                write(mean, 'mean_reconstruction.nii.gz')
                write(raw_mean, 'mean_raw_model_reconstruction.nii.gz')
                write(errors * p, 'mean_absolute_error_pericardium.nii.gz')
                write(errors * edit, 'mean_absolute_error_edit_region.nii.gz')
                write(np.abs(raw_mean - x) * p, 'raw_model_error_pericardium.nii.gz')
                write(np.sqrt(np.maximum(m2 / len(args.seeds), 0)), 'seed_variability_std.nii.gz')
                case['status'] = 'complete'; json_write(folder / 'case.json', case)
                report['completed_cases'].append(record['patient'])
                json_write(output / 'run_report.json', report)
                del z_context, generated, conditioning, latent_edit
        report['status'] = 'complete'
    except BaseException as exc:
        report['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report['runtime_seconds'] = time.monotonic() - started
        json_write(output / 'run_report.json', report)
        if rows:
            with (output / 'metrics.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f'Finished. Outputs: {output}', flush=True)
    print('Compare original, mean_reconstruction, and individual seeds. Use mean_raw_model_reconstruction to inspect uncomposited model behaviour.')


if __name__ == '__main__':
    main()
