#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 9_check_latents_and_sampling.py
"""Check one training latent and compare best diffusion samples. No training.

Run from the existing project/environment:
python -u Scripts/06a_check_latents_and_sampling.py
Stored latent means are raw: decode directly, without dividing by scale.
Diffusion samples use LatentDiffusionInferer, which reverses scaling internally.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--latent-dir', type=Path, default=PROJECT / 'Healthy_Latents')
    p.add_argument('--run-dir', type=Path, default=PROJECT / 'data/diffusion_training/healthy_ldm_pilot')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--autoencoder', type=Path)
    p.add_argument('--patient', help='Optional training patient ID; otherwise first training record.')
    p.add_argument('--steps', nargs='+', type=int, default=[100, 200, 500])
    p.add_argument('--seeds', nargs='+', type=int, default=[20042, 123, 456])
    p.add_argument('--roundtrip-only', action='store_true')
    args = p.parse_args()
    if any(s < 1 or s > 1000 for s in args.steps):
        p.error('--steps must be between 1 and 1000.')
    if any(s < 0 or s >= 2**32 for s in args.seeds):
        p.error('--seeds must be between 0 and 2**32-1.')

    import numpy as np
    import SimpleITK as sitk
    import torch
    from generative.networks.nets import AutoencoderKL, DiffusionModelUNet
    from generative.networks.schedulers import DDIMScheduler
    from generative.inferers import LatentDiffusionInferer

    if not torch.cuda.is_available():
        raise RuntimeError('This diagnostic requires the existing CUDA environment.')
    root = args.latent_dir.expanduser().resolve()
    manifest_path = root / 'latent_manifest.json'
    scaling_path = root / 'latent_scaling.json'
    manifest = json.loads(manifest_path.read_text())
    scaling = json.loads(scaling_path.read_text())
    if (manifest['status'] != 'complete' or manifest['encoding'] != 'latent_mean'
            or manifest['stored_values'] != 'raw_unscaled'):
        raise ValueError('Expected completed export of raw latent means.')
    factor = float(scaling['scale_factor'])
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Invalid scale factor.')
    for key in ('checkpoint_sha256', 'dataset_fingerprint'):
        if scaling[key] != manifest[key]:
            raise ValueError(f'Scaling and manifest disagree: {key}')
    ae_path = (args.autoencoder or Path(manifest['checkpoint'])).expanduser().resolve()
    if digest(ae_path) != manifest['checkpoint_sha256']:
        raise ValueError('Autoencoder differs from the latent export checkpoint.')
    # Load only trusted checkpoints produced by your own training scripts.
    saved_ae = torch.load(ae_path, map_location='cpu', weights_only=False)
    ae = AutoencoderKL(**saved_ae['model_config']).eval().to('cuda')
    ae.load_state_dict(saved_ae['model_state_dict'], strict=True)
    ae.requires_grad_(False)
    records = manifest['splits']['train']
    if args.patient:
        records = [r for r in records if r['patient'] == args.patient]
    if not records:
        raise ValueError('No matching training patient.')
    record = records[0]
    output = (args.output_dir or args.run_dir / 'diagnostics_best').expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output folder is not empty. Use a new --output-dir.')
    output.mkdir(parents=True, exist_ok=True)
    data_root = (args.data_dir or Path(manifest['data_root'])).expanduser().resolve()
    ct = sitk.ReadImage(str(data_root / record['ct']), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(data_root / record['mask']))
    for getter in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'):
        if not np.allclose(getattr(ct, getter)(), getattr(mask, getter)()):
            raise ValueError('CT/mask geometry mismatch.')
    if tuple(ct.GetSize()) != (208, 208, 208) or not np.allclose(ct.GetSpacing(), (1, 1, 1)):
        raise ValueError('Expected full 208 cubed CT with 1 mm spacing.')
    original = sitk.GetArrayFromImage(ct)
    foreground = sitk.GetArrayFromImage(mask) > 0
    if not foreground.any() or not np.isfinite(original).all() or original.min() < -1e-5 or original.max() > 1.00001:
        raise ValueError('Invalid CT intensity or empty foreground mask.')
    latent_path = root / record['latent']
    if digest(latent_path) != record['latent_sha256']:
        raise ValueError('Exported latent checksum differs from manifest.')
    raw = np.load(latent_path, allow_pickle=False)
    shape = tuple(manifest['latent_shape_czyx'])
    if raw.shape != shape or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError('Invalid exported latent.')
    amp = bool(manifest.get('amp', True))
    x = torch.from_numpy(original.copy())[None, None].to('cuda')
    z = torch.from_numpy(raw.copy())[None].to('cuda')
    def array(t):
        return t.detach().float().cpu().numpy()[0, 0]
    def write(values, path, reference=None):
        if values.shape != original.shape or not np.isfinite(values).all():
            raise ValueError('Invalid decoded volume.')
        image = sitk.GetImageFromArray(values.astype(np.float32))
        if reference is not None:
            image.CopyInformation(reference)
        else:
            image.SetSpacing(tuple(manifest['spacing_mm']))
        sitk.WriteImage(image, str(path))
    print(f'Decoding training patient {record["patient"]}...', flush=True)
    with torch.inference_mode(), torch.amp.autocast('cuda', enabled=amp):
        fresh, _ = ae.encode(x)
        decoded_saved = array(ae.decode(z))
        decoded_fresh = array(ae.decode(fresh))
        decoded_scaled = array(ae.decode((z * factor) / factor))
    latent_diff = fresh.float().cpu().numpy()[0] - raw
    delta = decoded_saved - decoded_fresh
    error = decoded_saved - original
    report = {
        'patient': record['patient'], 'autoencoder_checkpoint': str(ae_path),
        'scale_factor': factor, 'latent_saved_vs_fresh_mae': float(np.abs(latent_diff).mean()),
        'latent_saved_vs_fresh_max_error': float(np.abs(latent_diff).max()),
        'decoded_saved_vs_fresh_mae': float(np.abs(delta).mean()),
        'decoded_saved_vs_fresh_max_error': float(np.abs(delta).max()),
        'scaled_roundtrip_decoded_mae': float(np.abs(decoded_scaled - decoded_saved).mean()),
        'cardiac_mae_to_ct': float(np.abs(error[foreground]).mean()),
        'cardiac_rmse_to_ct': float(np.sqrt(np.mean(error[foreground] ** 2))),
        'note': 'Small floating point differences are possible. Inspect anatomy as well as errors.',
    }
    rt = output / 'latent_roundtrip'
    rt.mkdir()
    for name, values in [('original_normalized', original), ('decoded_saved_latent', decoded_saved),
                         ('decoded_fresh_latent', decoded_fresh), ('absolute_error_to_original', np.abs(error)),
                         ('difference_saved_vs_fresh', np.abs(delta))]:
        write(values, rt / f'{name}.nii.gz', ct)
    (rt / 'metrics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    del x, z, fresh
    if args.roundtrip_only:
        print(f'Outputs: {output}', flush=True)
        return

    checkpoint_path = args.run_dir.expanduser().resolve() / 'best.pt'
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    signature = hashlib.sha256(manifest_path.read_bytes() + scaling_path.read_bytes()).hexdigest()
    if (saved['autoencoder_sha256'] != manifest['checkpoint_sha256']
            or saved['core_config']['latent_export_signature'] != signature
            or not np.isclose(saved['scale_factor'], factor, rtol=1e-7)
            or tuple(saved['latent_shape']) != shape):
        raise ValueError('Diffusion checkpoint and latent export are inconsistent.')
    model = DiffusionModelUNet(**saved['model_config']).eval().to('cuda')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.requires_grad_(False)
    epoch = saved['training_state']['completed_epochs']
    print(f'Sampling diffusion best.pt (saved epoch {epoch})...', flush=True)
    samples = output / 'sampling_comparison'
    samples.mkdir()
    results = []
    for seed in dict.fromkeys(args.seeds):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            noise = torch.randn((1, *shape), device='cuda')
            noise_hash = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
            for steps in dict.fromkeys(args.steps):
                sampler = DDIMScheduler(**saved['scheduler_config'])
                sampler.set_timesteps(num_inference_steps=steps)
                inferer = LatentDiffusionInferer(scheduler=sampler, scale_factor=factor)
                start = time.monotonic()
                print(f'Seed {seed}; {steps} DDIM steps', flush=True)
                with torch.amp.autocast('cuda', enabled=bool(saved['core_config']['amp'])):
                    volume = inferer.sample(input_noise=noise.clone(), autoencoder_model=ae,
                                           diffusion_model=model, scheduler=sampler, verbose=True)
                values = array(volume)
                name = f'seed_{seed}_steps_{steps}.nii.gz'
                write(values, samples / name)
                results.append(dict(file=name, seed=seed, steps=steps, initial_noise_sha256=noise_hash,
                                    min=float(values.min()), max=float(values.max()),
                                    elapsed_seconds=time.monotonic() - start))
                del volume
    (output / 'sampling_report.json').write_text(json.dumps(dict(
        checkpoint=str(checkpoint_path), checkpoint_sha256=digest(checkpoint_path), epoch=epoch,
        scale_factor=factor, samples=results,
        note='Synthetic scans have neutral geometry. No patient-specific ground truth exists for these samples.'
    ), indent=2))
    print(f'Finished. Outputs: {output}', flush=True)

if __name__ == '__main__':
    main()
