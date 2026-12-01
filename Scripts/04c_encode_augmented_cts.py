#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 7b_encode_augmented_cts.py
"""Encode augmented training CTs using the SAME frozen AutoencoderKL.

Default outputs: Healthy_Latents/augmented_train/*.npy and
Healthy_Latents/augmented_latent_manifest.json. Original latents, manifests,
scaling, validation and test patients are unchanged. Stored means are float32,
raw/unscaled [4,52,52,52]. No training or sampling of the latent distribution.
This is an additional training export, not a replacement patient split.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, value):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)

def inside(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f'Unsafe or missing source: {relative}')
    return path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--latent-dir', type=Path, default=PROJECT / 'Healthy_Latents')
    p.add_argument('--augmentation-dir', type=Path, default=PROJECT / 'Healthy_Augmented_Train')
    p.add_argument('--autoencoder', type=Path, help='Default: checkpoint in original latent manifest; hash must match.')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    args = p.parse_args()
    import numpy as np
    import SimpleITK as sitk
    import torch
    from generative.networks.nets import AutoencoderKL

    root, augmented = args.latent_dir.expanduser().resolve(), args.augmentation_dir.expanduser().resolve()
    original_path, scaling_path = root / 'latent_manifest.json', root / 'latent_scaling.json'
    augmentation_path = augmented / 'augmentation_manifest.json'
    original, scaling, augmentation = [json.loads(path.read_text()) for path in (original_path,scaling_path,augmentation_path)]
    if original.get('status') != 'complete' or original.get('stored_values') != 'raw_unscaled':
        raise ValueError('Expected completed original raw latent export.')
    if augmentation.get('status') != 'complete' or augmentation.get('smoke_test'):
        raise ValueError('Use the completed FULL augmentation run, not Healthy_Augmented_Smoke.')
    if augmentation['source_manifest_sha256'] != sha(original_path):
        raise ValueError('Augmentation was made from a different original latent manifest.')
    for key in ('checkpoint_sha256','dataset_fingerprint'):
        if augmentation[key] != original[key] or scaling[key] != original[key]:
            raise ValueError(f'Export provenance mismatch: {key}')
    if (scaling.get('scale_applied_to_saved_arrays') is not False
            or scaling.get('mean_subtracted') is not False
            or not np.isfinite(scaling['scale_factor']) or scaling['scale_factor'] <= 0):
        raise ValueError('Expected valid original scaling for raw arrays without mean subtraction.')
    ae_path = (args.autoencoder or Path(original['checkpoint'])).expanduser().resolve()
    if sha(ae_path) != original['checkpoint_sha256']:
        raise ValueError('Autoencoder checkpoint differs from original latent encoder.')
    train = {(r['patient'],r['ct'],r['mask']) for r in original['splits']['train']}
    patients = {r['patient'] for r in original['splits']['train']}
    heldout = {r['patient'] for k in ('validation','test') for r in original['splits'][k]}
    if patients & heldout:
        raise ValueError('Original patient split overlap.')
    records = augmentation['augmented_train']
    if not records:
        raise ValueError('No augmented CTs.')
    seen = set()
    for r in records:
        if (r['patient'],r['source_ct'],r['source_mask']) not in train or r['patient'] in heldout or r['split'] != 'train':
            raise ValueError('Augmented record is not from an original training scan.')
        if r['ct'] in seen:
            raise ValueError('Duplicate augmented source.')
        seen.add(r['ct'])
    folder, manifest_path = root / 'augmented_train', root / 'augmented_latent_manifest.json'
    if manifest_path.exists() or (folder.exists() and any(folder.iterdir())):
        raise ValueError('Augmented latent outputs already exist. They will not be overwritten.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; activate your existing training environment.')
    # Trust only checkpoints from your own training pipeline.
    saved = torch.load(ae_path,map_location='cpu',weights_only=False)
    model = AutoencoderKL(**saved['model_config'])
    model.load_state_dict(saved['model_state_dict'],strict=True)
    model.to(args.device).eval().requires_grad_(False)
    del saved
    torch.backends.cudnn.benchmark = False
    use_amp = args.device == 'cuda' and bool(original.get('amp',True))
    shape = tuple(original['latent_shape_czyx'])
    folder.mkdir(parents=True,exist_ok=True)
    report = dict(format_version=1,status='in_progress',scope='additional_training_latents_only',
                  original_manifest_sha256=sha(original_path),original_scaling_sha256=sha(scaling_path),
                  augmentation_manifest_sha256=sha(augmentation_path),augmentation_dir=str(augmented),
                  checkpoint=str(ae_path),checkpoint_sha256=original['checkpoint_sha256'],
                  dataset_fingerprint=original['dataset_fingerprint'],encoding='latent_mean',
                  stored_values='raw_unscaled',storage_dtype='float32',latent_shape_czyx=list(shape),
                  scale_factor=scaling['scale_factor'],scaling_estimated_from='original_training_patients_unchanged',
                  device=args.device,amp=use_amp,train=[],
                  note='Merge with original training records only; do not create new patient splits.')
    write_json(manifest_path,report)
    started = time.monotonic()
    print(f'Frozen checkpoint: {ae_path}\nAdditional training CTs: {len(records)}\nScale factor unchanged: {scaling["scale_factor"]:.6f}',flush=True)
    with torch.inference_mode():
        for i,r in enumerate(records,1):
            ct_path, mask_path = inside(augmented,r['ct']),inside(augmented,r['mask'])
            if sha(ct_path) != r['ct_sha256'] or sha(mask_path) != r['mask_sha256']:
                raise ValueError('Augmented CT/mask checksum differs from augmentation manifest.')
            ct,mask = sitk.ReadImage(str(ct_path),sitk.sitkFloat32),sitk.ReadImage(str(mask_path))
            if any(im.GetDimension()!=3 or im.GetNumberOfComponentsPerPixel()!=1 for im in (ct,mask)):
                raise ValueError('Expected scalar 3D CT and mask.')
            if list(ct.GetSize()) != original['input_size_xyz'] or not np.allclose(ct.GetSpacing(),original['spacing_mm']):
                raise ValueError('Augmented grid differs from original training grid.')
            for getter in ('GetSize','GetSpacing','GetOrigin','GetDirection'):
                if not np.allclose(getattr(ct,getter)(),getattr(mask,getter)(),rtol=0,atol=1e-5):
                    raise ValueError('CT/mask geometry mismatch.')
            values,labels = sitk.GetArrayFromImage(ct),sitk.GetArrayFromImage(mask)
            if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError('CT must be finite and normalized to [0,1].')
            if not np.isin(labels,(0,1)).all() or not labels.any():
                raise ValueError('Expected nonempty binary mask.')
            x = torch.from_numpy(np.ascontiguousarray(values))[None,None].to(args.device)
            with torch.amp.autocast(args.device,enabled=use_amp):
                mu,_ = model.encode(x)
            latent = np.ascontiguousarray(mu[0].float().cpu().numpy())
            if latent.shape != shape or not np.isfinite(latent).all():
                raise ValueError('Encoded latent shape/values are invalid.')
            name = Path(r['ct']).parent.name + '_latent_mu.npy'
            path = folder / name
            if path.exists():
                raise ValueError(f'Output filename collision: {path}')
            temp = path.with_suffix('.npy.tmp')
            with temp.open('wb') as f:
                np.save(f,latent,allow_pickle=False)
            temp.replace(path)
            report['train'].append(dict(patient=r['patient'],variant=r['variant'],split='train',
                                        ct=r['ct'],mask=r['mask'],source_ct=r['source_ct'],
                                        latent=str(path.relative_to(root)),latent_sha256=sha(path),
                                        shape_czyx=list(shape),ct_origin_xyz=list(ct.GetOrigin()),
                                        ct_direction=list(ct.GetDirection()),ct_spacing_xyz=list(ct.GetSpacing()),
                                        ct_size_xyz=list(ct.GetSize())))
            write_json(manifest_path,report)
            print(f'[{i}/{len(records)}] {path.name}',flush=True)
            del x,mu
    report.update(status='complete',completed_scans=len(records),runtime_minutes=(time.monotonic()-started)/60)
    write_json(manifest_path,report)
    print(f'Finished: {len(records)} new latents; {len(original["splits"]["train"])+len(records)} total training samples.\nManifest: {manifest_path}',flush=True)
    print('Original train/validation/test latents and scale factor are unchanged. '
          'Script 8 still needs to be updated to load this additional manifest.',flush=True)

if __name__ == '__main__':
    main()
