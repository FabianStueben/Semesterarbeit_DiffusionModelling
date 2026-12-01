#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 9a_reconstruct_patient_ct.py
"""Patient-specific partial-noising / FULL reverse DDIM baseline on validation CTs.

Uses the existing 8a best.pt and the same frozen AE/export/scale. No training.
Default: first validation CT; start levels 50/150/250 and three seeds. --limit 0
runs all validation CTs. Does NOT evaluate test patients or label pathology.
Residuals are reconstruction differences, not calibrated anomaly probabilities.
This is an unconditioned latent-diffusion reconstruction baseline, not the
separate conditioned cDDPM architecture from the literature.
Dependencies: existing torch CUDA, monai-generative, SimpleITK, numpy, tqdm.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

PROJECT=Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
EXPERIMENT='combined_ldm_v1'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False));temp.replace(path)

def source(root,relative):
    path=(root/relative).resolve()
    if root not in path.parents or not path.is_file():raise ValueError(f'Unsafe/missing source: {relative}')
    return path

def chain_timesteps(timesteps,requested):
    selected=[int(t) for t in timesteps if int(t)<=requested]
    if not selected or selected[-1]!=0 or any(b>=a for a,b in zip(selected,selected[1:])):
        raise ValueError('Expected a strictly descending DDIM grid ending at zero.')
    return selected

def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=PROJECT/'data/diffusion_training'/EXPERIMENT)
    p.add_argument('--latent-dir',type=Path,default=PROJECT/'data/diffusion_inputs'/EXPERIMENT/'latents')
    p.add_argument('--output-dir',type=Path,default=PROJECT/'data/anomaly_development'/f'{EXPERIMENT}_validation')
    p.add_argument('--diffusion-checkpoint',type=Path,help='Default: run-dir/best.pt.')
    p.add_argument('--autoencoder',type=Path,help='Override frozen AE location; SHA256 must match.')
    p.add_argument('--data-dir',type=Path,help='Override CT root recorded in original export.')
    p.add_argument('--patient',help='Optional patient ID, from validation split only.')
    p.add_argument('--limit',type=int,default=1,help='Validation scans; 0 means all. Default 1 for inspection.')
    p.add_argument('--noise-levels',type=int,nargs='+',default=[50,150,250])
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,456])
    p.add_argument('--sampling-steps',type=int,default=1000,help='Full scheduler grid resolution; only tail up to chosen level is run.')
    a=p.parse_args(argv)
    if a.limit<0 or not 1<=a.sampling_steps<=1000 or any(not 1<=t<1000 for t in a.noise_levels):
        p.error('Invalid scan count, noise levels or sampler grid resolution.')
    if any(not 0<=s<2**32 for s in a.seeds):p.error('Seeds must be between 0 and 2**32-1.')
    return a

def main():
    a=arguments()
    import numpy as np
    import SimpleITK as sitk
    import torch
    from tqdm import tqdm
    from generative.networks.nets import AutoencoderKL,DiffusionModelUNet
    from generative.networks.schedulers import DDIMScheduler
    if not torch.cuda.is_available():raise RuntimeError('Activate the existing CUDA training environment.')
    root=a.latent_dir.expanduser().resolve()
    manifest_path,scale_path=root/'latent_manifest.json',root/'latent_scaling.json'
    manifest,scaling=json.loads(manifest_path.read_text()),json.loads(scale_path.read_text())
    if (manifest.get('status')!='complete' or manifest.get('encoding')!='latent_mean'
            or manifest.get('stored_values')!='raw_unscaled' or scaling.get('scale_applied_to_saved_arrays') is not False
            or scaling.get('mean_subtracted') is not False or scaling.get('scope')!='training_split_only'):
        raise ValueError('Expected completed raw latent means and original training-only scaling.')
    for key in ('checkpoint_sha256','dataset_fingerprint'):
        if scaling[key]!=manifest[key]:raise ValueError('Scaling/export provenance mismatch.')
    factor=float(scaling['scale_factor'])
    if not math.isfinite(factor) or factor<=0:raise ValueError('Invalid scale factor.')
    ckpt=(a.diffusion_checkpoint or a.run_dir/'best.pt').expanduser().resolve()
    # Full checkpoints should only be loaded from your own trusted training runs.
    saved=torch.load(ckpt,map_location='cpu',weights_only=False)
    signature=hashlib.sha256(manifest_path.read_bytes()+scale_path.read_bytes()).hexdigest()
    if (saved['autoencoder_sha256']!=manifest['checkpoint_sha256']
            or saved['core_config']['latent_export_signature']!=signature
            or not math.isclose(saved['scale_factor'],factor,rel_tol=1e-7)
            or tuple(saved['latent_shape'])!=tuple(manifest['latent_shape_czyx'])):
        raise ValueError('Diffusion checkpoint and CT latent export are incompatible.')
    config=saved['scheduler_config']
    if config.get('prediction_type')!='epsilon' or config.get('clip_sample') is not False:
        raise ValueError('This script requires the existing epsilon-prediction / unclipped latent schedule.')
    ae_path=(a.autoencoder or Path(manifest['checkpoint'])).expanduser().resolve()
    if sha(ae_path)!=manifest['checkpoint_sha256']:raise ValueError('Frozen AE checkpoint hash mismatch.')
    ae_saved=torch.load(ae_path,map_location='cpu',weights_only=False)
    ae=AutoencoderKL(**ae_saved['model_config']).to('cuda').eval().requires_grad_(False)
    ae.load_state_dict(ae_saved['model_state_dict'],strict=True);del ae_saved
    model=DiffusionModelUNet(**saved['model_config']).to('cuda').eval().requires_grad_(False)
    model.load_state_dict(saved['model_state_dict'],strict=True)
    epoch=saved['training_state']['completed_epochs']
    use_amp=bool(saved['core_config']['amp'])
    weights=saved.get('weights_for_inference','checkpoint_model_state_dict')
    # Only original validation patients may be selected; no test arrays are read.
    splits=manifest['splits']
    val_patients={r['patient'] for r in splits['validation']}
    if val_patients & {r['patient'] for k in ('train','test') for r in splits[k]}:
        raise ValueError('Patient overlap in original export.')
    records=[r for r in splits['validation'] if not a.patient or r['patient']==a.patient]
    checkpoint_validation={(r['patient'],r['latent']) for r in saved['splits']['validation']}
    if any((r['patient'],r['latent']) not in checkpoint_validation for r in records):
        raise ValueError('Validation records differ from diffusion training checkpoint.')
    if a.limit:records=records[:a.limit]
    if not records:raise ValueError('No matching validation patient.')
    del saved
    output=a.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Output is not empty. Choose a new --output-dir.')
    output.mkdir(parents=True,exist_ok=True)
    data=(a.data_dir or Path(manifest['data_root'])).expanduser().resolve()
    levels=list(dict.fromkeys(a.noise_levels));seeds=list(dict.fromkeys(a.seeds))
    report=dict(status='in_progress',purpose='validation_reconstruction_baseline_not_validated_anomaly_detection',
                diffusion_checkpoint=str(ckpt),diffusion_sha256=sha(ckpt),epoch=epoch,weights=weights,
                autoencoder=str(ae_path),autoencoder_sha256=manifest['checkpoint_sha256'],scale_factor=factor,
                noise_levels=levels,seeds=seeds,sampling_grid_steps=a.sampling_steps,ddim_eta=0.,
                mask_core_erosion_mm=2,test_patients_evaluated=False,completed_cases=[])
    write_json(output/'run_report.json',report)
    started=time.monotonic();rows=[]
    def decode(z):
        # Reverse training scaling exactly ONCE before AE decode.
        with torch.amp.autocast('cuda',enabled=use_amp):
            return ae.decode(z/factor)[0,0].float().cpu().numpy()
    with torch.inference_mode():
        for r in records:
            ct=sitk.ReadImage(str(source(data,r['ct'])),sitk.sitkFloat32)
            mask=sitk.ReadImage(str(source(data,r['mask'])))
            if any(im.GetDimension()!=3 or im.GetNumberOfComponentsPerPixel()!=1 for im in (ct,mask)):
                raise ValueError('Expected scalar 3D inputs.')
            if ct.GetSize()!=(208,208,208) or not np.allclose(ct.GetSpacing(),(1,1,1)):
                raise ValueError('Expected prepared 208 cubed CT at 1mm.')
            for getter,key in [('GetOrigin','ct_origin_xyz'),('GetDirection','ct_direction'),('GetSpacing','ct_spacing_xyz')]:
                if not np.allclose(getattr(ct,getter)(),r[key],rtol=0,atol=1e-5):
                    raise ValueError('CT spatial metadata differs from original latent export.')
            for getter in ('GetSize','GetSpacing','GetOrigin','GetDirection'):
                if not np.allclose(getattr(ct,getter)(),getattr(mask,getter)(),rtol=0,atol=1e-5):
                    raise ValueError('CT/mask geometry mismatch.')
            x=sitk.GetArrayFromImage(ct);labels=sitk.GetArrayFromImage(mask)
            if not np.isfinite(x).all() or x.min()<0 or x.max()>1 or not np.isin(labels,(0,1)).all() or not labels.any():
                raise ValueError('Invalid normalized CT or binary mask.')
            fg=labels>0
            binary=sitk.Cast(mask>0,sitk.sitkUInt8)
            core=sitk.GetArrayFromImage(sitk.BinaryErode(binary,[2,2,2]))>0
            if not core.any():raise ValueError('Empty eroded mask core.')
            latent_path=source(root,r['latent'])
            if sha(latent_path)!=r['latent_sha256']:raise ValueError('Latent checksum mismatch.')
            raw=np.load(latent_path,allow_pickle=False)
            if raw.dtype!=np.float32 or tuple(raw.shape)!=tuple(manifest['latent_shape_czyx']) or not np.isfinite(raw).all():
                raise ValueError('Invalid raw latent.')
            # Confirm current CT still encodes like the CT used for export.
            tensor=torch.from_numpy(np.ascontiguousarray(x))[None,None].to('cuda')
            with torch.amp.autocast('cuda',enabled=bool(manifest.get('amp',True))):
                fresh,_=ae.encode(tensor)
            latent_mae=float(np.abs(fresh[0].float().cpu().numpy()-raw).mean())
            if latent_mae>1e-3:raise ValueError('CT no longer matches exported latent (or precision/backend differs substantially).')
            del tensor,fresh
            z=torch.from_numpy(np.ascontiguousarray(raw))[None].to('cuda')*factor
            baseline=decode(z)
            case=output/f'{r["patient"]}_{hashlib.sha256(r["ct"].encode()).hexdigest()[:8]}'
            case.mkdir()
            def write(values,path):
                if values.shape!=x.shape or not np.isfinite(values).all():raise ValueError('Invalid output volume.')
                image=sitk.GetImageFromArray(np.asarray(values,dtype=np.float32));image.CopyInformation(ct)
                sitk.WriteImage(image,str(path),True)
            write(x,case/'original_normalized.nii.gz')
            sitk.WriteImage(binary,str(case/'pericardium.nii.gz'),True)
            core_image=sitk.GetImageFromArray(core.astype(np.uint8));core_image.CopyInformation(ct)
            sitk.WriteImage(core_image,str(case/'pericardium_core_2mm.nii.gz'),True)
            write(baseline,case/'autoencoder_only_reconstruction.nii.gz')
            write(np.abs(x-baseline)*fg,case/'autoencoder_only_error_pericardium.nii.gz')
            def measures(values):
                error=values-x
                return dict(cardiac_mae=float(np.abs(error[fg]).mean()),cardiac_rmse=float(np.sqrt(np.mean(error[fg]**2))),
                            core_mae=float(np.abs(error[core]).mean()),core_rmse=float(np.sqrt(np.mean(error[core]**2))))
            baseline_metrics=measures(baseline)
            base=dict(patient=r['patient'],ct=r['ct'],cohort=Path(r['ct']).parts[0])
            rows.append(dict(**base,method='autoencoder',requested_timestep=0,actual_timestep=0,seed='',reverse_steps=0,**baseline_metrics))
            for level in levels:
                sampler=DDIMScheduler(**config);sampler.set_timesteps(num_inference_steps=a.sampling_steps)
                chain=chain_timesteps(sampler.timesteps,level);actual=chain[0]
                folder=case/f'noise_{level:04d}';folder.mkdir()
                mean=np.zeros_like(x);m2=np.zeros_like(x);mean_error=np.zeros_like(x)
                for n,seed in enumerate(seeds,1):
                    # Same patient's starting noise is paired across noise levels.
                    patient_seed=int(hashlib.sha256(r['ct'].encode()).hexdigest()[:8],16)
                    generator=torch.Generator(device='cuda').manual_seed((patient_seed+seed)%2**32)
                    noise=torch.randn(z.shape,device='cuda',generator=generator)
                    t=torch.full((1,),actual,device='cuda',dtype=torch.long)
                    current=sampler.add_noise(original_samples=z,noise=noise,timesteps=t)
                    for step in tqdm(chain,desc=f'{r["patient"]} t={actual} seed={seed}'):
                        t=torch.full((1,),step,device='cuda',dtype=torch.long)
                        with torch.amp.autocast('cuda',enabled=use_amp):prediction=model(current,timesteps=t)
                        # Keep scheduler arithmetic in float32; eta=0 is deterministic.
                        current,_=sampler.step(prediction.float(),step,current.float(),eta=0.)
                    decoded=decode(current)
                    error=np.abs(decoded-x)
                    write(decoded,folder/f'seed_{seed}_reconstruction.nii.gz')
                    write(error*fg,folder/f'seed_{seed}_error_pericardium.nii.gz')
                    delta=decoded-mean;mean+=delta/n;m2+=delta*(decoded-mean);mean_error+=(error-mean_error)/n
                    rows.append(dict(**base,method='diffusion',requested_timestep=level,actual_timestep=actual,
                                     seed=seed,reverse_steps=len(chain),**measures(decoded)))
                    del current,prediction,noise
                write(mean,folder/'mean_reconstruction.nii.gz')
                write(mean_error*fg,folder/'mean_absolute_error_pericardium.nii.gz')
                write(mean_error*core,folder/'mean_absolute_error_core_2mm.nii.gz')
                write(np.sqrt(np.maximum(m2/len(seeds),0))*fg,folder/'seed_variability_std_pericardium.nii.gz')
                write(np.abs(mean-baseline)*fg,folder/'change_from_autoencoder_pericardium.nii.gz')
                write_json(folder/'settings.json',dict(requested_timestep=level,actual_timestep=actual,
                           reverse_steps=len(chain),seeds=seeds,seed_std_definition='population across seeds',
                           note='Mean absolute error is averaged across individual residual maps; not error of the averaged reconstruction. '
                                'Seed variability is descriptive, not calibrated uncertainty.'))
            write_json(case/'case.json',dict(**base,latent_saved_vs_fresh_mae=latent_mae,
                       baseline_metrics=baseline_metrics,reference_ct=str(data/r['ct']),mask_boundary_excluded_from_core_mm=2))
            with (output/'metrics.csv').open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            report['completed_cases'].append(str(case.relative_to(output)))
            write_json(output/'run_report.json',report)
    report.update(status='complete',runtime_minutes=(time.monotonic()-started)/60)
    write_json(output/'run_report.json',report)
    print(f'Finished: {len(records)} validation scans. Outputs: {output}\n'
          'Inspect anatomy and compare AE-only errors before choosing a noise level. No pathology thresholds have been applied.',flush=True)

if __name__=='__main__':main()
