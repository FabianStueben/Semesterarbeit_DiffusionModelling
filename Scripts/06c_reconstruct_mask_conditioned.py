#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 9b_reconstruct_mask_conditioned.py
"""Evaluate the NEW mask-conditioned best.pt, like script 9a. No training.

Keep mask_conditioning_common.py from scripts 7d/8b beside this file.
Errors compare with the ORIGINAL prepared CT inside the pericardium.
Default: one validation CT, t250, seed42. Full comparison with previous 9a:
  python -u Scripts/06c_reconstruct_mask_conditioned.py --limit 0 \
    --noise-levels 50 150 250 --seeds 42 123 456
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from mask_conditioning_common import PROJECT, STRUCTURES, read_prepared, child, sha, atomic_json, load_pair, same_grid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=PROJECT/'data/diffusion_inputs/combined_mask_conditioned_v1')
    p.add_argument('--checkpoint',type=Path,default=PROJECT/'data/diffusion_training/combined_mask_conditioned_v1/best.pt')
    p.add_argument('--output-dir',type=Path,default=PROJECT/'/home/fabianst/Documents/Semesterarbeit_DiffusionModelling/data/anomaly_development/mask_conditioned_validation')
    p.add_argument('--data-dir',type=Path,help='Optional relocated project/data root.')
    p.add_argument('--limit',type=int,default=1,help='Validation scans; 0 means all.')
    p.add_argument('--noise-levels',type=int,nargs='+',default=[250])
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    a=p.parse_args()
    if a.limit<0 or any(not 1<=t<1000 for t in a.noise_levels) or any(not 0<=s<2**32 for s in a.seeds):
        p.error('Invalid limit, noise level or seed.')
    a.input_dir=a.input_dir.expanduser().resolve();a.checkpoint=a.checkpoint.expanduser().resolve()
    output=a.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output folder is not empty; choose a new --output-dir.')
    levels=list(dict.fromkeys(a.noise_levels));seeds=list(dict.fromkeys(a.seeds))
    import torch
    import SimpleITK as sitk
    from generative.networks.nets import AutoencoderKL,DiffusionModelUNet
    from generative.networks.schedulers import DDIMScheduler
    if not torch.cuda.is_available():raise RuntimeError('Activate the CUDA environment used for training.')
    manifest,scaling,factor,shape,signature=read_prepared(a.input_dir)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)  # Your own trusted checkpoint.
    if (saved['autoencoder_sha256']!=manifest['checkpoint_sha256']
            or saved['core_config']['latent_export_signature']!=signature
            or not math.isclose(float(saved['scale_factor']),factor,rel_tol=1e-7)
            or saved['model_config']['in_channels']!=11 or saved['model_config']['out_channels']!=4
            or saved.get('structures')!=list(STRUCTURES)):
        raise ValueError('Checkpoint and mask-conditioned inputs do not match.')
    schedule=saved['scheduler_config']
    if schedule.get('prediction_type')!='epsilon' or schedule.get('clip_sample') is not False:
        raise ValueError('Expected the trained epsilon-prediction schedule without latent clipping.')
    records=[r for r in manifest['splits']['validation'] if r['variant']==0]
    allowed={(r['patient'],r['ct']) for r in saved['splits']['validation']}
    forbidden={r['patient'] for group in ('train','test') for r in saved['splits'][group]}
    if any((r['patient'],r['ct']) not in allowed or r['patient'] in forbidden for r in records):
        raise ValueError('Validation patient membership mismatch.')
    if a.limit:records=records[:a.limit]
    if not records:raise ValueError('No validation CTs selected.')
    model=DiffusionModelUNet(**saved['model_config']).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved['model_state_dict'],strict=True)  # EMA weights in this pipeline.
    epoch=saved['training_state']['completed_epochs'];amp=bool(saved['core_config']['amp'])
    ae_saved=torch.load(manifest['checkpoint'],map_location='cpu',weights_only=False)
    ae=AutoencoderKL(**ae_saved['model_config']).cuda().eval().requires_grad_(False)
    ae.load_state_dict(ae_saved['model_state_dict'],strict=True)
    del saved,ae_saved
    data=(a.data_dir or Path(manifest['data_root'])).expanduser().resolve()
    source_hashes={r['ct']:r['source_sha256'] for r in manifest['configuration']['selected']['validation']}
    output.mkdir(parents=True,exist_ok=True);started=time.monotonic();rows=[]
    report=dict(status='in_progress',checkpoint=str(a.checkpoint),checkpoint_sha256=sha(a.checkpoint),
        epoch=epoch,weights='EMA',autoencoder_sha256=manifest['checkpoint_sha256'],scale_factor=factor,
        noise_levels=levels,seeds=seeds,sampling_grid_steps=1000,ddim_eta=0.,
        error_reference='original prepared normalized CT',primary_roi='full pericardium including boundary',
        test_patients_evaluated=False,completed_cases=[])
    atomic_json(report,output/'run_report.json')
    def decode(z):
        with torch.amp.autocast('cuda',enabled=amp):
            return ae.decode(z/factor)[0,0].float().cpu().numpy()
    print(f'NEW model: epoch {epoch}; {len(records)} validation CTs; scale={factor:.6f}',flush=True)
    try:
        with torch.inference_mode():
            for index,r in enumerate(records,1):
                ct_path=child(data,r['ct']);mask_path=child(data,r['mask'])
                for relative,path in [(r['ct'],ct_path),(r['mask'],mask_path)]:
                    if sha(path)!=source_hashes[r['ct']][relative]:raise ValueError('CT/pericardium changed since preparation.')
                ct=sitk.ReadImage(str(ct_path),sitk.sitkFloat32);mask=sitk.ReadImage(str(mask_path))
                if not same_grid(ct,mask) or ct.GetSize()!=(208,208,208):raise ValueError('Invalid CT/mask grid.')
                x=sitk.GetArrayFromImage(ct);labels=sitk.GetArrayFromImage(mask)
                if not np.isfinite(x).all() or x.min()<0 or x.max()>1 or not np.isin(labels,(0,1)).all() or not labels.any():
                    raise ValueError('Invalid normalized CT or pericardium mask.')
                fg=labels>0;binary=sitk.Cast(mask>0,sitk.sitkUInt8)
                core=sitk.GetArrayFromImage(sitk.BinaryErode(binary,[2,2,2]))>0
                if not core.any():raise ValueError('Empty pericardium core.')
                pair_path=child(a.input_dir,r['latent'])
                if sha(pair_path)!=r['latent_sha256']:raise ValueError('Saved latent/mask pair was modified.')
                raw,condition=load_pair(pair_path)
                z=torch.from_numpy(raw.copy())[None].cuda()*factor
                condition=torch.from_numpy(condition)[None].cuda().float()
                baseline=decode(z)
                case=output/(r['patient']+'_'+hashlib.sha256(r['ct'].encode()).hexdigest()[:8]);case.mkdir()
                def write(values,path):
                    if values.shape!=x.shape or not np.isfinite(values).all():raise ValueError('Invalid output volume.')
                    image=sitk.GetImageFromArray(np.asarray(values,dtype=np.float32));image.CopyInformation(ct)
                    sitk.WriteImage(image,str(path),True)
                def measures(values):
                    error=values.astype(np.float64)-x
                    return dict(cardiac_mae=float(np.abs(error[fg]).mean()),cardiac_rmse=float(np.sqrt(np.mean(error[fg]**2))),
                        core_mae=float(np.abs(error[core]).mean()),core_rmse=float(np.sqrt(np.mean(error[core]**2))))
                base=dict(patient=r['patient'],ct=r['ct'],cohort=Path(r['ct']).parts[0])
                rows.append(dict(**base,method='autoencoder',requested_timestep=0,actual_timestep=0,seed='',reverse_steps=0,**measures(baseline)))
                write(x,case/'original_normalized.nii.gz');sitk.WriteImage(binary,str(case/'pericardium.nii.gz'),True)
                write(baseline,case/'autoencoder_only_reconstruction.nii.gz')
                write(np.abs(x-baseline)*fg,case/'autoencoder_only_error_pericardium.nii.gz')
                patient_seed=int(hashlib.sha256(r['ct'].encode()).hexdigest()[:8],16)
                for level in levels:
                    folder=case/f'noise_{level:04d}';folder.mkdir()
                    sampler=DDIMScheduler(**schedule);sampler.set_timesteps(1000)
                    mean=np.zeros_like(x);m2=np.zeros_like(x);mean_error=np.zeros_like(x)
                    for n,seed in enumerate(seeds,1):
                        generator=torch.Generator(device='cuda').manual_seed((patient_seed+seed)%2**32)
                        noise=torch.randn(z.shape,device='cuda',generator=generator)
                        t=torch.full((1,),level,device='cuda',dtype=torch.long)
                        current=sampler.add_noise(original_samples=z,noise=noise,timesteps=t)
                        print(f'[{index}/{len(records)}] {r["patient"]}: t{level}, seed {seed}, {level+1} reverse steps',flush=True)
                        for step in range(level,-1,-1):
                            t=torch.full((1,),step,device='cuda',dtype=torch.long)
                            with torch.amp.autocast('cuda',enabled=amp):
                                prediction=model(torch.cat((current,condition),dim=1),timesteps=t)
                            current,_=sampler.step(prediction.float(),step,current.float(),eta=0.)
                        decoded=decode(current);error=np.abs(decoded-x)
                        write(decoded,folder/f'seed_{seed}_reconstruction.nii.gz')
                        write(error*fg,folder/f'seed_{seed}_error_pericardium.nii.gz')
                        rows.append(dict(**base,method='diffusion',requested_timestep=level,actual_timestep=level,
                            seed=seed,reverse_steps=level+1,**measures(decoded)))
                        delta=decoded-mean;mean+=delta/n;m2+=delta*(decoded-mean);mean_error+=(error-mean_error)/n
                        del current,noise,prediction,decoded
                    write(mean,folder/'mean_reconstruction.nii.gz')
                    write(mean_error*fg,folder/'mean_absolute_error_pericardium.nii.gz')
                    write(mean_error*core,folder/'mean_absolute_error_core_2mm.nii.gz')
                    write(np.sqrt(np.maximum(m2/len(seeds),0))*fg,folder/'seed_variability_std_pericardium.nii.gz')
                with (output/'metrics.csv').open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                report['completed_cases'].append(r['patient']);atomic_json(report,output/'run_report.json')
        report['status']='complete'
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['runtime_minutes']=(time.monotonic()-started)/60
        atomic_json(report,output/'run_report.json')
    print(f'Finished. Outputs: {output}\nError maps compare with the original CT; metrics.csv uses the same columns as 9a.',flush=True)


if __name__=='__main__':main()
