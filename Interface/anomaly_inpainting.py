"""Full anomaly reconstruction followed by segmentation-guided effusion inpainting.

Both passes share the verified frozen AE/diffusion checkpoint. Only the editable
region is replaced; surrounding voxels come from the full reconstruction.
"""
import argparse
import hashlib
import time
from pathlib import Path
from anomaly_inference import event,load_models,sha,write_json,reconstruct_latent
from effusion_inpainting import read_case,inpaint_latent
from mask_conditioning import read_conditions,pool_conditions
from run_types import validate_run_options

SOURCE_SHA256='2481b08b803601728e1fab24e99e6906363be75ee829d78dd18e03fd84c1c878'


def combine_reconstruction(full,inpainted,edit,blend):
    """Feather inside the edit only. Never copy input CT into the output."""
    import numpy as np
    if not (full.shape==inpainted.shape==edit.shape==blend.shape):
        raise ValueError('Combined reconstruction arrays must share a grid.')
    result=full.copy()
    result[edit]=(1-blend[edit])*full[edit]+blend[edit]*inpainted[edit]
    if not np.array_equal(result[~edit],full[~edit]):raise AssertionError('Full reconstruction outside edit was changed.')
    return result


def run_case(args,context,progress=event):
    import numpy as np
    import SimpleITK as sitk
    import torch.nn.functional as F
    torch=context['torch'];ae=context['ae'];model=context['model'];device=context['device'];amp=context['amp'];factor=context['factor']
    if args.model_id!='heart_effusion' or len(context['info']['structures'])!=8:
        raise ValueError('This run uses the newest eight-mask effusion model.')
    progress('Checking full reconstruction inputs and the effusion edit region',phase='inputs')
    record=dict(patient=args.patient,ct=Path(args.input_ct),pericardium=Path(args.mask),
                effusion=Path(args.effusion_mask),anatomy=[Path(p) for p in args.heart_masks])
    ct,x,p,e,edit,blend,erased,condition,notes=read_case(record,args)
    # Full pass exactly matches normal inference: all eight masks, training
    # float16 occupancy round trip, and the export's AE encoding AMP setting.
    full_condition=pool_conditions(args.model_id,read_conditions(args.model_id,args.heart_masks,args.effusion_mask,ct))
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    names=dict(reconstruction='mean_reconstruction.nii.gz',error='mean_absolute_error.nii.gz',
               error_pericardium='mean_absolute_error_pericardium.nii.gz',
               ae_reconstruction='autoencoder_only_reconstruction.nii.gz',ae_error='autoencoder_only_error.nii.gz',
               ae_error_pericardium='autoencoder_only_error_pericardium.nii.gz',
               variability='seed_variability_std_pericardium.nii.gz',error_edit='mean_absolute_error_edit_region.nii.gz')
    paths={key:str(output/name) for key,name in names.items()}
    info=dict(context['info']);info.update(run_type='effusion_inpainting',composition_version=2,
        condition_pooling='Full pass: standard training occupancy with float16 round trip. Inpainting: 10b float32 occupancy, effusion channel zero.')
    full_calls=args.noise_level+1;paint_calls=999*args.resample_rounds+1 if edit.any() else 0
    calls=full_calls+paint_calls;total=calls*len(args.seeds)
    report=dict(status='running',purpose='full_reconstruction_with_effusion_replacement',**info,
                patient=args.patient,input_ct=str(args.input_ct),mask=str(args.mask),
                ct_sha256=sha(args.input_ct),mask_sha256=sha(args.mask),
                heart_masks={name:dict(path=str(path),sha256=sha(path)) for name,path in zip(info['structures'],[*args.heart_masks,args.effusion_mask])},
                seeds=args.seeds,noise_level=args.noise_level,noise_start=args.noise_level,
                inpainting_noise_start=999,sampling_grid_steps=1000,reverse_steps_per_seed=full_calls+(1000 if edit.any() else 0),
                full_reconstruction_calls_per_seed=full_calls,inpainting_calls_per_seed=paint_calls,model_calls_per_seed=calls,ddim_eta=0.,
                edit_margin_mm=args.edit_margin_mm,latent_halo_voxels=args.latent_halo,blend_mm=args.blend_mm,resample_rounds=args.resample_rounds,
                effusion_condition='Full reconstruction: supplied effusion mask. Inpainting: zero everywhere; mask defines editing.',
                context='Inpainting encodes original CT after erasing edit region with median of unedited cardiac intensities.',
                outside_composite='Copied exactly from the full diffusion reconstruction for each seed, never from the original CT.',
                interpretation='Exploratory reconstruction errors with segmentation-guided effusion replacement; generated tissue is not healthy ground truth.',
                algorithm_source='Standard script-10 reconstruction + 10b masked DDIM, composed in image space',inpainting_source_sha256=SOURCE_SHA256,
                full_condition_sha256=hashlib.sha256(full_condition.tobytes()).hexdigest(),
                native_grid=dict(size=ct.GetSize(),spacing=ct.GetSpacing(),origin=ct.GetOrigin(),direction=ct.GetDirection()),
                outputs=paths,**notes)
    started=time.monotonic();write_json(output/'run_report.json',report)
    def write(values,path):
        if values.shape!=x.shape or not np.isfinite(values).all():raise ValueError('Invalid combined output volume.')
        image=sitk.GetImageFromArray(values.astype(np.float32));image.CopyInformation(ct)
        sitk.WriteImage(image,str(path),True)
    def encode(values,encoding_amp):
        tensor=torch.from_numpy(np.ascontiguousarray(values))[None,None].to(device)
        with torch.amp.autocast(device_type=device,enabled=encoding_amp):mean,_=ae.encode(tensor)
        latent=mean.float()*factor
        if tuple(latent.shape)!=(1,4,52,52,52) or not torch.isfinite(latent).all():raise ValueError('Unexpected/non-finite encoded latent.')
        return latent
    def decode(latent):
        with torch.amp.autocast(device_type=device,enabled=amp):values=ae.decode(latent/factor)[0,0].float().cpu().numpy()
        if values.shape!=x.shape or not np.isfinite(values).all():raise ValueError('Unexpected/non-finite decoded CT.')
        return values
    try:
        with torch.inference_mode():
            progress('Encoding the full CT and creating the autoencoder baseline',phase='baseline')
            z_full=encode(x,context['encode_amp']);baseline=decode(z_full);baseline_error=np.abs(baseline-x)
            write(baseline,paths['ae_reconstruction']);write(baseline_error,paths['ae_error']);write(baseline_error*p,paths['ae_error_pericardium'])
            full_conditioning=torch.from_numpy(np.ascontiguousarray(full_condition))[None].to(device)
            if edit.any():
                progress('Encoding erased context for the effusion replacement',phase='encoding')
                z_context=encode(erased,amp)
                latent_edit=F.max_pool3d(torch.from_numpy(edit.astype(np.float32))[None,None].to(device),4,4)
                if args.latent_halo:
                    halo=args.latent_halo;latent_edit=F.max_pool3d(latent_edit,2*halo+1,1,halo)
                latent_edit=latent_edit>0
                report['edited_latent_fraction']=float(latent_edit.float().mean())
                condition=np.concatenate((condition,np.zeros((1,52,52,52),np.float32)))
                conditioning=torch.from_numpy(np.ascontiguousarray(condition))[None].to(device)
                report['effective_condition_sha256']=hashlib.sha256(condition.tobytes()).hexdigest()
            else:
                report['message']='Empty effusion mask: skipping replacement; full diffusion reconstruction still runs.'
                progress(report['message'],phase='encoding')
            mean,errors,m2=[np.zeros_like(x) for _ in range(3)];metrics=[]
            for n,seed in enumerate(args.seeds,1):
                actual_seed=(seed+int(hashlib.sha256(args.patient.encode()).hexdigest()[:8],16))%2**32
                offset=(n-1)*calls
                def full_step(index,step):
                    if index==1 or index%5==0 or index==full_calls:
                        progress(f'Full CT reconstruction · seed {n}/{len(args.seeds)} · timestep {step}',offset+index,total,
                                 phase='denoising',pass_name='full_reconstruction',seed_index=n,seed=seed,timestep=step)
                generated=reconstruct_latent(context,z_full,full_conditioning,args.noise_level,actual_seed,full_step)
                progress(f'Decoding full CT · seed {n}/{len(args.seeds)}',offset+full_calls,total,phase='decoding',seed_index=n,seed=seed,timestep=0)
                full=decode(generated);del generated
                if edit.any():
                    sampler=context['scheduler'](**info['scheduler_config']);sampler.set_timesteps(1000)
                    count=0
                    def step_done(step,repeat):
                        nonlocal count
                        count+=1
                        if count==1 or count%5==0 or count==paint_calls:
                            progress(f'Effusion replacement · seed {n}/{len(args.seeds)} · timestep {step}',offset+full_calls+count,total,
                                     phase='denoising',pass_name='effusion_replacement',seed_index=n,seed=seed,timestep=step,repeat=repeat+1)
                    generated=inpaint_latent(model,sampler,z_context,conditioning,latent_edit,actual_seed,amp,
                                             args.resample_rounds,progress=False,step_callback=step_done)
                    progress(f'Combining effusion replacement · seed {n}/{len(args.seeds)}',n*calls,total,phase='decoding',seed_index=n,seed=seed,timestep=0)
                    raw=decode(generated);del generated
                    composite=combine_reconstruction(full,raw,edit,blend);del raw
                else:composite=full
                error=np.abs(composite-x)
                delta=composite-mean;mean+=delta/n;m2+=delta*(composite-mean);errors+=(error-errors)/n
                outside=~edit
                metrics.append(dict(seed=seed,actual_seed=actual_seed,combined_cardiac_mae=float(error[p].mean()),
                    change_mae_effusion=float(error[e].mean()) if e.any() else None,
                    composite_max_deviation_from_full_outside_edit=float(np.abs(composite[outside]-full[outside]).max()) if outside.any() else None))
                progress(f'Combined reconstruction seed {n}/{len(args.seeds)} complete',n*calls,total,phase='seed_complete',seed_index=n,seed=seed,timestep=0)
            progress('Saving combined reconstruction and error maps',total,total,phase='saving')
            write(mean,paths['reconstruction']);write(errors,paths['error']);write(errors*p,paths['error_pericardium']);write(errors*edit,paths['error_edit'])
            write(np.sqrt(np.maximum(m2/len(args.seeds),0))*p,paths['variability'])
            report.update(status='complete',inpainting_status='complete' if edit.any() else 'skipped_empty_effusion_full_reconstruction_complete',
                diffusion_samples_generated=True,seed_metrics=metrics,runtime_seconds=time.monotonic()-started,
                error_definition='Mean absolute residual between each combined reconstruction and original CT, matching standard-run seed aggregation; not absolute residual of the mean.',
                seed_std_definition='Population standard deviation across combined seed reconstructions; not calibrated uncertainty.')
            write_json(output/'run_report.json',report)
        return paths
    except BaseException as exc:
        report.update(status='failed',error=str(exc),runtime_seconds=time.monotonic()-started)
        write_json(output/'run_report.json',report);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input-ct','mask','autoencoder','diffusion','latent-dir','output-dir','effusion-mask'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--heart-masks',type=Path,nargs=7,required=True)
    parser.add_argument('--model-id',choices=('heart_effusion',),default='heart_effusion')
    parser.add_argument('--noise-level',type=int,default=250,help='Full CT reconstruction timestep; effusion replacement always starts at 999.')
    parser.add_argument('--patient',required=True);parser.add_argument('--seeds',type=int,nargs='+',default=[42,123,456])
    parser.add_argument('--edit-margin-mm',type=float,default=3.);parser.add_argument('--latent-halo',type=int,default=1)
    parser.add_argument('--blend-mm',type=float,default=2.);parser.add_argument('--resample-rounds',type=int,default=1)
    args=parser.parse_args();vars(args).update(validate_run_options(dict(vars(args),run_type='effusion_inpainting')))
    if not args.seeds or len(args.seeds)>20 or any(not 0<=s<2**32 for s in args.seeds):parser.error('Enter 1–20 valid integer seeds.')
    args.seeds=list(dict.fromkeys(args.seeds))
    if Path(args.output_dir).exists() and any(Path(args.output_dir).iterdir()):parser.error('Choose an empty output folder.')
    run_case(args,load_models(args));event('Combined reconstruction and anomaly maps saved',phase='complete')

if __name__=='__main__':main()
