"""Single-case adapter for the supplied 10b effusion inpainting algorithm.

Uses the exact read_case and masked DDIM routines in effusion_inpainting.py.
Model loading/provenance and case-local output conventions match the viewer.
"""
import argparse
import hashlib
import time
from pathlib import Path
from anomaly_inference import event,load_models,sha,write_json
from effusion_inpainting import read_case,inpaint_latent
from run_types import validate_run_options

SOURCE_SHA256='2481b08b803601728e1fab24e99e6906363be75ee829d78dd18e03fd84c1c878'


def run_case(args,context,progress=event):
    import numpy as np
    import SimpleITK as sitk
    import torch.nn.functional as F
    torch=context['torch'];ae=context['ae'];model=context['model'];device=context['device'];amp=context['amp'];factor=context['factor']
    if args.model_id!='heart_effusion' or len(context['info']['structures'])!=8:
        raise ValueError('This interface run uses the newest eight-mask effusion model.')
    progress('Checking the effusion edit region and erasing input context',phase='inputs')
    record=dict(patient=args.patient,ct=Path(args.input_ct),pericardium=Path(args.mask),
                effusion=Path(args.effusion_mask),anatomy=[Path(p) for p in args.heart_masks])
    ct,x,p,e,edit,blend,erased,condition,notes=read_case(record,args)
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    names=dict(reconstruction='mean_reconstruction.nii.gz',error='mean_absolute_error.nii.gz',
               error_pericardium='mean_absolute_error_pericardium.nii.gz',
               ae_reconstruction='autoencoder_only_reconstruction.nii.gz',ae_error='autoencoder_only_error.nii.gz',
               ae_error_pericardium='autoencoder_only_error_pericardium.nii.gz',
               variability='seed_variability_std_pericardium.nii.gz',error_edit='mean_absolute_error_edit_region.nii.gz')
    if edit.any():names.update(raw_error='raw_model_error_pericardium.nii.gz',raw_reconstruction='mean_raw_model_reconstruction.nii.gz')
    paths={key:str(output/name) for key,name in names.items()}
    info=dict(context['info']);info.update(run_type='effusion_inpainting',condition_pooling='10b: float32 4x4x4 heart-mask occupancy; effusion channel zero everywhere')
    report=dict(status='running',purpose='segmentation_guided_effusion_inpainting_experiment',**info,
                patient=args.patient,input_ct=str(args.input_ct),mask=str(args.mask),
                ct_sha256=sha(args.input_ct),mask_sha256=sha(args.mask),
                heart_masks={name:dict(path=str(path),sha256=sha(path)) for name,path in zip(info['structures'],[*args.heart_masks,args.effusion_mask])},
                seeds=args.seeds,noise_level=999,noise_start=999,sampling_grid_steps=1000,reverse_steps_per_seed=1000,
                model_calls_per_seed=999*args.resample_rounds+1,ddim_eta=0.,
                edit_margin_mm=args.edit_margin_mm,latent_halo_voxels=args.latent_halo,blend_mm=args.blend_mm,resample_rounds=args.resample_rounds,
                effusion_condition='zero everywhere; the supplied effusion segmentation defines editing instead',
                context='encode CT after erasing edit region with median of unedited cardiac intensities',
                outside_composite='copied exactly from input; preservation is enforced',
                interpretation='Segmentation-guided editing, not independent anomaly detection. Generated tissue is not healthy ground truth.',
                algorithm_source='10b_inpaint_pericardial_effusion.py',algorithm_source_sha256=SOURCE_SHA256,
                native_grid=dict(size=ct.GetSize(),spacing=ct.GetSpacing(),origin=ct.GetOrigin(),direction=ct.GetDirection()),
                outputs=paths,**notes)
    started=time.monotonic();write_json(output/'run_report.json',report)
    def write(values,path,binary=False):
        if values.shape!=x.shape or not np.isfinite(values).all():raise ValueError('Invalid inpainting output volume.')
        image=sitk.GetImageFromArray(values.astype(np.uint8 if binary else np.float32));image.CopyInformation(ct)
        sitk.WriteImage(image,str(path),True)
    def encode(values):
        tensor=torch.from_numpy(np.ascontiguousarray(values))[None,None].to(device)
        # 10b deliberately encodes erased context using the checkpoint AMP setting.
        with torch.amp.autocast(device_type=device,enabled=amp):mean,_=ae.encode(tensor)
        latent=mean.float()*factor
        if tuple(latent.shape)!=(1,4,52,52,52) or not torch.isfinite(latent).all():raise ValueError('Unexpected/non-finite encoded latent.')
        return latent
    def decode(latent):
        with torch.amp.autocast(device_type=device,enabled=amp):values=ae.decode(latent/factor)[0,0].float().cpu().numpy()
        if values.shape!=x.shape or not np.isfinite(values).all():raise ValueError('Unexpected/non-finite decoded CT.')
        return values
    try:
        with torch.inference_mode():
            progress('Creating the autoencoder baseline',phase='baseline')
            baseline=decode(encode(x));baseline_error=np.abs(baseline-x)
            write(baseline,paths['ae_reconstruction']);write(baseline_error,paths['ae_error']);write(baseline_error*p,paths['ae_error_pericardium'])
            if not edit.any():
                for key in ('error','error_pericardium','error_edit','variability'):write(np.zeros_like(x),paths[key])
                write(x,paths['reconstruction'])
                report.update(inpainting_status='skipped_empty_effusion',diffusion_samples_generated=False,
                              message='Empty effusion mask: original copied unchanged; no diffusion samples generated.')
                progress(report['message'],phase='saving')
            else:
                progress('Encoding the CT after erasing the effusion edit region',phase='encoding')
                z_context=encode(erased)
                latent_edit=F.max_pool3d(torch.from_numpy(edit.astype(np.float32))[None,None].to(device),4,4)
                if args.latent_halo:
                    halo=args.latent_halo;latent_edit=F.max_pool3d(latent_edit,2*halo+1,1,halo)
                latent_edit=latent_edit>0
                report['edited_latent_fraction']=float(latent_edit.float().mean())
                condition=np.concatenate((condition,np.zeros((1,52,52,52),np.float32)))
                conditioning=torch.from_numpy(np.ascontiguousarray(condition))[None].to(device)
                report['effective_condition_sha256']=hashlib.sha256(condition.tobytes()).hexdigest()
                report['condition_shape_czyx']=list(condition.shape)
                mean,raw_mean,errors,m2=[np.zeros_like(x) for _ in range(4)]
                calls=999*args.resample_rounds+1;total=calls*len(args.seeds);metrics=[]
                for n,seed in enumerate(args.seeds,1):
                    sampler=context['scheduler'](**info['scheduler_config']);sampler.set_timesteps(1000)
                    actual_seed=(seed+int(hashlib.sha256(args.patient.encode()).hexdigest()[:8],16))%2**32
                    count=0
                    def step_done(step,repeat):
                        nonlocal count
                        count+=1
                        if count==1 or count%5==0 or count==calls:
                            progress(f'Inpainting seed {n}/{len(args.seeds)} · timestep {step}',(n-1)*calls+count,total,
                                     phase='denoising',seed_index=n,seed=seed,timestep=step,repeat=repeat+1)
                    generated=inpaint_latent(model,sampler,z_context,conditioning,latent_edit,actual_seed,amp,
                                             args.resample_rounds,progress=False,step_callback=step_done)
                    progress(f'Decoding inpainting seed {n}/{len(args.seeds)}',n*calls,total,phase='decoding',seed_index=n,seed=seed,timestep=0)
                    raw=decode(generated);composite=x.copy()
                    composite[edit]=(1-blend[edit])*x[edit]+blend[edit]*raw[edit]
                    if not np.array_equal(composite[~edit],x[~edit]):raise AssertionError('Outside-edit preservation failed.')
                    error=np.abs(composite-x)
                    delta=composite-mean;mean+=delta/n;m2+=delta*(composite-mean)
                    raw_mean+=(raw-raw_mean)/n;errors+=(error-errors)/n
                    outside=p&~edit
                    metrics.append(dict(seed=seed,actual_seed=actual_seed,change_mae_edit=float(error[edit].mean()),
                                        change_mae_effusion=float(error[e].mean()) if e.any() else None,
                                        raw_model_mae_unedited_cardiac=float(np.abs(raw-x)[outside].mean()) if outside.any() else None,
                                        composite_max_change_outside_edit=float(error[~edit].max()) if (~edit).any() else None))
                    progress(f'Inpainting seed {n}/{len(args.seeds)} complete',n*calls,total,phase='seed_complete',seed_index=n,seed=seed,timestep=0)
                mean[~edit]=x[~edit]
                progress('Saving composite and raw model reconstructions',total,total,phase='saving')
                write(mean,paths['reconstruction']);write(raw_mean,paths['raw_reconstruction'])
                write(errors,paths['error']);write(errors*p,paths['error_pericardium']);write(errors*edit,paths['error_edit'])
                write(np.abs(raw_mean-x)*p,paths['raw_error'])
                std=np.sqrt(np.maximum(m2/len(args.seeds),0))
                write(std*p,paths['variability'])
                report.update(inpainting_status='complete',diffusion_samples_generated=True,seed_metrics=metrics)
            report.update(status='complete',runtime_seconds=time.monotonic()-started,
                          error_definition='Composite: mean absolute change across seeds. Raw model map: absolute error of mean raw reconstruction. Outside-edit composite preservation is enforced.')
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
    parser.add_argument('--noise-level',type=int,choices=(999,),default=999)
    parser.add_argument('--patient',required=True);parser.add_argument('--seeds',type=int,nargs='+',default=[42,123,456])
    parser.add_argument('--edit-margin-mm',type=float,default=3.);parser.add_argument('--latent-halo',type=int,default=1)
    parser.add_argument('--blend-mm',type=float,default=2.);parser.add_argument('--resample-rounds',type=int,default=1)
    args=parser.parse_args();vars(args).update(validate_run_options(dict(vars(args),run_type='effusion_inpainting')))
    if not args.seeds or len(args.seeds)>20 or any(not 0<=s<2**32 for s in args.seeds):parser.error('Enter 1–20 valid integer seeds.')
    args.seeds=list(dict.fromkeys(args.seeds))
    if Path(args.output_dir).exists() and any(Path(args.output_dir).iterdir()):parser.error('Choose an empty output folder.')
    run_case(args,load_models(args));event('Effusion inpainting results saved',phase='complete')

if __name__=='__main__':main()
