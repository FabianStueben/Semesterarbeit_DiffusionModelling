# Retained semester thesis implementation. Original file: _pathology_visual_backend/anomaly_inference.py
"""Single prepared-case frozen AE + diffusion inference, derived from script 10.

Run only in the existing CUDA training environment. This module imports no Qt.
It preserves the native prepared grid and uses the checkpoint's architecture,
EMA inference state, scheduler and verified original training latent scaling.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from mask_conditioning import LATENT_SHAPE, read_export, read_conditions, pool_conditions
from model_profiles import PROFILES, profile, manifest_name


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def write_json(path,data):
    path=Path(path)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def event(stage,done=0,total=0,**metadata):
    print('@ANOMALY '+json.dumps(dict(stage=stage,done=done,total=total,**metadata)),flush=True)


def read_inputs(ct_path,mask_path):
    import numpy as np
    import SimpleITK as sitk
    ct=sitk.ReadImage(str(ct_path));mask=sitk.ReadImage(str(mask_path))
    for image in (ct,mask):
        if (image.GetDimension()!=3 or image.GetNumberOfComponentsPerPixel()!=1
                or image.GetSize()!=(208,208,208)
                or not np.allclose(image.GetSpacing(),(1,1,1),atol=1e-5,rtol=0)):
            raise ValueError('Inference requires prepared scalar 208³, 1-mm CT and mask.')
    if any(not np.allclose(getattr(ct,key)(),getattr(mask,key)(),atol=1e-5,rtol=0)
           for key in ('GetSize','GetSpacing','GetOrigin','GetDirection')):
        raise ValueError('Native prepared CT and mask geometry must match exactly.')
    x=sitk.GetArrayFromImage(ct).astype(np.float32)
    labels=sitk.GetArrayFromImage(mask)
    if not np.isfinite(x).all() or x.min()<0 or x.max()>1 or x.min()==x.max():
        raise ValueError('Expected a nonconstant prepared CT normalized to [0,1], not HU data.')
    if not np.isfinite(labels).all() or not np.isin(labels,(0,1)).all() or not labels.any():
        raise ValueError('Expected a nonempty binary pericardium mask.')
    return ct,x,labels>0


def validate_provenance(manifest_path,scale_path,saved,ae_saved,ae_path,model_id="heart"):
    expected=profile(model_id)["structures"]
    manifest,factor,signature=read_export(Path(manifest_path).parent,model_id)
    actual=saved.get('model_config',{}).get('in_channels')
    if (actual!=4+len(expected) or saved.get('model_config',{}).get('out_channels')!=4
            or (expected and (saved.get('structures')!=list(expected) or saved.get('conditioning_method')!='channel_concatenation'))
            or (not expected and (saved.get('structures') or saved.get('conditioning_method') not in (None,'none')))):
        raise ValueError(f'Selected model {profile(model_id)["name"]} requires {4+len(expected)} inputs and four outputs; checkpoint reports {actual} inputs. Choose the matching model/export. A seven-mask checkpoint cannot run without its masks.')
    if (saved['autoencoder_sha256']!=manifest['checkpoint_sha256']
            or saved['core_config']['latent_export_signature']!=signature
            or not math.isclose(float(saved['scale_factor']),factor,rel_tol=1e-7)
            or tuple(saved['latent_shape'])!=tuple(manifest['latent_shape_czyx'])):
        raise ValueError('Diffusion checkpoint, frozen AE and latent export do not match.')
    if sha(ae_path)!=manifest['checkpoint_sha256']:
        raise ValueError('Selected autoencoder does not match the frozen training checkpoint SHA256.')
    if ('model_config' in manifest and json.dumps(ae_saved['model_config'],sort_keys=True)!=json.dumps(manifest['model_config'],sort_keys=True)):
        raise ValueError('Autoencoder architecture differs from the latent export.')
    config=saved['scheduler_config']
    if (config.get('prediction_type')!='epsilon' or config.get('clip_sample') is not False
            or config.get('num_train_timesteps')!=1000):
        raise ValueError('Expected the trained 1000-step epsilon/unclipped scheduler.')
    return manifest,factor


def load_models(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Select the existing CUDA training Python environment; inference requires your NVIDIA GPU.')
    from generative.networks.nets import AutoencoderKL,DiffusionModelUNet
    from generative.networks.schedulers import DDIMScheduler
    event('Loading and checking frozen model checkpoints',phase='models')
    root=Path(args.latent_dir)
    selected=profile(args.model_id);structures=selected['structures']
    manifest_file=root/manifest_name(args.model_id)
    # These are the user's trusted training checkpoints, including their saved configs.
    saved=torch.load(args.diffusion,map_location='cpu',weights_only=False)
    ae_saved=torch.load(args.autoencoder,map_location='cpu',weights_only=False)
    manifest,factor=validate_provenance(manifest_file,root/'latent_scaling.json',
                                       saved,ae_saved,args.autoencoder,args.model_id)
    ae=AutoencoderKL(**ae_saved['model_config']).to('cuda').eval().requires_grad_(False)
    ae.load_state_dict(ae_saved['model_state_dict'],strict=True)
    model=DiffusionModelUNet(**saved['model_config']).to('cuda').eval().requires_grad_(False)
    model.load_state_dict(saved['model_state_dict'],strict=True)
    membership={}
    for source,splits in [('export',manifest.get('splits',{})),('diffusion',saved.get('splits',{})),('autoencoder',ae_saved.get('splits',{}))]:
        membership[source]=[name for name,records in splits.items() if isinstance(records,list)
                            and any(r.get('patient')==args.patient for r in records)]
    info=dict(diffusion_checkpoint=str(Path(args.diffusion).resolve()),diffusion_sha256=sha(args.diffusion),
              autoencoder=str(Path(args.autoencoder).resolve()),autoencoder_sha256=manifest['checkpoint_sha256'],
              scale_factor=factor,epoch=saved['training_state']['completed_epochs'],
              weights=saved.get('weights_for_inference','checkpoint_model_state_dict'),
              autoencoder_model_config=ae_saved['model_config'],diffusion_model_config=saved['model_config'],
              scheduler_config=saved['scheduler_config'],amp=bool(saved['core_config']['amp']),
              experiment=Path(args.diffusion).resolve().parent.name,model_id=args.model_id,model_name=selected['name'],structures=list(structures),
              conditioning_method='channel_concatenation' if structures else 'none',condition_shape_czyx=[len(structures),52,52,52],
              condition_pooling='4x4x4 mean occupancy; float16 round trip then float32; no pericardium filtering' if structures else 'none',
              known_patient_split_membership=membership,
              latent_manifest_file=manifest_file.name,latent_manifest_sha256=sha(manifest_file),latent_scaling_sha256=sha(root/'latent_scaling.json'))
    if structures:info['conditioned_manifest_sha256']=info['latent_manifest_sha256']
    event(f'{selected["name"]} · epoch {info["epoch"]} · {len(structures)} conditioning masks · {info["weights"]}',phase='models',epoch=info['epoch'],model_name=selected['name'])
    return dict(torch=torch,ae=ae,model=model,scheduler=DDIMScheduler,device='cuda',factor=factor,
                amp=info['amp'],encode_amp=bool(manifest.get('configuration',{}).get('amp',manifest.get('amp',info['amp']))),info=info)


def reconstruct_latent(context,z,condition_tensor,noise_level,actual_seed,step_callback=None):
    """Standard partial-noising DDIM chain, shared with combined inpainting."""
    torch=context['torch'];device=context['device']
    sampler=context['scheduler'](**context['info']['scheduler_config'])
    sampler.set_timesteps(num_inference_steps=1000)
    chain=[int(t) for t in sampler.timesteps if int(t)<=noise_level]
    if chain!=list(range(noise_level,-1,-1)):
        raise ValueError('Expected exact consecutive DDIM steps from selected noise level to zero.')
    generator=torch.Generator(device=device).manual_seed(actual_seed)
    noise=torch.randn(z.shape,device=device,generator=generator)
    t=torch.full((1,),noise_level,device=device,dtype=torch.long)
    current=sampler.add_noise(original_samples=z,noise=noise,timesteps=t)
    for index,step in enumerate(chain,1):
        t=torch.full((1,),step,device=device,dtype=torch.long)
        with torch.amp.autocast(device_type=device,enabled=context['amp']):
            prediction=context['model'](torch.cat((current,condition_tensor),dim=1) if condition_tensor.shape[1] else current,timesteps=t)
        current,_=sampler.step(prediction.float(),step,current.float(),eta=0.)
        if step_callback is not None:step_callback(index,step)
    return current


def run_case(args,context,progress=event):
    """Numerical inference uses the same full reverse chain as script 10."""
    import numpy as np
    import SimpleITK as sitk
    torch=context['torch'];device=context['device'];ae=context['ae'];model=context['model']
    factor=context['factor'];use_amp=context['amp']
    ct,x,fg=read_inputs(args.input_ct,args.mask)
    heart_images=read_conditions(args.model_id,args.heart_masks,args.effusion_mask,ct)
    condition=pool_conditions(args.model_id,heart_images)
    structures=profile(args.model_id)['structures']
    mask_paths=list(args.heart_masks)+([args.effusion_mask] if args.effusion_mask else [])
    output=Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    paths={key:str(output/name) for key,name in dict(
        reconstruction='mean_reconstruction.nii.gz',error='mean_absolute_error.nii.gz',
        error_pericardium='mean_absolute_error_pericardium.nii.gz',
        ae_reconstruction='autoencoder_only_reconstruction.nii.gz',ae_error='autoencoder_only_error.nii.gz',
        ae_error_pericardium='autoencoder_only_error_pericardium.nii.gz',
        variability='seed_variability_std_pericardium.nii.gz').items()}
    report=dict(run_type='reconstruction',status='running',purpose='interactive_frozen_model_reconstruction_error',
                patient=args.patient,input_ct=str(args.input_ct),mask=str(args.mask),
                ct_sha256=sha(args.input_ct),mask_sha256=sha(args.mask),noise_level=args.noise_level,
                seeds=args.seeds,sampling_grid_steps=1000,ddim_eta=0.,
                heart_masks={name:dict(path=str(path),sha256=sha(path)) for name,path in zip(structures,mask_paths)},
                condition_sha256=hashlib.sha256(condition.tobytes()).hexdigest(),
                native_grid=dict(size=ct.GetSize(),spacing=ct.GetSpacing(),origin=ct.GetOrigin(),direction=ct.GetDirection()),
                outputs=paths,**context['info'],
                interpretation='Exploratory reconstruction errors, not disease probabilities or a calibrated diagnosis. '
                               'Known training/validation/test membership is recorded; this viewer run is not held-out evaluation.')
    started=time.monotonic()
    write_json(output/'run_report.json',report)
    def write(values,path):
        if values.shape!=x.shape or not np.isfinite(values).all():raise ValueError('Invalid reconstructed output.')
        image=sitk.GetImageFromArray(np.asarray(values,dtype=np.float32));image.CopyInformation(ct)
        sitk.WriteImage(image,str(path),True)
    def decode(z):
        with torch.amp.autocast(device_type=device,enabled=use_amp):
            values=ae.decode(z/factor)[0,0].float().cpu().numpy()
        if values.shape!=x.shape or not np.isfinite(values).all():raise ValueError('Non-finite or wrong-size reconstruction.')
        return values
    try:
        with torch.inference_mode():
            # Fixed anatomical occupancy channels stay unchanged through the reverse chain.
            condition_tensor=torch.from_numpy(condition)[None].to(device)
            progress('Encoding the prepared CT with the frozen autoencoder',phase='encoding')
            tensor=torch.from_numpy(np.ascontiguousarray(x))[None,None].to(device)
            with torch.amp.autocast(device_type=device,enabled=context['encode_amp']):
                raw,_=ae.encode(tensor)
            z=raw.float()*factor
            if tuple(z.shape[1:])!=LATENT_SHAPE or not torch.isfinite(z).all():
                raise ValueError('Unexpected/non-finite encoded latent.')
            del tensor,raw
            progress('Creating the autoencoder baseline',phase='baseline')
            baseline=decode(z);baseline_error=np.abs(baseline-x)
            write(baseline,paths['ae_reconstruction']);write(baseline_error,paths['ae_error'])
            write(baseline_error*fg,paths['ae_error_pericardium'])
            mean,m2,mean_error=(np.zeros_like(x) for _ in range(3))
            total=(args.noise_level+1)*len(args.seeds)
            for n,seed in enumerate(args.seeds,1):
                patient_seed=int(hashlib.sha256(args.patient.encode()).hexdigest()[:8],16)
                def step_done(index,step):
                    if index==1 or index%5==0 or index==args.noise_level+1:
                        progress(f'Diffusion seed {n}/{len(args.seeds)} · timestep {step}',
                                 (n-1)*(args.noise_level+1)+index,total,
                                 phase='denoising',seed_index=n,seed=seed,timestep=step)
                current=reconstruct_latent(context,z,condition_tensor,args.noise_level,(patient_seed+seed)%2**32,step_done)
                progress(f'Decoding reconstruction seed {n}/{len(args.seeds)}',n*(args.noise_level+1),total,
                         phase='decoding',seed_index=n,seed=seed,timestep=0)
                decoded=decode(current);error=np.abs(decoded-x)
                delta=decoded-mean;mean+=delta/n;m2+=delta*(decoded-mean);mean_error+=(error-mean_error)/n
                del current
                progress(f'Reconstruction seed {n}/{len(args.seeds)} complete',n*(args.noise_level+1),total,
                         phase='seed_complete',seed_index=n,seed=seed,timestep=0)
            progress('Saving reconstruction and error maps',total,total,phase='saving')
            write(mean,paths['reconstruction']);write(mean_error,paths['error'])
            write(mean_error*fg,paths['error_pericardium'])
            write(np.sqrt(np.maximum(m2/len(args.seeds),0))*fg,paths['variability'])
        report.update(status='complete',reverse_steps_per_seed=args.noise_level+1,
                      runtime_seconds=time.monotonic()-started,
                      metrics=dict(autoencoder_cardiac_mae=float(baseline_error[fg].mean()),
                                   diffusion_cardiac_mae=float(mean_error[fg].mean())),
                      error_definition='Mean of absolute residuals across individual seed reconstructions, not absolute error of the mean reconstruction.',
                      seed_std_definition='Population standard deviation across seed reconstructions; not calibrated uncertainty.')
        write_json(output/'run_report.json',report)
        return paths
    except BaseException as exc:
        report.update(status='failed',error=str(exc),runtime_seconds=time.monotonic()-started)
        write_json(output/'run_report.json',report)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input-ct','mask','autoencoder','diffusion','latent-dir','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--model-id',choices=tuple(PROFILES),default='heart')
    parser.add_argument('--heart-masks',type=Path,nargs=7,default=[])
    parser.add_argument('--effusion-mask',type=Path)
    parser.add_argument('--patient',required=True)
    parser.add_argument('--noise-level',type=int,default=250)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,123,456])
    args=parser.parse_args()
    if not 1<=args.noise_level<=999 or len(args.seeds)>20 or any(not 0<=s<2**32 for s in args.seeds):parser.error('Invalid noise timestep or seeds.')
    args.seeds=list(dict.fromkeys(args.seeds))
    if Path(args.output_dir).exists() and any(Path(args.output_dir).iterdir()):
        parser.error('Inference output must be empty; previous outputs will not be overwritten.')
    ct,_,_=read_inputs(args.input_ct,args.mask)
    read_conditions(args.model_id,args.heart_masks,args.effusion_mask,ct)
    run_case(args,load_models(args))
    event('Anomaly maps saved',phase='complete')


if __name__=='__main__':main()
