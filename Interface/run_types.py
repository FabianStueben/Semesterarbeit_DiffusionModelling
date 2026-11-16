"""Run method metadata shared by the GUI and CUDA process (no Qt/torch)."""
import math
RUN_TYPES={'reconstruction':'Standard reconstruction','effusion_inpainting':'Full reconstruction + effusion inpainting'}

def run_type(report,options=None):
    return report.get('run_type',(options or {}).get('run_type','reconstruction'))

def run_name(report,options=None):
    if run_type(report,options)=='effusion_inpainting' and report and report.get('composition_version')!=2:
        return 'Effusion inpainting (legacy input surround)'
    return RUN_TYPES.get(run_type(report,options),'Unknown run type')

def validate_run_options(options):
    result=dict(options);kind=result.get('run_type','reconstruction')
    if kind not in RUN_TYPES:raise ValueError('Choose a supported anomaly run type.')
    result['run_type']=kind
    if kind=='effusion_inpainting':
        if result.get('model_id')!='heart_effusion':raise ValueError('Effusion inpainting uses the newest Heart + effusion masks model.')
        raw=result.get('noise_level',250);value=int(raw)
        if float(raw)!=value or not 1<=value<=999:raise ValueError('Reconstruction noise timestep must be between 1 and 999.')
        result['noise_level']=value
        result['composition_version']=2
        for key,default in [('edit_margin_mm',3.),('blend_mm',2.)]:
            value=float(result.get(key,default))
            if not math.isfinite(value) or value<0:raise ValueError('Inpainting margins must be finite and nonnegative.')
            result[key]=value
        for key,default,low,high in [('latent_halo',1,0,5),('resample_rounds',1,1,5)]:
            raw=result.get(key,default);value=int(raw)
            if float(raw)!=value or not low<=value<=high:raise ValueError(f'{key} must be an integer from {low} to {high}.')
            result[key]=value
    return result
