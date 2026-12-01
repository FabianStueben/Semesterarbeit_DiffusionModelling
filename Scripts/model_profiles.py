# Retained semester thesis implementation. Original file: _pathology_visual_backend/model_profiles.py
"""Model choices and provenance labels; no Qt or torch dependency."""
import json
from pathlib import Path
from mask_conditioning import STRUCTURES, PART_KEYS, same_grid, validate_heart_images

PROFILES = {
    'baseline': dict(name='No masks baseline', experiment='combined_ldm_v1', structures=()),
    'heart_v1': dict(name='v1', experiment='combined_mask_conditioned_v1', structures=STRUCTURES),
    'heart': dict(name='v2', experiment='combined_mask_conditioned_2020_2021_v2', structures=STRUCTURES),
    'heart_effusion': dict(name='Heart + effusion masks', experiment='combined_mask_effusion_2014_2019_v1',
                          structures=STRUCTURES+('pericardial_effusion',)),
}
DEFAULT_MODEL = 'heart_effusion'

def profile(model_id):
    try:return PROFILES[model_id]
    except KeyError:raise ValueError('Select a supported model: heart_v1, heart or heart_effusion.')

def required_keys(model_id):
    count=len(profile(model_id)['structures'])
    return (PART_KEYS if count else ()) + (('pericardial_effusion',) if count==8 else ())

def requirements(model_id):
    count=len(profile(model_id)['structures'])
    return ('No conditioning masks' if not count else '7 heart masks'+(' + pericardial effusion' if count==8 else '')) + '. Pericardium is used for error scoring in every model.'

def validate_case(model_id, reference, pericardium, images):
    import numpy as np
    import SimpleITK as sitk
    if pericardium is None:raise ValueError('Missing pericardium mask. Import the matching prepared pericardium for error scoring.')
    if pericardium.GetNumberOfComponentsPerPixel()!=1 or not same_grid(pericardium,reference):
        raise ValueError('Pericardium must match the native prepared CT grid exactly.')
    values=sitk.GetArrayViewFromImage(pericardium)
    if not np.isin(values,(0,1)).all() or not values.any():raise ValueError('Pericardium must be a nonempty binary mask.')
    if required_keys(model_id):validate_heart_images(images,reference)
    if 'pericardial_effusion' in required_keys(model_id):
        image=images.get('pericardial_effusion')
        if image is None:raise ValueError('Missing pericardial_effusion mask. Prepare with effusion selected or import its prepared mask. An existing empty mask is valid; a missing mask is not.')
        if image.GetNumberOfComponentsPerPixel()!=1 or not same_grid(image,reference):
            raise ValueError('pericardial_effusion must match the native prepared CT grid exactly.')
        values=sitk.GetArrayViewFromImage(image)
        if not np.isin(values,(0,1)).all():raise ValueError('pericardial_effusion must be binary 0/1 (an empty mask is valid).')

def manifest_name(model_id):
    return 'conditioned_manifest.json' if profile(model_id)['structures'] else 'latent_manifest.json'

def defaults(project, model_id):
    p=profile(model_id);project=Path(project)
    diffusion=project/'data/diffusion_training'/p['experiment']/'best.pt'
    root=project/'data/diffusion_inputs'/p['experiment']
    # Prefer the trainer's recorded export, especially for the original /latents layout.
    try:
        config=json.loads((diffusion.parent/'run_config.json').read_text())
        candidate=Path(config['latent_dir']).expanduser()
        if candidate.is_dir():root=candidate
    except (OSError,ValueError,KeyError,TypeError):pass
    if not (root/manifest_name(model_id)).is_file() and (root/'latents'/manifest_name(model_id)).is_file():root=root/'latents'
    ae=root/'frozen_autoencoder/best.pt'
    try:
        from mask_conditioning import autoencoder_path
        manifest=json.loads((root/manifest_name(model_id)).read_text())
        ae=autoencoder_path(root,manifest)
    except (OSError,ValueError,KeyError,TypeError):pass
    return dict(diffusion=str(diffusion),latent_dir=str(root),autoencoder=str(ae))

def model_label(report, options=None):
    """Use recorded provenance for old runs too, without guessing from epoch/hash."""
    options=options or {}
    experiment=report.get('experiment') or report.get('model_experiment')
    path=report.get('diffusion_checkpoint') or options.get('diffusion','')
    if not experiment and path:experiment=Path(path).parent.name
    for selected in PROFILES.values():
        if experiment==selected['experiment']:
            return selected['name']+' · '+str(experiment)
    explicit=report.get('model_name')
    if explicit:return f'{explicit} · {experiment}' if experiment else str(explicit)
    structures=report.get('structures')
    channels=report.get('diffusion_model_config',{}).get('in_channels')
    if isinstance(structures,list) and structures:
        kind='Heart + effusion masks' if 'pericardial_effusion' in structures else 'Heart masks'
    elif channels==4 or report.get('conditioning_method')=='none':kind='No mask conditioning'
    else:kind=''
    return ' · '.join(v for v in (kind,experiment) if v) or 'Unknown model (legacy run)'
