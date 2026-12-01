#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 7c_prepare_combined_latents.py
"""Prepare new combined-data diffusion inputs; never starts diffusion training.

Place in Scripts/ beside 04a_export_latents.py,
04b_augment_training_cts.py and 04c_encode_augmented_cts.py.
Freeze best AE/splits, export originals + training-only scaling, create training
CT variations, and encode variations with the SAME frozen AE. Old exports stay
unchanged. Use 05a_train_latent_diffusion.py separately after this completes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
# USER SETTINGS
EXPERIMENT = 'combined_ldm_v1'  # Must match EXPERIMENT in script 8a.
VARIANTS_PER_TRAINING_CT = 5
ROTATION_DEGREES = 10.0
SCALE_CHANGE = 0.05
SHIFT_MM = 3.0
SEED = 42

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def complete(path):
    if not path.exists(): return None
    obj=json.loads(path.read_text())
    if obj.get('status')!='complete':
        raise ValueError(f'Incomplete stage: {path}. Preserve/move the stage output before retrying; it will not be overwritten.')
    return obj

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,default=PROJECT)
    p.add_argument('--autoencoder-run',type=Path,help='Default: data/autoencoder_training/combined_augmented')
    p.add_argument('--name',default=EXPERIMENT)
    p.add_argument('--variants',type=int,default=VARIANTS_PER_TRAINING_CT)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.variants<1 or not a.name or any(not(c.isalnum() or c in '_-') for c in a.name):
        p.error('Variants must be positive; use a simple experiment name without spaces/slashes.')
    project=a.project_dir.expanduser().resolve()
    scripts=Path(__file__).resolve().parent
    source=(a.autoencoder_run or project/'data/autoencoder_training/combined_augmented').expanduser().resolve()
    inputs=project/'data/diffusion_inputs'/a.name
    snapshot=inputs/'frozen_autoencoder_run'
    latents=inputs/'latents'
    augmented=inputs/'augmented_training_cts'
    commands=[
        [sys.executable,str(scripts/'04a_export_latents.py'),'--data-dir',str(project),
         '--run-dir',str(snapshot),'--output-dir',str(latents)],
        [sys.executable,str(scripts/'04b_augment_training_cts.py'),'--latent-dir',str(latents),
         '--output-dir',str(augmented),'--variants',str(a.variants),'--rotation-deg',str(ROTATION_DEGREES),
         '--scale-change',str(SCALE_CHANGE),'--shift-mm',str(SHIFT_MM),'--seed',str(SEED)],
        [sys.executable,str(scripts/'04c_encode_augmented_cts.py'),'--latent-dir',str(latents),
         '--augmentation-dir',str(augmented)]
    ]
    if a.dry_run:
        import shlex
        for cmd in commands:print(shlex.join(cmd))
        return
    for cmd in commands:
        if not Path(cmd[1]).is_file():raise FileNotFoundError(f'Put the existing preparation script beside 7c: {cmd[1]}')
    for name in ('best.pt','splits.json'):
        if not (source/name).is_file():raise FileNotFoundError(source/name)
    snapshot.mkdir(parents=True,exist_ok=True)
    for name in ('best.pt','splits.json'):
        dst=snapshot/name
        if dst.exists():
            if sha(dst)!=sha(source/name):raise ValueError('Source best.pt/splits changed; use a NEW --name.')
        else:
            temporary=dst.with_suffix(dst.suffix+'.tmp')
            shutil.copy2(source/name,temporary);temporary.replace(dst)
    active=None
    stopping=False
    def stop(signum,frame):
        nonlocal stopping
        stopping=True
        if active is not None and active.poll() is None:active.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def execute(cmd):
        nonlocal active
        if stopping:raise SystemExit(0)
        import shlex
        print('\nRUN: '+shlex.join(cmd),flush=True)
        active=subprocess.Popen(cmd,cwd=project);code=active.wait();active=None
        if stopping:
            print('Preparation stopped. No further stages will start.',flush=True)
            raise SystemExit(0)
        if code:raise subprocess.CalledProcessError(code,cmd)
    print(f'Frozen autoencoder: {snapshot/"best.pt"}',flush=True)
    original=complete(latents/'latent_manifest.json')
    if original is None:
        execute(commands[0]);original=complete(latents/'latent_manifest.json')
    if original['checkpoint_sha256']!=sha(snapshot/'best.pt'):
        raise ValueError('Existing original latents use another AE; choose a NEW --name.')
    aug=complete(augmented/'augmentation_manifest.json')
    if aug is None:
        execute(commands[1]);aug=complete(augmented/'augmentation_manifest.json')
    expected=dict(variants_per_scan=a.variants,max_rotation_deg=ROTATION_DEGREES,
                  max_scale_change=SCALE_CHANGE,max_shift_mm=SHIFT_MM,seed=SEED)
    if (any(aug['configuration'].get(k)!=v for k,v in expected.items())
            or aug['source_manifest_sha256']!=sha(latents/'latent_manifest.json')):
        raise ValueError('Existing augmentation settings/source differ; use a NEW --name.')
    encoded=complete(latents/'augmented_latent_manifest.json')
    if encoded is None:
        execute(commands[2]);encoded=complete(latents/'augmented_latent_manifest.json')
    if (encoded['checkpoint_sha256']!=sha(snapshot/'best.pt')
            or encoded['augmentation_manifest_sha256']!=sha(augmented/'augmentation_manifest.json')):
        raise ValueError('Existing augmented latent provenance differs.')
    count=len(original['splits']['train'])+len(encoded['train'])
    print(f'\nPreparation finished: {count} training latents.\nLatent folder: {latents}\n'
          'Next: run 05a_train_latent_diffusion.py separately. No diffusion training was started.',flush=True)

if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,subprocess.CalledProcessError) as exc:
        print(f'Stopped: {exc}',file=sys.stderr,flush=True)
        raise SystemExit(1)
