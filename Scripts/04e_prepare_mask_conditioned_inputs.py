#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 7d_prepare_mask_conditioned_inputs.py
"""Prepare CT latents + matched heart masks. Does NOT launch diffusion training.

Keep mask_conditioning_common.py beside this file. Uses original patient splits
from 7c's original latent manifest; requires no old augmented CT/latent files.
Run after segmentation completes. --check-only can inspect progress meanwhile.
Exclusions can be edited before export; changing them after export needs a NEW
--name. Masks are geometry-checked, not automatically anatomically approved.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np
from mask_conditioning_common import (PROJECT, EXPERIMENT, STRUCTURES, GROUPS,
    LATENT_SHAPE, sha, digest, child, atomic_json, exclusions, check_splits,
    read_case, pool_masks, augment_case, save_pair, load_pair)

# USER SETTINGS. Only original TRAINING patients receive additional views.
MANUAL_EXCLUDED_PATIENT_IDS = (
    'IRM_14-0684',
    'IRM_14-1298',
    'IRM_14-1347',
)
VARIANTS_PER_TRAINING_CT = 5
ROTATION_DEGREES = 10.0
SCALE_CHANGE = 0.05
SHIFT_MM = 3.0
SEED = 42


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--source-manifest', type=Path, help='Default: data/diffusion_inputs/combined_ldm_v1/latents/latent_manifest.json')
    p.add_argument('--autoencoder', type=Path, help='Default: frozen checkpoint in the source manifest; SHA must match.')
    p.add_argument('--exclude-file', type=Path, action='append', help='Repeatable text files with patient IDs; default automatically reads data/heart_structure_masks/failed_patient_ids.txt if present.')
    p.add_argument('--name', default=EXPERIMENT)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--variants', type=int, default=VARIANTS_PER_TRAINING_CT)
    p.add_argument('--rotation-deg', type=float, default=ROTATION_DEGREES)
    p.add_argument('--scale-change', type=float, default=SCALE_CHANGE)
    p.add_argument('--shift-mm', type=float, default=SHIFT_MM)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--fp32', action='store_true')
    p.add_argument('--check-only', action='store_true', help='Validate files and write eligibility reports; no AE loading/encoding.')
    p.add_argument('--resume', action='store_true', help='Continue identical preparation; verify and reuse completed pairs.')
    p.add_argument('--allow-needs-review', action='store_true', help='Only after visual approval: accept complete mask sets flagged needs_review by script 3b.')
    a = p.parse_args(argv)
    if (a.variants < 0 or a.threads < 1 or not 0 <= a.rotation_deg <= 30
            or not 0 <= a.scale_change < .3 or not 0 <= a.shift_mm <= 20):
        p.error('Invalid augmentation ranges, number of variants or threads.')
    if not a.name or any(not(c.isalnum() or c in '_-') for c in a.name):
        p.error('Use a simple experiment name.')
    a.project_dir = a.project_dir.expanduser().resolve()
    def absolute(value):
        value = value.expanduser()
        return (value if value.is_absolute() else a.project_dir/value).resolve()
    a.source_manifest = absolute(a.source_manifest or Path('data/diffusion_inputs/combined_ldm_v1/latents/latent_manifest.json'))
    a.output_dir = absolute(a.output_dir or Path('data/diffusion_inputs')/a.name)
    a.exclude_file = [absolute(v) for v in a.exclude_file] if a.exclude_file else []
    automatic = a.project_dir/'data/heart_structure_masks/failed_patient_ids.txt'
    if automatic.is_file() and automatic not in a.exclude_file:
        a.exclude_file.append(automatic)
    if a.autoencoder: a.autoencoder = absolute(a.autoencoder)
    return a


def eligibility(a, source, excluded):
    selected = {g: [] for g in GROUPS}; rejected = []
    for group in GROUPS:
        for r in source['splits'][group]:
            try:
                if r['patient'] in excluded:
                    raise ValueError('Patient is on the exclusion list.')
                ct_path = child(a.project_dir, r['ct'])
                cohort = 'semi' if 'Semi_Healthy_Prepared' in ct_path.parts else 'healthy'
                state_path = a.project_dir/'data/heart_structure_masks/state'/cohort/(ct_path.parent.name+'.json')
                if state_path.exists():
                    state = json.loads(state_path.read_text())
                    if state['status'] not in ('complete', 'needs_review'):
                        raise ValueError(f'Segmentation state is {state["status"]}.')
                    if state['status'] == 'needs_review' and not a.allow_needs_review:
                        raise ValueError('Segmentation needs visual review; use --allow-needs-review only after approval.')
                ct, p, masks, paths = read_case(a.project_dir, r)
                hashes = {str(path.relative_to(a.project_dir)): sha(path) for path in paths}
                item = dict(r, split=group, source_sha256=hashes)
                selected[group].append(item)
                del ct, p, masks
                print(f'ELIGIBLE {group}: {r["patient"]}', flush=True)
            except Exception as exc:
                rejected.append(dict(patient=r['patient'], split=group, ct=r['ct'], reason=f'{type(exc).__name__}: {exc}'))
                print(f'EXCLUDED {group}: {r["patient"]}: {exc}', flush=True)
    return selected, rejected


def main(argv=None):
    a = arguments(argv); started = time.monotonic()
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(a.threads)
    source = json.loads(a.source_manifest.read_text())
    if source.get('status') != 'complete' or source.get('encoding') != 'latent_mean':
        raise ValueError('Expected 7c original latent manifest, not an augmented-only manifest.')
    check_splits(source['splits'])
    # Protect each source cohort folder; output is allowed under PROJECT/data.
    for group in GROUPS:
        for r in source['splits'][group]:
            for key in ('ct', 'mask'):
                relative = Path(r[key])
                if relative.is_absolute() or '..' in relative.parts or len(relative.parts) < 2:
                    raise ValueError('Expected cohort-relative prepared source paths.')
                protected = (a.project_dir/relative.parts[0]).resolve()
                if a.output_dir == protected or protected in a.output_dir.parents or a.output_dir in protected.parents:
                    raise ValueError('Output must be separate from source CT/mask folders.')
    excluded = exclusions(a.exclude_file, MANUAL_EXCLUDED_PATIENT_IDS)
    if not a.exclude_file:
        print('No exclusion text file yet: complete mask sets will be checked; add failed/manual IDs before the full export.', flush=True)
    selected, rejected = eligibility(a, source, excluded)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(status='eligibility_only', source_manifest=str(a.source_manifest),
                  exclusion_files=[str(v) for v in a.exclude_file], explicit_excluded_ids=sorted(excluded),
                  eligible_counts={g:len(selected[g]) for g in GROUPS}, excluded=rejected,
                  note='File checks do not establish anatomical correctness. Keep original patient splits.')
    atomic_json(report, a.output_dir/'eligibility_report.json')
    with (a.output_dir/'excluded_cases.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['patient', 'split', 'ct', 'reason']); writer.writeheader(); writer.writerows(rejected)
    print('Eligible counts: '+str(report['eligible_counts']), flush=True)
    if a.check_only:
        print(f'Checks finished; no latents encoded. Report: {a.output_dir/"eligibility_report.json"}')
        return 0
    if any(not selected[g] for g in GROUPS):
        raise ValueError('A filtered split is empty; inspect eligibility_report.json. No new split will be invented.')
    checkpoint = a.autoencoder or Path(source['checkpoint']).expanduser().resolve()
    if sha(checkpoint) != source['checkpoint_sha256']:
        raise ValueError('Autoencoder SHA does not match the source manifest.')
    configuration = dict(format='heart_mask_conditioning_v1', source_manifest_sha256=sha(a.source_manifest),
        checkpoint_sha256=source['checkpoint_sha256'], structures=list(STRUCTURES), selected=selected,
        excluded_ids=sorted(excluded), variants=a.variants, rotation_degrees=a.rotation_deg,
        scale_change=a.scale_change, shift_mm=a.shift_mm, seed=a.seed,
        amp=(a.device=='cuda' and not a.fp32), mask_pooling='mean occupancy over 4x4x4 blocks',
        device=a.device, allow_needs_review=a.allow_needs_review)
    signature = digest(configuration)
    manifest_path = a.output_dir/'conditioned_manifest.json'
    if manifest_path.exists():
        if not a.resume:
            raise ValueError('Preparation already exists. Use --resume for identical inputs or a NEW --name after changing exclusions/settings.')
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('preparation_signature') != signature:
            raise ValueError('Preparation inputs/exclusions/settings changed. Use a NEW --name.')
    else:
        allowed = {'eligibility_report.json', 'excluded_cases.csv', '.preparation.lock'}
        if any(v.name not in allowed for v in a.output_dir.iterdir()):
            raise ValueError('Untracked output files found; use a NEW --name.')
        manifest = dict(format='heart_mask_conditioning_v1', status='in_progress',
            preparation_signature=signature, configuration=configuration, checkpoint_relative='frozen_autoencoder/best.pt',
            checkpoint_sha256=source['checkpoint_sha256'], structures=list(STRUCTURES),
            input_size_xyz=[208,208,208], spacing_mm=[1.,1.,1.], latent_shape_czyx=list(LATENT_SHAPE),
            condition_shape_czyx=[7,52,52,52], mask_pooling='mean occupancy over 4x4x4 blocks',
            encoding='latent_mean', stored_values='raw_unscaled', data_root=str(a.project_dir),
            original_patient_splits={g:[r['patient'] for r in selected[g]] for g in GROUPS},
            excluded=rejected, splits={g:[] for g in GROUPS})
    import fcntl
    preparation_lock = (a.output_dir/'.preparation.lock').open('a')
    try: fcntl.flock(preparation_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        preparation_lock.close()
        raise RuntimeError('Another preparation process is using this output directory.')
    try:
        snapshot = a.output_dir/manifest['checkpoint_relative']; snapshot.parent.mkdir(parents=True, exist_ok=True)
        if snapshot.exists():
            if sha(snapshot) != source['checkpoint_sha256']: raise ValueError('Frozen checkpoint differs.')
        else:
            temp = snapshot.with_suffix('.pt.tmp'); shutil.copy2(checkpoint, temp); temp.replace(snapshot)
        atomic_json(manifest, manifest_path)
        import torch
        from generative.networks.nets import AutoencoderKL
        torch.set_num_threads(a.threads)
        if a.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable.')
        saved = torch.load(snapshot, map_location='cpu', weights_only=False)  # trusted OWN training checkpoint
        if digest(saved['model_config']) != digest(source['model_config']):
            raise ValueError('Autoencoder architecture differs from export manifest.')
        expected = {g:{(r['patient'],r['ct'],r['mask']) for r in source['splits'][g]} for g in GROUPS}
        actual = {g:{(r['patient'],r['ct'],r['mask']) for r in saved['splits'][g]} for g in GROUPS}
        if expected != actual: raise ValueError('Source split membership differs from the frozen autoencoder.')
        if (tuple(saved['training_size']) != (208,208,208) or tuple(saved['spacing']) != (1.,1.,1.)
                or saved['model_config']['latent_channels'] != 4):
            raise ValueError('Expected the existing 208^3, 1-mm, four-channel autoencoder.')
        model = AutoencoderKL(**saved['model_config']); model.load_state_dict(saved['model_state_dict'], strict=True)
        model.to(a.device).eval().requires_grad_(False); del saved
        existing = {r['sample_id']:r for group in GROUPS for r in manifest['splits'][group]}
        total = sum(len(selected[g]) * (a.variants+1 if g=='train' else 1) for g in GROUPS)
        completed = 0
        def stop(_signal, _frame): raise KeyboardInterrupt
        previous = signal.signal(signal.SIGTERM, stop)
        try:
            with torch.inference_mode():
                for group in GROUPS:
                    for record in selected[group]:
                        ct, pericardium, masks, paths = read_case(a.project_dir, record)
                        if {str(p.relative_to(a.project_dir)):sha(p) for p in paths} != record['source_sha256']:
                            raise ValueError('Source CT/masks changed during preparation; use a NEW --name.')
                        key = digest(record['ct'])[:12]
                        for variant in range(a.variants+1 if group=='train' else 1):
                            sample_id = f'{record["patient"]}_{key}_v{variant:02d}'
                            if sample_id in existing:
                                old = existing[sample_id]; path = child(a.output_dir, old['latent'])
                                if sha(path) != old['latent_sha256']: raise ValueError('Cached pair checksum differs.')
                                load_pair(path); completed += 1; continue
                            transformed, transformed_masks, transform = ct, masks, None
                            if variant:
                                variant_seed = int(digest([a.seed, record['ct'], variant])[:16], 16)
                                transformed, transformed_masks, transform = augment_case(ct, pericardium, masks,
                                    variant_seed, a.rotation_deg, a.scale_change, a.shift_mm)
                            array = sitk.GetArrayFromImage(transformed).astype(np.float32)
                            x = torch.from_numpy(np.ascontiguousarray(array))[None,None].to(a.device)
                            with torch.amp.autocast(a.device, enabled=configuration['amp'], dtype=torch.float16):
                                mu, _ = model.encode(x)
                            z = np.ascontiguousarray(mu[0].float().cpu().numpy())
                            condition = pool_masks(transformed_masks)
                            path = a.output_dir/group/(sample_id+'.npz'); save_pair(path, z, condition)
                            exported = dict(patient=record['patient'], ct=record['ct'], mask=record['mask'], split=group,
                                variant=variant, sample_id=sample_id, latent=str(path.relative_to(a.output_dir)),
                                latent_sha256=sha(path), transform=transform,
                                ct_origin_xyz=list(ct.GetOrigin()), ct_direction=list(ct.GetDirection()),
                                ct_spacing_xyz=list(ct.GetSpacing()), ct_size_xyz=list(ct.GetSize()))
                            manifest['splits'][group].append(exported); existing[sample_id]=exported
                            atomic_json(manifest, manifest_path); completed += 1
                            print(f'[{completed}/{total}] {group}: {sample_id}', flush=True)
                            del x, mu, z, condition, transformed, transformed_masks, array
            # Global population std over ELIGIBLE ORIGINAL training means only.
            count, mean, m2, originals = 0, 0., 0., 0
            for r in manifest['splits']['train']:
                if r['variant'] != 0: continue
                z, _ = load_pair(child(a.output_dir, r['latent'])); values = z.astype(np.float64)
                n, mu = values.size, float(values.mean()); delta = mu-mean
                local_m2 = float(np.square(values-mu).sum())
                m2 += local_m2 + delta*delta*count*n/(count+n)
                mean += delta*n/(count+n); count += n; originals += 1
            std = float(np.sqrt(m2/count))
            if not np.isfinite(std) or std < 1e-8: raise ValueError('Degenerate training latent scale.')
            scaling = dict(scope='eligible_original_training_patients_only', scale_factor=1/std,
                training_std=std, training_mean=mean, element_count=count, original_training_scans=originals,
                scale_applied_to_saved_arrays=False, mean_subtracted=False,
                checkpoint_sha256=source['checkpoint_sha256'], preparation_signature=signature,
                rule='Multiply ONLY z by scale_factor once in diffusion; divide z once before decoding. Never scale/noise masks.')
            atomic_json(scaling, a.output_dir/'latent_scaling.json')
            manifest.update(status='complete', runtime_seconds=time.monotonic()-started, samples=total)
            atomic_json(manifest, manifest_path)
        except BaseException as exc:
            manifest.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
            atomic_json(manifest, manifest_path); raise
        finally:
            signal.signal(signal.SIGTERM, previous)
        print(f'Finished: {total} latent/mask pairs; scale={1/std:.6f}.\nOutput: {a.output_dir}\nNext: run script 8b separately.', flush=True)
        return 0

    finally:
        fcntl.flock(preparation_lock, fcntl.LOCK_UN)
        preparation_lock.close()


if __name__ == '__main__':
    try: raise SystemExit(main())
    except KeyboardInterrupt:
        print('Stopped. Use --resume with identical inputs/settings to continue.', file=sys.stderr); raise SystemExit(130)
