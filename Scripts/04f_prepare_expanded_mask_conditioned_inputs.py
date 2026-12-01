#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 7e_prepare_expanded_mask_conditioned_inputs.py
"""Prepare the expanded 2020/2021 mask-conditioned diffusion dataset.

Keeps the existing frozen combined AutoencoderKL. Preserves all old split
assignments and exclusions from combined_mask_conditioned_v1; adds only new,
eligible 2020/2021 patients from Healthy_Prepared and Semi_Healthy_Prepared.
New eligible patients receive an approximately 80/10/10 split, separately by
year with a fixed seed. Five matched CT/mask augmentations per training CT.
Writes raw mean latents + seven pooled masks in the SAME format as 7d/8b.
One new scaling factor uses eligible ORIGINAL training latents only.
No autoencoder/diffusion training, no updates to previous manifests or splits.

Keep mask_conditioning_common.py beside this script (from scripts 7d/8b).
Defaults match the existing project and completed combined_mask_conditioned_v1.
  python -u Scripts/04f_prepare_expanded_mask_conditioned_inputs.py --check-only
  python -u Scripts/04f_prepare_expanded_mask_conditioned_inputs.py --resume
Settings may be edited below or overridden by CLI. --resume requires IDENTICAL
inputs/settings. Use a new --name after adding/removing cases or changing settings.
Exported .npz arrays contain z[4,52,52,52] and condition[7,52,52,52].
"""
import argparse
import csv
import json
import re
import shlex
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
MANUAL_EXCLUDED_PATIENT_IDS = ('IRM_14-0684', 'IRM_14-1298', 'IRM_14-1347')
NEW_EXPERIMENT = 'combined_mask_conditioned_2020_2021_v2'
VARIANTS_PER_TRAINING_CT = 5
ROTATION_DEGREES = 10.0
SCALE_CHANGE = 0.05
SHIFT_MM = 3.0
SEED = 42


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--previous-input-dir', type=Path, default=Path('data/diffusion_inputs/combined_mask_conditioned_v1'),
                   help='Previous COMPLETE 7d export; preserves eligible old cases and exclusions.')
    p.add_argument('--prepared-dirs', type=Path, nargs='+', default=[Path('Healthy_Prepared'), Path('Semi_Healthy_Prepared')])
    p.add_argument('--new-years', type=int, nargs='+', default=[2020, 2021], help='Years of previously unassigned patients to add.')
    p.add_argument('--source-manifest', type=Path, help='Default: data/diffusion_inputs/combined_ldm_v1/latents/latent_manifest.json')
    p.add_argument('--autoencoder', type=Path, help='Default: previous-input-dir/frozen_autoencoder/best.pt; SHA must match the original AE.')
    p.add_argument('--exclude-file', type=Path, action='append', help='Repeatable text files with patient IDs; default automatically reads data/heart_structure_masks/failed_patient_ids.txt if present.')
    p.add_argument('--name', default=NEW_EXPERIMENT)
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
    a.previous_input_dir = absolute(a.previous_input_dir)
    a.prepared_dirs = [absolute(p) for p in a.prepared_dirs]
    if any(not 2000 <= y <= 2099 for y in a.new_years) or not a.new_years:
        p.error('--new-years must contain years between 2000 and 2099.')
    a.new_years = sorted(set(a.new_years))
    for relative in ('data/preparation_2020_2021/failed_patient_ids.txt',):
        path = a.project_dir / relative
        if path.is_file() and path not in a.exclude_file:
            a.exclude_file.append(path)
    if not a.autoencoder:
        a.autoencoder = a.previous_input_dir / 'frozen_autoencoder/best.pt'
    else:
        a.autoencoder = absolute(a.autoencoder)
    for protected in [a.previous_input_dir, a.source_manifest.parent, *a.prepared_dirs]:
        if (a.output_dir == protected or protected in a.output_dir.parents
                or a.output_dir in protected.parents):
            p.error('New output must be separate from previous exports and prepared input folders.')
    for path in a.prepared_dirs:
        if not path.is_dir() or a.project_dir not in path.parents:
            p.error(f'Prepared source must be an existing folder beneath the project: {path}')
    if a.autoencoder: a.autoencoder = absolute(a.autoencoder)
    return a


def patient_id(text):
    match = re.search(r'IRM[_-](\d{2})-(\d{4})(?!\d)', text, re.I)
    if not match:
        raise ValueError(f'No patient ID in {text}')
    return f'IRM_{match[1]}-{match[2]}'


def load_expanded_source(a):
    original = json.loads(a.source_manifest.read_text())
    if original.get('status') != 'complete' or original.get('encoding') != 'latent_mean':
        raise ValueError('Expected the ORIGINAL 7c combined latent manifest for AE provenance.')
    check_splits(original['splits'])
    previous_path = a.previous_input_dir / 'conditioned_manifest.json'
    previous = json.loads(previous_path.read_text())
    if (previous.get('status') != 'complete' or previous.get('format') != 'heart_mask_conditioning_v1'
            or previous.get('structures') != list(STRUCTURES)
            or previous.get('checkpoint_sha256') != original['checkpoint_sha256']):
        raise ValueError('Previous mask-conditioned export is incomplete or uses another autoencoder/channel order.')
    old = previous['configuration']['selected']
    check_splits(old)
    for group in GROUPS:
        expected = {(r['patient'], r['ct'], r['mask']) for r in original['splits'][group]}
        if any((r['patient'], r['ct'], r['mask']) not in expected for r in old[group]):
            raise ValueError('Previous original patients do not match the original AE split assignments.')
        exported_originals = {(r['patient'], r['ct'], r['mask']) for r in previous['splits'][group] if r['variant'] == 0}
        if exported_originals != {(r['patient'], r['ct'], r['mask']) for r in old[group]}:
            raise ValueError('Previous selection differs from its exported original patients.')
    previous_excluded = set(previous['configuration'].get('excluded_ids', []))
    previous_excluded.update(r['patient'] for r in previous.get('excluded', []))
    # Preserve exclusions in ALL groups, including cases excluded only by file checks.
    for group in GROUPS:
        previous_excluded.update({r['patient'] for r in original['splits'][group]}
                                 - {r['patient'] for r in old[group]})
    baseline = {r['patient']: r['ct'] for rows in original['splits'].values() for r in rows}
    new, ignored, seen = [], [], {}
    for prepared in a.prepared_dirs:
        for folder in sorted(prepared.iterdir()):
            if not folder.is_dir() or not re.search(r'IRM[_-]\d{2}-\d{4}', folder.name, re.I):
                continue
            patient = patient_id(folder.name)
            if patient in seen:
                raise ValueError(f'Duplicate patient folder: {patient}: {seen[patient]} and {folder}')
            seen[patient] = str(folder)
            files = [p for p in folder.iterdir() if p.is_file() and p.name.startswith('CT_')
                     and p.name.endswith(('_masked_normalized.nii.gz', '_masked_normalized.nii'))]
            if patient in baseline:
                # Existing eligible/excluded patients are governed by the previous manifest.
                if len(files) != 1 or str(files[0].resolve().relative_to(a.project_dir)) != baseline[patient]:
                    raise ValueError(f'Existing patient CT moved, duplicated or missing: {patient}. Restore its original path.')
                continue
            year = 2000 + int(patient[4:6])
            if year not in a.new_years:
                ignored.append(dict(patient=patient, folder=str(folder), reason='Unassigned patient outside --new-years.'))
                continue
            if len(files) != 1:
                ignored.append(dict(patient=patient, folder=str(folder), reason=f'Expected one normalized CT, found {len(files)}.'))
                continue
            ct = files[0].resolve()
            if patient_id(ct.name) != patient:
                raise ValueError(f'Patient ID differs between folder and CT: {folder}')
            extension = '.nii.gz' if ct.name.endswith('.nii.gz') else '.nii'
            base = ct.name[len('CT_'):-len('_masked_normalized' + extension)]
            masks = [ct.with_name('pericardium_' + base + ext) for ext in ('.nii.gz', '.nii')]
            matches = [p for p in masks if p.is_file()]
            if len(matches) != 1:
                ignored.append(dict(patient=patient, folder=str(folder), reason=f'Expected one prepared pericardium mask, found {len(matches)}.'))
                continue
            new.append(dict(patient=patient, ct=str(ct.relative_to(a.project_dir)),
                            mask=str(matches[0].relative_to(a.project_dir)),
                            cohort='semi' if 'Semi_Healthy_Prepared' in ct.parts else 'healthy'))
    return dict(original, splits=old, autoencoder_splits=original['splits'], new_records=new,
                previous_excluded_ids=sorted(previous_excluded), ignored_discovery=ignored,
                previous_manifest_path=str(previous_path), previous_manifest_sha256=sha(previous_path))


def assign_new_patients(records, seed):
    """Patient-level, year-stratified 80/10/10; existing patients never enter here."""
    result = {g: [] for g in GROUPS}
    for year in sorted({r['patient'][4:6] for r in records}):
        rows = sorted((r for r in records if r['patient'][4:6] == year),
                      key=lambda r: digest([seed, year, r['patient']]))
        n = len(rows)
        counts = [int(.8*n), int(.1*n), int(.1*n)]
        fractions = [.8*n-counts[0], .1*n-counts[1], .1*n-counts[2]]
        order = sorted(range(3), key=lambda i: (-fractions[i], i))
        for i in order[:n-sum(counts)]:
            counts[i] += 1
        start = 0
        for group, count in zip(GROUPS, counts):
            result[group].extend(dict(r, split=group) for r in rows[start:start+count])
            start += count
    return result


def eligibility(a, source, excluded):
    selected = {g: [] for g in GROUPS}; rejected = []
    new_eligible = []
    for group, rows in [*((g, source['splits'][g]) for g in GROUPS), ('new', source['new_records'])]:
        for r in rows:
            try:
                if r['patient'] in excluded:
                    raise ValueError('Patient is on a carried-forward or current exclusion list.')
                ct_path = child(a.project_dir, r['ct'])
                cohort = 'semi' if 'Semi_Healthy_Prepared' in ct_path.parts else 'healthy'
                for report_root in (a.project_dir/'data/heart_structure_masks',
                                    a.project_dir/'data/preparation_2020_2021/heart_masks'):
                    state_path = report_root/'state'/cohort/(ct_path.parent.name+'.json')
                    if state_path.exists():
                        state = json.loads(state_path.read_text())
                        if state['status'] not in ('complete', 'needs_review'):
                            raise ValueError(f'Segmentation state is {state["status"]}: {state_path}')
                        if state['status'] == 'needs_review' and not a.allow_needs_review:
                            raise ValueError('Segmentation needs visual review; approve before --allow-needs-review.')
                ct, p, masks, paths = read_case(a.project_dir, r)
                hashes = {str(path.relative_to(a.project_dir)): sha(path) for path in paths}
                item = dict(r, source_sha256=hashes)
                if group == 'new':
                    new_eligible.append(item)
                else:
                    selected[group].append(dict(item, split=group))
                del ct, p, masks
                print(f'ELIGIBLE {group}: {r["patient"]}', flush=True)
            except Exception as exc:
                rejected.append(dict(patient=r['patient'], split=group, ct=r['ct'], reason=f'{type(exc).__name__}: {exc}'))
                print(f'EXCLUDED {group}: {r["patient"]}: {exc}', flush=True)
    new_splits = assign_new_patients(new_eligible, a.seed)
    for group in GROUPS:
        selected[group].extend(new_splits[group])
    source['new_patient_assignments'] = {g: [r['patient'] for r in new_splits[g]] for g in GROUPS}
    check_splits(selected)
    return selected, rejected


def main(argv=None):
    a = arguments(argv); started = time.monotonic()
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(a.threads)
    source = load_expanded_source(a)
    print('Existing eligible patients: ' + str({g: len(source['splits'][g]) for g in GROUPS}), flush=True)
    print(f'New candidate CTs: {len(source["new_records"])}', flush=True)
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
    excluded = exclusions(a.exclude_file, MANUAL_EXCLUDED_PATIENT_IDS) | set(source['previous_excluded_ids'])
    if not a.exclude_file:
        print('No exclusion text file yet: complete mask sets will be checked; add failed/manual IDs before the full export.', flush=True)
    selected, rejected = eligibility(a, source, excluded)
    for row in source['ignored_discovery']:
        rejected.append(dict(patient=row['patient'], split='unassigned', ct=row['folder'], reason=row['reason']))
    missing_old = sorted(set(source['previous_excluded_ids']) - {r['patient'] for r in rejected})
    rejected.extend(dict(patient=r['patient'], split='previous_exclusion', ct=r['ct'],
                         reason='Excluded in previous mask-conditioned preparation; not reintroduced.')
                    for g in GROUPS for r in source['autoencoder_splits'][g]
                    if r['patient'] in missing_old)
    print('New eligible assignments: ' + str({g: len(source['new_patient_assignments'][g]) for g in GROUPS}), flush=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(status='eligibility_only', source_manifest=str(a.source_manifest),
                  exclusion_files=[str(v) for v in a.exclude_file], explicit_excluded_ids=sorted(excluded),
                  eligible_counts={g:len(selected[g]) for g in GROUPS}, excluded=rejected,
                  new_patient_assignments=source['new_patient_assignments'],
                  carried_forward_excluded_ids=source['previous_excluded_ids'],
                  ignored_discovery=source['ignored_discovery'],
                  note='Existing assignments preserved. New eligible patients split ~80/10/10 by year. Geometry checks are not anatomical approval.')
    atomic_json(report, a.output_dir/'eligibility_report.json')
    with (a.output_dir/'excluded_cases.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['patient', 'split', 'ct', 'reason']); writer.writeheader(); writer.writerows(rejected)
    split_document = dict(status='eligible_patient_plan', data_root=str(a.project_dir),
        previous_manifest=source['previous_manifest_path'], previous_manifest_sha256=source['previous_manifest_sha256'],
        original_ae_manifest=str(a.source_manifest), seed=a.seed, new_years=a.new_years,
        new_patient_assignments=source['new_patient_assignments'], splits=selected,
        excluded_patient_ids=sorted(excluded | {r['patient'] for r in rejected}),
        note='Original patients only. No augmented validation/test cases. Previous split files are untouched.')
    atomic_json(split_document, a.output_dir/'patient_splits.json')
    print('Eligible counts: '+str(report['eligible_counts']), flush=True)
    print('Excluded patient IDs: ' + (', '.join(split_document['excluded_patient_ids']) or 'none'), flush=True)
    if a.check_only:
        print(f'Checks finished; no latents encoded. Report: {a.output_dir/"eligibility_report.json"}')
        return 0
    if not any(source['new_patient_assignments'].values()):
        raise ValueError('No eligible NEW patients. Inspect excluded_cases.csv and source folders before encoding.')
    if any(not selected[g] for g in GROUPS):
        raise ValueError('A filtered split is empty; inspect eligibility_report.json. No new split will be invented.')
    checkpoint = a.autoencoder or Path(source['checkpoint']).expanduser().resolve()
    if sha(checkpoint) != source['checkpoint_sha256']:
        raise ValueError('Autoencoder SHA does not match the source manifest.')
    configuration = dict(format='heart_mask_conditioning_v1', source_manifest_sha256=sha(a.source_manifest),
        checkpoint_sha256=source['checkpoint_sha256'], structures=list(STRUCTURES), selected=selected,
        previous_conditioned_manifest_sha256=source['previous_manifest_sha256'],
        new_years=a.new_years, new_patient_assignments=source['new_patient_assignments'],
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
        allowed = {'eligibility_report.json', 'excluded_cases.csv', 'patient_splits.json', '.preparation.lock'}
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
        expected = {g:{(r['patient'],r['ct'],r['mask']) for r in source['autoencoder_splits'][g]} for g in GROUPS}
        actual = {g:{(r['patient'],r['ct'],r['mask']) for r in saved['splits'][g]} for g in GROUPS}
        if expected != actual: raise ValueError('Original AE patient split provenance differs from the frozen autoencoder.')
        # New diffusion patients may differ; old AE validation/test patients must never become training patients.
        ae_held_out = {r['patient'] for g in ('validation', 'test') for r in saved['splits'][g]}
        if ae_held_out & {r['patient'] for r in selected['train']}:
            raise ValueError('AE held-out patient would enter diffusion training.')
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
        launch = [sys.executable, '-u', str(Path(__file__).with_name('05b_train_mask_conditioned_diffusion.py')),
                  '--latent-dir', str(a.output_dir), '--output-dir',
                  str(a.project_dir/'data/diffusion_training'/a.name)]
        print(f'Finished: {total} latent/mask pairs; scale={1/std:.6f}.\nOutput: {a.output_dir}', flush=True)
        print('Next training command (not launched):\n' + shlex.join(launch), flush=True)
        return 0

    finally:
        fcntl.flock(preparation_lock, fcntl.LOCK_UN)
        preparation_lock.close()


if __name__ == '__main__':
    try: raise SystemExit(main())
    except KeyboardInterrupt:
        print('Stopped. Use --resume with identical inputs/settings to continue.', file=sys.stderr); raise SystemExit(130)
