#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 7f_prepare_effusion_conditioned_inputs.py
"""Append effusion conditions to the previous 2014-2019 diffusion dataset.

Run AFTER 3e has exported pericardial-effusion masks. Keep the accompanying
mask_effusion_conditioning_common.py beside this script. This reuses the OLD
seven-mask input export, not the 2020/2021 run. No raw CTs, GPU, torch, new
augmentation, new AE encoding, or new patient splitting are required.

Defaults:
  source: data/diffusion_inputs/combined_mask_conditioned_v1
  prepared cases: Healthy_Prepared (supports cases moved from Semi_Healthy_Prepared)
  output: data/diffusion_inputs/combined_mask_effusion_2014_2019_v1

The CT, pericardium and seven existing heart masks must be byte-identical to
their original export provenance, even if their folder paths changed. The
existing latent z and first seven pooled conditions are reused exactly. Each
effusion mask is transformed using that sample's SAVED augmentation transform
and pooled to 52^3. A transformed myocardium anchor verifies alignment with the
cached condition. An effusion condition can be empty. Missing/ambiguous masks
and changed images stop preparation with an eligibility report; patients are
never silently reassigned. Explicit --exclude-file is available after review.

Only 2014-2019 patients ALREADY IN THE OLD SPLITS are considered; misplaced
2020/2021 cases are ignored. Five existing training augmentations are normally
reused. Validation/test receive their original view only. Scaling is calculated
from retained original TRAINING latents only; stored z remains raw/unscaled.
The old frozen autoencoder is copied into this independent output directory.

Examples:
  python -u Scripts/04g_prepare_effusion_inputs_experimental.py --check-only
  python -u Scripts/04g_prepare_effusion_inputs_experimental.py --resume
  python -u Scripts/04g_prepare_effusion_inputs_experimental.py --prepared-dirs Healthy_Prepared Semi_Healthy_Prepared

Reports: eligibility_report.json, excluded_cases.csv, patient_splits.json,
conditioned_manifest.json, latent_scaling.json. Existing model/input folders
are not modified. Use a NEW --name if inputs/settings change after export.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import shutil
import signal
import sys
import time

import numpy as np
from mask_effusion_conditioning_common import (
    PROJECT, EXPERIMENT, STRUCTURES, GROUPS, LATENT_SHAPE, CONDITION_SHAPE,
    sha, digest, child, atomic_json, check_splits, exclusions, read_case,
    pool_masks, save_pair, load_pair)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--source-input-dir', type=Path, default=Path('data/diffusion_inputs/combined_mask_conditioned_v1'))
    p.add_argument('--prepared-dirs', type=Path, nargs='+', default=[Path('Healthy_Prepared')])
    p.add_argument('--effusion-report-dir', type=Path, default=Path('data/pericardial_effusion_masks'))
    p.add_argument('--name', default=EXPERIMENT)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--exclude-file', type=Path, action='append', default=[])
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--check-only', action='store_true', help='Validate prepared files/provenance and write eligibility reports only.')
    p.add_argument('--resume', action='store_true', help='Reuse completed eight-channel pairs after checksum checks.')
    p.add_argument('--allow-needs-review', action='store_true', help='Accept effusion outputs flagged for review by 3e ONLY after visual inspection.')
    a = p.parse_args(argv)
    if a.threads < 1 or not re.fullmatch(r'[A-Za-z0-9_-]+', a.name):
        p.error('Threads must be positive and --name must use letters, digits, underscores or hyphens.')
    a.project_dir = a.project_dir.expanduser().resolve()
    def absolute(path):
        path = path.expanduser()
        return (path if path.is_absolute() else a.project_dir / path).resolve()
    a.source_input_dir = absolute(a.source_input_dir)
    a.prepared_dirs = [absolute(p) for p in a.prepared_dirs]
    a.effusion_report_dir = absolute(a.effusion_report_dir)
    a.output_dir = absolute(a.output_dir or Path('data/diffusion_inputs') / a.name)
    a.exclude_file = [absolute(p) for p in a.exclude_file]
    for protected in [a.source_input_dir, *a.prepared_dirs]:
        if a.output_dir == protected or protected in a.output_dir.parents or a.output_dir in protected.parents:
            p.error('Output must be separate from old inputs and prepared patient folders.')
    return a


def load_base(root):
    manifest = json.loads((root / 'conditioned_manifest.json').read_text())
    if (manifest.get('status') != 'complete' or manifest.get('format') != 'heart_mask_conditioning_v1'
            or manifest.get('structures') != list(STRUCTURES[:7])
            or manifest.get('encoding') != 'latent_mean' or manifest.get('stored_values') != 'raw_unscaled'):
        raise ValueError('Source must be the COMPLETE previous seven-mask input export, e.g. combined_mask_conditioned_v1.')
    original = {g: [r for r in manifest['splits'][g] if r['variant'] == 0] for g in GROUPS}
    check_splits(original)
    selected = manifest['configuration']['selected']
    if {g: {(r['patient'], r['ct'], r['mask']) for r in selected[g]} for g in GROUPS} != {
            g: {(r['patient'], r['ct'], r['mask']) for r in original[g]} for g in GROUPS}:
        raise ValueError('Previous selection and exported original patient membership differ.')
    seen = set()
    for g in GROUPS:
        originals = {(r['patient'], r['ct'], r['mask']) for r in original[g]}
        for r in manifest['splits'][g]:
            if (r['sample_id'] in seen or r['split'] != g
                    or (r['patient'], r['ct'], r['mask']) not in originals
                    or (g != 'train' and r['variant'] != 0)):
                raise ValueError('Invalid prior split/augmentation membership.')
            seen.add(r['sample_id'])
    checkpoint = child(root, manifest['checkpoint_relative'])
    if sha(checkpoint) != manifest['checkpoint_sha256']:
        raise ValueError('Previous frozen autoencoder SHA differs from the previous manifest.')
    scale = json.loads((root / 'latent_scaling.json').read_text())
    if (scale.get('scope') != 'eligible_original_training_patients_only'
            or scale.get('scale_applied_to_saved_arrays') is not False
            or scale.get('mean_subtracted') is not False
            or scale.get('checkpoint_sha256') != manifest['checkpoint_sha256']
            or scale.get('preparation_signature') != manifest['preparation_signature']
            or scale.get('original_training_scans') != len(original['train'])):
        raise ValueError('Previous training-only scaling provenance is invalid.')
    factor, std = float(scale['scale_factor']), float(scale['training_std'])
    if not math.isfinite(factor) or factor <= 0 or not math.isclose(factor * std, 1., rel_tol=1e-5):
        raise ValueError('Previous scale factor is invalid.')
    return manifest, original, checkpoint


def resolve_moved_case(project, folders, record):
    """Find the identical scan by patient ID + original filenames, never by proximity."""
    patient = record['patient']
    if len(folders.get(patient, [])) != 1:
        raise ValueError(f'Expected ONE prepared folder for {patient}; found {folders.get(patient, [])}')
    folder = folders[patient][0]
    ct = folder / Path(record['ct']).name
    mask = folder / Path(record['mask']).name
    if not ct.is_file() or not mask.is_file():
        raise FileNotFoundError(f'Original prepared CT/pericardium filenames missing inside {folder}')
    return dict(record, ct=str(ct.relative_to(project)), mask=str(mask.relative_to(project)),
                previous_ct=record['ct'], previous_mask=record['mask'])


def require_old_hashes(record, old_record, paths):
    expected = old_record['source_sha256']
    # CT and pericardium may have moved; their filenames and byte hashes must match.
    for old_key, current in ((old_record['ct'], paths[0]), (old_record['mask'], paths[1])):
        if sha(current) != expected.get(old_key):
            raise ValueError(f'{current.name} differs from the CT/pericardium used to create the cached latent.')
    for structure, current in zip(STRUCTURES[:7], paths[2:9]):
        candidates = [value for path, value in expected.items()
                      if Path(path).name in (structure + '_cardiac_208x208x208_1p0mm.nii.gz',
                                             structure + '_cardiac_208x208x208_1p0mm.nii')
                      or Path(path).name.startswith(structure + '_prepared_')]
        if len(candidates) != 1 or sha(current) != candidates[0]:
            raise ValueError(f'{structure} mask changed since the cached seven-mask export. Do not reuse stale latents/conditions.')


def select_cases(a, base):
    import SimpleITK as sitk
    excluded_ids = exclusions(a.exclude_file)
    folders = defaultdict(list)
    for root in a.prepared_dirs:
        if not root.is_dir():
            raise FileNotFoundError(f'Prepared directory not found: {root}')
        for folder in sorted(root.iterdir()):
            match = re.search(r'IRM[_-](\d{2})-(\d{4})(?!\d)', folder.name, re.I)
            if folder.is_dir() and match:
                folders[f'IRM_{match[1]}-{match[2]}'].append(folder.resolve())
    selected, rejected, problems = {g: [] for g in GROUPS}, [], []
    for g in GROUPS:
        for old in base['configuration']['selected'][g]:
            pid = old['patient']
            if not re.fullmatch(r'IRM_\d{2}-\d{4}', pid):
                raise ValueError(f'Invalid patient ID: {pid}')
            year = int(pid[4:6]) + 2000
            if year not in range(2014, 2020) or pid in excluded_ids:
                rejected.append(dict(patient=pid, split=g, reason='Outside 2014-2019' if year not in range(2014, 2020) else 'Explicit exclusion'))
                continue
            try:
                item = resolve_moved_case(a.project_dir, folders, old)
                ct, pericardium, masks, paths = read_case(a.project_dir, item)
                require_old_hashes(item, old, paths)
                hashes = {str(p.relative_to(a.project_dir)): sha(p) for p in paths}
                state_path = a.effusion_report_dir / 'state' / (pid + '.json')
                state = json.loads(state_path.read_text())
                if state.get('status') not in ('prepared', 'skipped') or state.get('output_sha256') != sha(paths[-1]):
                    raise ValueError('Missing/invalid 3e success provenance or changed effusion output.')
                if state.get('needs_review') and not a.allow_needs_review:
                    raise ValueError('Effusion needs visual review; only after approval use --allow-needs-review.')
                volume = int(np.count_nonzero(sitk.GetArrayViewFromImage(masks[-1]))) / 1000.
                item.update(split=g, source_sha256=hashes, effusion_volume_ml=volume,
                            effusion_provenance_signature=digest(dict(
                                source=state.get('source'), output_sha256=state['output_sha256'],
                                prepared_at=state.get('prepared_at'))))
                selected[g].append(item)
                print(f'ELIGIBLE {g}: {pid}; effusion {volume:.3f} mL', flush=True)
                del ct, pericardium, masks
            except Exception as exc:
                problems.append(dict(patient=pid, split=g, reason=f'{type(exc).__name__}: {exc}'))
                print(f'PROBLEM {g}: {pid}: {exc}', flush=True)
    return selected, rejected, problems


def load_base_pair(path):
    with np.load(path, allow_pickle=False) as data:
        z, condition = data['z'], data['condition']
    if (z.shape != LATENT_SHAPE or z.dtype != np.float32 or condition.shape != (7, 52, 52, 52)
            or condition.dtype != np.float16 or not np.isfinite(z).all() or not np.isfinite(condition).all()
            or condition.min() < 0 or condition.max() > 1 or any(not c.any() for c in condition)):
        raise ValueError(f'Invalid previous latent/condition pair: {path}')
    return z, condition


def apply_saved_transform(image, reference, transform):
    import SimpleITK as sitk
    if transform is None:
        return image
    convention = 'output=center+scale*rotation*(input-center)+translation; resample uses inverse'
    if transform.get('transform_convention') != convention:
        raise ValueError('Unsupported saved augmentation convention; cannot safely align the effusion mask.')
    forward = sitk.AffineTransform(3)
    forward.SetCenter(transform['center_physical_xyz'])
    forward.SetMatrix(transform['forward_matrix'])
    forward.SetTranslation(transform['translation_mm'])
    return sitk.Resample(image, reference, forward.GetInverse(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


def training_scaling(root, manifest, signature):
    count, mean, m2, originals = 0, 0., 0., 0
    for record in manifest['splits']['train']:
        if record['variant'] != 0:
            continue
        z, _ = load_pair(child(root, record['latent']))
        values = z.astype(np.float64)
        n, local_mean = values.size, float(values.mean())
        delta = local_mean - mean
        m2 += float(np.square(values - local_mean).sum()) + delta * delta * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
        originals += 1
    std = float(np.sqrt(m2 / count))
    if not np.isfinite(std) or std < 1e-8:
        raise ValueError('Degenerate training latent scale.')
    return dict(scope='eligible_original_training_patients_only', scale_factor=1/std,
                training_std=std, training_mean=mean, element_count=count, original_training_scans=originals,
                scale_applied_to_saved_arrays=False, mean_subtracted=False,
                checkpoint_sha256=manifest['checkpoint_sha256'], preparation_signature=signature,
                rule='Multiply ONLY z once by scale_factor in diffusion; divide once before decoding. Masks stay clean and unscaled.')


def main(argv=None):
    a = arguments(argv)
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(a.threads)
    started = time.monotonic()
    base, original, checkpoint = load_base(a.source_input_dir)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (a.output_dir / '.preparation.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another preparation process is using this output directory.')
    try:
        selected, rejected, problems = select_cases(a, base)
        counts = {g: len(selected[g]) for g in GROUPS}
        report = dict(status='eligibility_only', eligible_counts=counts, excluded=rejected,
                      problems=problems, source_input_dir=str(a.source_input_dir),
                      scope='Existing 2014-2019 split membership only; no 2020/2021 patients added.')
        atomic_json(report, a.output_dir / 'eligibility_report.json')
        with (a.output_dir / 'excluded_cases.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['patient', 'split', 'reason'])
            writer.writeheader()
            writer.writerows([*rejected, *problems])
        print(f'Eligible originals: {counts}; unresolved cases: {len(problems)}', flush=True)
        if problems:
            raise ValueError('Resolve eligibility_report.json problems, or explicitly exclude reviewed cases with --exclude-file. No patients were silently dropped.')
        check_splits(selected)
        atomic_json(dict(years=list(range(2014, 2020)), splits=selected), a.output_dir / 'patient_splits.json')
        if a.check_only:
            print('Prepared CT/mask checks passed. No new latent pairs or training created.', flush=True)
            return 0
        configuration = dict(format='heart_effusion_mask_conditioning_v1', source_manifest_sha256=sha(a.source_input_dir / 'conditioned_manifest.json'),
                             source_scaling_sha256=sha(a.source_input_dir / 'latent_scaling.json'),
                             checkpoint_sha256=base['checkpoint_sha256'], structures=list(STRUCTURES), selected=selected,
                             previous_augmentation=base['configuration'],
                             retained_years=list(range(2014, 2020)), allow_needs_review=a.allow_needs_review,
                             method='Reuse exact original z and seven conditions; append aligned pooled effusion')
        signature = digest(configuration)
        path = a.output_dir / 'conditioned_manifest.json'
        if path.exists():
            if not a.resume:
                raise ValueError('Preparation exists. Use --resume for identical inputs or a NEW --name.')
            manifest = json.loads(path.read_text())
            if manifest.get('preparation_signature') != signature:
                raise ValueError('Source inputs/settings changed. Use a NEW --name instead of mixing exports.')
        else:
            allowed = {'.preparation.lock', 'eligibility_report.json', 'excluded_cases.csv', 'patient_splits.json'}
            if any(p.name not in allowed for p in a.output_dir.iterdir()):
                raise ValueError('Untracked output files found; use a NEW --name.')
            manifest = dict(format='heart_effusion_mask_conditioning_v1', status='in_progress',
                            preparation_signature=signature, configuration=configuration,
                            checkpoint_relative='frozen_autoencoder/best.pt', checkpoint_sha256=base['checkpoint_sha256'],
                            structures=list(STRUCTURES), condition_shape_czyx=list(CONDITION_SHAPE),
                            latent_shape_czyx=list(LATENT_SHAPE), input_size_xyz=[208, 208, 208], spacing_mm=[1., 1., 1.],
                            mask_pooling='mean occupancy over 4x4x4 blocks', encoding='latent_mean', stored_values='raw_unscaled',
                            data_root=str(a.project_dir), original_patient_splits={g: [r['patient'] for r in selected[g]] for g in GROUPS},
                            excluded=rejected, splits={g: [] for g in GROUPS})
        target = a.output_dir / manifest['checkpoint_relative']
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(target) != base['checkpoint_sha256']:
            raise ValueError('New output contains a different frozen autoencoder.')
        if not target.exists():
            temporary = target.with_suffix('.pt.tmp')
            shutil.copy2(checkpoint, temporary)
            temporary.replace(target)
        atomic_json(manifest, path)
        def stop(signum, frame):
            raise KeyboardInterrupt
        previous = signal.signal(signal.SIGTERM, stop)
        existing = {r['sample_id']: r for g in GROUPS for r in manifest['splits'][g]}
        wanted = {g: {r['patient'] for r in selected[g]} for g in GROUPS}
        total = sum(r['patient'] in wanted[g] for g in GROUPS for r in base['splits'][g])
        completed = 0
        try:
            for g in GROUPS:
                for record in selected[g]:
                    ct, pericardium, masks, paths = read_case(a.project_dir, record)
                    if {str(p.relative_to(a.project_dir)): sha(p) for p in paths} != record['source_sha256']:
                        raise ValueError('Prepared CT/masks changed during preparation.')
                    original_conditions = pool_masks(masks[:7])
                    samples = [r for r in base['splits'][g] if r['patient'] == record['patient']]
                    if {record['previous_ct']} != {r['ct'] for r in samples}:
                        raise ValueError('Multiple or mismatched CTs for one patient in source manifest.')
                    variants = [r['variant'] for r in samples]
                    expected_variants = set(range(int(base['configuration']['variants']) + 1)) if g == 'train' else {0}
                    if set(variants) != expected_variants or len(variants) != len(set(variants)):
                        raise ValueError('Missing/duplicate previous augmentation variants.')
                    for old in samples:
                        old_path = child(a.source_input_dir, old['latent'])
                        if sha(old_path) != old['latent_sha256']:
                            raise ValueError(f'Previous latent pair missing/changed: {old_path}')
                        z, anatomy = load_base_pair(old_path)
                        if old['sample_id'] in existing:
                            cached = existing[old['sample_id']]
                            cached_path = child(a.output_dir, cached['latent'])
                            if sha(cached_path) != cached['latent_sha256']:
                                raise ValueError('Resumed eight-mask pair checksum changed.')
                            load_pair(cached_path)
                            completed += 1
                            continue
                        if old['variant'] == 0:
                            if old.get('transform') is not None or not np.array_equal(anatomy, original_conditions):
                                raise ValueError('Original seven mask conditions differ from current masks.')
                            effusion = masks[-1]
                        else:
                            if old.get('transform') is None:
                                raise ValueError('Augmented pair has no saved transform.')
                            anchor = apply_saved_transform(masks[0], ct, old['transform'])
                            if not np.array_equal(pool_masks([anchor])[0], anatomy[0]):
                                raise ValueError('Saved augmentation does not reproduce myocardium condition; refusing a misaligned effusion.')
                            effusion = apply_saved_transform(masks[-1], ct, old['transform'])
                        pooled_effusion = pool_masks([effusion])
                        condition = np.concatenate((anatomy, pooled_effusion), axis=0)
                        output = a.output_dir / g / (old['sample_id'] + '.npz')
                        save_pair(output, z, condition)
                        item = dict(old, ct=record['ct'], mask=record['mask'],
                                    previous_ct=old['ct'], previous_mask=old['mask'],
                                    latent=str(output.relative_to(a.output_dir)), latent_sha256=sha(output),
                                    previous_latent_sha256=old['latent_sha256'],
                                    effusion_mask=str(paths[-1].relative_to(a.project_dir)),
                                    effusion_mask_sha256=record['source_sha256'][str(paths[-1].relative_to(a.project_dir))],
                                    effusion_empty=not bool(pooled_effusion.any()))
                        manifest['splits'][g].append(item)
                        existing[item['sample_id']] = item
                        atomic_json(manifest, path)
                        completed += 1
                        print(f'[{completed}/{total}] {g}: {old["sample_id"]}; effusion empty={item["effusion_empty"]}', flush=True)
                    del ct, pericardium, masks, original_conditions
            if completed != total:
                raise ValueError('Unexpected pair count after export.')
            scaling = training_scaling(a.output_dir, manifest, signature)
            atomic_json(scaling, a.output_dir / 'latent_scaling.json')
            manifest.pop('error', None)
            manifest.update(status='complete', samples=total, runtime_seconds=time.monotonic() - started)
            atomic_json(manifest, path)
        except BaseException as exc:
            manifest.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
            atomic_json(manifest, path)
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)
        positive_train = sum(r['effusion_volume_ml'] > 0 for r in selected['train'])
        print(f'Finished: {total} pairs; originals {counts}; training scale {scaling["scale_factor"]:.6f}.\n'
              f'Training originals with nonempty effusion: {positive_train}/{counts["train"]}.\nOutput: {a.output_dir}', flush=True)
        if positive_train == 0:
            print('NOTE: Every training effusion mask is empty. This run cannot learn a response to nonempty effusion conditions from these data.', flush=True)
        print('Next: launch 05c_train_effusion_diffusion_experimental.py separately.', flush=True)
        return 0
    finally:
        lock.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Stopped. Rerun with --resume to continue identical inputs.', file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(1)
