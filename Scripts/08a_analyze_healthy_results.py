#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 16_analyze_healthy_results.py
"""Final healthy reconstruction analysis from COMPLETED script-13 caches.

CPU only. No checkpoints, CT loading, neural inference or model training.
Requires numpy, scipy, matplotlib. Never changes the source evaluation.
One common cutoff is recalibrated using all THREE diffusion models' validation
errors at t250, with equal voxel samples per patient and model. No test values
enter calibration. MAE/RMSE are preserved from the original seed-wise metrics.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
MODELS = ('baseline', 'heart_v1', 'heart')
LABELS = {'baseline': 'No-mask baseline', 'heart_v1': 'Heart masks v1',
          'heart': 'Expanded heart masks v2', 'autoencoder': 'Autoencoder'}
COLORS = {'baseline': '#be6a21', 'heart_v1': '#3267c8', 'heart': '#078c87',
          'autoencoder': '#666666'}
TIMESTEPS = [50, 100, 150, 250, 350, 500, 700, 900]
METRICS = ('cardiac_mae', 'cardiac_rmse', 'highlighted_percent',
           'highlighted_volume_ml', 'mean_seed_std', 'runtime_seconds')
METRIC_LABELS = {'cardiac_mae': 'MAE (normalized intensity)',
                 'cardiac_rmse': 'RMSE (normalized intensity)',
                 'highlighted_percent': 'Highlighted pericardium (%)',
                 'highlighted_volume_ml': 'Highlighted volume (mL)',
                 'mean_seed_std': 'Mean voxel-wise SD across seeds',
                 'runtime_seconds': 'Reconstruction time, all three seeds (s)'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--input-dir', type=Path, help='Completed script-13 output directory.')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--ae-dir', type=Path, help='Optional completed script-11 evaluation, from which ONLY the AE caches are read.')
    p.add_argument('--timesteps', type=int, nargs='+', default=TIMESTEPS)
    p.add_argument('--percentile', type=float, default=99.5)
    p.add_argument('--samples-per-patient', type=int, default=100_000)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--preview-patients', type=int, default=2,
                   help='First N sorted test IDs, independent of outcomes. 0 disables slice panels.')
    p.add_argument('--display-max', type=float, default=.15, help='Fixed error color scale for preview panels.')
    p.add_argument('--check-inputs', action='store_true', help='Check protocol and all requested error caches, with no outputs.')
    p.add_argument('--resume', action='store_true', help='Regenerate a report only when source files and analysis settings match.')
    a = p.parse_args(argv)
    if len(set(a.timesteps)) != len(a.timesteps) or 250 not in a.timesteps or any(not 1 <= t <= 999 for t in a.timesteps):
        p.error('Use unique timesteps 1-999 including the calibration timestep 250.')
    if not 90 <= a.percentile < 100 or a.samples_per_patient < 100 or a.bootstrap < 100:
        p.error('Require percentile in [90,100), samples >=100, bootstrap >=100.')
    if a.preview_patients < 0 or not math.isfinite(a.display_max) or a.display_max <= 0:
        p.error('Require preview-patients >=0 and finite display-max >0.')
    a.project_dir = a.project_dir.expanduser().resolve()
    a.input_dir = (a.input_dir or a.project_dir / 'data/healthy_evaluation/baseline_v1_v2_noise_sweep_v1').expanduser().resolve()
    a.output_dir = (a.output_dir or a.project_dir / 'data/healthy_evaluation/three_model_final_results_v2').expanduser().resolve()
    a.ae_dir = a.ae_dir.expanduser().resolve() if a.ae_dir else None
    a.timesteps = sorted(a.timesteps)
    for root in [a.input_dir, *([a.ae_dir] if a.ae_dir else [])]:
        if a.output_dir == root or a.output_dir in root.parents or root in a.output_dir.parents:
            p.error('Use an output folder separate from every input directory.')
    if not (a.input_dir / 'protocol.json').is_file():
        p.error(f'No protocol.json in {a.input_dir}. Finish script 13 first or set --input-dir to its output.')
    return a


def load_protocol(root):
    p = read_json(root / 'protocol.json')
    if digest({k: v for k, v in p.items() if k != 'signature'}) != p.get('signature'):
        raise ValueError(f'Invalid protocol signature: {root}')
    return p


def verify_protocol(a):
    p = load_protocol(a.input_dir)
    for key in MODELS:
        if key not in p.get('models', {}):
            raise ValueError(f'{key} is missing. Input must be the completed THREE-model script-13 evaluation.')
    if not set(a.timesteps) <= set(p.get('timesteps', [])):
        raise ValueError('Requested timesteps are absent from this evaluation. Finish script 13 for all levels, '
                         'or use --timesteps 250 and a separate output for a t250-only report.')
    if p.get('smoke') or p.get('ddim_eta') != 0 or p.get('region') != 'full pericardium including boundary':
        raise ValueError('Expected the non-smoke, full-pericardium DDIM eta=0 evaluation.')
    if p.get('error') != 'mean absolute residual over seeds; not residual of mean':
        raise ValueError('Unrecognized error definition. Cannot safely mix reconstruction metrics.')
    if p.get('seeds') != [42, 123, 456]:
        raise ValueError('Expected the three matched seeds 42, 123, 456.')
    cohort = p['cohort']
    for g in ('validation', 'test'):
        if not cohort.get(g) or len(cohort[g]) != len(set(cohort[g])):
            raise ValueError(f'Missing or duplicated {g} patients.')
        if any(Path(patient).name != patient for patient in cohort[g]):
            raise ValueError('Invalid patient identifier.')
    if set(cohort['validation']) & set(cohort['test']):
        raise ValueError('Validation and test cohorts overlap.')
    ae_hashes = {p['models'][k].get('autoencoder_sha256') for k in MODELS}
    if len(ae_hashes) != 1 or not next(iter(ae_hashes)):
        raise ValueError('The models must share the same recorded frozen autoencoder.')
    schedules = [digest(p['models'][k]['scheduler_config']) for k in MODELS]
    if len(set(schedules)) != 1:
        raise ValueError('Diffusion scheduler configurations differ.')
    for key in MODELS:
        c = p['models'][key]['model_config']
        if c.get('in_channels') != (4 if key == 'baseline' else 11) or c.get('out_channels') != 4:
            raise ValueError(f'Unexpected model channels: {key}')
        if not p['models'][key].get('checkpoint_sha256'):
            raise ValueError(f'Checkpoint provenance missing: {key}')
    if a.ae_dir:
        ap = load_protocol(a.ae_dir)
        if ('matched_diffusion_protocol_signature' in ap
                and ap['matched_diffusion_protocol_signature'] != p['signature']):
            raise ValueError('AE reference was prepared against a different diffusion evaluation protocol.')
        hashes = {v.get('autoencoder_sha256') for v in ap.get('models', {}).values()}
        if hashes != ae_hashes:
            raise ValueError('Optional AE evaluation uses different or missing AE checkpoint hashes.')
        for group in ('validation', 'test'):
            if not set(cohort[group]) <= set(ap['cohort'][group]):
                raise ValueError('Optional AE results have different held-out assignments.')
            for patient in cohort[group]:
                previous = {Path(k).name: v for k, v in ap['inputs'][patient].items()}
                current = {Path(k).name: v for k, v in p['input_sha256'][patient].items()}
                names = [n for n in current if n.startswith('CT_') or n.startswith('pericardium_')]
                if len(names) != 2 or any(previous.get(n) != current[n] for n in names):
                    raise ValueError(f'AE CT/pericardium source differs for {patient}.')
        if ap.get('threshold_region') != p['region']:
            raise ValueError('Optional AE scoring region differs.')
    return p


def cache_paths(a, group, model, patient, t):
    if model == 'autoencoder':
        folder = a.ae_dir / 'cases' / group / model / patient
        return folder / 'result.json', folder / 'cardiac_residuals.npz'
    folder = a.input_dir / 'cases' / group / model / patient / f't{t:04d}'
    return folder / 'result.json', folder / 'residuals.npz'


def load_cache(a, group, model, patient, t):
    meta, cache = cache_paths(a, group, model, patient, t)
    if not meta.is_file() or not cache.is_file():
        raise ValueError(f'Missing completed cache: {meta.parent}. Finish/resume the original evaluation first.')
    r = read_json(meta)
    expected_hash = r.get('residual_cache_sha256' if model == 'autoencoder' else 'cache_sha256')
    if r.get('status') != 'complete' or sha(cache) != expected_hash:
        raise ValueError(f'Incomplete or damaged error cache: {cache}')
    if any(r.get(k) != v for k, v in dict(split=group, method=model, patient=patient).items()):
        raise ValueError(f'Cache labels differ: {meta}')
    if model != 'autoencoder' and (r.get('timestep') != t or r.get('reverse_steps') != t + 1):
        raise ValueError(f'Timestep or reverse-step count differs: {meta}')
    with np.load(cache, allow_pickle=False) as z:
        e = z['error']
    if e.ndim != 1 or not e.size or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError(f'Expected finite, nonnegative 1D ROI errors: {cache}')
    if r.get('cardiac_voxels') != e.size or not np.isclose(r['voxel_volume_ml'], .001, rtol=0, atol=1e-9):
        raise ValueError(f'ROI count or 1-mm voxel volume differs: {meta}')
    for field in ('cardiac_mae', 'cardiac_rmse', 'mean_seed_std', 'runtime_seconds'):
        if not math.isfinite(float(r[field])) or r[field] < 0:
            raise ValueError(f'Invalid metric {field}: {meta}')
    if not np.isclose(e.mean(dtype=np.float64), r['cardiac_mae'], rtol=1e-5, atol=1e-7):
        raise ValueError(f'Cached MAE does not match ROI errors: {meta}')
    if r['cardiac_rmse'] + 1e-7 < r['cardiac_mae']:
        raise ValueError(f'RMSE is smaller than MAE: {meta}')
    return r, e, dict(result_json=str(meta), result_sha256=sha(meta), cache=str(cache), cache_sha256=expected_hash)


def calibrate(a, p):
    values = []
    provenance = []
    for model in MODELS:
        for patient in sorted(p['cohort']['validation']):
            r, e, entry = load_cache(a, 'validation', model, patient, 250)
            # Same voxel indices for a given patient across all three models.
            seed = int(hashlib.sha256(patient.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            idx = rng.choice(e.size, a.samples_per_patient, replace=e.size < a.samples_per_patient)
            values.append(e[idx])
            provenance.append(entry)
    cutoff = float(np.percentile(np.concatenate(values), a.percentile))
    return cutoff, provenance


def collect(a, p, cutoff):
    rows, provenance = [], []
    roi_counts = {}
    old_path = a.input_dir / 'common_threshold.json'
    old = read_json(old_path).get('common_threshold') if old_path.is_file() else None
    if old is not None and (not math.isfinite(float(old)) or old < 0):
        raise ValueError('Invalid previous source threshold.')
    for group in ('validation', 'test'):
        for model in (*MODELS, *(['autoencoder'] if a.ae_dir else [])):
            levels = [0] if model == 'autoencoder' else a.timesteps
            for patient in sorted(p['cohort'][group]):
                for t in levels:
                    r, e, entry = load_cache(a, group, model, patient, t)
                    key = (group, patient)
                    if key in roi_counts and roi_counts[key] != e.size:
                        raise ValueError(f'Models do not use the same ROI size: {patient}')
                    roi_counts[key] = e.size
                    row = {k: r[k] for k in ('split', 'method', 'patient', 'cardiac_mae', 'cardiac_rmse',
                           'mean_seed_std', 'runtime_seconds', 'cardiac_voxels', 'voxel_volume_ml')}
                    n = int(np.count_nonzero(e > cutoff))
                    row.update(timestep=t, common_threshold=cutoff, highlighted_voxels=n,
                               highlighted_percent=100 * n / e.size,
                               highlighted_volume_ml=n * r['voxel_volume_ml'])
                    if old is not None:
                        old_n = int(np.count_nonzero(e > old))
                        row.update(previous_threshold=float(old), previous_highlighted_percent=100 * old_n / e.size,
                                   previous_highlighted_volume_ml=old_n * r['voxel_volume_ml'])
                    rows.append(row)
                    provenance.append(entry)
                print(f'Checked {group} {model} {patient}', flush=True)
    return rows, provenance, old


def bootstrap(values, indices):
    v = np.asarray(values, dtype=np.float64)
    lo, hi = np.percentile(v[indices].mean(axis=1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def summarize(a, p, rows):
    results = []
    rng = np.random.default_rng(20261123)
    models = (*MODELS, *(['autoencoder'] if a.ae_dir else []))
    for group in ('validation', 'test'):
        ids = sorted(p['cohort'][group])
        indices = rng.integers(0, len(ids), size=(a.bootstrap, len(ids)))
        for model in models:
            for t in ([0] if model == 'autoencoder' else a.timesteps):
                lookup = {r['patient']: r for r in rows if r['split'] == group and r['method'] == model and r['timestep'] == t}
                for metric in METRICS:
                    v = np.array([lookup[patient][metric] for patient in ids])
                    mean, low, high = bootstrap(v, indices)
                    q1, med, q3 = np.percentile(v, [25, 50, 75])
                    results.append(dict(split=group, method=model, model_name=LABELS[model], timestep=t,
                                        metric=metric, patients=len(ids), mean=mean, mean_ci95_low=low,
                                        mean_ci95_high=high, median=float(med), q25=float(q1), q75=float(q3)))
    return results


def holm(rows):
    running = 0.
    for rank, index in enumerate(np.argsort([r['wilcoxon_p'] for r in rows], kind='stable')):
        running = min(1., max(running, (len(rows) - rank) * rows[index]['wilcoxon_p']))
        rows[index]['holm_adjusted_p'] = running
        rows[index]['family_size'] = len(rows)
    return rows


def paired(a, p, rows, levels, pairs, family):
    from scipy.stats import wilcoxon
    ids = sorted(p['cohort']['test'])
    lookup = {(r['method'], r['patient'], r['timestep']): r for r in rows if r['split'] == 'test'}
    rng = np.random.default_rng(20261124)
    indices = rng.integers(0, len(ids), size=(a.bootstrap, len(ids)))
    out = []
    for left, right in pairs:
        for t in levels:
            lt = 0 if left == 'autoencoder' else t
            rt = 0 if right == 'autoencoder' else t
            d = np.array([lookup[right, patient, rt]['cardiac_mae'] - lookup[left, patient, lt]['cardiac_mae'] for patient in ids])
            mean, low, high = bootstrap(d, indices)
            pv = 1. if np.all(d == 0) else float(wilcoxon(d, alternative='two-sided', zero_method='wilcox', method='auto').pvalue)
            out.append(dict(family=family, metric='cardiac_mae', timestep=t, left_model=left, right_model=right,
                            difference_definition='right minus left', patients=len(ids), mean_difference=mean,
                            paired_ci95_low=low, paired_ci95_high=high, wilcoxon_p=pv))
    return holm(out)


def selected_settings(p, summaries):
    out = []
    for model in MODELS:
        values = [r for r in summaries if r['split'] == 'validation' and r['method'] == model and r['metric'] == 'cardiac_mae']
        best = min(values, key=lambda r: (r['mean'], r['timestep']))
        for metric in METRICS:
            s = next(r for r in summaries if r['split'] == 'test' and r['method'] == model and r['timestep'] == best['timestep'] and r['metric'] == metric)
            out.append(dict(method=model, validation_selected_timestep=best['timestep'], validation_mae=best['mean'],
                            selection_criterion='Lowest mean validation MAE, ties favour smaller timestep', **{k: s[k] for k in ('metric', 'patients', 'mean', 'mean_ci95_low', 'mean_ci95_high')}))
    return out


def save_figure(fig, path):
    import matplotlib.pyplot as plt
    for ext in ('png', 'pdf'):
        fig.savefig(path.with_suffix('.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_statistics(a, rows, summaries, cutoff):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = a.output_dir / 'figures'
    out.mkdir(exist_ok=True)
    models = (*(['autoencoder'] if a.ae_dir else []), *MODELS)
    for metric in METRICS:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        for ax, group in zip(axes, ('validation', 'test')):
            for model in MODELS:
                data = sorted([r for r in summaries if r['split'] == group and r['method'] == model and r['metric'] == metric], key=lambda r: r['timestep'])
                x, y = [r['timestep'] for r in data], [r['mean'] for r in data]
                ax.plot(x, y, '-o', ms=3, color=COLORS[model], label=LABELS[model])
                ax.fill_between(x, [r['mean_ci95_low'] for r in data], [r['mean_ci95_high'] for r in data], color=COLORS[model], alpha=.12)
            if a.ae_dir and metric in ('cardiac_mae', 'cardiac_rmse'):
                ae = next(r for r in summaries if r['split'] == group and r['method'] == 'autoencoder' and r['metric'] == metric)
                ax.axhline(ae['mean'], ls='--', color=COLORS['autoencoder'], label='AE reference')
            n = next(r['patients'] for r in summaries if r['split'] == group)
            ax.set(title=f'{group.title()} patients (n={n})', xlabel='Noise timestep', ylabel=METRIC_LABELS[metric])
            ax.set_xticks(a.timesteps)
            ax.tick_params(axis='x', labelrotation=45)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        if metric.startswith('highlighted'):
            fig.suptitle(f'Fixed three-model validation threshold: {cutoff:.6f}')
        save_figure(fig, out / f'{metric}_vs_timestep')
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, metric in zip(axes, ('cardiac_mae', 'cardiac_rmse', 'highlighted_percent')):
        ids = sorted({r['patient'] for r in rows if r['split'] == 'test'})
        matrix = np.array([[next(r[metric] for r in rows if r['split'] == 'test' and r['method'] == model and r['patient'] == patient and r['timestep'] == (0 if model == 'autoencoder' else 250)) for model in models] for patient in ids])
        for patient_values in matrix:
            ax.plot(np.arange(len(models)), patient_values, color='#cccccc', lw=.7, alpha=.6, zorder=1)
        for i, model in enumerate(models):
            ax.scatter(np.full(len(ids), i), matrix[:, i], s=13, color=COLORS[model], alpha=.7, zorder=2)
            s = next(r for r in summaries if r['split'] == 'test' and r['method'] == model and r['metric'] == metric and r['timestep'] == (0 if model == 'autoencoder' else 250))
            ax.errorbar(i + .08, s['mean'], yerr=[[s['mean'] - s['mean_ci95_low']], [s['mean_ci95_high'] - s['mean']]], fmt='D', ms=5, color='black', capsize=3, zorder=3)
        ax.set_xticks(np.arange(len(models)), [LABELS[m] for m in models], rotation=25, ha='right', fontsize=8)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Paired test-patient results at t250 | black diamonds: mean and 95% bootstrap CI')
    save_figure(fig, out / 'test_t250_paired_comparison')


def preview_panels(a, p, cutoff):
    import matplotlib.pyplot as plt
    notes = []
    for patient in sorted(p['cohort']['test'])[:a.preview_patients]:
        source = a.input_dir / 'cases/test' / MODELS[0] / patient / 'original_slices.npz'
        if not source.is_file():
            notes.append(f'{patient}: no original_slices.npz, qualitative panels omitted.')
            continue
        with np.load(source, allow_pickle=False) as z:
            original, mask = z['original'], z['mask']
        panels = {}
        missing = False
        for model in MODELS:
            other = a.input_dir / 'cases/test' / model / patient / 'original_slices.npz'
            if not other.is_file():
                missing = True
                break
            with np.load(other, allow_pickle=False) as z:
                if not np.array_equal(z['original'], original) or not np.array_equal(z['mask'], mask):
                    raise ValueError(f'Preview source slices differ across models: {patient}')
            for t in a.timesteps:
                with np.load(cache_paths(a, 'test', model, patient, t)[1], allow_pickle=False) as z:
                    if 'mean_slices' not in z or 'error_slices' not in z:
                        missing = True
                        break
                    panels[model, t] = (z['mean_slices'][0], z['error_slices'][0])
        if missing:
            notes.append(f'{patient}: cached slices incomplete, qualitative panels omitted.')
            continue
        fig, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
        axes[0, 0].imshow(original[0], cmap='gray', vmin=0, vmax=1, origin='lower')
        axes[0, 0].set_title('Original')
        axes[1, 0].imshow(mask[0], cmap='gray', vmin=0, vmax=1, origin='lower')
        axes[1, 0].set_title('Scoring region')
        for j, model in enumerate(MODELS, 1):
            recon, error = panels[model, 250]
            axes[0, j].imshow(recon, cmap='gray', vmin=0, vmax=1, origin='lower')
            axes[0, j].set_title(LABELS[model], fontsize=9)
            axes[1, j].imshow(original[0], cmap='gray', vmin=0, vmax=1, origin='lower')
            heat = np.ma.masked_where((error <= cutoff) | (mask[0] == 0), error)
            im = axes[1, j].imshow(heat, cmap='magma', vmin=0, vmax=a.display_max, alpha=.85, origin='lower')
            axes[1, j].set_title('Original + error', fontsize=9)
        for ax in axes.flat:
            ax.axis('off')
        fig.colorbar(im, ax=axes[1, 1:], shrink=.7, label='Mean absolute error')
        fig.suptitle(f'{patient} | t250 | native Z-index plane | common cutoff {cutoff:.5f}')
        save_figure(fig, a.output_dir / 'figures' / f'{patient}_t250_reconstructions')
        fig, axes = plt.subplots(3, len(a.timesteps), figsize=(max(5, 2.2 * len(a.timesteps)), 7), squeeze=False, constrained_layout=True)
        for i, model in enumerate(MODELS):
            for j, t in enumerate(a.timesteps):
                ax = axes[i, j]
                ax.imshow(original[0], cmap='gray', vmin=0, vmax=1, origin='lower')
                e = panels[model, t][1]
                im = ax.imshow(np.ma.masked_where((e <= cutoff) | (mask[0] == 0), e), cmap='magma', vmin=0, vmax=a.display_max, alpha=.85, origin='lower')
                ax.set_title(f'{LABELS[model]}\nt{t}', fontsize=8)
                ax.axis('off')
        fig.colorbar(im, ax=axes, shrink=.5, label='Mean absolute error')
        fig.suptitle(f'{patient} | matched slice and error color scale | common cutoff {cutoff:.5f}')
        save_figure(fig, a.output_dir / 'figures' / f'{patient}_timestep_error_overlays')
    return notes


def report(a, p, summaries, cutoff, old, comparisons, selected, preview_notes):
    def get(group, model, metric, t=250):
        return next(r for r in summaries if r['split'] == group and r['method'] == model and r['metric'] == metric and r['timestep'] == t)
    def formatted(s, places=5):
        return f"{s['mean']:.{places}f} [{s['mean_ci95_low']:.{places}f}, {s['mean_ci95_high']:.{places}f}]"
    models = (*(['autoencoder'] if a.ae_dir else []), *MODELS)
    text = ['# Healthy reconstruction results', '',
            f"Shared validation patients: {len(p['cohort']['validation'])}. Shared test patients: {len(p['cohort']['test'])}.",
            f"Noise timesteps: {', '.join(map(str, a.timesteps))}. Three matched seeds per diffusion result.", '',
            f'Common threshold: **{cutoff:.8f}**, the {a.percentile:g}th percentile of equally patient/model-sampled validation errors at t250.',
            'All three diffusion models contribute. Test errors never determine the threshold. The AE, if supplied, does not contribute to calibration.', '',
            '## Test comparison at timestep 250', '',
            'Values are patient means with 95% bootstrap confidence intervals.', '',
            '| Model | MAE | RMSE | Highlighted (%) | Highlighted (mL) |',
            '|---|---|---|---|---|']
    for model in models:
        t = 0 if model == 'autoencoder' else 250
        vals = [formatted(get('test', model, m, t), 5 if m.startswith('cardiac') else 3)
                for m in ('cardiac_mae', 'cardiac_rmse', 'highlighted_percent', 'highlighted_volume_ml')]
        text.append('| ' + ' | '.join([LABELS[model], *vals]) + ' |')
    text += ['', '## Paired MAE comparisons at timestep 250', '',
             'Differences are right model minus left model. Negative values favour the right model. Holm correction covers the three diffusion-model comparisons in this fixed-t250 family.', '',
             '| Left model | Right model | Mean MAE difference | 95% paired CI | Holm p |',
             '|---|---|---|---|---|']
    for r in comparisons:
        text.append(f"| {LABELS[r['left_model']]} | {LABELS[r['right_model']]} | {r['mean_difference']:.6f} | [{r['paired_ci95_low']:.6f}, {r['paired_ci95_high']:.6f}] | {r['holm_adjusted_p']:.4g} |")
    text += ['', '## Timestep comparison', '',
             'The timestep chosen below minimizes mean validation MAE among the evaluated levels. This selects reconstruction fidelity, not an optimal anomaly-detection setting.', '']
    for model in MODELS:
        r = next(r for r in selected if r['method'] == model and r['metric'] == 'cardiac_mae')
        text.append(f"- {LABELS[model]}: validation-selected t{r['validation_selected_timestep']}, test MAE {r['mean']:.6f} [{r['mean_ci95_low']:.6f}, {r['mean_ci95_high']:.6f}].")
    if old is not None:
        text += ['', f'Previous two-model threshold: {old:.8f}. New three-model threshold: {cutoff:.8f}.',
                 'Only highlighted volumes and percentages change when the threshold changes. MAE and RMSE retain their original definitions and values. See threshold_change_impact_t250.csv.']
    text += ['', '## Interpretation and scope', '',
             '- MAE is the mean absolute normalized-intensity difference inside the original pericardium, averaged across seeds.',
             '- RMSE uses the original mean squared errors across seeds and voxels. It is not recomputed from the mean absolute error map.',
             '- Highlighting uses the mean of seed-wise absolute errors, not the absolute error of the averaged reconstruction.',
             '- Highlighted tissue in these reference scans represents reconstruction differences. It is not confirmed pathology or a diagnostic false-positive rate.',
             '- Patients, not voxels or seeds, are the independent units for bootstrap and paired tests.',
             '- Bootstrap intervals are pointwise. Fixed-t250 and full-sweep Holm tests are separately labelled families and must not be treated as one interchangeable p-value set.',
             '- Diffusion runtimes are the recorded total of three denoising/decoding seed passes, excluding model loading. The optional AE runtime covers one encode/decode pass. These are not the runtime of this analysis script.',
             '- Dataset sizes and training histories differ across models. These comparisons do not isolate a causal effect of mask conditioning.',
             '- No pathological ground truth or diagnostic performance estimates are included.',
             '- No cases are excluded based on the later HU-outlier screen. Existing patient assignments are retained.', '']
    if preview_notes:
        text += ['## Preview availability', '', *preview_notes, '']
    (a.output_dir / 'results_overview.md').write_text('\n'.join(text), encoding='utf-8')
    caption = ('Healthy test-patient reconstruction results at noise timestep 250. '
               r'Values are patient means with 95\% bootstrap confidence intervals.')
    if a.ae_dir:
        caption += ' The autoencoder reference uses no added noise.'
    latex = [r'% Paste into Results. Upload the figures folder to Overleaf.',
             r'% Mean [95\% confidence interval]. Requires booktabs and graphicx.',
             r'\begin{table}[htbp]', r'\centering', r'\scriptsize',
             r'\caption{' + caption + '}',
             r'\label{tab:healthy_three_models_t250}', r'\begin{tabular}{lrrrr}', r'\toprule',
             r'Model & MAE & RMSE & Highlighted (\%) & Highlighted (mL) \\', r'\midrule']
    for model in models:
        t = 0 if model == 'autoencoder' else 250
        vals = [formatted(get('test', model, m, t), 4 if m.startswith('cardiac') else 2)
                for m in ('cardiac_mae', 'cardiac_rmse', 'highlighted_percent', 'highlighted_volume_ml')]
        latex.append(' & '.join([LABELS[model], *vals]) + r' \\')
    latex += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
              f"The comparison included {len(p['cohort']['test'])} shared test patients. A common highlighting threshold of {cutoff:.6f} was derived from the {a.percentile:g}th percentile of equally sampled validation errors from all three diffusion models at timestep 250.",
              'MAE and RMSE were measured in normalized intensity units inside the original pericardium. Highlighted volume described reconstruction differences and was not interpreted as confirmed pathological tissue.', '',
              r'\begin{figure}[htbp]', r'\centering',
              r'\includegraphics[width=\textwidth]{figures/test_t250_paired_comparison.pdf}',
              r'\caption{Paired reconstruction results for the shared test patients at timestep 250. Lines connect results from the same patient. Black diamonds show cohort means and 95\% bootstrap confidence intervals.}',
              r'\label{fig:healthy_t250_comparison}', r'\end{figure}', '',
              r'\begin{figure}[htbp]', r'\centering',
              r'\includegraphics[width=\textwidth]{figures/cardiac_mae_vs_timestep.pdf}',
              r'\caption{Mean reconstruction MAE across noise timesteps. Shaded regions show pointwise 95\% patient-bootstrap confidence intervals. Validation and test results are displayed separately.}',
              r'\label{fig:healthy_mae_timesteps}', r'\end{figure}', '',
              r'\begin{figure}[htbp]', r'\centering',
              r'\includegraphics[width=\textwidth]{figures/highlighted_percent_vs_timestep.pdf}',
              r'\caption{Percentage of pericardium voxels above the same validation-derived error threshold across models and timesteps.}',
              r'\label{fig:healthy_highlighting_timesteps}', r'\end{figure}']
    (a.output_dir / 'results_tables_and_figures.tex').write_text('\n'.join(latex) + '\n', encoding='utf-8')


def main(argv=None):
    a = arguments(argv)
    p = verify_protocol(a)
    print('Checking shared cohorts:', {g: len(p['cohort'][g]) for g in ('validation', 'test')}, flush=True)
    cutoff, calibration_sources = calibrate(a, p)
    rows, sources, old = collect(a, p, cutoff)
    print(f'Checked {len(rows)} patient/model/timestep results. New three-model threshold: {cutoff:.8f}', flush=True)
    if a.check_inputs:
        print('Input check passed. No output files written. No GPU needed.', flush=True)
        return 0
    analysis = dict(version=1, source_directory=str(a.input_dir), source_protocol_signature=p['signature'],
                    source_protocol_sha256=sha(a.input_dir / 'protocol.json'),
                    ae_protocol_sha256=sha(a.ae_dir / 'protocol.json') if a.ae_dir else None,
                    models=list(MODELS), cohort=p['cohort'], timesteps=a.timesteps, seeds=p['seeds'],
                    threshold_reference_timestep=250, percentile=a.percentile,
                    samples_per_patient_per_model=a.samples_per_patient, bootstrap=a.bootstrap,
                    bootstrap_unit='patient', error_definition=p['error'], display_max=a.display_max,
                    preview_patients=a.preview_patients, script_sha256=sha(__file__),
                    source_results=sources)
    signature = digest(analysis)
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        path = a.output_dir / 'analysis_protocol.json'
        if not a.resume or not path.is_file() or read_json(path).get('signature') != signature:
            raise ValueError('Output already contains files. Use --resume for identical inputs/settings or a NEW --output-dir.')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (a.output_dir / '.analysis.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another analysis is writing to this output directory.')
    try:
        write_json(a.output_dir / 'analysis_protocol.json', dict(signature=signature, **analysis))
        write_json(a.output_dir / 'common_threshold.json', dict(analysis_signature=signature, common_threshold=cutoff,
                   models=list(MODELS), reference_timestep=250, validation_patient_ids=p['cohort']['validation'],
                   percentile=a.percentile, samples_per_patient_per_model=a.samples_per_patient,
                   source='Validation only, equal samples per patient/model, shared voxel indices across models',
                   calibration_source_caches=calibration_sources, old_threshold=old))
        summaries = summarize(a, p, rows)
        pairs = list(itertools.combinations(MODELS, 2))
        fixed = paired(a, p, rows, [250], pairs, 'fixed_t250_three_diffusion_pairs')
        sweep = paired(a, p, rows, a.timesteps, pairs, 'all_diffusion_pairs_and_evaluated_timesteps')
        selected = selected_settings(p, summaries)
        write_csv(a.output_dir / 'per_patient_metrics.csv', rows)
        write_csv(a.output_dir / 'summary_all_timesteps.csv', summaries)
        write_csv(a.output_dir / 'summary_t250.csv', [r for r in summaries if r['timestep'] in (0, 250)])
        write_csv(a.output_dir / 'paired_mae_t250.csv', fixed)
        write_csv(a.output_dir / 'paired_mae_full_sweep.csv', sweep)
        if a.ae_dir:
            ae_pairs = paired(a, p, rows, [250], [('autoencoder', m) for m in MODELS], 'secondary_ae_vs_diffusion_t250')
            write_csv(a.output_dir / 'paired_mae_ae_reference_t250.csv', ae_pairs)
        write_csv(a.output_dir / 'validation_selected_fidelity_settings.csv', selected)
        if old is not None:
            write_csv(a.output_dir / 'threshold_change_impact_t250.csv',
                      [{k: r[k] for k in ('split', 'method', 'patient', 'timestep', 'previous_threshold',
                         'common_threshold', 'previous_highlighted_percent', 'highlighted_percent',
                         'previous_highlighted_volume_ml', 'highlighted_volume_ml')}
                       for r in rows if r['timestep'] in (0, 250)])
        plot_statistics(a, rows, summaries, cutoff)
        notes = preview_panels(a, p, cutoff)
        report(a, p, summaries, cutoff, old, fixed, selected, notes)
        write_json(a.output_dir / 'run_report.json', dict(status='complete', analysis_signature=signature,
                   cohort_counts={g: len(p['cohort'][g]) for g in ('validation', 'test')},
                   patient_model_timestep_results=len(rows), common_threshold=cutoff,
                   previous_threshold=old, ae_reference_included=bool(a.ae_dir),
                   qualitative_preview_notes=notes, source_images_modified=False, neural_inference_run=False))
    finally:
        lock.close()
    print(f'Finished. Open results_overview.md first.\nResults: {a.output_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
