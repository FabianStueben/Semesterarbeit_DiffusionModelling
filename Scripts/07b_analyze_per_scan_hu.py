#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 15_analyze_per_scan_hu.py
"""Describe per-scan HU distributions and flag unusual scans for visual review.

Run from the project root:
    python -u Scripts/07b_analyze_per_scan_hu.py

Requires numpy, SimpleITK and matplotlib. CPU only, one scan at a time.
Reads CT_*_HU.nii[.gz] inside Healthy_Prepared recursively. Uses the original
binary pericardium mask, without the preparation buffer. Never modifies inputs.
Flags describe unusual distributions within this cohort, not diagnoses or
automatic exclusions. Do not use held-out scan flags to tune model settings.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
LOWER_HU = -200.0
UPPER_HU = 150.0
IQR_FACTOR = 1.5


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir', type=Path, default=PROJECT / 'Healthy_Prepared')
    p.add_argument('--output-dir', type=Path, default=PROJECT / 'data/hu_outlier_analysis')
    p.add_argument('--lower-hu', type=float, default=LOWER_HU)
    p.add_argument('--upper-hu', type=float, default=UPPER_HU)
    p.add_argument('--iqr-factor', type=float, default=IQR_FACTOR)
    a = p.parse_args()
    if not all(np.isfinite(x) for x in (a.lower_hu, a.upper_hu, a.iqr_factor)):
        p.error('Window limits and IQR factor must be finite.')
    if a.lower_hu >= a.upper_hu or a.iqr_factor <= 0:
        p.error('Require lower HU < upper HU and IQR factor > 0.')
    a.input_dir = a.input_dir.expanduser().resolve()
    a.output_dir = a.output_dir.expanduser().resolve()
    if not a.input_dir.is_dir():
        p.error(f'Input folder not found: {a.input_dir}')
    if a.output_dir == a.input_dir or a.output_dir in a.input_dir.parents:
        p.error('Use a separate output folder, not the input folder or its parent.')
    return a


def nifti_stem(path):
    return path.name[:-7] if path.name.endswith('.nii.gz') else path.name[:-4]


def discover(root):
    return sorted({p.resolve() for p in root.rglob('CT_*_HU.nii*')
                   if p.is_file() and p.name.endswith(('_HU.nii', '_HU.nii.gz'))})


def mask_for(ct):
    stem = nifti_stem(ct)[3:-3]
    matches = [ct.parent / (f'pericardium_{stem}' + ext) for ext in ('.nii.gz', '.nii')]
    matches = [p for p in matches if p.is_file()]
    if not matches:
        matches = [p for p in ct.parent.glob('pericardium*.nii*')
                   if p.is_file() and p.name.endswith(('.nii', '.nii.gz'))]
    if len(matches) != 1:
        raise ValueError(f'Expected one matching pericardium mask, found {[p.name for p in matches]}')
    return matches[0]


def read_values(ct_path, mask_path):
    import SimpleITK as sitk
    ct = sitk.ReadImage(str(ct_path))
    mask = sitk.ReadImage(str(mask_path))
    for image in (ct, mask):
        if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError('CT and mask must be scalar 3D images.')
    if ct.GetSize() != mask.GetSize():
        raise ValueError('CT/mask sizes differ. Masks are not resampled by this script.')
    for attr in ('GetSpacing', 'GetOrigin', 'GetDirection'):
        if not np.allclose(getattr(ct, attr)(), getattr(mask, attr)(), rtol=0, atol=1e-5):
            raise ValueError(f'CT/mask physical grids differ: {attr}.')
    labels = sitk.GetArrayFromImage(mask)
    if not np.isin(labels, (0, 1)).all() or not labels.any():
        raise ValueError('Pericardium mask must be nonempty and binary (0/1).')
    values = sitk.GetArrayFromImage(ct)[labels > 0].astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite HU values inside the mask.')
    if values.min() >= 0 and values.max() <= 1:
        raise ValueError('All in-mask values are in [0,1]. Check that the CT is unnormalized HU.')
    return values, float(np.prod(ct.GetSpacing()))


def describe(values, voxel_mm3, lower, upper):
    p01, p05, p25, median, p75, p95, p99 = np.percentile(values, [1, 5, 25, 50, 75, 95, 99])
    below = int(np.count_nonzero(values < lower))
    above = int(np.count_nonzero(values > upper))
    n = int(values.size)
    return dict(voxel_count=n, pericardium_ml=n * voxel_mm3 / 1000,
                mean_hu=float(values.mean()), std_hu=float(values.std()),
                min_hu=float(values.min()), p01_hu=float(p01), p05_hu=float(p05),
                p25_hu=float(p25), median_hu=float(median), p75_hu=float(p75),
                p95_hu=float(p95), p99_hu=float(p99), max_hu=float(values.max()),
                voxels_below_window=below, voxels_above_window=above,
                percent_below_window=100 * below / n,
                percent_above_window=100 * above / n,
                percent_outside_window=100 * (below + above) / n)


def flag_outliers(records, factor):
    # Equal weight per scan. Tail fractions are checked only for unusually HIGH
    # values. Having almost no clipped voxels is not itself an adverse finding.
    metrics = {'median_hu': 'both', 'p05_hu': 'both', 'p95_hu': 'both',
               'percent_below_window': 'high', 'percent_above_window': 'high',
               'percent_outside_window': 'high'}
    rules = {}
    for r in records:
        r['review_reasons'] = []
    for metric, side in metrics.items():
        values = np.array([r[metric] for r in records])
        q1, q3 = np.percentile(values, [25, 75])
        iqr = float(q3 - q1)
        enabled = len(records) >= 4 and iqr > 1e-12
        low, high = float(q1 - factor * iqr), float(q3 + factor * iqr)
        rules[metric] = dict(q1=float(q1), q3=float(q3), iqr=iqr,
                             lower_fence=low, upper_fence=high, side=side,
                             enabled=enabled,
                             disabled_reason=None if enabled else 'Fewer than four scans or zero IQR')
        if not enabled:
            continue
        for r in records:
            if r[metric] > high:
                r['review_reasons'].append(f'{metric}: high')
            elif side == 'both' and r[metric] < low:
                r['review_reasons'].append(f'{metric}: low')
    for r in records:
        r['flag_count'] = len(r['review_reasons'])
        r['flag_for_review'] = bool(r['review_reasons'])
        r['review_reasons'] = ' | '.join(r['review_reasons'])
    return rules


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(records, rules, lower, upper, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, orange, red = '#2878ad', '#e7a541', '#c34646'
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    ordered = sorted(records, key=lambda r: r['percent_outside_window'], reverse=True)
    x = np.arange(1, len(ordered) + 1)
    below = np.array([r['percent_below_window'] for r in ordered])
    above = np.array([r['percent_above_window'] for r in ordered])
    ax = axes[0]
    ax.bar(x, below, color=blue, width=.9, label=f'Below {lower:g} HU')
    ax.bar(x, above, bottom=below, color=orange, width=.9, label=f'Above {upper:g} HU')
    rule = rules['percent_outside_window']
    if rule['enabled']:
        ax.axhline(rule['upper_fence'], ls='--', color=red, lw=1,
                   label='Upper IQR review fence')
    for i, r in enumerate(ordered[:5], 1):
        ax.annotate(r['patient_id'], (i, r['percent_outside_window']), xytext=(3, 7),
                    textcoords='offset points', rotation=55, fontsize=7)
    ax.margins(y=.3)
    ax.set(xlabel='Scan rank, highest outside-window percentage first',
           ylabel='Voxels outside window (%)', title='Potentially clipped intensities per scan')
    ax.legend(fontsize=8)
    ordered_median = sorted(records, key=lambda r: r['median_hu'])
    ax = axes[1]
    for flag, color, label in ((False, blue, 'Within review fences'), (True, red, 'Flagged for review')):
        idx = [i for i, r in enumerate(ordered_median, 1) if r['flag_for_review'] == flag]
        rows = [r for r in ordered_median if r['flag_for_review'] == flag]
        ax.vlines(idx, [r['p05_hu'] for r in rows], [r['p95_hu'] for r in rows],
                  color=color, alpha=.3, lw=1)
        ax.scatter(idx, [r['median_hu'] for r in rows], s=12, color=color, label=label)
    ax.axhline(lower, ls=':', color='grey', lw=.8)
    ax.axhline(upper, ls=':', color='grey', lw=.8)
    ax.set(xlabel='Scan rank, sorted by median HU', ylabel='Hounsfield units (HU)',
           title='Median and 5th to 95th percentile per scan')
    ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_xlim(0, len(records) + 1)
    fig.suptitle(f'Per-scan HU quality review | {len(records)} scans | original pericardium ROI')
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'per_scan_hu_overview.{extension}', dpi=220)
    plt.close(fig)
    # Label a manageable number of candidates. Complete list remains in the CSV.
    flagged = sorted((r for r in records if r['flag_for_review']),
                     key=lambda r: (r['flag_count'], r['percent_outside_window']), reverse=True)
    if flagged:
        shown = flagged[:25]
        fig, ax = plt.subplots(figsize=(10, max(4, len(shown) * .28 + 1.8)), constrained_layout=True)
        y = np.arange(len(shown))
        low = np.array([r['percent_below_window'] for r in shown])
        high = np.array([r['percent_above_window'] for r in shown])
        ax.barh(y, low, color=blue, label=f'Below {lower:g} HU')
        ax.barh(y, high, left=low, color=orange, label=f'Above {upper:g} HU')
        ax.set_yticks(y, [f"{r['patient_id']} ({r['flag_count']} flags)" for r in shown])
        ax.invert_yaxis()
        ax.set_xlabel('Voxels outside window (%)')
        ax.set_title(f'Cases to review: showing {len(shown)} of {len(flagged)}\n'
                     'Ordered by number of flagged metrics, then outside-window percentage')
        ax.grid(axis='x', alpha=.2)
        ax.legend(fontsize=8)
        for extension in ('png', 'pdf'):
            fig.savefig(output / f'flagged_cases_overview.{extension}', dpi=220)
        plt.close(fig)
    else:
        for extension in ('png', 'pdf'):
            (output / f'flagged_cases_overview.{extension}').unlink(missing_ok=True)


def main():
    a = arguments()
    try:
        import SimpleITK  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f'Missing dependency: {exc}. Activate the preprocessing environment, '
                         'or install numpy SimpleITK matplotlib.') from exc
    files = discover(a.input_dir)
    if not files:
        raise SystemExit('No CT_*_HU.nii or CT_*_HU.nii.gz files found. Normalized files are not used.')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    records, failures = [], []
    print(f'Found {len(files)} HU CT files. Reading one scan at a time.', flush=True)
    for i, ct in enumerate(files, 1):
        try:
            mask = mask_for(ct)
            values, voxel_mm3 = read_values(ct, mask)
            match = re.search(r'IRM_\d{2}-\d+', ct.name)
            r = dict(patient_id=match.group() if match else ct.parent.name,
                     case_folder=ct.parent.name, ct=str(ct), mask=str(mask))
            r.update(describe(values, voxel_mm3, a.lower_hu, a.upper_hu))
            del values
            records.append(r)
            print(f'[{i}/{len(files)}] {r["patient_id"]}: median {r["median_hu"]:.1f} HU; '
                  f'outside window {r["percent_outside_window"]:.3f}%', flush=True)
        except Exception as exc:
            failures.append(dict(ct=str(ct), reason=f'{type(exc).__name__}: {exc}'))
            print(f'[{i}/{len(files)}] SKIPPED {ct.parent.name}: {exc}', flush=True)
    write_csv(a.output_dir / 'skipped_scans.csv', failures, ['ct', 'reason'])
    if not records:
        raise SystemExit('No valid scans. See skipped_scans.csv.')
    rules = flag_outliers(records, a.iqr_factor)
    records.sort(key=lambda r: r['ct'])
    fields = list(records[0])
    write_csv(a.output_dir / 'per_scan_hu_statistics.csv', records, fields)
    flagged = sorted((r for r in records if r['flag_for_review']),
                     key=lambda r: (r['flag_count'], r['percent_outside_window']), reverse=True)
    write_csv(a.output_dir / 'flagged_scans_for_review.csv', flagged, fields)
    (a.output_dir / 'flagged_patient_ids.txt').write_text(
        ''.join(patient + '\n' for patient in sorted({r['patient_id'] for r in flagged})), encoding='utf-8')
    summary = dict(input_dir=str(a.input_dir), output_dir=str(a.output_dir),
                   discovered=len(files), included=len(records), skipped=len(failures),
                   flagged_scans=len(flagged), flagged_patient_ids=sorted({r['patient_id'] for r in flagged}),
                   roi='Original binary pericardium, no buffer', lower_hu=a.lower_hu,
                   upper_hu=a.upper_hu, iqr_factor=a.iqr_factor,
                   percentiles='NumPy linear interpolation', review_rules=rules)
    (a.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    plot(records, rules, a.lower_hu, a.upper_hu, a.output_dir)
    note = (
        f'Included {len(records)} of {len(files)} scans. Skipped {len(failures)}. '
        f'Flagged {len(flagged)} scans for visual review.\n\n'
        'INPUTS: unnormalized prepared HU crops and matching original pericardium masks.\n'
        'All finite in-mask HU values are used without clipping. Input images are not changed.\n'
        'Window percentages use strictly below/above the limits, not values equal to the limits.\n'
        'If HU crops were already clipped upstream, missing original values cannot be recovered.\n\n'
        'OUTPUTS\n'
        'per_scan_hu_statistics.csv: all included scans, HU percentiles and outside-window percentages.\n'
        'flagged_scans_for_review.csv: candidates with the exact reasons for each flag.\n'
        'flagged_patient_ids.txt: unique IDs of candidates.\n'
        'skipped_scans.csv: missing masks, grid problems or invalid intensities, separate from statistical flags.\n'
        'per_scan_hu_overview.png/pdf: all scans with one distribution summary per scan.\n'
        'flagged_cases_overview.png/pdf: up to 25 flagged scans, when any are present.\n'
        'summary.json: cohort counts, settings and exact review fences.\n\n'
        'INTERPRETATION\n'
        'Each scan has equal weight when calculating Q1 and Q3 across scans.\n'
        f'Review fences: Q1 - {a.iqr_factor:g} * IQR and Q3 + {a.iqr_factor:g} * IQR.\n'
        'Median, p05 and p95 HU use both fences. Outside-window percentages use the upper fence only.\n'
        'A flag on ANY enabled metric includes the scan in the review list. Several metrics are correlated.\n'
        'No significance tests or diagnostic thresholds are calculated. This is an exploratory QC screen.\n'
        'Fewer than four scans or a zero IQR disables that metric rather than making an unstable rule.\n'
        'Flags are not evidence of disease or poor data. They can reflect anatomy, fat, calcification,\n'
        'artifacts or mask differences. Inspect candidates visually before deciding on exclusions.\n'
        'This describes the prepared cohort, not a healthy reference for anomaly diagnosis.\n'
        'Do not use test-set findings to tune preprocessing, thresholds or model selection.\n'
    )
    (a.output_dir / 'README.txt').write_text(note, encoding='utf-8')
    print(f'\nIncluded {len(records)}; skipped {len(failures)}; flagged {len(flagged)} for review.\n'
          f'Outputs: {a.output_dir}\nNo CTs or masks were modified.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
