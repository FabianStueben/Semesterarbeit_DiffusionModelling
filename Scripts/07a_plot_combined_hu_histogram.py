#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 14_plot_combined_hu_histogram.py
"""Combine prepared, UNNORMALIZED HU CTs inside their pericardium masks.

Run: python -u Scripts/07a_plot_combined_hu_histogram.py
Requires numpy, SimpleITK and matplotlib; no GPU or model weights needed.
Reads images only. Outputs a PNG/PDF, exact histogram bin counts and scan/QC CSVs.
All finite in-mask HU values count; the [-200,150] training window is marked,
not applied as a filter. Larger pericardium volumes contribute more voxels.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', type=Path, default=PROJECT/'Healthy_Prepared')
    parser.add_argument('--output-dir', type=Path, default=PROJECT/'data/hu_histogram')
    parser.add_argument('--bin-width', type=float, default=5., help='Histogram bin width in HU (default 5).')
    args = parser.parse_args()
    if not np.isfinite(args.bin_width) or args.bin_width <= 0:
        parser.error('Bin width must be finite and greater than zero.')
    args.input_dir = args.input_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.input_dir.is_dir():parser.error(f'Input folder missing: {args.input_dir}')
    if args.output_dir == args.input_dir or args.output_dir in args.input_dir.parents:
        parser.error('Choose a separate output folder, not the input folder or its parent.')
    return args


def nifti_stem(path):
    return path.name[:-7] if path.name.endswith('.nii.gz') else path.name[:-4]


def discover(root):
    return sorted({p.resolve() for p in root.rglob('CT_*_HU.nii*')
                   if p.name.endswith(('_HU.nii.gz', '_HU.nii'))})


def mask_for(ct):
    # CT_SCAN_cardiac_..._HU -> pericardium_SCAN_cardiac_...
    stem = nifti_stem(ct)[3:-3]
    candidates = [ct.parent/(f'pericardium_{stem}'+ext) for ext in ('.nii.gz','.nii')]
    found = [p for p in candidates if p.is_file()]
    if not found:
        found = [p for p in ct.parent.glob('pericardium*.nii*') if p.name.endswith(('.nii','.nii.gz'))]
    if len(found) != 1:
        raise ValueError('Expected one matching pericardium mask; found '+str([p.name for p in found]))
    return found[0]


def read_values(ct_path, mask_path):
    import SimpleITK as sitk
    ct = sitk.ReadImage(str(ct_path));mask = sitk.ReadImage(str(mask_path))
    if any(i.GetDimension()!=3 or i.GetNumberOfComponentsPerPixel()!=1 for i in (ct,mask)):
        raise ValueError('Expected scalar 3D CT and mask.')
    if any(not np.allclose(getattr(ct,k)(),getattr(mask,k)(),rtol=0,atol=1e-5)
           for k in ('GetSize','GetSpacing','GetOrigin','GetDirection')):
        raise ValueError('CT and mask do not share the same physical grid.')
    labels = sitk.GetArrayFromImage(mask)
    if not np.isin(labels,(0,1)).all() or not labels.any():
        raise ValueError('Pericardium must be a nonempty binary mask.')
    values = sitk.GetArrayFromImage(ct)[labels>0].astype(np.float64)
    if not np.isfinite(values).all():raise ValueError('Non-finite HU values inside the mask.')
    if values.min() >= 0 and values.max() <= 1:
        raise ValueError('Intensities are entirely in [0,1]; check that this is genuinely the HU volume.')
    return values


def bin_counts(values,width):
    scaled = np.floor(values/width)
    if np.any(np.abs(scaled)>1e12):raise ValueError('HU/bin values are implausibly large; inspect the source file.')
    indices,counts = np.unique(scaled.astype(np.int64),return_counts=True)
    return dict(zip(indices.tolist(),counts.tolist()))


def combine(totals,values,width):
    for index,count in bin_counts(values,width).items():
        totals[index] = totals.get(index,0)+count


def write_csv(path,rows,fields):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def plot(totals,width,scan_count,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    first,last=min(totals),max(totals)
    if last-first>200_000:
        raise ValueError('HU range spans more than 200,000 bins. Check scan statistics for extreme values, or increase --bin-width.')
    indices=np.arange(first,last+1,dtype=np.int64)
    counts=np.array([totals.get(int(i),0) for i in indices],dtype=np.int64)
    edges=np.arange(first,last+2,dtype=np.float64)*width
    rows=[dict(bin_start_hu=float(i*width),bin_end_hu=float((i+1)*width),voxel_count=int(n)) for i,n in zip(indices,counts)]
    write_csv(output/'combined_hu_histogram.csv',rows,['bin_start_hu','bin_end_hu','voxel_count'])
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for ax in axes:
        ax.stairs(counts,edges,fill=True,color='#2866ad',alpha=.8)
        ax.axvspan(-200,150,color='#e6b440',alpha=.16,label='Training window: -200 to +150 HU')
        ax.axvline(-200,color='#b37a13',linestyle='--',linewidth=1)
        ax.axvline(150,color='#b37a13',linestyle='--',linewidth=1)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Voxel count');axes[0].legend(fontsize=9)
    axes[1].set_yscale('log');axes[1].set_ylabel('Voxel count (log scale)')
    axes[1].set_xlabel('Hounsfield units (HU)')
    fig.suptitle(f'Combined prepared CT histogram | {scan_count} scans\nInside pericardium only; full observed HU range; {width:g}-HU bins')
    fig.tight_layout(rect=(0,0,1,.92))
    fig.savefig(output/'combined_hu_histogram.png',dpi=220)
    fig.savefig(output/'combined_hu_histogram.pdf')
    plt.close(fig)


def main():
    args=arguments()
    files=discover(args.input_dir)
    if not files:raise SystemExit('No CT_*_HU.nii.gz or CT_*_HU.nii files found. Normalized CTs are not used.')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    totals={};records=[];failures=[]
    print(f'Found {len(files)} HU scans. Input: {args.input_dir}',flush=True)
    for i,ct in enumerate(files,1):
        try:
            mask=mask_for(ct);values=read_values(ct,mask)
            case_counts=bin_counts(values,args.bin_width)
            low,q1,median,q3,high=np.percentile(values,[1,25,50,75,99])
            record=dict(case=ct.parent.name,ct=str(ct),mask=str(mask),voxels=len(values),
                        min_hu=float(values.min()),p01_hu=float(low),p25_hu=float(q1),median_hu=float(median),
                        p75_hu=float(q3),p99_hu=float(high),max_hu=float(values.max()),
                        percent_below_minus200=float(100*np.mean(values < -200)),
                        percent_above_plus150=float(100*np.mean(values > 150)))
        except Exception as exc:
            failures.append(dict(ct=str(ct),reason=f'{type(exc).__name__}: {exc}'))
            print(f'[{i}/{len(files)}] SKIPPED {ct.parent.name}: {exc}',flush=True)
            continue
        for index,count in case_counts.items():totals[index]=totals.get(index,0)+count
        records.append(record)
        print(f'[{i}/{len(files)}] INCLUDED {ct.parent.name}: {record["min_hu"]:.1f} to {record["max_hu"]:.1f} HU',flush=True)
    write_csv(args.output_dir/'skipped_scans.csv',failures,['ct','reason'])
    if not records:raise SystemExit('No valid scans included. See skipped_scans.csv.')
    write_csv(args.output_dir/'included_scan_statistics.csv',records,list(records[0]))
    plot(totals,args.bin_width,len(records),args.output_dir)
    note=(f'Included {len(records)} of {len(files)} discovered HU scans; skipped {len(failures)}.\n'
          f'Pooled in-mask voxels: {sum(totals.values())}. Bin width: {args.bin_width:g} HU.\n'
          'All finite HU values inside binary pericardium masks were counted, with no HU clipping.\n'
          'Histogram is voxel-weighted: larger masks contribute more. Scans/patients are not equally weighted.\n'
          'Training window [-200,+150] HU is marked for reference, not used to select voxels.\n'
          'If preparation already clipped HU values, the original intensities cannot be recovered here.\n'
          'Log scale shows rare intensities; extreme values do not automatically indicate an error.\n'
          'Images and masks were only read; none were modified.\n')
    (args.output_dir/'README.txt').write_text(note)
    print(note+f'Outputs: {args.output_dir}',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
