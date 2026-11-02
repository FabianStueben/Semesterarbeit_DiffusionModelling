#!/usr/bin/env python3
"""Save seven heart masks in existing Pathological_Prepared patient folders.

Reuses script 3b: original HU CT -> TotalSegmentator -> nearest-neighbour
alignment to the EXISTING prepared CT grid. No CT/pericardium/split changes.
Put this file beside 3b_prepare_heart_structure_masks.py in Scripts/.
"""
import argparse
from pathlib import Path
import subprocess
import sys

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir', type=Path, default=PROJECT)
    p.add_argument('--raw-dir', type=Path, help='Original, unnormalized HU CTs. Default: PROJECT/Pathological_Images.')
    p.add_argument('--prepared-dir', type=Path, help='Default: PROJECT/Pathological_Prepared.')
    p.add_argument('--totalsegmentator', type=Path, help='Optional executable in your TotalSegmentator environment.')
    p.add_argument('--patient', action='append', help='Optional patient ID; repeat for several.')
    p.add_argument('--overwrite', action='store_true', help='Recompute only the seven heart mask files.')
    p.add_argument('--dry-run', action='store_true', help='Check case matching without segmentation.')
    a = p.parse_args()
    project = a.project_dir.expanduser().resolve()
    def location(value, default):
        value = (value or Path(default)).expanduser()
        return (value if value.is_absolute() else project / value).resolve()
    raw = location(a.raw_dir, 'Pathological_Images')
    prepared = location(a.prepared_dir, 'Pathological_Prepared')
    helper = Path(__file__).resolve().with_name('3b_prepare_heart_structure_masks.py')
    if not helper.is_file():
        p.error('Keep 3b_prepare_heart_structure_masks.py beside this script in Scripts/.')
    if not raw.is_dir():
        p.error(f'Original CT folder missing: {raw}. Specify its location with --raw-dir.')
    if not prepared.is_dir():
        p.error(f'Prepared folder missing: {prepared}')
    # Reuse 3b's first source/destination pair for these external cases. The
    # routing flag "healthy" does not enroll patients in any training split.
    command = [sys.executable, '-u', str(helper), '--project-dir', str(project),
        '--cohort', 'healthy', '--healthy-images', str(raw),
        '--healthy-prepared', str(prepared), '--report-dir',
        str(project / 'data/heart_structure_masks_pathological')]
    executable = a.totalsegmentator or project / '.venv-totalseg/bin/TotalSegmentator'
    if a.totalsegmentator or executable.is_file():
        command += ['--totalsegmentator', str(executable.expanduser().resolve())]
    for patient in a.patient or []:
        command += ['--patient', patient]
    if a.overwrite: command.append('--overwrite')
    if a.dry_run: command.append('--dry-run')
    print(f'Original CTs: {raw}\nSave masks inside: {prepared}/<matching patient folder>/', flush=True)
    return subprocess.run(command).returncode


if __name__ == '__main__':
    raise SystemExit(main())
