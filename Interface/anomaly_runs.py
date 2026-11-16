"""Case-local anomaly history and result loading. No model or CUDA dependency."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PySide6 import QtCore, QtWidgets
from mask_conditioning import same_grid
from ui_theme import label
from model_profiles import model_label
from run_types import run_name,run_type

MAP_NAMES = dict(error='mean_absolute_error.nii.gz', error_pericardium='mean_absolute_error_pericardium.nii.gz',
                 ae_error='autoencoder_only_error.nii.gz', variability='seed_variability_std_pericardium.nii.gz')
RECON_NAMES = dict(reconstruction='mean_reconstruction.nii.gz', ae_reconstruction='autoencoder_only_reconstruction.nii.gz')
OPTIONAL_MAP_NAMES=dict(error_edit='mean_absolute_error_edit_region.nii.gz',raw_error='raw_model_error_pericardium.nii.gz')
OPTIONAL_RECON_NAMES=dict(raw_reconstruction='mean_raw_model_reconstruction.nii.gz')


def read_json(path):
    try:
        value=json.loads(Path(path).read_text(encoding='utf-8'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}


def image_identity(image):
    values=sitk.GetArrayFromImage(image).astype(np.float32,copy=False)
    return dict(voxel_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                size=list(image.GetSize()),spacing=list(image.GetSpacing()),
                origin=list(image.GetOrigin()),direction=list(image.GetDirection()))


def matches_identity(first,second):
    try:
        return (first['voxel_sha256']==second['voxel_sha256']
                and all(np.allclose(first[k],second[k],rtol=0,atol=1e-5)
                        for k in ('size','spacing','origin','direction')))
    except (KeyError,TypeError,ValueError):return False


def anomaly_root(source_path,case_directory,case_name,project):
    """Preparation cases own their runs; loose CTs get a scan-named subfolder."""
    if case_directory and Path(case_directory).is_dir():return Path(case_directory)/'anomaly'
    if source_path and Path(source_path).is_file():
        source=Path(source_path).resolve()
        for parent in source.parents:
            if parent.name=='prepared' and read_json(parent.parent/'run.json').get('source_ct'):
                return parent.parent/'anomaly'
        stem=re.sub(r'\.nii(?:\.gz)?$','',source.name,flags=re.I)
        return source.parent/'anomaly'/stem
    stem=re.sub(r'[^\w.-]+','_',case_name).strip('._')[:160] or 'CT_case'
    return Path(project)/'Interface_Results'/stem/'anomaly'


def run_summary(report,baseline=False):
    level=report.get('noise_level')
    if not isinstance(level,int) or not 1<=level<=999:return 'Noise timestep: unknown · imported reconstruction'
    values=report.get('seeds',[])
    seeds=', '.join(str(s) for s in values) if isinstance(values,list) and values else 'unknown'
    prefix=f'Autoencoder baseline · no diffusion steps · parent run t={level}' if baseline else f'Noise timestep: {level}'
    if run_type(report)=='effusion_inpainting':
        prefix=('Autoencoder baseline · no diffusion steps · parent inpainting run' if baseline else 'Effusion inpainting · full t999→0 · outside-edit pixels copied')
        if report.get('composition_version')==2:
            prefix=('Autoencoder baseline · no diffusion steps · parent combined run' if baseline else f'Full CT t{level}→0 + effusion t999→0 · surround from full reconstruction')
            if report.get('inpainting_status')=='skipped_empty_effusion_full_reconstruction_complete':prefix+=' · empty mask: full reconstruction only'
        if report.get('display_output')=='raw_model' and not baseline:prefix='Effusion inpainting · raw model output (uncomposited)'
        if report.get('inpainting_status')=='skipped_empty_effusion':prefix+=' · empty mask: no diffusion samples'
    return f'{prefix} · Seeds: {seeds} · Model: {model_label(report)}'


def saved_paths(run_dir,report):
    out=Path(run_dir).resolve()/'outputs'
    paths={}
    if not isinstance(report.get('outputs'),dict):raise ValueError('Run has no output list.')
    names={**MAP_NAMES,**RECON_NAMES}
    names.update({key:name for key,name in {**OPTIONAL_MAP_NAMES,**OPTIONAL_RECON_NAMES}.items() if key in report['outputs']})
    for key,name in names.items():
        recorded=report.get('outputs',{}).get(key)
        if not isinstance(recorded,str) or Path(recorded).name!=name:
            raise ValueError('Run is missing a recognized output: '+key)
        # Resolve within this run, even if its old absolute paths became stale.
        path=(out/name).resolve()
        if out not in path.parents or not path.is_file():raise ValueError('Run output is missing: '+name)
        paths[key]=str(path)
    return paths


def scan_runs(roots,image,case_name):
    identity=image_identity(image);rows=[];seen=set()
    patient=re.search(r'IRM[_-]\d{2}-\d{4}',case_name,re.I)
    patient=patient[0].upper().replace('IRM-','IRM_') if patient else None
    for root in roots:
        root=Path(root)
        candidates=([root] if (root/'run.json').is_file() else [])
        if root.is_dir():candidates += [p.parent for p in root.glob('*/run.json')]
        for folder in candidates:
            folder=folder.resolve()
            if folder in seen:continue
            seen.add(folder);record=read_json(folder/'run.json')
            if not record:continue
            saved_identity=record.get('case_identity')
            if saved_identity is None:
                # Legacy global runs: names narrow the search, voxels and physical
                # grid still decide the match (a patient may have several scans).
                if patient and record.get('patient') and record['patient']!=patient:continue
                source=folder/'inputs/prepared_normalized.nii.gz'
                if not source.is_file():continue
                try:saved_identity=image_identity(sitk.ReadImage(str(source)))
                except RuntimeError:continue
            if not matches_identity(identity,saved_identity):continue
            report=read_json(folder/'outputs/run_report.json')
            status=record.get('status','unknown')
            if status=='running' and report.get('status')=='complete':status='complete'
            available=status=='complete' and report.get('status')=='complete'
            reason=''
            if available:
                try:
                    saved_paths(folder,report)
                    if not (folder/'inputs/prepared_normalized.nii.gz').is_file():
                        raise ValueError('Run input CT is missing.')
                except ValueError as exc:available=False;reason=str(exc)
            options=record.get('options',{})
            if not isinstance(options,dict):options={}
            seeds=report.get('seeds',options.get('seeds',[]))
            if not isinstance(seeds,list):seeds=[]
            rows.append(dict(run_dir=str(folder),noise_level=report.get('noise_level',options.get('noise_level')),
                seeds=seeds,epoch=report.get('epoch','—'),
                model=model_label(report,options),checkpoint=report.get('diffusion_sha256','')[:10] or Path(options.get('diffusion','')).name,
                method=run_name(report,options),started=record.get('started_utc',folder.name),status=status if not reason else 'Missing outputs',
                available=available,reason=reason,report=report))
    return sorted(rows,key=lambda row:str(row['started']),reverse=True)


def load_saved_run(run_dir,image,display_reference):
    from error_maps import align_scalar
    run_dir=Path(run_dir).resolve();report=read_json(run_dir/'outputs/run_report.json')
    if report.get('status')!='complete':raise ValueError('This run is incomplete; start a new run to generate results.')
    original=sitk.ReadImage(str(run_dir/'inputs/prepared_normalized.nii.gz'))
    if not same_grid(original,image) or not matches_identity(image_identity(original),image_identity(image)):
        raise ValueError('This anomaly run belongs to a different CT volume or physical grid.')
    paths=saved_paths(run_dir,report)
    error_image=sitk.ReadImage(paths['error_pericardium']);recon_image=sitk.ReadImage(paths['reconstruction'])
    if not same_grid(error_image,image) or not same_grid(recon_image,image):
        raise ValueError('Saved anomaly output geometry differs from the prepared CT.')
    error,metadata=align_scalar(error_image,display_reference)
    reconstructed,rmeta=align_scalar(recon_image,display_reference,'reconstruction')
    return dict(error=error,error_metadata=metadata,reconstruction=reconstructed,reconstruction_metadata=rmeta,
                run_dir=str(run_dir),maps={k:paths[k] for k in (*MAP_NAMES,*OPTIONAL_MAP_NAMES) if k in paths},
                reconstructions={k:paths[k] for k in (*RECON_NAMES,*OPTIONAL_RECON_NAMES) if k in paths},report=report,output_dir=str(run_dir/'outputs'))


class HistoryWorker(QtCore.QThread):
    def __init__(self,roots,image,case_name,parent=None):
        super().__init__(parent);self.roots=roots;self.image=sitk.Image(image);self.case_name=case_name
        self.rows=[];self.error=None
    def run(self):
        try:self.rows=scan_runs(self.roots,self.image,self.case_name)
        except Exception as exc:self.error=str(exc)


class SavedRunLoader(QtCore.QThread):
    completed=QtCore.Signal(object)
    failed=QtCore.Signal(str)
    def __init__(self,run_dir,image,reference,parent=None):
        super().__init__(parent);self.run_dir=run_dir;self.image=sitk.Image(image);self.reference=sitk.Image(reference)
    def run(self):
        try:self.completed.emit(load_saved_run(self.run_dir,self.image,self.reference))
        except Exception as exc:self.failed.emit(str(exc))


class RunHistoryDialog(QtWidgets.QDialog):
    def __init__(self,rows,output_root,can_run=True,reason='',parent=None):
        super().__init__(parent);self.rows=rows;self.action=None;self.run_dir=None
        # NumPy comparisons can return numpy.bool_; Qt requires a Python bool.
        can_run=bool(can_run)
        self.setWindowTitle('Anomaly runs for this CT');self.resize(960,540)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(24,24,24,24)
        layout.addWidget(label('Anomaly detection','heading'))
        layout.addWidget(label('View a completed run or generate another with a different method, model or timestep. '
                               'Viewing saved results does not load models.','subtle',True))
        self.table=QtWidgets.QTableWidget(len(rows),7)
        self.table.setHorizontalHeaderLabels(['Date (UTC)','Run type','Timestep','Seeds','Model','Checkpoint','Status'])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setMinimumSectionSize(90)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(4,QtWidgets.QHeaderView.ResizeMode.Stretch)
        for i,row in enumerate(rows):
            values=[str(row['started']).replace('T',' ')[:19],row.get('method','Standard reconstruction'),row['noise_level'],', '.join(map(str,row['seeds'])),
                    row['model'],row.get('checkpoint','—'),row['status']]
            for j,value in enumerate(values):
                item=QtWidgets.QTableWidgetItem(str(value));item.setToolTip(row['model']+'\n'+row['run_dir']+'\n'+row['reason'])
                self.table.setItem(i,j,item)
        layout.addWidget(self.table,1)
        if not rows:layout.addWidget(label('No previous runs found for this CT.','fieldHint',True))
        destination=label('New runs: '+str(output_root),'fieldHint',True);layout.addWidget(destination)
        if not can_run:layout.addWidget(label('New run unavailable: '+reason,'fieldHint',True))
        buttons=QtWidgets.QHBoxLayout();layout.addLayout(buttons)
        close=QtWidgets.QPushButton('Close');close.clicked.connect(self.reject);buttons.addWidget(close)
        buttons.addStretch(1)
        self.view_button=QtWidgets.QPushButton('View selected run');self.view_button.clicked.connect(self.view_run)
        buttons.addWidget(self.view_button)
        self.new_button=QtWidgets.QPushButton('New run…');self.new_button.setProperty('primary',True)
        self.new_button.setEnabled(can_run);self.new_button.clicked.connect(self.new_run);buttons.addWidget(self.new_button)
        self.table.itemSelectionChanged.connect(self.sync)
        self.table.itemDoubleClicked.connect(lambda *_:self.view_run())
        if rows:self.table.selectRow(next((i for i,r in enumerate(rows) if r['available']),0))
        self.sync()
    def sync(self):
        row=self.table.currentRow()
        self.view_button.setEnabled(0<=row<len(self.rows) and self.rows[row]['available'])
    def view_run(self):
        self.sync()
        if not self.view_button.isEnabled():return
        self.action='view';self.run_dir=self.rows[self.table.currentRow()]['run_dir'];self.accept()
    def new_run(self):
        if self.new_button.isEnabled():self.action='new';self.accept()
