"""GUI-side frozen-model runner. PyTorch stays in a separate training process."""
import json
import hashlib
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import SimpleITK as sitk
from PySide6 import QtCore,QtWidgets
from processing import Cancelled,stop_process
from ui_theme import label,fold,CompactSpinBox
from anomaly_inference import read_inputs,write_json
from anomaly_runs import image_identity,load_saved_run
from mask_conditioning import (EXPERIMENT, STRUCTURES, PART_KEYS, read_export,
                               autoencoder_path, validate_heart_images)


def validate_options(options):
    result=dict(options)
    python=shutil.which(os.path.expanduser(str(result['python'])))
    if not python:raise ValueError('Select the Python executable in your existing CUDA training environment (bin/python).')
    # Preserve the venv path, which may itself be a symlink to the system Python.
    result['python']=str(Path(python).absolute())
    for key in ('autoencoder','diffusion'):
        path=Path(result[key]).expanduser().resolve()
        if not path.is_file():raise ValueError('Select an existing '+key+' checkpoint.')
        result[key]=str(path)
    root=Path(result['latent_dir']).expanduser().resolve()
    for name in ('conditioned_manifest.json','latent_scaling.json'):
        if not (root/name).is_file():raise ValueError('Select the NEW conditioned export folder containing '+name+'.')
    read_export(root)
    result['latent_dir']=str(root)
    result['output_root']=str(Path(result['output_root']).expanduser().resolve())
    if not 1<=int(result['noise_level'])<=999:raise ValueError('Noise timestep must be between 1 and 999.')
    seeds=list(dict.fromkeys(int(s) for s in result['seeds']))
    if not seeds or len(seeds)>20 or any(not 0<=s<2**32 for s in seeds):
        raise ValueError('Enter 1–20 integer seeds, each between 0 and 4294967295.')
    result['seeds']=seeds
    return result


class AnomalyDialog(QtWidgets.QDialog):
    def __init__(self,parent=None,output_root=None):
        super().__init__(parent)
        self.setWindowTitle('Run mask-conditioned anomaly detection')
        self.resize(900,650)
        self.settings=QtCore.QSettings('Semesterarbeit','HeartCTViewer')
        project=Path(__file__).resolve().parents[1]
        outer=QtWidgets.QVBoxLayout(self);outer.setContentsMargins(24,24,24,24)
        outer.addWidget(label('Generate anomaly maps','heading'))
        outer.addWidget(label('Use the new diffusion model with the frozen autoencoder and all seven prepared heart masks. '
                              'Results are reconstruction-error scores.','subtle',True))
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True)
        content=QtWidgets.QWidget();form=QtWidgets.QFormLayout(content)
        form.setVerticalSpacing(12);form.setHorizontalSpacing(16)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(content);outer.addWidget(scroll,1)
        def saved(key,default):return str(self.settings.value(self.setting_key(key),str(default)))
        latent=project/'data/diffusion_inputs'/EXPERIMENT
        self.latent_dir=QtWidgets.QLineEdit(saved('latent_dir',latent))
        candidates=[project/'.venv/bin/python',Path.home()/'.venv/bin/python']
        default_python=next((str(p) for p in candidates if p.is_file()),'')
        self.python=QtWidgets.QLineEdit(saved('python',default_python))
        self.diffusion=QtWidgets.QLineEdit(saved('diffusion',project/'data/diffusion_training'/EXPERIMENT/'best.pt'))
        default_ae=''
        try:
            root=Path(self.latent_dir.text())
            default_ae=autoencoder_path(root,json.loads((root/'conditioned_manifest.json').read_text(encoding='utf-8')))
        except (OSError,ValueError,KeyError):pass
        self.autoencoder=QtWidgets.QLineEdit(saved('autoencoder',default_ae))
        self.case_output_root=output_root
        self.output_root=QtWidgets.QLineEdit(str(output_root) if output_root is not None else saved('output_root',project/'Interface_Results/anomaly'))
        for title,field,kind in [('Training Python',self.python,'python'),('Frozen autoencoder',self.autoencoder,'model'),
                                 ('Diffusion checkpoint',self.diffusion,'model'),('Conditioned export folder',self.latent_dir,'folder'),
                                 ('Save results under',self.output_root,'folder')]:self.picker(form,title,field,kind)
        self.latent_dir.editingFinished.connect(self.find_ae)
        form.addRow(label(f'Default conditioned export: data/diffusion_inputs/{EXPERIMENT}, containing '
                          'conditioned_manifest.json and latent_scaling.json. The frozen autoencoder must match this export. '
                          'Heart masks are taken from the loaded case, independently of overlay visibility.','fieldHint',True))
        advanced=QtWidgets.QVBoxLayout()
        self.inference_section=fold(advanced,'Inference settings')
        group=self.inference_section.body_layout
        self.noise_level=CompactSpinBox();self.noise_level.setDecimals(0);self.noise_level.setRange(1,999)
        self.noise_level.setValue(float(saved('noise_level',250)))
        group.addWidget(label('Noise timestep (match your validation setting)','fieldLabel'));group.addWidget(self.noise_level)
        self.seeds=QtWidgets.QLineEdit(saved('seeds','42 123 456'))
        group.addWidget(label('Seeds (space-separated)','fieldLabel'));group.addWidget(self.seeds)
        group.addWidget(label('Full 1000-step scheduler grid · reverse from selected timestep to zero · DDIM eta 0. '
                              'No training or parameter updates.','fieldHint',True))
        form.addRow(advanced)
        self.error=label('','error',True);outer.addWidget(self.error)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText('Generate anomaly maps')
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setProperty('primary',True)
        buttons.accepted.connect(self.validate);buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
    @staticmethod
    def setting_key(key):
        # Keep model/export selections together per training run. Switching the
        # default experiment must not silently restore the previous checkpoint
        # or latent scaling from older QSettings.
        prefix=f'anomaly_mask_conditioned/{EXPERIMENT}/' if key in ('autoencoder','diffusion','latent_dir') else 'anomaly/'
        return prefix+key
    def picker(self,form,title,field,kind):
        row=QtWidgets.QWidget();layout=QtWidgets.QHBoxLayout(row);layout.setContentsMargins(0,0,0,0)
        layout.addWidget(field,1)
        if field is self.output_root and self.case_output_root is not None:
            field.setReadOnly(True);form.addRow(title,row);return
        button=QtWidgets.QPushButton('Browse…');layout.addWidget(button)
        def browse():
            if kind=='folder':path=QtWidgets.QFileDialog.getExistingDirectory(self,title,field.text())
            else:path,_=QtWidgets.QFileDialog.getOpenFileName(self,title,field.text(),
                      'Checkpoint (*.pt *.pth);;All files (*)' if kind=='model' else 'All files (*)')
            if path:field.setText(path)
            if field is self.latent_dir:self.find_ae()
        button.clicked.connect(browse);form.addRow(title,row)
    def find_ae(self):
        if self.autoencoder.text().strip():return
        try:
            root=Path(self.latent_dir.text())
            self.autoencoder.setText(str(autoencoder_path(root,json.loads((root/'conditioned_manifest.json').read_text(encoding='utf-8')))))
        except (OSError,ValueError,KeyError):pass
    def validate(self):
        try:
            options={key:getattr(self,key).text().strip() for key in ('python','autoencoder','diffusion','latent_dir','output_root')}
            if not options['output_root']:raise ValueError('Choose an output directory.')
            options.update(noise_level=int(self.noise_level.value()),seeds=self.seeds.text().replace(',',' ').split())
            self.options=validate_options(options)
            for key,value in self.options.items():
                if key=='output_root' and self.case_output_root is not None:continue
                self.settings.setValue(self.setting_key(key),' '.join(map(str,value)) if key=='seeds' else value)
            self.accept()
        except (ValueError,TypeError) as exc:self.error.setText(str(exc))


def run_process(command,run_dir,cancel,report,progress):
    if cancel.is_set():raise Cancelled('Cancelled before anomaly inference.')
    log_path=run_dir/'inference.log'
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
    env['PATH']=str(Path(command[0]).parent)+os.pathsep+env.get('PATH','')
    env.pop('PYTHONHOME',None);env.pop('PYTHONPATH',None)
    with log_path.open('wb') as output:
        process=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                 env=env,start_new_session=True,cwd=str(run_dir))
        try:
            with log_path.open('rb') as tail:
                pending=b''
                def line(value):
                    value=value.decode('utf-8',errors='replace')
                    if value.startswith('@ANOMALY '):
                        payload=json.loads(value[len('@ANOMALY '):]);progress(payload)
                    elif value.strip():report(value)
                while True:
                    chunk=tail.read(65536)
                    if chunk:
                        lines=(pending+chunk.replace(b'\r',b'\n')).split(b'\n');pending=lines.pop()
                        for value in lines:line(value)
                    if cancel.is_set():raise Cancelled('Anomaly detection cancelled; partial results retained.')
                    code=process.poll()
                    if code is not None and not chunk:
                        if pending:line(pending)
                        break
                    cancel.wait(.1)
            if code!=0:raise RuntimeError(f'Anomaly inference exited with code {code}. See {log_path}')
        finally:stop_process(process)


class AnomalyWorker(QtCore.QThread):
    progress=QtCore.Signal(object)
    log=QtCore.Signal(str)
    created=QtCore.Signal(str)
    completed=QtCore.Signal(object)
    failed=QtCore.Signal(str)
    cancelled=QtCore.Signal(str)
    def __init__(self,options,image,mask,case_name,display_reference,parent=None,heart_masks=None):
        super().__init__(parent)
        self.options=options;self.image=sitk.Image(image);self.mask=sitk.Image(mask)
        self.case_name=case_name;self.display_reference=sitk.Image(display_reference)
        self.heart_masks={key:sitk.Image(value) for key,value in (heart_masks or {}).items() if key in PART_KEYS}
        self.cancel_event=threading.Event();self.run_dir=None
    def run(self):
        record={}
        try:
            options=validate_options(self.options)
            validate_heart_images(self.heart_masks,self.image)
            if self.cancel_event.is_set():raise Cancelled('Cancelled before anomaly inference.')
            self.run_dir=Path(options['output_root'])/(f't{int(options["noise_level"]):04d}_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
            self.run_dir.mkdir(parents=True,exist_ok=False);self.created.emit(str(self.run_dir))
            inputs=self.run_dir/'inputs';inputs.mkdir()
            ct_path=inputs/'prepared_normalized.nii.gz';mask_path=inputs/'pericardium.nii.gz'
            self.progress.emit(dict(stage='Saving native prepared CT, pericardium and seven heart masks',done=0,total=0,phase='inputs'))
            sitk.WriteImage(self.image,str(ct_path),True)
            # Imported masks are aligned directly to the native CT, not through a display reformat.
            mask=sitk.Resample(self.mask,self.image,sitk.Transform(3,sitk.sitkIdentity),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
            sitk.WriteImage(mask,str(mask_path),True)
            read_inputs(ct_path,mask_path)
            heart_paths=[]
            for key,name in zip(PART_KEYS,STRUCTURES):
                if self.cancel_event.is_set():raise Cancelled('Cancelled while saving inference inputs.')
                path=inputs/(name+'.nii.gz')
                # Copy exact native masks; do not reconstruct them from display arrays.
                sitk.WriteImage(self.heart_masks[key],str(path),True)
                heart_paths.append(str(path))
            match=re.search(r'IRM[_-](\d{2})-(\d{4})(?!\d)',self.case_name,re.I)
            patient=f'IRM_{match[1]}-{match[2]}' if match else 'case_'+hashlib.sha256(sitk.GetArrayViewFromImage(self.image).tobytes()).hexdigest()[:12]
            output=self.run_dir/'outputs'
            command=[options['python'],'-u',str(Path(__file__).with_name('anomaly_inference.py')),
                     '--input-ct',str(ct_path),'--mask',str(mask_path),'--autoencoder',options['autoencoder'],
                     '--diffusion',options['diffusion'],'--latent-dir',options['latent_dir'],'--output-dir',str(output),
                     '--heart-masks',*heart_paths,
                     '--patient',patient,'--noise-level',str(options['noise_level']),'--seeds',*map(str,options['seeds'])]
            record=dict(status='running',case_name=self.case_name,patient=patient,options=options,command=command,
                        case_identity=image_identity(self.image),
                        started_utc=datetime.now(timezone.utc).isoformat())
            write_json(self.run_dir/'run.json',record)
            self.log.emit('Run folder: '+str(self.run_dir))
            run_process(command,self.run_dir,self.cancel_event,self.log.emit,self.progress.emit)
            if self.cancel_event.is_set():raise Cancelled('Cancelled before loading anomaly maps.')
            result=json.loads((output/'run_report.json').read_text(encoding='utf-8'))
            if result.get('status')!='complete':raise ValueError('Inference did not report successful completion.')
            if result.get('conditioning_method')!='channel_concatenation' or result.get('structures')!=list(STRUCTURES):
                raise ValueError('Inference did not confirm the new seven-mask conditioning protocol.')
            payload=load_saved_run(self.run_dir,self.image,self.display_reference)
            if self.cancel_event.is_set():raise Cancelled('Cancelled while loading anomaly maps; generated files retained.')
            record.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(self.run_dir/'run.json',record)
            self.completed.emit(payload)
        except Exception as exc:
            record.update(status='cancelled' if isinstance(exc,Cancelled) else 'failed',error=str(exc))
            if self.run_dir is not None and self.run_dir.is_dir():
                try:write_json(self.run_dir/'run.json',record)
                except OSError:pass  # Still deliver the original failure if the destination is unwritable/full.
            message=str(exc)+(f'\nRun folder: {self.run_dir}' if self.run_dir else '')
            (self.cancelled if isinstance(exc,Cancelled) else self.failed).emit(message)


class AnomalyMapLoader(QtCore.QThread):
    loaded=QtCore.Signal(object)
    failed=QtCore.Signal(str)
    def __init__(self,error,reconstruction,reference,parent=None):
        super().__init__(parent)
        self.error,self.reconstruction,self.reference=error,reconstruction,reference
    def run(self):
        try:
            from error_maps import align_scalar
            error,metadata=align_scalar(sitk.ReadImage(self.error),self.reference)
            if 'variability' in Path(self.error).name:
                metadata['map_label']='Seed variability (standard deviation)'
            reconstruction,rmeta=align_scalar(sitk.ReadImage(self.reconstruction),self.reference,'reconstruction')
            self.loaded.emit(dict(error=error,error_metadata=metadata,reconstruction=reconstruction,
                                 reconstruction_metadata=rmeta,name=Path(self.error).name))
        except Exception as exc:self.failed.emit(str(exc))
