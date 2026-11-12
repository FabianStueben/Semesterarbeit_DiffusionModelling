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
from ui_theme import label,fold,CompactSpinBox,SafeComboBox
from anomaly_inference import read_inputs,write_json
from anomaly_runs import image_identity,load_saved_run
from run_types import RUN_TYPES,validate_run_options
from mask_conditioning import PART_KEYS, read_export, autoencoder_path
from model_profiles import (PROFILES, DEFAULT_MODEL, profile, required_keys, requirements,
                            validate_case, defaults, manifest_name)


def validate_options(options):
    result=validate_run_options(options)
    python=shutil.which(os.path.expanduser(str(result['python'])))
    if not python:raise ValueError('Select the Python executable in your existing CUDA training environment (bin/python).')
    # Preserve the venv path, which may itself be a symlink to the system Python.
    result['python']=str(Path(python).absolute())
    for key in ('autoencoder','diffusion'):
        path=Path(result[key]).expanduser().resolve()
        if not path.is_file():raise ValueError('Select an existing '+key+' checkpoint.')
        result[key]=str(path)
    root=Path(result['latent_dir']).expanduser().resolve()
    result['model_id']=result.get('model_id', 'heart')
    selected=profile(result['model_id'])
    result['model_name']=selected['name']
    # Read validates the selected protocol as well as the metadata.
    read_export(root,result['model_id'])
    result['latent_dir']=str(root)
    result['output_root']=str(Path(result['output_root']).expanduser().resolve())
    if not 1<=int(result['noise_level'])<=999:raise ValueError('Noise timestep must be between 1 and 999.')
    seeds=list(dict.fromkeys(int(s) for s in result['seeds']))
    if not seeds or len(seeds)>20 or any(not 0<=s<2**32 for s in seeds):
        raise ValueError('Enter 1–20 integer seeds, each between 0 and 4294967295.')
    result['seeds']=seeds
    return result


class AnomalyDialog(QtWidgets.QDialog):
    def __init__(self,parent=None,output_root=None,reference=None,pericardium=None,heart_masks=None):
        super().__init__(parent)
        self.setWindowTitle('Run anomaly detection');self.resize(920,720)
        self.settings=QtCore.QSettings('Semesterarbeit','HeartCTViewer')
        self.project=Path(__file__).resolve().parents[1]
        self.reference=reference;self.pericardium=pericardium;self.heart_masks=heart_masks or {}
        self.current_model=None;self.model_fields={}
        outer=QtWidgets.QVBoxLayout(self);outer.setContentsMargins(24,24,24,24)
        outer.addWidget(label('Generate anomaly maps','heading'))
        outer.addWidget(label('Choose a frozen model. Its required masks are taken from this CT, independently of overlay visibility.','subtle',True))
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True)
        content=QtWidgets.QWidget();form=QtWidgets.QFormLayout(content)
        form.setVerticalSpacing(12);form.setHorizontalSpacing(16)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(content);outer.addWidget(scroll,1)
        self.run_type_choice=SafeComboBox()
        for key,title in RUN_TYPES.items():self.run_type_choice.addItem(title,key)
        form.addRow('Run type',self.run_type_choice)
        self.run_hint=label('','fieldHint',True);form.addRow(self.run_hint)
        self.model_choice=SafeComboBox()
        for key,p in PROFILES.items():self.model_choice.addItem(p['name']+' · '+p['experiment'],key)
        form.addRow('Diffusion model',self.model_choice)
        self.requirement_hint=label('','fieldHint',True);form.addRow(self.requirement_hint)
        self.mask_warning=label('','error',True);form.addRow(self.mask_warning)
        def saved(key,default):return str(self.settings.value('anomaly/'+key,str(default)))
        candidates=[self.project/'.venv/bin/python',Path.home()/'.venv/bin/python']
        default_python=next((str(p) for p in candidates if p.is_file()),'')
        self.python=QtWidgets.QLineEdit(saved('python',default_python))
        self.diffusion=QtWidgets.QLineEdit();self.latent_dir=QtWidgets.QLineEdit();self.autoencoder=QtWidgets.QLineEdit()
        self.case_output_root=output_root
        self.output_root=QtWidgets.QLineEdit(str(output_root) if output_root is not None else saved('output_root',self.project/'Interface_Results/anomaly'))
        for title,field,kind in [('Training Python',self.python,'python'),('Diffusion checkpoint',self.diffusion,'model'),
                                 ('Matching latent export',self.latent_dir,'folder'),('Frozen autoencoder',self.autoencoder,'model'),
                                 ('Save results under',self.output_root,'folder')]:self.picker(form,title,field,kind)
        self.latent_dir.editingFinished.connect(self.find_ae)
        form.addRow(label('Model paths are remembered separately for each choice. Checkpoint input channels, mask order, frozen AE checksum and latent scaling must match.','fieldHint',True))
        advanced=QtWidgets.QVBoxLayout();self.inference_section=fold(advanced,'Inference settings')
        group=self.inference_section.body_layout
        self.noise_level=CompactSpinBox();self.noise_level.setDecimals(0);self.noise_level.setRange(1,999)
        self.noise_level.setValue(float(saved('noise_level',250)))
        group.addWidget(label('Noise timestep (match your validation setting)','fieldLabel'));group.addWidget(self.noise_level)
        self.seeds=QtWidgets.QLineEdit(saved('seeds','42 123 456'))
        group.addWidget(label('Seeds (space-separated)','fieldLabel'));group.addWidget(self.seeds)
        group.addWidget(label('Full trained 1000-step scheduler grid · reverse from the selected timestep to zero · DDIM eta 0.','fieldHint',True))
        self.inpainting_section=fold(advanced,'Inpainting settings')
        paint=self.inpainting_section.body_layout
        self.inpainting_controls={}
        for key,title,default,low,high,decimals in [
                ('edit_margin_mm','Edit margin (mm)',3.,0.,100.,2),
                ('latent_halo','Latent halo (voxels; 4 mm each)',1,0,5,0),
                ('blend_mm','Blend inside the edit margin (mm)',2.,0.,100.,2),
                ('resample_rounds','Resample rounds per timestep',1,1,5,0)]:
            control=CompactSpinBox();control.setDecimals(decimals);control.setRange(low,high)
            control.setValue(float(self.settings.value('anomaly_inpainting/'+key,default)))
            self.inpainting_controls[key]=control;paint.addWidget(label(title,'fieldLabel'));paint.addWidget(control)
        paint.addWidget(label('Defaults match script 10b. Extra rounds repeat reverse/forward steps and increase runtime.','fieldHint',True))
        form.addRow(advanced)
        self.error=label('','error',True);outer.addWidget(self.error)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.generate_button=buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        self.generate_button.setText('Generate anomaly maps');self.generate_button.setProperty('primary',True)
        buttons.accepted.connect(self.validate);buttons.rejected.connect(self.reject);outer.addWidget(buttons)
        selected=str(self.settings.value('anomaly/selected_model',DEFAULT_MODEL))
        if selected=='no_masks':selected='heart_v1'  # Correct the earlier misidentified v1 choice.
        self.model_choice.setCurrentIndex(max(0,self.model_choice.findData(selected)))
        self.model_choice.currentIndexChanged.connect(self.change_model)
        self.change_model()
        self._standard_model=self.current_model;self._standard_level=self.noise_level.value()
        self._inpainting=False
        self.run_type_choice.currentIndexChanged.connect(self.change_run_type)
        kind=str(self.settings.value('anomaly/run_type','reconstruction'))
        self.run_type_choice.setCurrentIndex(max(0,self.run_type_choice.findData(kind)))
        self.change_run_type()

    def change_run_type(self,*_):
        editing=self.run_type_choice.currentData()=='effusion_inpainting'
        if editing and not self._inpainting:
            self._standard_model=self.current_model;self._standard_level=self.noise_level.value()
            self.model_choice.setCurrentIndex(self.model_choice.findData('heart_effusion'))
        elif not editing and self._inpainting:
            self.model_choice.setCurrentIndex(max(0,self.model_choice.findData(self._standard_model)))
        self._inpainting=editing
        self.model_choice.setEnabled(not editing);self.noise_level.setEnabled(not editing)
        self.noise_level.setValue(999 if editing else self._standard_level)
        self.inpainting_section.setVisible(editing)
        self.run_hint.setText('Uses the same newest effusion-model checkpoint and frozen AE. The effusion channel is zeroed; the supplied mask guides editing. Full t999→0 DDIM (1000 levels). Outside the edit is copied from the input.' if editing else 'Partial-noising reconstruction using the selected frozen model and its required masks.')

    def setting_key(self,key,model_id=None):
        model_id=model_id or self.current_model or DEFAULT_MODEL
        return 'anomaly_models/'+model_id+'/'+profile(model_id)['experiment']+'/'+key if key in ('autoencoder','diffusion','latent_dir') else 'anomaly/'+key

    def remember_fields(self):
        if self.current_model:
            self.model_fields[self.current_model]={k:getattr(self,k).text().strip() for k in ('diffusion','latent_dir','autoencoder')}

    def change_model(self,*_):
        self.remember_fields();self.current_model=self.model_choice.currentData()
        values=defaults(self.project,self.current_model)
        for key in values:
            # Retain previous v2 selections while isolating all three models.
            old_key='anomaly_mask_conditioned/combined_mask_conditioned_2020_2021_v2/'+key
            fallback=self.settings.value(old_key,values[key]) if self.current_model=='heart' else values[key]
            value=self.model_fields.get(self.current_model,{}).get(key,self.settings.value(self.setting_key(key),fallback))
            getattr(self,key).setText(str(value))
        self.requirement_hint.setText(requirements(self.current_model))
        warning=''
        if self.reference is not None:
            try:validate_case(self.current_model,self.reference,self.pericardium,self.heart_masks)
            except ValueError as exc:warning=str(exc)
        self.mask_warning.setText(warning);self.generate_button.setEnabled(not warning)
        self.error.clear()

    def picker(self,form,title,field,kind):
        row=QtWidgets.QWidget();layout=QtWidgets.QHBoxLayout(row);layout.setContentsMargins(0,0,0,0);layout.addWidget(field,1)
        if field is self.output_root and self.case_output_root is not None:
            field.setReadOnly(True);form.addRow(title,row);return
        button=QtWidgets.QPushButton('Browse…');layout.addWidget(button)
        def browse():
            if kind=='folder':path=QtWidgets.QFileDialog.getExistingDirectory(self,title,field.text())
            else:path,_=QtWidgets.QFileDialog.getOpenFileName(self,title,field.text(),'Checkpoint (*.pt *.pth);;All files (*)' if kind=='model' else 'All files (*)')
            if path:field.setText(path)
            if field is self.latent_dir:self.find_ae()
        button.clicked.connect(browse);form.addRow(title,row)

    def find_ae(self):
        try:
            root=Path(self.latent_dir.text())
            self.autoencoder.setText(str(autoencoder_path(root,json.loads((root/manifest_name(self.current_model)).read_text(encoding='utf-8')))))
        except (OSError,ValueError,KeyError,TypeError):pass

    def validate(self):
        try:
            if self.reference is not None:validate_case(self.current_model,self.reference,self.pericardium,self.heart_masks)
            options={key:getattr(self,key).text().strip() for key in ('python','autoencoder','diffusion','latent_dir','output_root')}
            if not options['output_root']:raise ValueError('Choose an output directory.')
            options.update(model_id=self.current_model,run_type=self.run_type_choice.currentData(),noise_level=int(self.noise_level.value()),seeds=self.seeds.text().replace(',',' ').split())
            if options['run_type']=='effusion_inpainting':options.update({key:control.value() for key,control in self.inpainting_controls.items()})
            self.options=validate_options(options)
            self.remember_fields()
            for model_id,values in self.model_fields.items():
                for key,value in values.items():self.settings.setValue(self.setting_key(key,model_id),value)
            for key in ('python','noise_level','seeds'):
                value=self.options[key]
                if key=='noise_level' and self._inpainting:value=self._standard_level
                self.settings.setValue(self.setting_key(key),' '.join(map(str,value)) if key=='seeds' else value)
            self.settings.setValue('anomaly/selected_model',self.current_model)
            self.settings.setValue('anomaly/run_type',self.options['run_type'])
            if self._inpainting:
                for key in self.inpainting_controls:self.settings.setValue('anomaly_inpainting/'+key,self.options[key])
            self.accept()
        except (OSError,ValueError,TypeError,KeyError) as exc:self.error.setText(str(exc))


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
        self.heart_masks={key:sitk.Image(value) for key,value in (heart_masks or {}).items() if key in (*PART_KEYS,'pericardial_effusion')}
        self.cancel_event=threading.Event();self.run_dir=None
    def run(self):
        record={}
        try:
            options=validate_options(self.options)
            validate_case(options['model_id'],self.image,self.mask,self.heart_masks)
            if self.cancel_event.is_set():raise Cancelled('Cancelled before anomaly inference.')
            method='_inpaint' if options['run_type']=='effusion_inpainting' else ''
            self.run_dir=Path(options['output_root'])/(f'{options["model_id"]}{method}_t{int(options["noise_level"]):04d}_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
            self.run_dir.mkdir(parents=True,exist_ok=False);self.created.emit(str(self.run_dir))
            inputs=self.run_dir/'inputs';inputs.mkdir()
            ct_path=inputs/'prepared_normalized.nii.gz';mask_path=inputs/'pericardium.nii.gz'
            self.progress.emit(dict(stage='Saving native CT and selected model masks',done=0,total=0,phase='inputs'))
            sitk.WriteImage(self.image,str(ct_path),True)
            # Imported masks are aligned directly to the native CT, not through a display reformat.
            mask=sitk.Resample(self.mask,self.image,sitk.Transform(3,sitk.sitkIdentity),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
            sitk.WriteImage(mask,str(mask_path),True)
            read_inputs(ct_path,mask_path)
            heart_paths=[]
            for key,name in zip(required_keys(options['model_id']),profile(options['model_id'])['structures']):
                if self.cancel_event.is_set():raise Cancelled('Cancelled while saving inference inputs.')
                path=inputs/(name+'.nii.gz')
                # Copy exact native masks; do not reconstruct them from display arrays.
                sitk.WriteImage(self.heart_masks[key],str(path),True)
                heart_paths.append(str(path))
            match=re.search(r'IRM[_-](\d{2})-(\d{4})(?!\d)',self.case_name,re.I)
            patient=f'IRM_{match[1]}-{match[2]}' if match else 'case_'+hashlib.sha256(sitk.GetArrayViewFromImage(self.image).tobytes()).hexdigest()[:12]
            output=self.run_dir/'outputs'
            script='anomaly_inpainting.py' if options['run_type']=='effusion_inpainting' else 'anomaly_inference.py'
            command=[options['python'],'-u',str(Path(__file__).with_name(script)),
                     '--input-ct',str(ct_path),'--mask',str(mask_path),'--autoencoder',options['autoencoder'],
                     '--diffusion',options['diffusion'],'--latent-dir',options['latent_dir'],'--output-dir',str(output),
                     '--model-id',options['model_id'],
                     '--patient',patient,'--noise-level',str(options['noise_level']),'--seeds',*map(str,options['seeds'])]
            if heart_paths:command+=['--heart-masks',*heart_paths[:7]]
            if len(heart_paths)==8:command+=['--effusion-mask',heart_paths[7]]
            if options['run_type']=='effusion_inpainting':
                for key in ('edit_margin_mm','latent_halo','blend_mm','resample_rounds'):command+=['--'+key.replace('_','-'),str(options[key])]
            record=dict(run_type=options['run_type'],model_id=options['model_id'],model_name=options['model_name'],status='running',case_name=self.case_name,patient=patient,options=options,command=command,
                        case_identity=image_identity(self.image),
                        started_utc=datetime.now(timezone.utc).isoformat())
            write_json(self.run_dir/'run.json',record)
            self.log.emit('Run folder: '+str(self.run_dir))
            run_process(command,self.run_dir,self.cancel_event,self.log.emit,self.progress.emit)
            if self.cancel_event.is_set():raise Cancelled('Cancelled before loading anomaly maps.')
            result=json.loads((output/'run_report.json').read_text(encoding='utf-8'))
            if result.get('status')!='complete':raise ValueError('Inference did not report successful completion.')
            if result.get('model_id')!=options['model_id'] or result.get('structures')!=list(profile(options['model_id'])['structures']):
                raise ValueError('Inference did not confirm the selected model and conditioning protocol.')
            if result.get('run_type','reconstruction')!=options['run_type']:raise ValueError('Inference returned a different run type.')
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
