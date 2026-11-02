"""Patient-mask turntable for anomaly inference; CPU meshes and Qt raster painting.

The scan effect is decorative. Only inference events advance run progress.
No OpenGL window, torch import, or change to model inputs is involved.
"""
import math
import time
import numpy as np
import SimpleITK as sitk
from PySide6 import QtCore, QtGui, QtWidgets
from anatomy_data import HEART_PARTS
from mask_conditioning import PART_KEYS
from ui_theme import label


def make_meshes(images,cancel=lambda:False):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    triangles=[];colors=[];parts=[]
    for index,key in enumerate(PART_KEYS):
        if cancel():return None
        image=images[key]
        values=sitk.GetArrayFromImage(image)
        if values.shape!=(208,208,208):raise ValueError('Preview expects prepared 208³ heart masks.')
        # Maximum occupancy preserves thin labels in this display-only copy.
        small=values.reshape(104,2,104,2,104,2).max(axis=(1,3,5))
        small=np.ascontiguousarray(np.pad(small,1),dtype=np.uint8)
        grid=vtk.vtkImageData();grid.SetDimensions(*small.shape[::-1])
        grid.GetPointData().SetScalars(numpy_to_vtk(small.ravel(),deep=True))
        surface=vtk.vtkFlyingEdges3D();surface.SetInputData(grid);surface.SetValue(0,.5);surface.Update()
        mesh=surface.GetOutput()
        if not mesh.GetNumberOfCells():continue
        if mesh.GetNumberOfCells()>300:
            decimator=vtk.vtkQuadricDecimation();decimator.SetInputData(mesh)
            decimator.SetTargetReduction(1-300/mesh.GetNumberOfCells());decimator.Update();mesh=decimator.GetOutput()
        if cancel():return None
        points=vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)
        faces=vtk_to_numpy(mesh.GetPolys().GetData()).reshape(-1,4)[:,1:]
        # Pooled voxel centres -> original native indices -> physical LPS.
        indices=(points-1)*2+.5
        physical=(indices*np.asarray(image.GetSpacing()))@np.asarray(image.GetDirection()).reshape(3,3).T+image.GetOrigin()
        tris=physical[faces]
        triangles.append(tris)
        rgb=QtGui.QColor(HEART_PARTS[key][1]).getRgb()[:3]
        colors.extend([rgb]*len(tris));parts.extend([index]*len(tris))
    if not triangles:raise ValueError('No heart surfaces available for the preview.')
    tris=np.concatenate(triangles)
    lower=tris.min(axis=(0,1));upper=tris.max(axis=(0,1))
    tris=(tris-(lower+upper)/2)/max(float((upper-lower).max()/2),1.)
    normals=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-9)
    return dict(triangles=tris.astype(np.float32),colors=np.asarray(colors),parts=np.asarray(parts),normals=normals)


class MeshWorker(QtCore.QThread):
    ready=QtCore.Signal(object)
    failed=QtCore.Signal(str)
    def __init__(self,images,parent=None):
        super().__init__(parent);self.images={k:sitk.Image(images[k]) for k in PART_KEYS}
    def run(self):
        try:
            payload=make_meshes(self.images,self.isInterruptionRequested)
            if payload is not None and not self.isInterruptionRequested():self.ready.emit(payload)
        except Exception as exc:
            if not self.isInterruptionRequested():self.failed.emit(str(exc))
        finally:self.images={}


class HeartCanvas(QtWidgets.QWidget):
    def __init__(self,parent=None):
        super().__init__(parent);self.mesh=None;self.angle=.4;self.sweep=0.;self.message='Building heart preview…'
        self.setMinimumSize(180,150)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,QtWidgets.QSizePolicy.Policy.Expanding)
    def project(self,points):
        c,s=math.cos(self.angle),math.sin(self.angle)
        rotation=np.array(((c,-s,0),(s,c,0),(0,0,1)))
        rotated=points@rotation.T
        elevation=.18
        vertical=rotated[...,2]*math.cos(elevation)-rotated[...,1]*math.sin(elevation)
        depth=rotated[...,1]*math.cos(elevation)+rotated[...,2]*math.sin(elevation)
        scale=min(self.width()/2.8,self.height()/2.55)
        perspective=1/(1+.12*depth)
        return np.stack((self.width()/2+rotated[...,0]*scale*perspective,
                         self.height()*.49-vertical*scale*perspective),axis=-1),depth
    @staticmethod
    def polygon(points):return QtGui.QPolygonF([QtCore.QPointF(float(x),float(y)) for x,y in points])
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        background=QtGui.QLinearGradient(0,0,self.width(),self.height())
        background.setColorAt(0,QtGui.QColor('#101E35'));background.setColorAt(1,QtGui.QColor('#071221'))
        p.setPen(QtCore.Qt.PenStyle.NoPen);p.setBrush(background);p.drawRoundedRect(self.rect(),12,12)
        if self.mesh is None:
            p.setPen(QtGui.QColor('#ABC3DF'));p.drawText(self.rect().adjusted(12,12,-12,-12),QtCore.Qt.AlignmentFlag.AlignCenter|QtCore.Qt.TextFlag.TextWordWrap,self.message)
            return
        # Floor halo and scan grid are deliberately independent of inference.
        theta=np.linspace(0,2*math.pi,65)
        for radius,alpha in ((.85,65),(1.,22)):
            ring=np.stack((radius*np.cos(theta),radius*np.sin(theta),np.full_like(theta,-1.08)),axis=1)
            xy,_=self.project(ring);p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QColor(55,194,255,alpha),1.2));p.drawPolyline(self.polygon(xy))
        height=-.96+1.92*(.5-.5*math.cos(self.sweep))
        plane=np.array(((-1.08,-1.08,height),(1.08,-1.08,height),(1.08,1.08,height),(-1.08,1.08,height)))
        xy,_=self.project(plane);p.setBrush(QtGui.QColor(40,196,255,13));p.setPen(QtGui.QPen(QtGui.QColor(60,204,255,105),1.))
        p.drawPolygon(self.polygon(xy))
        for t in np.linspace(-1.08,1.08,9):
            for segment in (((t,-1.08,height),(t,1.08,height)),((-1.08,t,height),(1.08,t,height))):
                line,_=self.project(np.asarray(segment));p.setPen(QtGui.QPen(QtGui.QColor(50,193,255,28),.7));p.drawPolyline(self.polygon(line))
        tris=self.mesh['triangles'];xy,depth=self.project(tris)
        c,s=math.cos(self.angle),math.sin(self.angle)
        light=np.array((-.3,-.75,.6));rot=np.array(((c,-s,0),(s,c,0),(0,0,1)))
        illumination=.6+.4*np.abs((self.mesh['normals']@rot.T)@light)
        colors=np.clip(self.mesh['colors']*illumination[:,None]+15,0,255).astype(np.uint8)
        for i in np.argsort(depth.mean(axis=1))[::-1]:
            r,g,b=map(int,colors[i]);alpha=54 if self.mesh['parts'][i]==0 else 140
            p.setBrush(QtGui.QColor(r,g,b,alpha));p.setPen(QtGui.QPen(QtGui.QColor(min(r+45,255),min(g+45,255),min(b+45,255),52),.45))
            p.drawPolygon(self.polygon(xy[i]))
        # Glowing intersections follow the actual heart surfaces as the plane sweeps.
        intersecting=np.where((tris[:,:,2].min(1)<=height)&(tris[:,:,2].max(1)>=height))[0]
        segments=[]
        for i in intersecting:
            hits=[]
            for a,b in ((0,1),(1,2),(2,0)):
                va,vb=tris[i,a],tris[i,b];dz=float(vb[2]-va[2])
                if abs(dz)>1e-8:
                    t=(height-va[2])/dz
                    if 0<=t<=1:hits.append(va+t*(vb-va))
            if len(hits)>=2:segments.append(self.project(np.asarray(hits[:2]))[0])
        for width,alpha in ((5.,25),(1.4,210)):
            p.setPen(QtGui.QPen(QtGui.QColor(65,224,255,alpha),width))
            for line in segments:p.drawPolyline(self.polygon(line))
        p.setPen(QtGui.QColor('#91ADC9'));p.drawText(self.rect().adjusted(8,0,-8,-9),QtCore.Qt.AlignmentFlag.AlignBottom|QtCore.Qt.AlignmentFlag.AlignHCenter,'Input heart masks · illustrative scan effect')


class AnomalyPreview(QtWidgets.QWidget):
    warning=QtCore.Signal(str)
    def __init__(self,parent=None):
        super().__init__(parent);self.active=False;self.builders=set();self.generation=0
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Ignored)
        self.started=self.last_tick=0.;self.level=0;self.seeds=[];self.current_seed=0;self.phase='inputs'
        layout=QtWidgets.QHBoxLayout(self);layout.setContentsMargins(0,10,0,0);layout.setSpacing(18)
        summary=QtWidgets.QFrame();summary.setFixedWidth(176)
        summary.setStyleSheet('QFrame {background:white; border:1px solid #DFE7F2; border-radius:12px;} QLabel {border:0;}')
        details=QtWidgets.QVBoxLayout(summary);details.setContentsMargins(14,16,14,16)
        details.addWidget(label('Anomaly detection','fieldLabel',True))
        self.summary={}
        for key,title in (('level','Noise timestep'),('seeds','Seeds'),('masks','Heart masks'),('epoch','Model epoch')):
            details.addSpacing(12);details.addWidget(label(title,'fieldHint'))
            self.summary[key]=label('—','fieldLabel',True);details.addWidget(self.summary[key])
        details.addStretch(1);details.addWidget(label('Preview of the input anatomy, not a live reconstruction.','fieldHint',True))
        layout.addWidget(summary)
        content=QtWidgets.QVBoxLayout();content.setSpacing(8);layout.addLayout(content,1)
        heading=QtWidgets.QHBoxLayout();heading.addWidget(label('Reconstructing healthy anatomy','heading'),1)
        self.hide_button=QtWidgets.QPushButton('Hide animation');self.hide_button.setCheckable(True)
        self.hide_button.toggled.connect(self.toggle_animation);heading.addWidget(self.hide_button)
        content.addLayout(heading)
        content.addWidget(label('Denoising the CT latent representation','subtle'))
        hero=QtWidgets.QHBoxLayout();hero.setSpacing(10);content.addLayout(hero,1)
        self.canvas=HeartCanvas();hero.addWidget(self.canvas,1)
        metrics=QtWidgets.QVBoxLayout();metrics.setSpacing(8);hero.addLayout(metrics)
        self.metrics={}
        for key,title in (('timestep','Current timestep'),('seed','Reconstruction seed'),('elapsed','Elapsed time')):
            card=QtWidgets.QFrame();card.setFixedWidth(166)
            card.setStyleSheet('QFrame {background:#14253D; border:1px solid #2D4564; border-radius:12px;} QLabel {border:0; background:transparent; color:#D3E6FF;}')
            box=QtWidgets.QVBoxLayout(card);box.setContentsMargins(14,12,14,12);box.addWidget(label(title,'fieldHint',True))
            value=label('—');value.setStyleSheet('font-size:24px; font-weight:700; color:#F1F7FF; border:0; background:transparent;')
            box.addWidget(value);self.metrics[key]=value;metrics.addWidget(card,1)
        progress_row=QtWidgets.QHBoxLayout()
        self.progress_caption=label('Denoising progress','fieldLabel')
        self.percent=label('—','fieldLabel');progress_row.addWidget(self.progress_caption,1);progress_row.addWidget(self.percent)
        content.addLayout(progress_row)
        self.progress=QtWidgets.QProgressBar();self.progress.setTextVisible(False);self.progress.setFixedHeight(6);self.progress.setRange(0,0)
        content.addWidget(self.progress)
        chips=QtWidgets.QHBoxLayout();self.chips=[]
        for _ in range(3):
            chip=label('','fieldLabel',True);chip.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            chips.addWidget(chip,1);self.chips.append(chip)
        content.addLayout(chips)
        self.stage=label('Checking inputs…','fieldHint',True);self.stage.setParent(self);self.stage.hide()
        self.stages=label('Inputs checked  →  CT encoded  →  Denoising  →  Saving maps','fieldHint',True)
        content.addWidget(self.stages)
        self.timer=QtCore.QTimer(self);self.timer.setInterval(100);self.timer.timeout.connect(self.tick)

    def begin(self,images,options):
        self.stop();self.generation+=1;generation=self.generation;self.active=True
        self.level=int(options['noise_level']);self.seeds=list(options['seeds']);self.current_seed=0
        self.phase='inputs';self.done_seeds=set();self.started=self.last_tick=time.monotonic()
        self.canvas.mesh=None;self.canvas.message='Building your heart preview…';self.canvas.angle=.4;self.canvas.sweep=0.
        self.hide_button.setChecked(False)
        for key,value in dict(level=self.level,seeds=', '.join(map(str,self.seeds[:3]))+(' …' if len(self.seeds)>3 else ''),masks='7 of 7',epoch='Checking…').items():self.summary[key].setText(str(value))
        self.summary['seeds'].setToolTip(', '.join(map(str,self.seeds)))
        self.metrics['timestep'].setText(f'— / {self.level}');self.metrics['seed'].setText(f'— of {len(self.seeds)}')
        self.metrics['elapsed'].setText('00:00');self.progress.setRange(0,0)
        self.percent.setText('—')
        self.update_progress(dict(stage='Checking prepared inputs…',phase='inputs'))
        self.timer.start()
        try:builder=MeshWorker(images,self)
        except Exception as exc:self.preview_failed(str(exc),generation);return
        self.builders.add(builder)
        builder.ready.connect(lambda payload:self.mesh_ready(payload,generation))
        builder.failed.connect(lambda message:self.preview_failed(message,generation))
        def finished():
            self.builders.discard(builder);builder.deleteLater()
        builder.finished.connect(finished);builder.start()

    def mesh_ready(self,payload,generation):
        if self.active and generation==self.generation:self.canvas.mesh=payload;self.canvas.update()

    def preview_failed(self,message,generation):
        if not self.active or generation!=self.generation:return
        self.canvas.message='Heart preview unavailable.\nAnomaly detection continues.';self.canvas.mesh=None;self.canvas.update()
        self.warning.emit('Holographic preview unavailable: '+message)

    def toggle_animation(self,hidden):
        self.hide_button.setText('Show animation' if hidden else 'Hide animation')
        self.canvas.setVisible(not hidden)

    def update_progress(self,payload):
        if not self.active:return
        self.phase=payload.get('phase',self.phase)
        self.stage.setText(str(payload.get('stage','Running anomaly detection…')))
        if 'epoch' in payload:self.summary['epoch'].setText(str(payload['epoch']))
        if 'seed_index' in payload:
            self.current_seed=int(payload['seed_index'])
            self.metrics['seed'].setText(f'{self.current_seed} of {len(self.seeds)}')
        if 'timestep' in payload:self.metrics['timestep'].setText(f'{int(payload["timestep"])} / {self.level}')
        if self.phase=='seed_complete':self.done_seeds.add(self.current_seed-1)
        total=int(payload.get('total',0));done=int(payload.get('done',0))
        if total>0:
            self.progress.setRange(0,total);self.progress.setValue(min(max(0,done),total))
            self.percent.setText(f'{int(100*min(max(done,0),total)/total)}%')
        active=max(0,self.current_seed-1);start=max(0,min(active-1,len(self.seeds)-3))
        for offset,chip in enumerate(self.chips):
            index=start+offset;chip.setVisible(index<len(self.seeds))
            if index>=len(self.seeds):continue
            complete=index in self.done_seeds
            current=index==active and self.current_seed>0 and not complete
            state='Complete' if complete else ('Decoding' if self.phase=='decoding' else 'Denoising') if current else 'Queued'
            chip.setText(f'Seed {self.seeds[index]} · {state}')
            bg,fg=('#E5F4EB','#19844B') if complete else ('#2E63EF','white') if current else ('#EDF2FA','#71839C')
            chip.setStyleSheet(f'background:{bg}; color:{fg}; border-radius:8px; padding:8px;')
        phase_index={'inputs':0,'models':1,'encoding':1,'baseline':1,'denoising':2,'decoding':2,'seed_complete':2,'saving':3,'complete':4}.get(self.phase,0)
        names=('Inputs checked','CT encoded','Denoising','Saving maps')
        self.stages.setText('  →  '.join(('✓ ' if i<phase_index else '● ' if i==phase_index else '')+name for i,name in enumerate(names)))

    def tick(self):
        if not self.active:return
        now=time.monotonic();elapsed=int(now-self.started);delta=min(now-self.last_tick,.25);self.last_tick=now
        self.metrics['elapsed'].setText(f'{elapsed//60:02d}:{elapsed%60:02d}')
        if self.isVisible() and self.canvas.isVisible():
            self.canvas.angle+=delta*.18;self.canvas.sweep+=delta*1.05;self.canvas.update()

    def stop(self,wait=False):
        self.active=False;self.timer.stop();self.canvas.mesh=None
        for builder in list(self.builders):
            builder.requestInterruption()
            if wait:builder.wait()
