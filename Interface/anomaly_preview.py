"""Patient-mask turntable for anomaly inference; CPU meshes and Qt raster painting.

The scan effect is decorative. Only inference events advance run progress.
No OpenGL window, torch import, or change to model inputs is involved.
"""
import math
import threading
import time
import numpy as np
import SimpleITK as sitk
from PySide6 import QtCore, QtGui, QtWidgets
from anatomy_data import HEART_PARTS
from mask_conditioning import PART_KEYS
from ui_theme import label
from model_profiles import profile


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


class HeartPainter:
    """Rasterize into a worker-owned QImage, never a QWidget or QPixmap."""
    def __init__(self,mesh,size,angle,sweep):
        self.mesh=mesh;self.size=size;self.angle=angle;self.sweep=sweep
    def width(self):return self.size[0]
    def height(self):return self.size[1]
    def rect(self):return QtCore.QRect(0,0,*self.size)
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
    def paint(self,p):
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        background=QtGui.QLinearGradient(0,0,self.width(),self.height())
        background.setColorAt(0,QtGui.QColor('#101E35'));background.setColorAt(1,QtGui.QColor('#071221'))
        p.setPen(QtCore.Qt.PenStyle.NoPen);p.setBrush(background);p.drawRoundedRect(self.rect(),12,12)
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


class FrameWorker(QtCore.QThread):
    ready=QtCore.Signal(object,int)
    failed=QtCore.Signal(str,int)
    def __init__(self,mesh,generation,parent=None):
        super().__init__(parent);self.mesh=mesh;self.generation=generation
        self.condition=threading.Condition();self.pending=None
    def submit(self,size,angle,sweep):
        # One latest request replaces any pending one; slow frames cannot build
        # an ever-growing render queue while inference uses the CPU/GPU.
        with self.condition:
            self.pending=(size,angle,sweep);self.condition.notify()
    def shutdown(self):
        self.requestInterruption()
        with self.condition:self.pending=None;self.condition.notify()
    def run(self):
        try:
            while not self.isInterruptionRequested():
                with self.condition:
                    while self.pending is None and not self.isInterruptionRequested():self.condition.wait()
                    if self.isInterruptionRequested():break
                    size,angle,sweep=self.pending;self.pending=None
                image=QtGui.QImage(*size,QtGui.QImage.Format.Format_ARGB32_Premultiplied)
                image.fill(QtCore.Qt.GlobalColor.transparent)
                painter=QtGui.QPainter(image)
                try:HeartPainter(self.mesh,size,angle,sweep).paint(painter)
                finally:painter.end()
                if not self.isInterruptionRequested():self.ready.emit(image,self.generation)
        except Exception as exc:
            if not self.isInterruptionRequested():self.failed.emit(str(exc),self.generation)
        finally:self.mesh=None


class HeartCanvas(QtWidgets.QWidget):
    failed=QtCore.Signal(str)
    def __init__(self,parent=None):
        super().__init__(parent);self.mesh=None;self.angle=.4;self.sweep=0.;self.message='Building heart preview…'
        self.image=None;self.worker=None;self.workers=set();self.generation=0
        self.setMinimumSize(180,150)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,QtWidgets.QSizePolicy.Policy.Expanding)
    def set_mesh(self,mesh):
        self.stop_frames();self.mesh=mesh
        worker=FrameWorker(mesh,self.generation,self);self.worker=worker;self.workers.add(worker)
        worker.ready.connect(self.accept_frame);worker.failed.connect(self.frame_failed)
        def finished():
            self.workers.discard(worker);worker.deleteLater()
        worker.finished.connect(finished);worker.start(QtCore.QThread.Priority.LowPriority);self.request_frame()
    def request_frame(self):
        if self.worker is None or not self.isVisible():return
        # Bound raster work independently of the desktop/window resolution.
        ratio=min(1.,800/max(self.width(),1),600/max(self.height(),1))
        size=(max(1,int(self.width()*ratio)),max(1,int(self.height()*ratio)))
        self.worker.submit(size,self.angle,self.sweep)
    def accept_frame(self,image,generation):
        if generation==self.generation and self.mesh is not None:self.image=image;self.update()
    def frame_failed(self,message,generation):
        if generation==self.generation:self.failed.emit(message)
    def stop_frames(self,wait=False):
        self.generation+=1;self.worker=None;self.mesh=None;self.image=None
        for worker in list(self.workers):
            worker.shutdown()
            if wait:worker.wait()
    def paintEvent(self,event):
        # Expensive triangle sorting, intersections and rasterization happen in
        # FrameWorker. The UI thread only presents the latest completed image.
        p=QtGui.QPainter(self)
        if self.image is not None:
            p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(self.rect(),self.image);return
        p.fillRect(self.rect(),QtGui.QColor('#101E35'))
        p.setPen(QtGui.QColor('#ABC3DF'))
        p.drawText(self.rect().adjusted(12,12,-12,-12),QtCore.Qt.AlignmentFlag.AlignCenter|QtCore.Qt.TextFlag.TextWordWrap,self.message)


class AnomalyPreview(QtWidgets.QWidget):
    warning=QtCore.Signal(str)
    progress_presented=QtCore.Signal(object)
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
        for key,title in (('level','Noise timestep'),('seeds','Seeds'),('masks','Conditioning masks'),('model','Model')):
            details.addSpacing(12);details.addWidget(label(title,'fieldHint'))
            self.summary[key]=label('—','fieldLabel',True);details.addWidget(self.summary[key])
        details.addStretch(1);details.addWidget(label('Preview of the input anatomy, not a live reconstruction.','fieldHint',True))
        layout.addWidget(summary)
        content=QtWidgets.QVBoxLayout();content.setSpacing(8);layout.addLayout(content,1)
        heading=QtWidgets.QHBoxLayout();self.heading=label('Reconstructing healthy anatomy','heading');heading.addWidget(self.heading,1)
        self.hide_button=QtWidgets.QPushButton('Hide animation');self.hide_button.setCheckable(True)
        self.hide_button.toggled.connect(self.toggle_animation);heading.addWidget(self.hide_button)
        content.addLayout(heading)
        content.addWidget(label('Denoising the CT latent representation','subtle'))
        hero=QtWidgets.QHBoxLayout();hero.setSpacing(10);content.addLayout(hero,1)
        self.canvas=HeartCanvas();hero.addWidget(self.canvas,1)
        self.canvas.failed.connect(lambda message:self.preview_failed(message,self.generation))
        metrics=QtWidgets.QVBoxLayout();metrics.setSpacing(8);hero.addLayout(metrics)
        self.metrics={}
        for key,title in (('timestep','Current timestep'),('seed','Reconstruction seed'),('elapsed','Elapsed time')):
            card=QtWidgets.QFrame();card.setFixedWidth(166)
            card.setStyleSheet('QFrame {background:#14253D; border:1px solid #2D4564; border-radius:12px;} QLabel {border:0; background:transparent; color:#D3E6FF;}')
            box=QtWidgets.QVBoxLayout(card);box.setContentsMargins(14,12,14,12);box.addWidget(label(title,'fieldHint',True))
            value=label('—');value.setStyleSheet('font-size:24px; font-weight:700; color:#F1F7FF; border:0; background:transparent;')
            value.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
            box.addWidget(value);self.metrics[key]=value;metrics.addWidget(card,1)
        progress_row=QtWidgets.QHBoxLayout()
        self.progress_caption=label('Denoising progress','fieldLabel')
        self.percent=label('—','fieldLabel');progress_row.addWidget(self.progress_caption,1);progress_row.addWidget(self.percent)
        self.percent.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.percent.setMinimumWidth(62);self.percent.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight|QtCore.Qt.AlignmentFlag.AlignVCenter)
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
        self.pending_progress=None;self.last_presented=0.;self.last_frame=0.
        self.target_fraction=self.display_fraction=0.;self.confirmed_done=self.confirmed_total=0
        self.chip_styles={}
        self.timer=QtCore.QTimer(self);self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.setInterval(33);self.timer.timeout.connect(self.tick)

    def begin(self,images,options):
        self.stop();self.generation+=1;generation=self.generation;self.active=True
        editing=options.get('run_type')=='effusion_inpainting'
        self.heading.setText('Reconstructing CT and replacing effusion' if editing else 'Reconstructing healthy anatomy')
        self.level=int(options['noise_level']);self.full_level=self.level;self.editing=editing;self.seeds=list(options['seeds']);self.current_seed=0
        self.phase='inputs';self.done_seeds=set();self.started=self.last_tick=time.monotonic()
        self.pending_progress=None;self.last_presented=self.last_frame=0.
        self.target_fraction=self.display_fraction=0.;self.confirmed_done=self.confirmed_total=0
        self.canvas.mesh=None;self.canvas.message='Building your heart preview…';self.canvas.angle=.4;self.canvas.sweep=0.
        self.hide_button.setChecked(False)
        for key,value in dict(level=self.level,seeds=', '.join(map(str,self.seeds[:3]))+(' …' if len(self.seeds)>3 else ''),masks=str(len(profile(options.get('model_id','heart'))['structures'])),model=profile(options.get('model_id','heart'))['name']).items():self.summary[key].setText(f'{self.full_level} + 999' if key=='level' and editing else str(value))
        self.summary['seeds'].setToolTip(', '.join(map(str,self.seeds)))
        self.metrics['timestep'].setText(f'— / {self.level}');self.metrics['seed'].setText(f'— of {len(self.seeds)}')
        self.metrics['elapsed'].setText('00:00');self.progress.setRange(0,0)
        self.progress_caption.setText('Denoising progress')
        self.percent.setText('—')
        self.update_progress(dict(stage='Checking prepared inputs…',phase='inputs'))
        self.flush_progress()
        self.timer.start()
        if not all(key in images for key in PART_KEYS):
            self.canvas.message='Running without anatomical conditioning.\nProgress appears here as inference proceeds.'
            self.canvas.update();return
        try:builder=MeshWorker(images,self)
        except Exception as exc:self.preview_failed(str(exc),generation);return
        self.builders.add(builder)
        builder.ready.connect(lambda payload:self.mesh_ready(payload,generation))
        builder.failed.connect(lambda message:self.preview_failed(message,generation))
        def finished():
            self.builders.discard(builder);builder.deleteLater()
        builder.finished.connect(finished);builder.start()

    def mesh_ready(self,payload,generation):
        if self.active and generation==self.generation:self.canvas.set_mesh(payload)

    def preview_failed(self,message,generation):
        if not self.active or generation!=self.generation:return
        self.canvas.stop_frames()
        self.canvas.message='Heart preview unavailable.\nAnomaly detection continues.';self.canvas.update()
        self.warning.emit('Holographic preview unavailable: '+message)

    def toggle_animation(self,hidden):
        self.hide_button.setText('Show animation' if hidden else 'Hide animation')
        self.canvas.setVisible(not hidden)

    def update_progress(self,payload):
        if not self.active:return
        # Inference logs may deliver several updates together. Retain the newest
        # fields and every completed seed, then update UI at a bounded cadence.
        if payload.get('phase')=='seed_complete':
            index=int(payload.get('seed_index',(self.pending_progress or {}).get('seed_index',self.current_seed)))
            if index>0:self.done_seeds.add(index-1)
        if self.pending_progress is None:self.pending_progress={}
        self.pending_progress.update(payload)

    @staticmethod
    def set_text(widget,text):
        if widget.text()!=text:widget.setText(text)

    def flush_progress(self):
        if not self.active or self.pending_progress is None:return
        payload=self.pending_progress;self.pending_progress=None;self.last_presented=time.monotonic()
        self.phase=payload.get('phase',self.phase)
        self.set_text(self.stage,str(payload.get('stage','Running anomaly detection…')))
        if 'model_name' in payload:self.set_text(self.summary['model'],str(payload['model_name']))
        if 'seed_index' in payload:
            self.current_seed=int(payload['seed_index'])
            self.set_text(self.metrics['seed'],f'{self.current_seed} of {len(self.seeds)}')
        if payload.get('pass_name')=='effusion_replacement':self.level=999
        elif payload.get('pass_name')=='full_reconstruction':self.level=self.full_level
        if 'timestep' in payload:self.set_text(self.metrics['timestep'],f'{int(payload["timestep"])} / {self.level}')
        total=int(payload.get('total',0));done=int(payload.get('done',0))
        if total>0:
            self.confirmed_total=total;self.confirmed_done=max(self.confirmed_done,min(max(0,done),total))
            self.target_fraction=max(self.target_fraction,self.confirmed_done/total)
            if self.progress.maximum()!=10000:self.progress.setRange(0,10000)
            self.set_text(self.progress_caption,f'Denoising progress · {self.confirmed_done:,} / {total:,} steps')
        active=max(0,self.current_seed-1);start=max(0,min(active-1,len(self.seeds)-3))
        for offset,chip in enumerate(self.chips):
            index=start+offset
            visible=index<len(self.seeds)
            if chip.isHidden()==visible:chip.setVisible(visible)
            if index>=len(self.seeds):continue
            complete=index in self.done_seeds
            current=index==active and self.current_seed>0 and not complete
            state='Complete' if complete else ('Decoding' if self.phase=='decoding' else 'Denoising') if current else 'Queued'
            self.set_text(chip,f'Seed {self.seeds[index]} · {state}')
            bg,fg=('#E5F4EB','#19844B') if complete else ('#2E63EF','white') if current else ('#EDF2FA','#71839C')
            if self.chip_styles.get(offset)!=(bg,fg):
                chip.setStyleSheet(f'background:{bg}; color:{fg}; border-radius:8px; padding:8px;')
                self.chip_styles[offset]=(bg,fg)
        phase_index={'inputs':0,'models':1,'encoding':1,'baseline':1,'denoising':2,'decoding':2,'seed_complete':2,'saving':3,'complete':4}.get(self.phase,0)
        names=('Inputs checked','CT encoded','Denoising','Saving maps')
        self.set_text(self.stages,'  →  '.join(('✓ ' if i<phase_index else '● ' if i==phase_index else '')+name for i,name in enumerate(names)))
        self.progress_presented.emit(payload)

    def tick(self):
        if not self.active:return
        now=time.monotonic();elapsed=max(0.,now-self.started);delta=max(0.,now-self.last_tick);self.last_tick=now
        self.set_text(self.metrics['elapsed'],f'{int(elapsed)//60:02d}:{int(elapsed)%60:02d}')
        if now-self.last_presented>=.125:self.flush_progress()
        if self.confirmed_total:
            # Ease only toward completed, reported work. Never estimate future
            # iterations or invent timesteps during encoding/decoding/saving.
            self.display_fraction=min(self.target_fraction,self.target_fraction-(self.target_fraction-self.display_fraction)*math.exp(-delta/.14))
            if self.target_fraction-self.display_fraction<.00005:self.display_fraction=self.target_fraction
            value=int(self.display_fraction*10000)
            if self.progress.value()!=value:self.progress.setValue(value)
            tenths=min(1000 if self.confirmed_done==self.confirmed_total else 999,int(self.display_fraction*1000))
            self.set_text(self.percent,f'{tenths/10:.1f}%')
        if self.isVisible() and self.canvas.isVisible():
            self.canvas.angle=.4+elapsed*.18;self.canvas.sweep=elapsed*1.05
            if now-self.last_frame>=.05:self.canvas.request_frame();self.last_frame=now

    def stop(self,wait=False):
        self.active=False;self.timer.stop();self.pending_progress=None;self.canvas.stop_frames(wait)
        for builder in list(self.builders):
            builder.requestInterruption()
            if wait:builder.wait()
