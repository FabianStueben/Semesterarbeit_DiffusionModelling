"""Decorative, low-resolution CT preview while the real preparation runs."""
import math
import time
import numpy as np
from PySide6 import QtCore, QtWidgets
from ui_theme import label, icon


class ProcessingPreview(QtWidgets.QWidget):
    warning = QtCore.Signal(str)
    HU_MIN, HU_MAX = -100., 200.

    def __init__(self,parent=None):
        super().__init__(parent)
        self.widget = self.renderer = self.vtk = None
        self.volume = self.mapper = self.grid = None
        self.scan_actors = []
        self.active = self.paused = False
        self.started = self.last_tick = 0.
        self.layout = QtWidgets.QVBoxLayout(self)
        self.layout.setContentsMargins(0,10,0,0)
        self.layout.setSpacing(10)
        header = QtWidgets.QHBoxLayout()
        titles = QtWidgets.QVBoxLayout()
        titles.addWidget(label('Preparing your scan','heading'))
        titles.addWidget(label('Original CT · −100 to 200 HU · visual processing preview','subtle'))
        header.addLayout(titles,1)
        self.elapsed_label = label('0 s','subtle')
        header.addWidget(self.elapsed_label)
        self.pause_button = QtWidgets.QPushButton('Pause animation')
        self.pause_button.setCheckable(True)
        self.pause_button.setEnabled(False)
        self.pause_button.toggled.connect(self.set_paused)
        header.addWidget(self.pause_button)
        self.layout.addLayout(header)
        self.placeholder = QtWidgets.QFrame()
        self.placeholder.setStyleSheet('QFrame {background:#101B29; border-radius:10px;}')
        empty = QtWidgets.QVBoxLayout(self.placeholder)
        empty.addStretch()
        mark = QtWidgets.QLabel()
        mark.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        mark.setPixmap(icon('prepare','#6DCBE4',58).pixmap(58,58))
        empty.addWidget(mark)
        self.wait_label = label('Loading original CT…')
        self.wait_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.wait_label.setStyleSheet('color:#B8CBE1; font-size:16px; padding:16px;')
        empty.addWidget(self.wait_label)
        empty.addStretch()
        self.layout.addWidget(self.placeholder,1)
        self.stage_label = label('Checking raw CT…','fieldLabel',True)
        self.layout.addWidget(self.stage_label)
        self.layout.addWidget(label('The scanning effect is an animation. Preparation progress is shown below.','fieldHint',True))
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(80)  # Low frame rate keeps the preview lightweight.
        self.timer.timeout.connect(self.tick)

    def begin(self):
        self.stop()
        self.active = True
        self.started = self.last_tick = time.monotonic()
        self.pause_button.setChecked(False)
        self.pause_button.setEnabled(False)
        self.wait_label.setText('Loading original CT…')
        self.stage_label.setText('Checking raw CT…')
        self.elapsed_label.setText('0 s')
        self.timer.start()

    def set_stage(self,text):
        self.stage_label.setText(text)

    def set_paused(self,paused):
        self.paused = paused
        self.pause_button.setText('Resume animation' if paused else 'Pause animation')

    def setup_vtk(self):
        if self.widget is not None:
            return
        from startup import require_vtk_platform
        require_vtk_platform()
        import vtk
        import vtkmodules.qt
        vtkmodules.qt.PyQtImpl = 'PySide6'
        from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
        self.vtk = vtk
        self.widget = QVTKRenderWindowInteractor(self)
        window = self.widget.GetRenderWindow()
        window.SetMultiSamples(0)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.035,0.065,0.105)
        window.AddRenderer(self.renderer)
        style = vtk.vtkInteractorStyleTrackballCamera()
        window.GetInteractor().SetInteractorStyle(style)
        window.GetInteractor().SetDesiredUpdateRate(12)
        self.layout.replaceWidget(self.placeholder,self.widget)
        self.placeholder.hide()
        self.widget.Initialize()

    def set_data(self,payload):
        if not self.active:
            return
        try:
            self.setup_vtk()
            from view3d import to_vtk_image
            values = np.array(payload['array'],dtype=np.float32,copy=True,order='C')
            # True display threshold: values above 200 HU are transparent too.
            values[(values<self.HU_MIN)|(values>self.HU_MAX)] = self.HU_MIN-1
            self.grid = to_vtk_image(values,payload['spacing'],payload['origin'])
            vtk = self.vtk
            self.mapper = vtk.vtkGPUVolumeRayCastMapper()
            self.mapper.SetInputData(self.grid)
            self.mapper.AutoAdjustSampleDistancesOn()
            self.mapper.SetImageSampleDistance(2.)
            self.mapper.SetMinimumImageSampleDistance(2.)
            self.mapper.SetMaximumImageSampleDistance(4.)
            colors = vtk.vtkColorTransferFunction()
            colors.AddRGBPoint(-100,0.24,0.42,0.55)
            colors.AddRGBPoint(0,0.60,0.78,0.85)
            colors.AddRGBPoint(200,0.94,0.98,1.0)
            opacity = vtk.vtkPiecewiseFunction()
            opacity.AddPoint(-101,0.)
            opacity.AddPoint(-100,0.025)
            opacity.AddPoint(0,0.065)
            opacity.AddPoint(200,0.10)
            opacity.AddPoint(201,0.)
            prop = vtk.vtkVolumeProperty()
            prop.SetColor(colors)
            prop.SetScalarOpacity(opacity)
            prop.SetInterpolationTypeToLinear()
            prop.SetScalarOpacityUnitDistance(float(min(payload['spacing'])))
            prop.ShadeOn()
            prop.SetAmbient(0.45)
            prop.SetDiffuse(0.55)
            self.volume = vtk.vtkVolume()
            self.volume.SetMapper(self.mapper)
            self.volume.SetProperty(prop)
            self.renderer.AddVolume(self.volume)
            self.make_scanner()
            bounds = self.grid.GetBounds()
            center = np.asarray(self.grid.GetCenter())
            extent = max(bounds[2*i+1]-bounds[2*i] for i in range(3))
            camera = self.renderer.GetActiveCamera()
            camera.SetFocalPoint(*center)
            camera.SetPosition(*(center+max(extent,1)*np.array((1.6,-2.,0.35))))
            camera.SetViewUp(0,0,1)
            self.renderer.ResetCamera()
            camera.Zoom(1.12)
            self.renderer.ResetCameraClippingRange()
            self.pause_button.setEnabled(True)
            self.render()
        except Exception as exc:
            was_active = self.active
            self.stop()
            self.active = was_active
            if was_active:
                self.timer.start()
            self.wait_label.setText('Preparation is running. The 3D preview is unavailable.')
            self.warning.emit('Animated preview unavailable: '+str(exc))
            self.pause_button.setEnabled(False)

    def make_scanner(self):
        vtk = self.vtk
        bounds = self.grid.GetBounds()
        plane = vtk.vtkPlaneSource()
        plane.SetOrigin(bounds[0],bounds[2],0)
        plane.SetPoint1(bounds[1],bounds[2],0)
        plane.SetPoint2(bounds[0],bounds[3],0)
        plane.SetXResolution(12)
        plane.SetYResolution(12)
        plane.Update()
        for wireframe,opacity in ((False,0.055),(True,0.30)):
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(plane.GetOutput())
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.SetPosition(0,0,(bounds[4]+bounds[5])/2)
            actor.GetProperty().SetColor(0.12,0.83,1.)
            actor.GetProperty().SetOpacity(opacity)
            actor.GetProperty().LightingOff()
            if wireframe:
                actor.GetProperty().SetRepresentationToWireframe()
                actor.GetProperty().SetLineWidth(1.2)
            self.renderer.AddActor(actor)
            self.scan_actors.append(actor)

    def tick(self):
        if not self.active:
            return
        now = time.monotonic()
        elapsed = now-self.started
        delta = min(max(now-self.last_tick,0),0.2)
        self.last_tick = now
        self.elapsed_label.setText(f'{int(elapsed)//60:02d}:{int(elapsed)%60:02d}')
        if self.renderer is None or self.grid is None or self.paused:
            return
        # With Z as view-up, orbiting the camera gives a Z-axis turntable view.
        self.renderer.GetActiveCamera().Azimuth(18*delta)
        bounds = self.grid.GetBounds()
        fraction = 0.5-0.5*math.cos(elapsed*2*math.pi/5.)
        height = bounds[4]+fraction*(bounds[5]-bounds[4])
        for actor in self.scan_actors:
            actor.SetPosition(0,0,height)
        self.renderer.ResetCameraClippingRange()
        self.render()

    def render(self):
        if self.widget is not None and self.isVisible():
            self.widget.GetRenderWindow().Render()

    def stop(self):
        self.active = False
        self.timer.stop()
        self.pause_button.setEnabled(False)
        if self.renderer is not None:
            self.renderer.RemoveAllViewProps()
        self.volume = self.mapper = self.grid = None
        self.scan_actors.clear()
        self.renderer = self.vtk = None
        if self.widget is not None:
            widget = self.widget
            self.layout.replaceWidget(widget,self.placeholder)
            widget.hide()
            widget.Finalize()
            widget.deleteLater()
            self.widget = None
        self.placeholder.show()
