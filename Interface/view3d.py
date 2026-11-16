"""Optional VTK volume/surface view. VTK is loaded only when Build 3D is clicked."""
import math
from display_updates import affects, stops_key
import numpy as np
from PySide6 import QtCore, QtWidgets
from error_maps import ErrorControls, CMAPS, brighten
from matplotlib import colormaps
from palettes import sample_palette
from ui_theme import CompactSpinBox, SafeComboBox, fold, label, field, percentage, icon, SlimSlider
from anatomy import AnatomyControls
from anatomy_data import PARTS
from PySide6 import QtGui


def prepare_preview(array, mask, spacing, origin, crop_to_mask=True, inside_only=True, maximum=256):
    """Produce a bounded-resolution physical LPS display copy; never modify source arrays."""
    if mask is not None and mask.shape != array.shape:
        raise ValueError('3D mask and CT must use the same display grid.')
    start = np.zeros(3, dtype=int)  # z,y,x
    stop = np.array(array.shape)
    if mask is not None and mask.any() and crop_to_mask:
        for axis in range(3):
            indices = np.flatnonzero(np.any(mask, axis=tuple(i for i in range(3) if i != axis)))
            padding = int(math.ceil(5 / spacing[2-axis]))
            start[axis] = max(0, int(indices[0])-padding)
            stop[axis] = min(array.shape[axis], int(indices[-1])+padding+1)
    stride = max(1, int(math.ceil(max(stop-start) / maximum)))
    region = tuple(slice(int(lo), int(hi), stride) for lo,hi in zip(start,stop))
    values = np.array(array[region], dtype=np.float32, order='C', copy=True)
    labels = np.ascontiguousarray(mask[region], dtype=np.uint8) if mask is not None else None
    normalized = array.min() >= 0 and array.max() <= 1.01
    if inside_only and labels is not None:
        values[labels == 0] = -1 if normalized else -10000
    preview_origin = np.asarray(origin) + start[::-1]*np.asarray(spacing)
    preview_spacing = np.asarray(spacing)*stride
    return values, labels, tuple(preview_spacing), tuple(preview_origin)


def to_vtk_image(array, spacing, origin):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
    image = vtk.vtkImageData()
    image.SetDimensions(*array.shape[::-1])
    image.SetSpacing(*spacing)
    image.SetOrigin(*origin)
    scalars = numpy_to_vtk(np.ascontiguousarray(array).ravel(order='C'), deep=True)
    scalars.SetName('intensity')
    image.GetPointData().SetScalars(scalars)
    return image


class VolumeView(QtWidgets.QWidget):
    def __init__(self, parent=None, error_state=None, anatomy_state=None):
        super().__init__(parent)
        self._pending_updates=set()
        self._render_dirty=False;self._flushing=False
        self._error_style_key=None
        self._render_timer=QtCore.QTimer(self)
        self._render_timer.setSingleShot(True);self._render_timer.setInterval(16)
        self._render_timer.timeout.connect(self.flush_updates)
        self.error_state = error_state
        self.anatomy_state = anatomy_state
        self.anatomy_actors, self.anatomy_mappers = {}, {}
        self.error_grid = self.error_cut = self.error_colors = self.error_lut = self.scalar_bar = None
        self.preview_values = self.preview_labels = None
        self.image = self.array = self.mask = None
        self.built_settings = None
        self.vtk = self.widget = self.renderer = None
        self.volume = self.surface = self.volume_mapper = self.surface_mapper = None
        self.grid = self.mask_grid = self.marker = None
        self.cut_slice = self.cut_colors = self.cut_lut = self.plane_outline = None
        self.layout = QtWidgets.QVBoxLayout(self)
        self.layout.setContentsMargins(0,10,0,0)
        self.layout.setSpacing(10)
        self.controls_panel = QtWidgets.QWidget()
        controls = QtWidgets.QVBoxLayout(self.controls_panel)
        controls.setContentsMargins(16,20,16,22)
        controls.setSpacing(9)
        controls.addWidget(label('3D settings','heading'))
        controls.addWidget(label('Volume, surface and clipping','subtle'))
        controls.addSpacing(6)
        self.build_button = QtWidgets.QPushButton('Build / refresh 3D')
        self.build_button.setProperty('primary',True)
        self.build_button.setEnabled(False)
        self.build_button.clicked.connect(self.build)
        self.actions_panel = QtWidgets.QFrame()
        self.actions_panel.setObjectName('fixed3DActions')
        self.actions_panel.setStyleSheet('QFrame#fixed3DActions {border-bottom:1px solid #E0E7F0;}')
        actions = QtWidgets.QVBoxLayout(self.actions_panel)
        actions.setContentsMargins(20,16,20,12)
        actions.addWidget(self.build_button)
        self.heatmap_section = fold(controls,'Error heatmap')
        if error_state is not None:
            self.error_controls = ErrorControls(error_state,'3d')
            self.heatmap_section.body_layout.addWidget(self.error_controls)
            error_state.changed.connect(self.error_changed)
        self.ct_section = fold(controls,'CT volume')
        group = self.ct_section.body_layout
        self.show_ct = QtWidgets.QCheckBox('CT volume')
        self.show_ct.setChecked(True)
        self.show_ct.toggled.connect(self.update_appearance)
        group.addWidget(self.show_ct)
        self.density,_ = percentage(group,'CT opacity',35)
        self.ct_palette = SafeComboBox()
        self.ct_palette.addItems(['Grayscale','Warm tissue'])
        self.ct_palette.currentIndexChanged.connect(self.update_appearance)
        field(group,'CT palette',self.ct_palette)
        self.density.valueChanged.connect(self.update_appearance)
        self.lower,self.upper = CompactSpinBox(),CompactSpinBox()
        for spin in (self.lower,self.upper):
            spin.setRange(-10000,10000)
            spin.setDecimals(3)
            spin.setSingleStep(0.01)
            spin.valueChanged.connect(self.update_appearance)
        self.upper.setValue(1)
        field(group,'Intensity minimum',self.lower)
        field(group,'Intensity maximum',self.upper)
        self.surface_section = fold(controls,'Mask surface')
        group = self.surface_section.body_layout
        self.show_surface = QtWidgets.QCheckBox('Pericardium surface')
        self.show_surface.setChecked(True)
        self.show_surface.toggled.connect(self.update_appearance)
        group.addWidget(self.show_surface)
        self.surface_opacity,_ = percentage(group,'Surface opacity',20)
        self.surface_opacity.valueChanged.connect(self.update_appearance)
        self.anatomy_section = fold(controls,'Heart parts')
        self.anatomy_controls = AnatomyControls(anatomy_state, '3d') if anatomy_state is not None else None
        if self.anatomy_controls is not None:
            self.anatomy_section.body_layout.addWidget(self.anatomy_controls)
            anatomy_state.changed.connect(self.anatomy_changed)
        self.focus_section = fold(controls,'Focus region & mask')
        group = self.focus_section.body_layout
        self.crop = QtWidgets.QCheckBox('Crop near mask')
        self.crop.setChecked(True)
        self.crop.toggled.connect(self.mark_stale)
        group.addWidget(self.crop)
        self.inside_only = QtWidgets.QCheckBox('CT inside mask only')
        self.inside_only.setChecked(True)
        self.inside_only.toggled.connect(self.mark_stale)
        group.addWidget(self.inside_only)
        self.exclude_errors = QtWidgets.QCheckBox('Exclude errors outside mask')
        self.exclude_errors.setChecked(True)
        self.exclude_errors.setToolTip(
            '3D error filtering is independent of CT filtering. Other error-region filters still apply. '
            'To view the entire volume, also turn off Crop near mask and Build / refresh.')
        self.exclude_errors.toggled.connect(self.update_error_mask)
        group.addWidget(self.exclude_errors)
        self.error_mask_status = label('No mask loaded.','fieldHint',True)
        group.addWidget(self.error_mask_status)
        group.addWidget(label('Apply focus and renderer changes with Build / refresh.','fieldHint',True))
        self.clipping_section = fold(controls,'Clipping')
        group = self.clipping_section.body_layout
        self.clip_enabled = QtWidgets.QCheckBox('Clip interior')
        self.clip_enabled.toggled.connect(self.update_clip)
        group.addWidget(self.clip_enabled)
        self.clip_axis = SafeComboBox()
        self.clip_axis.addItems(['X · Right / left','Y · Anterior / posterior','Z · Inferior / superior'])
        self.clip_axis.currentIndexChanged.connect(self.update_clip)
        group.addWidget(self.clip_axis)
        self.clip_position = SlimSlider(QtCore.Qt.Orientation.Horizontal)
        self.clip_position.setFixedHeight(24)
        self.clip_position.setRange(0,1000)
        self.clip_position.setValue(500)
        self.clip_position.valueChanged.connect(self.update_clip)
        group.addWidget(self.clip_position)
        self.clip_label = label('Enable clipping to move the cut.','fieldHint',True)
        group.addWidget(self.clip_label)
        self.flip = QtWidgets.QCheckBox('Reverse side')
        self.flip.toggled.connect(self.update_clip)
        group.addWidget(self.flip)
        self.show_cut_slice = QtWidgets.QCheckBox('Show cut slice')
        self.show_cut_slice.setChecked(True)
        self.show_cut_slice.toggled.connect(self.update_clip)
        group.addWidget(self.show_cut_slice)
        self.show_plane = QtWidgets.QCheckBox('Plane outline')
        self.show_plane.setChecked(True)
        self.show_plane.toggled.connect(self.update_clip)
        group.addWidget(self.show_plane)
        reset_clip = QtWidgets.QPushButton('Reset cut')
        reset_clip.clicked.connect(self.reset_clip)
        group.addWidget(reset_clip)
        self.camera_section = fold(controls,'Camera')
        group = self.camera_section.body_layout
        cameras = QtWidgets.QGridLayout()
        cameras.setSpacing(8)
        for index,(text,kind) in enumerate([('Reset','iso'),('Front','front'),('Left','left'),('Top','top')]):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(lambda checked=False,k=kind:self.reset_camera(k))
            cameras.addWidget(button,index//2,index%2)
        group.addLayout(cameras)
        self.renderer_section = fold(controls,'Renderer')
        group = self.renderer_section.body_layout
        self.backend = SafeComboBox()
        self.backend.addItems(['GPU','CPU'])
        self.backend.currentIndexChanged.connect(self.mark_stale)
        field(group,'Renderer',self.backend)
        controls.addStretch(1)
        self.message = label('Load a CT, then build its 3D preview.','subtle',True)
        self.layout.addWidget(self.message)
        self.placeholder = QtWidgets.QFrame()
        self.placeholder.setObjectName('renderPlaceholder')
        self.placeholder.setStyleSheet('QFrame#renderPlaceholder {background:#101B29; border-radius:10px;}')
        empty = QtWidgets.QVBoxLayout(self.placeholder)
        empty.addStretch(1)
        mark = QtWidgets.QLabel()
        mark.setPixmap(icon('cube','#7D99C0',56).pixmap(56,56))
        mark.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(mark)
        empty.addSpacing(12)
        title = label('Build a 3D preview')
        title.setStyleSheet('color:#D8E4F4; font-size:19px; font-weight:600;')
        title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(title)
        description = label('Use the settings on the left to render the loaded CT.')
        description.setStyleSheet('color:#92A7C3; font-size:12px;')
        description.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(description)
        empty.addStretch(1)
        self.layout.addWidget(self.placeholder,1)
        self.layout.addWidget(label('Drag to rotate  ·  Scroll to zoom  ·  Middle drag to pan  ·  L / P / S axes','fieldHint',True))
        self.set_mask_controls(False)


    def set_mask_controls(self, enabled):
        for control in (self.show_surface,self.surface_opacity,self.crop,self.inside_only,self.exclude_errors):
            control.setEnabled(enabled)
        self.update_error_mask_status()

    def update_error_mask_status(self):
        if self.mask is None:
            text = 'No mask loaded · no mask exclusion.'
        elif self.exclude_errors.isChecked():
            text = 'Outside-mask errors: excluded in 3D.'
        else:
            text = 'Outside-mask errors: included in 3D. Error region and preview crop still apply.'
        self.error_mask_status.setText(text)

    def update_error_mask(self, *_):
        self.update_error_mask_status()
        self.error_changed('roi')

    def set_volume(self, image, array):
        self.image,self.array,self.mask = image,array,None
        self.set_mask_controls(False)
        self.heatmap_section.set_expanded(False)
        self.build_button.setEnabled(True)
        normalized = array.min() >= 0 and array.max() <= 1.01
        self.lower.blockSignals(True)
        self.upper.blockSignals(True)
        self.lower.setValue(0.05 if normalized else -200)
        self.upper.setValue(1.0 if normalized else 600)
        self.lower.setSingleStep(0.01 if normalized else 10)
        self.upper.setSingleStep(0.01 if normalized else 10)
        self.lower.blockSignals(False)
        self.upper.blockSignals(False)
        self.invalidate_scene()
        self.mark_stale()

    def set_mask(self, mask):
        self.mask = mask
        self.set_mask_controls(mask is not None)
        self.invalidate_scene()
        self.mark_stale()

    def invalidate_scene(self):
        self._pending_updates.clear();self._error_style_key=None
        self.built_settings = None
        if self.renderer is not None:
            self.renderer.RemoveAllViewProps()
        self.volume = self.surface = self.volume_mapper = self.surface_mapper = None
        self.anatomy_actors, self.anatomy_mappers = {}, {}
        self.grid = self.mask_grid = None
        self.error_grid = self.error_cut = self.error_colors = self.error_lut = self.scalar_bar = None
        self.preview_values = self.preview_labels = None
        self.cut_slice = self.cut_colors = self.cut_lut = self.plane_outline = None
        self.render()

    def mark_stale(self, *_):
        if self.array is not None:
            self.message.setText('Click Build / refresh 3D to render the current CT and mask with these options.')

    def setup_vtk(self):
        if self.widget is not None:
            return
        from startup import require_vtk_platform
        require_vtk_platform()
        # Lazy loading keeps 2D viewing usable even before VTK is installed.
        import vtk
        import vtkmodules.qt
        vtkmodules.qt.PyQtImpl = 'PySide6'
        from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
        self.vtk = vtk
        self.widget = QVTKRenderWindowInteractor(self)
        self.widget.GetRenderWindow().SetMultiSamples(0)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.035,0.055,0.08)
        self.widget.GetRenderWindow().AddRenderer(self.renderer)
        style = vtk.vtkInteractorStyleTrackballCamera()
        self.widget.GetRenderWindow().GetInteractor().SetInteractorStyle(style)
        self.layout.replaceWidget(self.placeholder,self.widget)
        self.placeholder.hide()
        self.widget.Initialize()
        axes = vtk.vtkAxesActor()
        axes.SetXAxisLabelText('L')
        axes.SetYAxisLabelText('P')
        axes.SetZAxisLabelText('S')
        self.marker = vtk.vtkOrientationMarkerWidget()
        self.marker.SetOrientationMarker(axes)
        self.marker.SetInteractor(self.widget.GetRenderWindow().GetInteractor())
        self.marker.SetViewport(0,0,0.18,0.23)
        self.marker.SetEnabled(1)
        self.marker.InteractiveOff()

    def build(self):
        if self.array is None:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.message.setText('Building 3D preview…')
            self.setup_vtk()
            self.invalidate_scene()
            values,labels,spacing,origin = prepare_preview(
                self.array,self.mask,self.image.GetSpacing(),self.image.GetOrigin(),
                self.crop.isChecked(),self.inside_only.isChecked())
            self.preview_values,self.preview_labels = values,labels
            self.grid = to_vtk_image(values,spacing,origin)
            self.refresh_components()
            vtk = self.vtk
            if self.backend.currentText() == 'CPU':
                self.volume_mapper = vtk.vtkFixedPointVolumeRayCastMapper()
            else:
                self.volume_mapper = vtk.vtkGPUVolumeRayCastMapper()
                self.volume_mapper.AutoAdjustSampleDistancesOn()
            self.volume_mapper.SetInputData(self.grid)
            prop = vtk.vtkVolumeProperty()
            prop.IndependentComponentsOn()
            prop.SetInterpolationTypeToLinear()
            prop.ShadeOn()
            prop.SetAmbient(0.3)
            prop.SetDiffuse(0.7)
            prop.SetSpecular(0.15)
            prop.SetScalarOpacityUnitDistance(0,float(min(spacing)))
            prop.ShadeOff(1)
            prop.SetScalarOpacityUnitDistance(1,float(min(spacing)))
            self.volume = vtk.vtkVolume()
            self.volume.SetMapper(self.volume_mapper)
            self.volume.SetProperty(prop)
            self.renderer.AddVolume(self.volume)
            if labels is not None and labels.any():
                # Pad one empty voxel so foreground at preview boundaries forms a closed surface.
                padded = np.pad(labels,1)
                mask_origin = tuple(np.asarray(origin)-np.asarray(spacing))
                self.mask_grid = to_vtk_image(padded,spacing,mask_origin)
                contour = vtk.vtkFlyingEdges3D()
                contour.SetInputData(self.mask_grid)
                contour.SetValue(0,0.5)
                contour.ComputeNormalsOn()
                contour.Update()
                self.surface_mapper = vtk.vtkPolyDataMapper()
                self.surface_mapper.SetInputData(contour.GetOutput())
                self.surface_mapper.ScalarVisibilityOff()
                self.surface = vtk.vtkActor()
                self.surface.SetMapper(self.surface_mapper)
                self.surface.GetProperty().SetColor(0.1,0.95,0.65)
                self.surface.GetProperty().SetInterpolationToPhong()
                self.renderer.AddActor(self.surface)
            self.cut_lut = vtk.vtkLookupTable()
            self.cut_lut.SetNumberOfTableValues(256)
            self.cut_lut.SetBelowRangeColor(0,0,0,0)
            self.cut_lut.UseBelowRangeColorOn()
            self.cut_lut.SetAboveRangeColor(1,1,1,1)
            self.cut_lut.UseAboveRangeColorOn()
            for index in range(256):
                value = index/255
                self.cut_lut.SetTableValue(index,value,value,value,1)
            self.cut_colors = vtk.vtkImageMapToColors()
            self.cut_colors.SetInputData(self.grid)
            self.cut_colors.SetActiveComponent(0)
            self.cut_colors.SetLookupTable(self.cut_lut)
            self.cut_colors.SetOutputFormatToRGBA()
            self.cut_slice = vtk.vtkImageActor()
            self.cut_slice.GetMapper().SetInputConnection(self.cut_colors.GetOutputPort())
            self.cut_slice.InterpolateOff()
            self.cut_slice.VisibilityOff()
            self.renderer.AddActor(self.cut_slice)
            self.error_lut = vtk.vtkLookupTable()
            self.error_lut.SetNumberOfTableValues(256)
            self.error_lut.SetBelowRangeColor(0,0,0,0)
            self.error_lut.UseBelowRangeColorOn()
            self.error_colors = vtk.vtkImageMapToColors()
            self.error_colors.SetInputData(self.error_grid)
            self.error_colors.SetLookupTable(self.error_lut)
            self.error_colors.SetOutputFormatToRGBA()
            self.error_cut = vtk.vtkImageActor()
            self.error_cut.GetMapper().SetInputConnection(self.error_colors.GetOutputPort())
            self.error_cut.InterpolateOff()
            self.error_cut.VisibilityOff()
            self.renderer.AddActor(self.error_cut)
            self.scalar_bar = vtk.vtkScalarBarActor()
            self.scalar_bar.SetLookupTable(self.error_lut)
            self.scalar_bar.SetTitle('Reconstruction error')
            self.scalar_bar.SetOrientationToHorizontal()
            self.scalar_bar.SetPosition(.55,.035)
            self.scalar_bar.SetWidth(.4)
            self.scalar_bar.SetHeight(.1)
            self.scalar_bar.SetNumberOfLabels(3)
            self.scalar_bar.SetLabelFormat('%.3g')
            self.scalar_bar.GetTitleTextProperty().SetFontSize(13)
            self.scalar_bar.GetLabelTextProperty().SetFontSize(12)
            self.renderer.AddViewProp(self.scalar_bar)
            self.plane_outline = vtk.vtkActor()
            self.plane_outline.GetProperty().SetColor(1.,0.65,0.1)
            self.plane_outline.GetProperty().SetLineWidth(2)
            self.plane_outline.GetProperty().LightingOff()
            self.plane_outline.VisibilityOff()
            self.renderer.AddActor(self.plane_outline)
            self.build_anatomy()
            self.update_appearance()
            self.update_error_appearance()
            self.update_clip()
            self.reset_camera('iso')
            self.built_settings=dict(backend=self.backend.currentIndex(),crop=self.crop.isChecked(),inside_only=self.inside_only.isChecked())
            self.message.setText(
                f'3D preview: XYZ {values.shape[::-1]} | Spacing: '
                + ' × '.join(f'{v:.2f}' for v in spacing)
                + ' mm | CT and error opacity are independent; error colors use the shared display range.')
        except ImportError:
            self.message.setText('Install VTK in .venv-interface: python -m pip install "vtk>=9.3,<10"')
            QtWidgets.QMessageBox.information(self,'3D dependency missing',self.message.text())
        except Exception as exc:
            self.message.setText('Unable to build 3D preview: '+str(exc))
            QtWidgets.QMessageBox.critical(self,'3D view error',str(exc))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def update_appearance(self,*_):
        self.request_updates('ct')

    def _update_appearance(self):
        if self.volume is None:
            return
        vtk = self.vtk
        low,high = self.lower.value(),self.upper.value()
        if high <= low:
            self.message.setText('Intensity max must be greater than min.')
            return
        colors = vtk.vtkColorTransferFunction()
        if self.ct_palette.currentIndex()==0:
            colors.AddRGBPoint(low,.12,.14,.17)
            colors.AddRGBPoint(low+.45*(high-low),.6,.64,.68)
            colors.AddRGBPoint(high,.95,.97,1.)
        else:
            colors.AddRGBPoint(low,0.12,0.09,0.07)
            colors.AddRGBPoint(low+0.45*(high-low),0.7,0.42,0.3)
            colors.AddRGBPoint(high,1.0,0.95,0.86)
        opacity = vtk.vtkPiecewiseFunction()
        factor = self.density.value()/100
        opacity.AddPoint(low,0)
        opacity.AddPoint(low+0.15*(high-low),0.015*factor)
        opacity.AddPoint(low+0.6*(high-low),0.12*factor)
        opacity.AddPoint(high,0.4*factor)
        if self.cut_lut is not None:
            self.cut_lut.SetTableRange(low,high)
            self.cut_lut.Modified()
            self.cut_colors.Modified()
        prop = self.volume.GetProperty()
        prop.SetColor(0,colors)
        prop.SetScalarOpacity(0,opacity)
        prop.SetComponentWeight(0,1 if self.show_ct.isChecked() else 0)
        active=self.error_state is not None and self.error_state.array is not None and self.error_state.visible3d
        self.volume.SetVisibility(self.show_ct.isChecked() or active)
        if self.cut_slice is not None:
            self.cut_slice.SetVisibility(self.clip_enabled.isChecked() and self.show_cut_slice.isChecked()
                                         and self.show_ct.isChecked())
        if self.surface is not None:
            self.surface.SetVisibility(self.show_surface.isChecked())
            self.surface.GetProperty().SetOpacity(self.surface_opacity.value()/100)
        self.render()

    def anatomy_changed(self,reason):
        if self.grid is None or self.volume is None or not affects(reason,'3d'):return
        if reason=='data':self.request_updates('anatomy_data','clip')
        else:self.request_updates('anatomy')

    def build_anatomy(self):
        if self.renderer is None or self.grid is None: return
        for actor in self.anatomy_actors.values(): self.renderer.RemoveActor(actor)
        self.anatomy_actors, self.anatomy_mappers = {}, {}
        if self.anatomy_state is None: return
        # Use exactly the built CT crop and stride, independent of pending UI changes.
        source_spacing = np.asarray(self.image.GetSpacing())
        start = np.rint((np.asarray(self.grid.GetOrigin()) - self.image.GetOrigin()) / source_spacing).astype(int)[::-1]
        stride = np.rint(np.asarray(self.grid.GetSpacing()) / source_spacing).astype(int)[::-1]
        dimensions = self.grid.GetDimensions()[::-1]
        region = tuple(slice(int(a), int(a+n*s), int(s)) for a,n,s in zip(start,dimensions,stride))
        for key, array in self.anatomy_state.arrays.items():
            values = np.ascontiguousarray(array[region], dtype=np.uint8)
            if not values.any(): continue
            grid = to_vtk_image(np.pad(values,1), self.grid.GetSpacing(),
                                tuple(np.asarray(self.grid.GetOrigin())-self.grid.GetSpacing()))
            contour = self.vtk.vtkFlyingEdges3D()
            contour.SetInputData(grid); contour.SetValue(0,.5); contour.ComputeNormalsOn(); contour.Update()
            mapper = self.vtk.vtkPolyDataMapper()
            mapper.SetInputData(contour.GetOutput()); mapper.ScalarVisibilityOff()
            actor = self.vtk.vtkActor(); actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*QtGui.QColor(PARTS[key][1]).getRgbF()[:3])
            actor.GetProperty().SetInterpolationToPhong()
            self.renderer.AddActor(actor)
            self.anatomy_actors[key], self.anatomy_mappers[key] = actor, mapper
        self._update_anatomy_style()

    def update_anatomy_style(self):
        self.request_updates('anatomy')

    def _update_anatomy_style(self):
        if self.anatomy_state is None: return
        state = self.anatomy_state
        for key, actor in self.anatomy_actors.items():
            actor.SetVisibility(state.layer_visible(key,'3d'))
            actor.GetProperty().SetOpacity(state.layer_opacity(key,'3d'))
        self.render()

    def refresh_components(self):
        """Use the identical physical crop and stride for both scalar components."""
        if self.grid is None:return
        from vtk.util.numpy_support import numpy_to_vtk
        values=self.preview_values
        errors=np.zeros(values.shape,dtype=np.float32)
        state=self.error_state
        if state is not None and state.display_array is not None:
            start=np.rint((np.asarray(self.grid.GetOrigin())-self.image.GetOrigin())/
                          np.asarray(self.image.GetSpacing())).astype(int)[::-1]
            step=np.rint(np.asarray(self.grid.GetSpacing())/self.image.GetSpacing()).astype(int)[::-1]
            region=tuple(slice(int(a),int(a+n*d),int(d)) for a,n,d in zip(start,values.shape,step))
            errors=np.array(state.display_array[region],dtype=np.float32,copy=True)
            if self.exclude_errors.isChecked() and self.preview_labels is not None:
                errors[self.preview_labels==0]=0
        combined=np.stack((values,errors),axis=-1).reshape(-1,2)
        scalars=numpy_to_vtk(np.ascontiguousarray(combined),deep=True)
        scalars.SetName('CT and reconstruction error')
        self.grid.GetPointData().SetScalars(scalars)
        self.grid.Modified()
        self.error_grid=to_vtk_image(errors,self.grid.GetSpacing(),self.grid.GetOrigin())
        if self.error_colors is not None:self.error_colors.SetInputData(self.error_grid)

    def error_changed(self,kind):
        if self.volume is None or not affects(kind,'3d'):return
        if kind in ('data','roi'):self.request_updates('components','error')
        else:self.request_updates('error')

    def update_error_appearance(self):
        self.request_updates('error')

    def _update_error_appearance(self):
        if self.volume is None:return
        state=self.error_state
        active=state is not None and state.array is not None and state.visible3d
        style=(active,state is not None and state.array is not None,
               state.low,state.high,state.gamma,state.cmap,state.reverse,stops_key(state.custom_stops),
               state.brightness3d,state.opacity3d,state.low_alpha,state.metadata.get('map_label','Reconstruction error')) if state is not None else (False,)
        if self._error_style_key==style:
            self.volume.SetVisibility(self.show_ct.isChecked() or active)
            if self.error_cut is not None:
                self.error_cut.SetVisibility(active and self.clip_enabled.isChecked() and self.show_cut_slice.isChecked())
            self.render()
            return
        self._error_style_key=style
        vtk=self.vtk
        colors=vtk.vtkColorTransferFunction()
        opacity=vtk.vtkPiecewiseFunction()
        low,high=(state.low,state.high) if state is not None else (0.,1.)
        span=max(high-low,1e-8)
        cmap=state.sample_colors if state is not None else lambda t:sample_palette('Inferno',t)
        brightness=state.brightness3d if state is not None else 1.
        opacity.AddPoint(0,0)
        opacity.AddPoint(low,0)
        gamma=state.gamma if state is not None else 1.
        powers=np.asarray([(i/128)**gamma for i in range(129)])
        sampled=brighten(np.asarray(cmap(powers))[:,:3],brightness)
        for i,(power,rgb) in enumerate(zip(powers,sampled)):
            t=i/128
            value=low+t*span
            colors.AddRGBPoint(value,*rgb)
            low_alpha=state.low_alpha if state is not None else .15
            if i>0:opacity.AddPoint(value,((.025/.15)*low_alpha*(1-power)+.35*power)*(state.opacity3d if active else 0))
        prop=self.volume.GetProperty()
        prop.SetColor(1,colors)
        prop.SetScalarOpacity(1,opacity)
        prop.SetComponentWeight(1,1 if active else 0)
        self.volume.SetVisibility(self.show_ct.isChecked() or active)
        if self.error_lut is not None:
            self.error_lut.SetTableRange(low,high)
            powers=np.asarray([(i/255)**gamma for i in range(256)])
            sampled=brighten(np.asarray(cmap(powers))[:,:3],brightness)
            for i,(power,rgb) in enumerate(zip(powers,sampled)):
                alpha=(state.opacity3d*(state.low_alpha+(1-state.low_alpha)*power) if active and i>0 else 0)
                self.error_lut.SetTableValue(i,*rgb,alpha)
            self.error_lut.SetAboveRangeColor(*brighten(cmap(1.)[:3],brightness),state.opacity3d if active else 0)
            self.error_lut.UseAboveRangeColorOn()
            self.error_lut.Modified()
            self.error_colors.Modified()
            self.scalar_bar.SetTitle(state.metadata.get('map_label','Reconstruction error') if state is not None else 'Reconstruction error')
            self.scalar_bar.SetVisibility(active)
        if self.error_cut is not None:
            self.error_cut.SetVisibility(active and self.clip_enabled.isChecked() and self.show_cut_slice.isChecked())
        self.render()

    def reset_clip(self):
        self.clip_position.setValue(500)
        self.flip.setChecked(False)
        self.clip_enabled.setChecked(False)
        self.update_clip()

    def update_clip(self,*_):
        self.request_updates('clip')

    def _update_clip(self):
        if self.volume_mapper is None:
            return
        # The display grid is axis aligned LPS. Use the volume mapper's native
        # subvolume cropping for the CT, plus a matching plane for the surface.
        self.volume_mapper.RemoveAllClippingPlanes()
        self.volume_mapper.CroppingOff()
        if self.surface_mapper is not None:
            self.surface_mapper.RemoveAllClippingPlanes()
        for mapper in self.anatomy_mappers.values(): mapper.RemoveAllClippingPlanes()
        if self.cut_slice is not None:
            self.cut_slice.VisibilityOff()
        if self.error_cut is not None:self.error_cut.VisibilityOff()
        if self.plane_outline is not None:
            self.plane_outline.VisibilityOff()
        if self.clip_enabled.isChecked():
            bounds = list(self.grid.GetBounds())
            axis = self.clip_axis.currentIndex()
            dimensions = self.grid.GetDimensions()
            index = int(round(self.clip_position.value()/1000*(dimensions[axis]-1)))
            coordinate = self.grid.GetOrigin()[axis] + index*self.grid.GetSpacing()[axis]
            region = bounds.copy()
            # Positive normal keeps the positive-coordinate side, as vtkMapper's
            # clipping planes do. Reverse side keeps the negative-coordinate side.
            region[2*axis+(1 if self.flip.isChecked() else 0)] = coordinate
            self.volume_mapper.SetCroppingRegionPlanes(*region)
            self.volume_mapper.SetCroppingRegionFlagsToSubVolume()
            self.volume_mapper.CroppingOn()
            normal = [0.,0.,0.]
            normal[axis] = -1. if self.flip.isChecked() else 1.
            point = [(bounds[2*i]+bounds[2*i+1])/2 for i in range(3)]
            point[axis] = coordinate
            plane = self.vtk.vtkPlane()
            plane.SetOrigin(*point)
            plane.SetNormal(*normal)
            if self.surface_mapper is not None:
                self.surface_mapper.AddClippingPlane(plane)
            for mapper in self.anatomy_mappers.values(): mapper.AddClippingPlane(plane)
            if self.cut_slice is not None:
                extent = list(self.grid.GetExtent())
                extent[2*axis] = extent[2*axis+1] = index
                self.cut_slice.SetDisplayExtent(*extent)
                self.cut_slice.SetVisibility(self.show_cut_slice.isChecked() and self.show_ct.isChecked())
            if self.error_cut is not None:
                extent=list(self.grid.GetExtent())
                extent[2*axis]=extent[2*axis+1]=index
                self.error_cut.SetDisplayExtent(*extent)
                self.error_cut.SetPosition(*(-np.asarray(normal)*min(self.grid.GetSpacing())*.02))
                state=self.error_state
                self.error_cut.SetVisibility(state is not None and state.array is not None and state.visible3d
                                             and self.show_cut_slice.isChecked())
            if self.plane_outline is not None:
                others = [i for i in range(3) if i != axis]
                corners = []
                for u,v in ((0,0),(1,0),(1,1),(0,1)):
                    corner = point.copy()
                    corner[others[0]] = bounds[2*others[0]+u]
                    corner[others[1]] = bounds[2*others[1]+v]
                    corners.append(corner)
                points = self.vtk.vtkPoints()
                for corner in corners:
                    points.InsertNextPoint(*corner)
                line = self.vtk.vtkPolyLine()
                line.GetPointIds().SetNumberOfIds(5)
                for i in range(5):
                    line.GetPointIds().SetId(i,i%4)
                lines = self.vtk.vtkCellArray()
                lines.InsertNextCell(line)
                geometry = self.vtk.vtkPolyData()
                geometry.SetPoints(points)
                geometry.SetLines(lines)
                mapper = self.vtk.vtkPolyDataMapper()
                mapper.SetInputData(geometry)
                self.plane_outline.SetMapper(mapper)
                self.plane_outline.SetVisibility(self.show_plane.isChecked())
            axis_name = 'XYZ'[axis]
            self.clip_label.setText(f'{axis_name} {coordinate:.1f} mm | {100*self.clip_position.value()/1000:.0f}%')
        else:
            self.clip_label.setText('Enable Clip interior, then move the slider')
        self.volume_mapper.Modified()
        self.volume.Modified()
        if self.surface_mapper is not None:
            self.surface_mapper.Modified()
        self.renderer.ResetCameraClippingRange()
        self.render()

    def reset_camera(self, kind='iso'):
        if self.renderer is None or self.grid is None:
            return
        bounds=list(self.grid.GetBounds())
        # Frame the visible anatomy rather than the empty border of a prepared cube.
        if self.preview_values is not None:
            occupied=self.preview_values>self.lower.value()
            if occupied.any():
                for axis in range(3):
                    ids=np.flatnonzero(np.any(occupied,axis=tuple(i for i in range(3) if i!=2-axis)))
                    bounds[2*axis]=self.grid.GetOrigin()[axis]+max(0,int(ids[0])-3)*self.grid.GetSpacing()[axis]
                    bounds[2*axis+1]=self.grid.GetOrigin()[axis]+min(self.grid.GetDimensions()[axis]-1,int(ids[-1])+3)*self.grid.GetSpacing()[axis]
        extent = np.asarray(bounds).reshape(3,2)
        center = extent.mean(axis=1)
        distance = max(float(np.max(extent[:,1]-extent[:,0]))*2,1.)
        direction = {'front':(0,-1,0),'left':(1,0,0),'top':(0,0,1),'iso':(-1,-1,0.7)}[kind]
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center+distance*np.asarray(direction)))
        camera.SetViewUp(*( (0,-1,0) if kind=='top' else (0,0,1)))
        self.renderer.ResetCamera(*bounds)
        self.renderer.ResetCameraClippingRange()
        self.render()

    def request_updates(self,*kinds):
        if self.volume is None:return
        self._pending_updates.update(kinds)
        self.render()

    def render(self):
        self._render_dirty=True
        if not self._flushing and self.isVisible() and not self._render_timer.isActive():
            self._render_timer.start()

    def flush_updates(self,render=True):
        # Scene restoration/saving can explicitly flush model properties without
        # painting a hidden OpenGL widget. Normal timer work is visible-only.
        if render and not self.isVisible():return
        pending=self._pending_updates;self._pending_updates=set()
        self._flushing=True
        try:
            if self.volume is not None:
                if 'components' in pending:self.refresh_components()
                if 'anatomy_data' in pending:self.build_anatomy()
                elif 'anatomy' in pending:self._update_anatomy_style()
                if 'ct' in pending:self._update_appearance()
                if 'error' in pending:self._update_error_appearance()
                if 'clip' in pending:self._update_clip()
        finally:self._flushing=False
        if render and self._render_dirty:
            self._render_dirty=False
            self._render_now()
        if self._pending_updates:self.render()

    def _render_now(self):
        if self.widget is not None and self.isVisible():
            self.widget.GetRenderWindow().Render()

    def showEvent(self,event):
        super().showEvent(event)
        if self._render_dirty or self._pending_updates:self.render()

    def hideEvent(self,event):
        self._render_timer.stop()
        super().hideEvent(event)

    def shutdown(self):
        self._render_timer.stop();self._pending_updates.clear();self._render_dirty=False
        if self.marker is not None:
            self.marker.SetEnabled(0)
        if self.widget is not None:
            self.widget.Finalize()
