"""Shared colored anatomy layers for the slice and surface views."""
from pathlib import Path
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from anatomy_data import HEART_PARTS, PARTS, read_binary, align_binary, mask_path, mask_cases
from ui_theme import label, percentage
from display_updates import affects, slice_array, OverlayCache


class AnatomyState(QtCore.QObject):
    changed = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.arrays = {}
        self.counts = {}
        self.visible = {}
        self.show2d = self.show3d = True
        self.opacity2d, self.opacity3d = .45, .75
        self.show_effusion2d = self.show_effusion3d = True
        self.opacity_effusion2d, self.opacity_effusion3d = .45, .75
        self.spacing = (1., 1., 1.)
        self._slice_cache=OverlayCache()
        self.changed.connect(self._invalidate_slices)

    def _invalidate_slices(self,reason):
        if reason=='data':self._slice_cache.clear()

    def reset(self, spacing=(1., 1., 1.)):
        self.arrays, self.visible, self.spacing = {}, {}, spacing
        self.counts = {}
        self.show2d = self.show3d = True
        self.opacity2d, self.opacity3d = .45, .75
        self.show_effusion2d = self.show_effusion3d = True
        self.opacity_effusion2d, self.opacity_effusion3d = .45, .75
        self.changed.emit('data')

    def set_layers(self, arrays):
        if set(arrays) - set(PARTS):
            raise ValueError('Unknown anatomy label.')
        self.arrays = dict(arrays)
        self.counts = {key:int(np.count_nonzero(array)) for key,array in arrays.items()}
        self.visible = {key: self.visible.get(key, True) for key in arrays}
        self.changed.emit('data')

    def set_visible(self, key, visible):
        if self.visible.get(key,True)==bool(visible):return
        self.visible[key] = bool(visible)
        self.changed.emit('style')

    def layer_visible(self, key, mode):
        overall=getattr(self,('show_effusion' if key=='pericardial_effusion' else 'show')+mode)
        return bool(overall and self.visible.get(key,True))

    def layer_opacity(self, key, mode):
        return getattr(self,('opacity_effusion' if key=='pericardial_effusion' else 'opacity')+mode)

    def rgba(self, plane, index):
        style=tuple((key,self.layer_visible(key,'2d'),self.layer_opacity(key,'2d')) for key in self.arrays)
        cache_key=(plane,index,style)
        cached=self._slice_cache.get(cache_key)
        if cached is not None:return cached
        shape=slice_array(next(iter(self.arrays.values())),plane,index).shape
        rgba=np.zeros((*shape,4),np.float32)
        for key,array in self.arrays.items():
            if self.layer_visible(key,'2d'):
                selection=slice_array(array,plane,index)>0
                rgba[selection,:3]=QtGui.QColor(PARTS[key][1]).getRgbF()[:3]
                rgba[selection,3]=self.layer_opacity(key,'2d')
        return self._slice_cache.put(cache_key,rgba)


class AnatomyControls(QtWidgets.QWidget):
    import_requested = QtCore.Signal()

    def __init__(self, state, mode='2d', parent=None):
        super().__init__(parent)
        self.state, self.mode = state, mode
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.import_button = QtWidgets.QPushButton('Import heart masks folder…')
        self.import_button.setEnabled(False)
        self.import_button.clicked.connect(self.import_requested)
        layout.addWidget(self.import_button)
        self.note = label('Prepare with heart parts, or import a folder of named binary masks.', 'fieldHint', True)
        layout.addWidget(self.note)
        self.show_layers = QtWidgets.QCheckBox('Show colored overlays' if mode == '2d' else 'Show heart-part surfaces')
        self.show_layers.setChecked(True)
        self.show_layers.toggled.connect(self.change_show)
        layout.addWidget(self.show_layers)
        self.opacity, _ = percentage(layout, 'Overlay opacity' if mode == '2d' else 'Parts opacity', 45 if mode == '2d' else 75)
        self.opacity.valueChanged.connect(self.change_opacity)
        row = QtWidgets.QHBoxLayout()
        for title, value in [('Show all', True), ('Hide all', False)]:
            button = QtWidgets.QPushButton(title)
            button.clicked.connect(lambda checked=False, v=value: self.show_all(v))
            row.addWidget(button)
        layout.addLayout(row)
        self.rows = {}
        for key, (title, color) in HEART_PARTS.items():
            check = QtWidgets.QCheckBox(title)
            swatch = label('●')
            swatch.setStyleSheet(f'color:{color}; font-size:18px;')
            line = QtWidgets.QHBoxLayout()
            line.addWidget(swatch); line.addWidget(check, 1)
            widget = QtWidgets.QWidget(); widget.setLayout(line)
            line.setContentsMargins(0, 0, 0, 0)
            check.toggled.connect(lambda value, k=key: state.set_visible(k, value))
            layout.addWidget(widget)
            self.rows[key] = (widget, check)
        layout.addWidget(label('Part selection is shared between 2D and 3D. Opacity and overall visibility are separate. '
                               'Vessel surfaces are limited to the loaded CT and the active 3D crop.', 'fieldHint', True))
        state.changed.connect(self.sync)
        self.sync()

    def change_show(self, value):
        setattr(self.state, 'show' + self.mode, value)
        self.state.changed.emit('style:'+self.mode)

    def change_opacity(self, value):
        setattr(self.state, 'opacity' + self.mode, value / 100)
        self.state.changed.emit('style:'+self.mode)

    def show_all(self, value):
        for key in HEART_PARTS:
            if key in self.state.arrays:self.state.visible[key]=bool(value)
        self.state.changed.emit('style')

    def sync(self, reason=None):
        if not affects(reason,self.mode):return
        state = self.state
        for key, (widget, check) in self.rows.items():
            widget.setVisible(key in state.arrays)
            check.blockSignals(True)
            check.setChecked(state.visible.get(key, True))
            check.blockSignals(False)
            if key in state.arrays:
                count = state.counts[key]
                check.setToolTip(f'{count * float(np.prod(state.spacing)) / 1000:.2f} mL on the loaded CT grid' if count else 'Empty prediction on this CT grid')
        count=sum(key in state.arrays for key in HEART_PARTS)
        self.note.setText(f'{count} heart parts loaded. Hover a part for its volume.' if count else
                          'Prepare with heart parts, or import a folder of named binary masks.')
        for control, value in [(self.show_layers, getattr(state, 'show'+self.mode)),
                               (self.opacity, round(getattr(state, 'opacity'+self.mode)*100))]:
            control.blockSignals(True)
            if isinstance(control, QtWidgets.QCheckBox): control.setChecked(value)
            else: control.setValue(value)
            control.blockSignals(False)


class EffusionControls(QtWidgets.QWidget):
    import_requested=QtCore.Signal()
    remove_requested=QtCore.Signal()
    def __init__(self,state,mode='2d',parent=None):
        super().__init__(parent);self.state=state;self.mode=mode
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        self.import_button=QtWidgets.QPushButton('Import effusion mask…')
        self.import_button.clicked.connect(self.import_requested);layout.addWidget(self.import_button)
        self.note=label('Prepare with effusion selected, or import its prepared binary mask.','fieldHint',True);layout.addWidget(self.note)
        self.opacity,_=percentage(layout,'Overlay opacity' if mode=='2d' else 'Surface opacity',45 if mode=='2d' else 75)
        self.opacity.valueChanged.connect(self.change_opacity)
        layout.addWidget(label('Effusion visibility and opacity are independent of Heart parts. The layer eye controls visibility in this view.','fieldHint',True))
        self.remove_button=QtWidgets.QPushButton('Remove effusion mask');self.remove_button.setProperty('danger',True)
        self.remove_button.clicked.connect(self.remove_requested);layout.addWidget(self.remove_button)
        state.changed.connect(self.sync);self.sync()
    def change_opacity(self,value):
        setattr(self.state,'opacity_effusion'+self.mode,value/100);self.state.changed.emit('style:'+self.mode)
    def sync(self,reason=None):
        if not affects(reason,self.mode):return
        key='pericardial_effusion';count=self.state.counts.get(key)
        self.opacity.setEnabled(count is not None);self.remove_button.setEnabled(count is not None)
        if count is None:text='Prepare with effusion selected, or import its prepared binary mask.'
        elif count:text=f'{count*float(np.prod(self.state.spacing))/1000:.2f} mL on the loaded CT grid'
        else:text='Empty effusion prediction on this CT grid · valid for model conditioning.'
        self.note.setText(text)
        self.opacity.blockSignals(True);self.opacity.setValue(round(getattr(self.state,'opacity_effusion'+self.mode)*100));self.opacity.blockSignals(False)


class EffusionLoader(QtCore.QThread):
    loaded=QtCore.Signal(object)
    failed=QtCore.Signal(str)
    def __init__(self,path,reference,parent=None):
        super().__init__(parent);self.path=path;self.reference=reference;self.native_images={}
    def run(self):
        try:
            import SimpleITK as sitk
            image=read_binary(self.path);self.native_images={'pericardial_effusion':image}
            array=sitk.GetArrayFromImage(align_binary(image,self.reference,allow_empty=True))
            self.loaded.emit({'pericardial_effusion':array})
        except Exception as exc:self.failed.emit(str(exc))


class AnatomyLoader(QtCore.QThread):
    loaded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, folder, reference, parent=None, scan_stem=None):
        super().__init__(parent)
        self.folder, self.reference = Path(folder), reference
        self.scan_stem = scan_stem
        self.native_images = {}

    def run(self):
        try:
            arrays = {}
            had_foreground = False
            cases = mask_cases(self.folder)
            selected = self.scan_stem
            if selected is None and len(cases) == 1:
                selected = cases[0]
            elif selected is None and len(cases) > 1:
                raise ValueError('This folder contains masks from several CT scans. Select a CT name before importing.')
            if selected is not None and cases and selected not in cases:
                raise ValueError('No masks for the selected CT name in this folder.')
            for key in PARTS:
                path = mask_path(self.folder, key, selected, allow_legacy=not cases)
                if path.is_file():
                    import SimpleITK as sitk
                    image = read_binary(path)
                    self.native_images[key] = image
                    had_foreground |= bool(np.any(sitk.GetArrayViewFromImage(image)))
                    arrays[key] = sitk.GetArrayFromImage(align_binary(image, self.reference, allow_empty=True))
            if not arrays:
                raise ValueError('No named heart masks found. Choose the heartchambers_highres folder containing '
                                 'myocardium.nii.gz or heart_myocardium.nii.gz, etc.')
            if had_foreground and not any(a.any() for a in arrays.values()):
                raise ValueError('These masks have no foreground on the loaded CT grid. Check the selected scan.')
            self.loaded.emit(arrays)
        except Exception as exc:
            self.failed.emit(str(exc))
