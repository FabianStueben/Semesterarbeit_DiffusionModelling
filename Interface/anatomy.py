"""Shared colored anatomy layers for the slice and surface views."""
from pathlib import Path
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from anatomy_data import PARTS, read_binary, align_binary, mask_path, mask_cases
from ui_theme import label, percentage


class AnatomyState(QtCore.QObject):
    changed = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.arrays = {}
        self.counts = {}
        self.visible = {}
        self.show2d = self.show3d = True
        self.opacity2d, self.opacity3d = .45, .75
        self.spacing = (1., 1., 1.)

    def reset(self, spacing=(1., 1., 1.)):
        self.arrays, self.visible, self.spacing = {}, {}, spacing
        self.counts = {}
        self.show2d = self.show3d = True
        self.opacity2d, self.opacity3d = .45, .75
        self.changed.emit('data')

    def set_layers(self, arrays):
        if set(arrays) - set(PARTS):
            raise ValueError('Unknown anatomy label.')
        self.arrays = dict(arrays)
        self.counts = {key:int(np.count_nonzero(array)) for key,array in arrays.items()}
        self.visible = {key: self.visible.get(key, True) for key in arrays}
        self.changed.emit('data')

    def set_visible(self, key, visible):
        self.visible[key] = bool(visible)
        self.changed.emit('style')

    def rgba(self, plane, index):
        shape = np.take(next(iter(self.arrays.values())), index, axis=plane).shape
        rgba = np.zeros((*shape, 4), np.float32)
        if self.show2d:
            for key, array in self.arrays.items():
                if self.visible.get(key, True):
                    selection = np.take(array, index, axis=plane) > 0
                    rgba[selection, :3] = QtGui.QColor(PARTS[key][1]).getRgbF()[:3]
                    rgba[selection, 3] = self.opacity2d
        return rgba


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
        for key, (title, color) in PARTS.items():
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
        self.state.changed.emit('style')

    def change_opacity(self, value):
        setattr(self.state, 'opacity' + self.mode, value / 100)
        self.state.changed.emit('style')

    def show_all(self, value):
        self.state.visible = dict.fromkeys(self.state.arrays, value)
        self.state.changed.emit('style')

    def sync(self, *_):
        state = self.state
        for key, (widget, check) in self.rows.items():
            widget.setVisible(key in state.arrays)
            check.blockSignals(True)
            check.setChecked(state.visible.get(key, True))
            check.blockSignals(False)
            if key in state.arrays:
                count = state.counts[key]
                check.setToolTip(f'{count * float(np.prod(state.spacing)) / 1000:.2f} mL on the loaded CT grid' if count else 'Empty prediction on this CT grid')
        self.note.setText(f'{len(state.arrays)} anatomy layers loaded. Hover a part for its volume.' if state.arrays else
                          'Prepare with heart parts, or import a folder of named binary masks.')
        for control, value in [(self.show_layers, getattr(state, 'show'+self.mode)),
                               (self.opacity, round(getattr(state, 'opacity'+self.mode)*100))]:
            control.blockSignals(True)
            if isinstance(control, QtWidgets.QCheckBox): control.setChecked(value)
            else: control.setValue(value)
            control.blockSignals(False)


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
