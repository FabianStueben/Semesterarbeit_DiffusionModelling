"""Local Heart CT interface with a card-based start screen and 2D/3D inspection. Run with --demo for synthetic test data."""
# Route direct launches through the same Qt-first bootstrap as launch.sh.
if __name__ == '__main__':
    from startup import main
    raise SystemExit(main())

import sys
import shutil
import threading
from itertools import product
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PySide6 import QtCore, QtGui, QtWidgets
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from processing import run_pipeline, Cancelled
from view3d import VolumeView
from error_maps import ErrorState, ErrorControls, ScalarLoader
from processing_preview import ProcessingPreview
from anomaly_preview import AnomalyPreview
from layer_inspector import LayerInspector
from anomaly import AnomalyDialog, AnomalyWorker, AnomalyMapLoader
from anomaly_runs import anomaly_root,run_summary,HistoryWorker,SavedRunLoader,RunHistoryDialog
from anatomy import AnatomyState, AnatomyControls, AnatomyLoader
from anatomy_data import align_binary, read_binary, mask_cases
from mask_conditioning import PART_KEYS, same_grid, validate_heart_images
from batch_preparation import source_paths, run_batch, SourceQueueDialog, BatchResultsDialog
import scenes
from ui_theme import CompactSpinBox, SafeComboBox, fold, icon, label, field, percentage, LaunchCard, ElidedLabel, apply_theme, SlimSlider, AdaptiveStack


def prepare_image(image):
    """Display copy in axis-aligned LPS space; source file is never changed."""
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Please select a scalar 3D volume (not 2D, RGB or 4D).')
    if any(n < 2 for n in image.GetSize()):
        raise ValueError('The selected series must contain a 3D volume, not a localizer.')
    image = sitk.DICOMOrient(image, 'LPS')
    if not np.allclose(np.reshape(image.GetDirection(), (3, 3)), np.eye(3), atol=1e-5):
        # Reformat oblique acquisitions on a physical LPS grid for correct labels.
        corners = np.array([image.TransformIndexToPhysicalPoint(tuple(p))
                            for p in product(*[(0, n-1) for n in image.GetSize()])])
        spacing = np.array(image.GetSpacing())
        lower, upper = corners.min(axis=0), corners.max(axis=0)
        size = np.ceil((upper-lower)/spacing).astype(int)+1
        if np.prod(size.astype(float)) > 512*512*2000:
            raise ValueError('Oblique reformat would be too large for this viewer.')
        image = sitk.Resample(image, size.tolist(), sitk.Transform(), sitk.sitkLinear,
                              lower.tolist(), spacing.tolist(), np.eye(3).ravel().tolist(),
                              -1024.0, sitk.sitkFloat32)
    array = sitk.GetArrayFromImage(image)
    if not np.isfinite(array).all():
        raise ValueError('The volume contains NaN or infinite values.')
    return image, array


def align_mask(mask, reference):
    """Sample a binary mask onto the display grid, preserving physical placement."""
    if mask.GetDimension() != 3 or mask.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Select a scalar 3D pericardium mask.')
    values = sitk.GetArrayViewFromImage(mask)
    if not np.isfinite(values).all() or not np.isin(values, (0, 1)).all():
        raise ValueError('Expected a binary pericardium-only mask (0/1). '
                         'A combined trunk_cavities label map must be extracted first.')
    if not np.any(values):
        raise ValueError('The selected mask is empty.')
    aligned = sitk.Resample(sitk.Cast(mask, sitk.sitkUInt8), reference,
                            sitk.Transform(3, sitk.sitkIdentity),
                            sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    array = sitk.GetArrayFromImage(aligned)
    if not np.any(array):
        raise ValueError('The mask does not overlap the loaded volume. '
                         'Check that the CT and mask belong together and retain their original geometry.')
    return array


class MaskLoader(QtCore.QThread):
    loaded = QtCore.Signal(object, str)
    failed = QtCore.Signal(str)

    def __init__(self, path, reference, parent=None):
        super().__init__(parent)
        self.path, self.reference = path, reference

    def run(self):
        try:
            self.native_mask = sitk.ReadImage(self.path)
            array = align_mask(self.native_mask, self.reference)
            self.loaded.emit(array, Path(self.path).name)
        except Exception as exc:
            self.failed.emit(str(exc))


def demo_image():
    z, y, x = np.ogrid[-1:1:64j, -1:1:96j, -1:1:96j]
    r = x*x + (y/0.8)**2 + (z/0.9)**2
    a = np.full(r.shape, -1000, np.float32)
    a[r < 0.9] = 35
    a[r < 0.3] = 90
    a[(x+0.3)**2+(y-0.2)**2+z*z < 0.03] = 500
    image = sitk.GetImageFromArray(a)
    image.SetSpacing((1.0, 1.0, 2.0))
    return image


class Loader(QtCore.QThread):
    loaded = QtCore.Signal(object, object, str)
    failed = QtCore.Signal(str)

    def __init__(self, path='', files=None, demo=False, parent=None):
        super().__init__(parent)
        self.path, self.files, self.demo = path, files, demo

    def run(self):
        try:
            if self.demo:
                image = demo_image()
            elif self.files:
                reader = sitk.ImageSeriesReader()
                reader.SetFileNames(self.files)
                image = reader.Execute()
            else:
                image = sitk.ReadImage(self.path)
            self.native_image = sitk.Image(image)
            image, array = prepare_image(image)
            self.loaded.emit(image, array, 'Synthetic demo' if self.demo else Path(self.path).name)
        except Exception as exc:
            self.failed.emit(str(exc))


class PipelineWorker(QtCore.QThread):
    preview_ready = QtCore.Signal(object)
    progress = QtCore.Signal(str)
    log = QtCore.Signal(str)
    completed = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal(str)

    def __init__(self, options, parent=None):
        super().__init__(parent)
        self.options = options
        self.cancel_event = threading.Event()

    def run(self):
        try:
            result = run_pipeline(**self.options, cancel=self.cancel_event,
                                  report=self.log.emit, stage=self.progress.emit, preview=self.make_preview)
            self.completed.emit(self.load_result(result))
        except Cancelled as exc:
            self.cancelled.emit(str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))

    def load_result(self, result):
        self.progress.emit('Loading prepared volume and mask…')
        native_image = sitk.ReadImage(result['normalized_output'])
        native_mask = sitk.ReadImage(result['mask_output'])
        image, array = prepare_image(native_image)
        mask = align_mask(native_mask, image)
        native_parts = {key: read_binary(record['prepared_output'])
                        for key, record in (result.get('heartchambers_highres') or {}).items()}
        parts = {key: sitk.GetArrayFromImage(align_binary(value, image)) for key,value in native_parts.items()}
        if result.get('pericardial_effusion'):
            native_parts['pericardial_effusion'] = read_binary(result['pericardial_effusion']['prepared_output'])
            parts['pericardial_effusion'] = sitk.GetArrayFromImage(align_binary(native_parts['pericardial_effusion'], image))
        return {'image': image, 'array': array, 'mask': mask, 'outputs': result,
                'native_image': native_image, 'native_mask': native_mask, 'heart_parts': parts,
                'native_heart_parts': native_parts}

    def make_preview(self,image):
        if self.cancel_event.is_set():
            return
        # Reuse the validated raw CT already in memory. This small display copy
        # has no effect on the source CT or the native model preparation grid.
        factors = [max(1,int(np.ceil(n/144))) for n in image.GetSize()]
        small = sitk.Shrink(image,factors)
        small,values = prepare_image(small)
        if not self.cancel_event.is_set():
            self.preview_ready.emit(dict(array=np.asarray(values,dtype=np.float32),
                                         spacing=small.GetSpacing(),origin=small.GetOrigin()))


class BatchPipelineWorker(PipelineWorker):
    item_changed = QtCore.Signal(int, object)
    batch_finished = QtCore.Signal(object, object)

    def __init__(self, options, sources, parent=None):
        super().__init__(options, parent)
        self.sources = list(sources)

    def run(self):
        try:
            summary = run_batch(self.options, self.sources, cancel=self.cancel_event,
                report=self.log.emit, stage=self.progress.emit, preview=self.make_preview,
                on_item=self.item_changed.emit)
            last_result = None
            for row in reversed(summary['cases']):
                if row.get('outputs'):
                    try:
                        last_result = self.load_result(row['outputs'])
                        break
                    except Exception as exc:
                        self.log.emit('Preparation completed but viewer loading failed: ' + str(exc))
            self.batch_finished.emit(summary, last_result)
        except Exception as exc:
            self.failed.emit(str(exc))


class PreparedCaseLoader(PipelineWorker):
    def run(self):
        try: self.completed.emit(self.load_result(self.options))
        except Exception as exc: self.failed.emit(str(exc))


class PipelineDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Generate pericardium mask + prepare CT')
        self.resize(900, 660)
        self.setMinimumWidth(760)
        self.settings = QtCore.QSettings('Semesterarbeit', 'HeartCTViewer')
        self.sources = []
        form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(28,28,28,28)
        form.setHorizontalSpacing(22)
        form.setVerticalSpacing(12)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow(label('Prepare pericardium','heading'))
        explanation = QtWidgets.QLabel(
            'Select one or several original CT NIfTI files in HU. Scans run sequentially. TotalSegmentator creates the masks; '
            'preparation then uses your training settings. Original files are preserved.')
        explanation.setWordWrap(True)
        form.addRow(explanation)
        self.source = QtWidgets.QLineEdit()
        self.source.textEdited.connect(lambda _: self.sources.clear())
        self.output = QtWidgets.QLineEdit(str(self.settings.value(
            'output_root', str(Path(__file__).resolve().parents[1] / 'Interface_Results'))))
        candidates = [shutil.which('TotalSegmentator'),
                      str(Path(__file__).resolve().parents[1]/'.venv-totalseg/bin/TotalSegmentator'),
                      str(Path.home()/'.venv/bin/TotalSegmentator'),
                      str(Path(__file__).resolve().parents[1]/'.venv/bin/TotalSegmentator')]
        default_exe = next((p for p in candidates if p and Path(p).is_file()), '')
        self.executable = QtWidgets.QLineEdit(str(self.settings.value('totalseg_executable', default_exe)))
        self.executable.setToolTip('Only needed when a segmentation task must run. Complete cached results can be reused without it.')
        self.add_picker(form, 'Raw CT NIfTI', self.source, 'ct')
        self.add_picker(form, 'TotalSegmentator executable', self.executable, 'exe')
        self.add_picker(form, 'Save results under', self.output, 'folder')
        self.device = SafeComboBox()
        self.device.addItems(['gpu', 'cpu'])
        form.addRow('Device', self.device)
        self.existing_policy = SafeComboBox()
        self.existing_policy.addItem('Skip existing outputs', 'skip')
        self.existing_policy.addItem('Overwrite existing outputs', 'overwrite')
        self.existing_policy.setCurrentIndex(0)
        form.addRow('Existing outputs', self.existing_policy)
        form.addRow(label('Reuses the case folder and skips completed steps. Overwrite reruns base preparation '
                          'and the selected segmentation tasks. Original input CT is preserved.', 'fieldHint', True))
        self.extract_effusion = QtWidgets.QCheckBox('Also extract pericardial effusion')
        self.extract_effusion.setChecked(self.settings.value('extract_pericardial_effusion', False, type=bool))
        form.addRow(self.extract_effusion)
        effusion_hint = label('Saves a separate mask on the original and prepared CT grids. '
                              'Runs an additional TotalSegmentator task; its model may download on first use.',
                              'fieldHint', True)
        form.addRow(effusion_hint)
        self.prepare_for_anomaly = QtWidgets.QCheckBox('Prepare for anomaly detection · heart masks required')
        self.prepare_for_anomaly.setChecked(True)
        self.prepare_for_anomaly.setToolTip('Keeps all seven heart-part masks selected. '
                                           'Anomaly inference is started separately after preparation.')
        form.addRow(self.prepare_for_anomaly)
        self.extract_heart = QtWidgets.QCheckBox('Segment heart parts · high resolution')
        # Always start ready for the mask-conditioned setup, even if an older
        # interface saved extract_heartchambers=False in QSettings.
        self.extract_heart.setChecked(True)
        self.extract_heart.setToolTip('Required for anomaly detection. Turn off Prepare for anomaly detection '
                                     'to make this optional for preparation or visualization only.')
        self.prepare_for_anomaly.toggled.connect(self.update_heart_requirement)
        self.update_heart_requirement()
        form.addRow(self.extract_heart)
        heart_hint = label('Seven colored heart parts, saved on the original and prepared grids. '
                           'Requires a TotalSegmentator license in the selected environment '
                           '(free academic license available). First use may download model weights.', 'fieldHint', True)
        heart_hint.setOpenExternalLinks(True)
        heart_hint.setTextFormat(QtCore.Qt.TextFormat.RichText)
        heart_hint.setText(heart_hint.text() + ' <a href="https://backend.totalsegmentator.com/license-academic/">Get academic license</a>')
        form.addRow(heart_hint)
        parameters = QtWidgets.QLabel('208³ • 1 mm • 15 mm margin • 3 mm mask buffer • −200 to +150 HU → 0–1')
        parameters.setWordWrap(True)
        form.addRow(parameters)
        self.error = QtWidgets.QLabel('')
        self.error.setObjectName('error')
        self.error.setWordWrap(True)
        form.addRow(self.error)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.generate_button = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        self.generate_button.setText('Generate + prepare')
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setProperty('primary',True)
        buttons.accepted.connect(self.validate)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        # Styled controls are taller than their initial unpolished size hints.
        # Reserve their full height, including wrapped license information.
        self.ensurePolished()
        for row in (self.source.parentWidget(), self.executable.parentWidget(), self.output.parentWidget(), buttons):
            row.setMinimumHeight(row.sizeHint().height())
        heart_hint.setMinimumHeight(heart_hint.heightForWidth(700))

    def update_heart_requirement(self, *_):
        required = self.prepare_for_anomaly.isChecked()
        if required:
            self.extract_heart.setChecked(True)
        self.extract_heart.setEnabled(not required)

    def add_picker(self, form, title, field, kind):
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0,0,0,0)
        layout.addWidget(field)
        button = QtWidgets.QPushButton('Select scans…' if kind == 'ct' else 'Browse…')
        if kind == 'ct':
            button.setToolTip('Select several files with Ctrl/Shift, or use Edit queue to add a folder.')
        def browse():
            if kind == 'ct':
                paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, 'Select raw CT scans',
                    self.sources[0] if self.sources else field.text(), 'NIfTI (*.nii *.nii.gz)')
                if paths: self.set_sources(paths)
                return
            if kind == 'folder':
                path = QtWidgets.QFileDialog.getExistingDirectory(self, title, field.text())
            else:
                path, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, title, field.text(), 'NIfTI (*.nii *.nii.gz)' if kind == 'ct' else 'All files (*)')
            if path:
                field.setText(path)
        button.clicked.connect(browse)
        layout.addWidget(button)
        if kind == 'ct':
            self.queue_button = QtWidgets.QPushButton('Edit queue…')
            self.queue_button.clicked.connect(self.edit_sources)
            layout.addWidget(self.queue_button)
        form.addRow(title, row)

    def set_sources(self, paths):
        self.sources = list(dict.fromkeys(str(Path(p).expanduser().resolve()) for p in paths))
        multiple = len(self.sources)>1
        self.source.setReadOnly(multiple)
        self.source.setText(f'{len(self.sources)} CT scans selected' if multiple else self.sources[0] if self.sources else '')
        self.source.setToolTip('\n'.join(self.sources))
        if hasattr(self, 'generate_button'):
            self.generate_button.setText(f'Prepare {len(self.sources)} CT scans' if multiple else 'Generate + prepare')

    def edit_sources(self):
        paths = self.sources or ([self.source.text().strip()] if self.source.text().strip() else [])
        dialog = SourceQueueDialog(paths, self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.set_sources(dialog.selected_sources)

    def validate(self):
        try:
            sources = source_paths(self.sources or [self.source.text().strip()])
            executable = self.executable.text().strip()
            output = self.output.text().strip()
            if not output:
                raise ValueError('Choose a results directory.')
            if len(sources)>1 and (Path(output).expanduser()/'run.json').is_file():
                raise ValueError('For several scans, select a common parent results folder, not a single case folder.')
            self.update_heart_requirement()
            self.sources = sources
            self.options = dict(source=sources[0], output_root=output,
                                executable=executable, device=self.device.currentText(),
                                extract_pericardial_effusion=self.extract_effusion.isChecked(),
                                extract_heartchambers=self.extract_heart.isChecked(),
                                require_heart_masks=self.prepare_for_anomaly.isChecked(),
                                existing_policy=self.existing_policy.currentData())
            self.settings.setValue('totalseg_executable', executable)
            self.settings.setValue('output_root', output)
            self.settings.setValue('extract_pericardial_effusion', self.extract_effusion.isChecked())
            self.accept()
        except ValueError as exc:
            self.error.setText(str(exc))


class SliceView(QtWidgets.QWidget):
    def __init__(self, name, plane, error_state=None, anatomy_state=None):
        super().__init__()
        self.anatomy_state, self.anatomy_artist = anatomy_state, None
        if anatomy_state is not None:
            anatomy_state.changed.connect(self.redraw)
        self.plane, self.array, self.artist = plane, None, None
        self.mask, self.mask_artist = None, None
        self.error_state, self.error_artist = error_state, None
        if error_state is not None:
            error_state.changed.connect(self.redraw)
        self.mask_visible, self.mask_opacity = True, 0.35
        self.ct_visible = True
        self.volume_origin = (0.,0.,0.)
        self.drag = self.home_limits = None
        self.setObjectName('slicePanel')
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground,True)
        self.fig = Figure(facecolor='#101B29')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_axes((0.02, 0.06, 0.96, 0.88))
        self.ax.set_facecolor('black')
        self.ax.set_axis_off()
        self.title = QtWidgets.QLabel(name)
        self.title.setObjectName('sliceTitle')
        self.title.setFixedHeight(26)
        self.title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.position = label('','slicePosition')
        self.position.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.position.setFixedHeight(20)
        self.position.setToolTip('Physical coordinate of the current slice centre in LPS space (X left, Y posterior, Z superior).')
        self.slider = SlimSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setProperty('dark',True)
        self.slider.setFixedHeight(24)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.redraw)
        self.canvas.mpl_connect('scroll_event', self.scroll)
        self.canvas.mpl_connect('button_press_event', self.begin_drag)
        self.canvas.mpl_connect('motion_notify_event', self.move_drag)
        self.canvas.mpl_connect('button_release_event', self.end_drag)
        self.canvas.mpl_connect('figure_leave_event', self.end_drag)
        self.canvas.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.NoContextMenu)
        self.canvas.setToolTip('Scroll: slices · Right-drag: zoom · Middle-drag: pan · Double right-click: reset view')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10,8,10,10)
        layout.setSpacing(6)
        layout.addWidget(self.title)
        layout.addWidget(self.position)
        layout.addWidget(self.canvas,1)
        layout.addWidget(self.slider)
        self.name, self.level, self.width = name, 40, 350

    def scroll(self, event):
        if self.array is not None:
            step = 1 if event.button == 'up' else -1
            self.slider.setValue(self.slider.value()+step)

    def begin_drag(self,event):
        if self.array is None or event.inaxes is not self.ax or event.button not in (2,3):return
        if event.button==3 and event.dblclick:
            self.reset_navigation()
            return
        self.drag=dict(button=event.button,x=event.x,y=event.y,
                       xlim=np.asarray(self.ax.get_xlim()),ylim=np.asarray(self.ax.get_ylim()),
                       width=self.ax.bbox.width,height=self.ax.bbox.height,
                       anchor=self.ax.transData.inverted().transform((event.x,event.y)))
        self.canvas.grab_mouse(self.ax)
        self.canvas.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor if event.button==2
                              else QtCore.Qt.CursorShape.SizeVerCursor)

    def move_drag(self,event):
        if self.drag is None or event.x is None or event.y is None:return
        drag=self.drag
        if drag['button']==2:
            dx=(event.x-drag['x'])*np.diff(drag['xlim'])[0]/max(drag['width'],1)
            dy=(event.y-drag['y'])*np.diff(drag['ylim'])[0]/max(drag['height'],1)
            xlim,ylim=drag['xlim']-dx,drag['ylim']-dy
        else:
            factor=np.exp(np.clip(-(event.y-drag['y'])/160.,-6,6))
            zoom=abs(np.diff(self.home_limits[0])[0]/np.diff(drag['xlim'])[0])
            factor=zoom/np.clip(zoom/factor,.25,64.)
            x,y=drag['anchor']
            xlim=x+(drag['xlim']-x)*factor
            ylim=y+(drag['ylim']-y)*factor
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)
        self.canvas.draw_idle()

    def end_drag(self,*_):
        self.drag=None
        if self.canvas.mouse_grabber is self.ax:self.canvas.release_mouse(self.ax)
        self.canvas.unsetCursor()

    def reset_navigation(self):
        self.end_drag()
        if self.home_limits is None:return
        self.ax.set_xlim(*self.home_limits[0])
        self.ax.set_ylim(*self.home_limits[1])
        self.canvas.draw_idle()

    def set_ct_visible(self,visible):
        self.ct_visible=visible
        self.redraw()

    def set_volume(self, array, spacing, origin=(0.,0.,0.)):
        self.end_drag()
        self.home_limits=None
        self.volume_origin=origin
        self.error_artist = None
        self.anatomy_artist = None
        self.array, self.spacing = array, spacing
        self.mask, self.mask_artist = None, None
        self.slider.blockSignals(True)
        self.slider.setRange(0, array.shape[self.plane]-1)
        self.slider.setValue(array.shape[self.plane]//2)
        self.slider.blockSignals(False)
        self.slider.setEnabled(True)
        self.ax.clear()
        self.ax.set_axis_off()
        self.artist = None
        self.redraw()

    def set_mask(self, mask):
        self.mask = mask
        self.redraw()

    def set_mask_style(self, visible, opacity):
        self.mask_visible, self.mask_opacity = visible, opacity
        self.redraw()

    def set_window(self, level, width):
        self.level, self.width = level, width
        self.redraw()

    def redraw(self, *_):
        if self.array is None:
            return
        i = self.slider.value()
        sx, sy, sz = self.spacing
        if self.plane == 0:
            data, aspect, origin, labels = self.array[i, :, :], sy/sx, 'upper', ('R','L','A','P')
        elif self.plane == 1:
            data, aspect, origin, labels = self.array[:, i, :], sz/sx, 'lower', ('R','L','S','I')
        else:
            data, aspect, origin, labels = self.array[:, :, i], sz/sy, 'lower', ('A','P','S','I')
        if self.artist is None:
            self.artist = self.ax.imshow(data, cmap='gray', origin=origin,
                                         aspect=aspect, interpolation='nearest')
            self.home_limits=(self.ax.get_xlim(),self.ax.get_ylim())
            self.ax.set_autoscale_on(False)
            for label, px, py in zip(labels, (0.03,0.97,0.5,0.5), (0.5,0.5,0.97,0.03)):
                self.ax.text(px, py, label, transform=self.ax.transAxes,
                             color='#62d7e7', ha='center', va='center', fontsize=11)
        else:
            self.artist.set_data(data)
        self.artist.set_clim(self.level-self.width/2, self.level+self.width/2)
        self.artist.set_visible(self.ct_visible)
        self.title.setText(f'{self.name}  |  {i+1} / {self.array.shape[self.plane]}')
        axis=2-self.plane
        coordinate=self.volume_origin[axis]+i*self.spacing[axis]
        self.position.setText(f'{"XYZ"[axis]} = {coordinate:.1f} mm')
        if self.mask is not None:
            if self.plane == 0:
                overlay = self.mask[i, :, :]
            elif self.plane == 1:
                overlay = self.mask[:, i, :]
            else:
                overlay = self.mask[:, :, i]
            overlay = np.ma.masked_where(overlay == 0, overlay)
            if self.mask_artist is None:
                self.mask_artist = self.ax.imshow(
                    overlay, cmap=ListedColormap(['#25e8a1']), vmin=0, vmax=1,
                    origin=origin, aspect=aspect, interpolation='nearest', zorder=2)
            else:
                self.mask_artist.set_data(overlay)
            self.mask_artist.set_alpha(self.mask_opacity)
            self.mask_artist.set_visible(self.mask_visible and self.ct_visible)
        elif self.mask_artist is not None:
            self.mask_artist.remove()
            self.mask_artist = None
        anatomy = self.anatomy_state
        if anatomy is not None and anatomy.arrays:
            rgba = anatomy.rgba(self.plane, i)
            if self.anatomy_artist is None:
                self.anatomy_artist = self.ax.imshow(rgba, origin=origin, aspect=aspect,
                                                     interpolation='nearest', zorder=2.5)
            else:
                self.anatomy_artist.set_data(rgba)
            self.anatomy_artist.set_visible(anatomy.show2d)
        elif self.anatomy_artist is not None:
            self.anatomy_artist.remove()
            self.anatomy_artist = None
        state = self.error_state
        if state is not None and state.display_array is not None:
            scores = np.take(state.display_array,i,axis=self.plane)
            rgba = state.rgba(scores)
            if self.error_artist is None:
                self.error_artist = self.ax.imshow(rgba,origin=origin,aspect=aspect,
                                                   interpolation='nearest',zorder=3)
            else:
                self.error_artist.set_data(rgba)
            self.error_artist.set_visible(state.visible2d)
        elif self.error_artist is not None:
            self.error_artist.remove()
            self.error_artist = None
        self.canvas.draw_idle()


class ComparisonView(QtWidgets.QWidget):
    """Linked original, reconstruction and original-with-error slices."""
    def __init__(self,state,parent=None):
        super().__init__(parent)
        self.ct=self.reconstruction=None
        layout=QtWidgets.QVBoxLayout(self)
        toolbar=QtWidgets.QHBoxLayout()
        toolbar.addWidget(label('Linked comparison','fieldLabel'))
        toolbar.addStretch(1)
        self.orientation=SafeComboBox()
        self.orientation.addItems(['Axial','Coronal','Sagittal'])
        self.orientation.currentIndexChanged.connect(self.refresh)
        toolbar.addWidget(self.orientation)
        layout.addLayout(toolbar)
        self.run_info=label('Noise timestep: unknown · imported reconstruction','fieldHint',True)
        layout.addWidget(self.run_info)
        row=QtWidgets.QHBoxLayout()
        self.views=[SliceView('Original',0),SliceView('Reconstruction',0),
                    SliceView('Original + error',0,state)]
        for view in self.views:
            row.addWidget(view,1)
            view.slider.hide()
            view.slider.valueChanged.connect(self.move)
        layout.addLayout(row,1)
        self.slider=SlimSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0,0)
        self.slider.setFixedHeight(24)
        self.slider.valueChanged.connect(self.move)
        layout.addWidget(self.slider)
    def move(self,index):
        for slider in [self.slider]+[v.slider for v in self.views]:
            old=slider.blockSignals(True)
            slider.setValue(index)
            slider.blockSignals(old)
        for view in self.views:view.redraw()
    def set_data(self,ct,reconstruction,spacing,origin=(0.,0.,0.)):
        self.ct,self.reconstruction,self.spacing=ct,reconstruction,spacing
        self.volume_origin=origin
        self.refresh()
    def refresh(self,*_):
        if self.ct is None or self.reconstruction is None:return
        axis=self.orientation.currentIndex()
        for view,data in zip(self.views,[self.ct,self.reconstruction,self.ct]):
            view.plane=axis
            view.set_volume(data,self.spacing,self.volume_origin)
        self.slider.setRange(0,self.ct.shape[axis]-1)
        self.move(self.ct.shape[axis]//2)
    def set_window(self,level,width):
        for view in self.views:view.set_window(level,width)


class Viewer(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Heart CT')
        self.setWindowIcon(icon('prepare'))
        self.resize(1440,900)
        self.setMinimumSize(1024,720)
        self.worker = None
        self.scene_cache = None
        self.scene_path = None
        file_menu=self.menuBar().addMenu('File')
        self.load_scene_action=QtGui.QAction('Load scene…',self)
        self.load_scene_action.setShortcut(QtGui.QKeySequence('Ctrl+O'))
        self.load_scene_action.triggered.connect(self.choose_scene)
        file_menu.addAction(self.load_scene_action)
        self.save_scene_action=QtGui.QAction('Save scene',self)
        self.save_scene_action.setShortcut(QtGui.QKeySequence('Ctrl+S'))
        self.save_scene_action.setEnabled(False)
        self.save_scene_action.triggered.connect(self.save_current_scene)
        file_menu.addAction(self.save_scene_action)
        self.save_scene_as_action=QtGui.QAction('Save scene as…',self)
        self.save_scene_as_action.setShortcut(QtGui.QKeySequence('Ctrl+Shift+S'))
        self.save_scene_as_action.setEnabled(False)
        self.save_scene_as_action.triggered.connect(self.choose_save_scene)
        file_menu.addAction(self.save_scene_as_action)
        self.image = self.array = self.mask_array = None
        self.current_results_dir = None
        self.batch_dialog = None
        self.native_image = self.native_mask = None
        self.source_ct_path=self.case_directory=None
        self.anomaly_run_metadata={}
        self.comparison_run_metadata={}
        self.native_heart_parts = {}
        self.anomaly_mask_error = 'Prepare or import all seven heart masks.'
        self.prepared_input_eligible = False
        self.anomaly_maps = {}
        self.anomaly_reconstructions = {}
        self.error_state = ErrorState(self)
        self.anatomy_state = AnatomyState(self)
        self.reconstruction = None
        root = QtWidgets.QWidget()
        root.setObjectName('appRoot')
        self.setCentralWidget(root)
        root_layout = QtWidgets.QVBoxLayout(root)
        root_layout.setContentsMargins(0,0,0,0)
        self.stack = QtWidgets.QStackedWidget()
        root_layout.addWidget(self.stack)

        # Landing page: exactly three entry cards, with no viewer controls.
        home = QtWidgets.QWidget()
        home.setObjectName('homePage')
        home_layout = QtWidgets.QVBoxLayout(home)
        home_layout.setContentsMargins(48,40,48,40)
        self.resume_bar = QtWidgets.QWidget()
        resume_layout = QtWidgets.QHBoxLayout(self.resume_bar)
        resume_layout.setContentsMargins(0,0,0,0)
        self.resume_button = QtWidgets.QPushButton('Back to viewer')
        self.resume_button.setIcon(icon('back',size=18))
        self.resume_button.clicked.connect(self.resume_viewer)
        resume_layout.addWidget(self.resume_button)
        self.resume_caption = ElidedLabel('')
        self.resume_caption.setObjectName('subtle')
        resume_layout.addWidget(self.resume_caption,1)
        home_layout.addWidget(self.resume_bar)
        self.resume_bar.hide()
        home_layout.addStretch(1)
        card_container = QtWidgets.QWidget()
        card_container.setMaximumWidth(1060)
        cards = QtWidgets.QHBoxLayout(card_container)
        cards.setSpacing(22)
        cards.setContentsMargins(0,0,0,0)
        definitions = [
            ('Open NIfTI','Inspect a CT volume.\nSupports .nii and .nii.gz.','Select volume','nifti','blue',self.choose_nifti),
            ('Open DICOM','Open a CT series from\na DICOM folder.','Select folder','dicom','teal',self.choose_dicom),
            ('Prepare Mask','Generate a pericardium mask\nand prepare your CT.','Start preparation','prepare','violet',self.choose_pipeline),
        ]
        self.home_cards = []
        for title,description,action,kind,tone,callback in definitions:
            card = LaunchCard(title,description,action,kind,tone)
            card.clicked.connect(lambda checked=False,fn=callback:self.launch_from_home(fn))
            cards.addWidget(card)
            self.home_cards.append(card)
        centered = QtWidgets.QHBoxLayout()
        centered.addStretch(1)
        centered.addWidget(card_container,8)
        centered.addStretch(1)
        home_layout.addLayout(centered)
        home_layout.addStretch(1)
        self.stack.addWidget(home)

        workspace = QtWidgets.QWidget()
        workspace.setObjectName('workspace')
        work_layout = QtWidgets.QVBoxLayout(workspace)
        work_layout.setContentsMargins(0,0,0,0)
        work_layout.setSpacing(0)
        self.stack.addWidget(workspace)
        header = QtWidgets.QFrame()
        header.setObjectName('header')
        head = QtWidgets.QHBoxLayout(header)
        head.setContentsMargins(22,13,24,13)
        head.setSpacing(12)
        self.home_button = QtWidgets.QPushButton('Home')
        self.home_button.setIcon(icon('home','#526781',18))
        self.home_button.clicked.connect(self.go_home)
        head.addWidget(self.home_button)
        head.addSpacing(10)
        head.addWidget(label('Heart CT','brand'))
        head.addStretch(1)
        self.open_nii = QtWidgets.QPushButton('NIfTI')
        self.open_nii.setIcon(icon('nifti',size=18))
        self.open_dicom = QtWidgets.QPushButton('DICOM')
        self.open_dicom.setIcon(icon('dicom',size=18))
        self.process_ct = QtWidgets.QPushButton('Prepare mask')
        self.process_ct.setIcon(icon('prepare',size=18))
        self.open_nii.clicked.connect(self.choose_nifti)
        self.open_dicom.clicked.connect(self.choose_dicom)
        self.process_ct.clicked.connect(self.choose_pipeline)
        for button in (self.open_nii,self.open_dicom,self.process_ct):
            head.addWidget(button)
        self.import_error = QtWidgets.QPushButton('Import error map')
        self.import_error.setIcon(icon('mask',size=18))
        self.import_error.setEnabled(False)
        self.import_error.clicked.connect(lambda:self.choose_scalar('error'))
        head.addWidget(self.import_error)
        self.demo = QtWidgets.QPushButton('Demo',self)
        self.demo.clicked.connect(lambda:self.start_load(demo=True))
        self.demo.hide()
        work_layout.addWidget(header)
        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(20,20,22,16)
        body.setSpacing(20)
        work_layout.addLayout(body,1)

        sidebar = QtWidgets.QFrame()
        self.sidebar = sidebar
        sidebar.setObjectName('sidebar')
        sidebar.setFixedWidth(280)
        sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0,0,0,0)
        scroll = QtWidgets.QScrollArea()
        self.settings_scroll=scroll
        self.sidebar_positions={0:0,1:0,2:0}
        self.sidebar_tab=0
        self.sidebar_restore_token=0
        self.sidebar_restoring=False
        scroll.verticalScrollBar().valueChanged.connect(self.remember_sidebar_scroll)
        scroll.verticalScrollBar().rangeChanged.connect(self.sidebar_range_changed)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.controls_stack = AdaptiveStack()
        scroll.setWidget(self.controls_stack)
        sidebar_layout.addWidget(scroll)
        body.addWidget(sidebar)
        two_d = QtWidgets.QWidget()
        settings = QtWidgets.QVBoxLayout(two_d)
        settings.setContentsMargins(16,20,16,22)
        settings.setSpacing(9)
        settings.addWidget(label('Slice settings','heading'))
        settings.addWidget(label('Display and mask overlay','subtle'))
        self.heatmap_section = fold(settings,'Error heatmap')
        group = self.heatmap_section.body_layout
        self.error_controls = ErrorControls(self.error_state)
        group.addWidget(self.error_controls)
        self.remove_error = QtWidgets.QPushButton('Remove error map')
        self.remove_error.setEnabled(False)
        self.remove_error.clicked.connect(self.clear_error)
        group.addWidget(self.remove_error)
        self.window_section = fold(settings,'CT display')
        group = self.window_section.body_layout
        self.show_ct_2d = QtWidgets.QCheckBox('Show CT image')
        self.show_ct_2d.setChecked(True)
        self.show_ct_2d.setToolTip('Hides CT and the green pericardium overlay in the slices and comparison error panel. '
                                    'Error maps and colored anatomy layers have independent visibility controls.')
        self.show_ct_2d.toggled.connect(self.update_2d_visibility)
        group.addWidget(self.show_ct_2d)
        self.reset_2d_view = QtWidgets.QPushButton('Reset zoom & pan')
        self.reset_2d_view.clicked.connect(self.reset_2d_navigation)
        group.addWidget(self.reset_2d_view)
        self.preset = SafeComboBox()
        self.preset.addItems(['Soft tissue','Lung','Bone','Normalized 0–1'])
        field(group,'Preset',self.preset)
        self.level,self.width = CompactSpinBox(),CompactSpinBox()
        self.level.setRange(-100000,100000)
        self.width.setRange(0.001,200000)
        for control,value in ((self.level,40),(self.width,350)):
            control.setDecimals(3)
            control.setValue(value)
            control.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,QtWidgets.QSizePolicy.Policy.Fixed)
        field(group,'Level',self.level)
        field(group,'Width',self.width)
        self.mask_section = fold(settings,'Pericardium mask')
        group = self.mask_section.body_layout
        self.import_mask = QtWidgets.QPushButton('Import mask')
        self.import_mask.setIcon(icon('mask',size=18))
        self.import_mask.setEnabled(False)
        self.import_mask.clicked.connect(self.choose_mask)
        group.addWidget(self.import_mask)
        self.mask_info = ElidedLabel('No mask loaded')
        self.mask_info.setObjectName('subtle')
        group.addWidget(self.mask_info)
        self.show_mask = QtWidgets.QCheckBox('Show overlay')
        self.show_mask.setChecked(True)
        self.show_mask.setEnabled(False)
        self.show_mask.toggled.connect(self.update_mask_style)
        group.addWidget(self.show_mask)
        self.opacity,self.opacity_label = percentage(group,'Overlay opacity',35)
        self.opacity.setEnabled(False)
        self.opacity.valueChanged.connect(self.update_mask_style)
        self.center_mask = QtWidgets.QPushButton('Center on mask')
        self.center_mask.setIcon(icon('center',size=18))
        self.center_mask.setEnabled(False)
        self.center_mask.clicked.connect(self.center_on_mask)
        group.addWidget(self.center_mask)
        self.remove_mask = QtWidgets.QPushButton('Remove mask')
        self.remove_mask.setProperty('danger',True)
        self.remove_mask.setEnabled(False)
        self.remove_mask.clicked.connect(self.clear_mask)
        group.addWidget(self.remove_mask)
        self.anatomy_section = fold(settings,'Heart parts & effusion')
        self.anatomy_controls = AnatomyControls(self.anatomy_state)
        self.anatomy_controls.import_requested.connect(self.choose_anatomy)
        self.anatomy_section.body_layout.addWidget(self.anatomy_controls)
        self.reconstruction_section = fold(settings,'Reconstruction')
        group = self.reconstruction_section.body_layout
        self.import_reconstruction = QtWidgets.QPushButton('Import reconstruction')
        self.import_reconstruction.setEnabled(False)
        self.import_reconstruction.clicked.connect(lambda:self.choose_scalar('reconstruction'))
        group.addWidget(self.import_reconstruction)
        group.addWidget(label('Adds a linked original / reconstruction comparison.','fieldHint',True))
        self.anomaly_section = fold(settings,'Anomaly detection')
        group = self.anomaly_section.body_layout
        self.anomaly_hint = label('Load the prepared normalized CT, pericardium and all seven heart masks.','fieldHint',True)
        group.addWidget(self.anomaly_hint)
        self.anomaly_button = QtWidgets.QPushButton('Run anomaly detection')
        self.anomaly_button.setProperty('primary',True)
        self.anomaly_button.setEnabled(False)
        self.anomaly_button.clicked.connect(self.choose_anomaly)
        group.addWidget(self.anomaly_button)
        self.anomaly_map_choice = SafeComboBox()
        self.anomaly_map_choice.addItems(['Diffusion error · full map','Diffusion error · pericardium',
                                         'Autoencoder baseline error','Seed variability · pericardium'])
        self.anomaly_map_choice.setEnabled(False)
        self.anomaly_map_choice.activated.connect(self.load_anomaly_map)
        field(group,'Generated maps',self.anomaly_map_choice)
        settings.addStretch(1)
        settings.addSpacing(12)
        settings.addWidget(label('Scroll: slices · Right-drag: zoom\nMiddle-drag: pan · Double right-click: reset\nPositions use physical LPS coordinates.','fieldHint',True))
        self.controls_stack.addWidget(two_d)

        content = QtWidgets.QVBoxLayout()
        content.setSpacing(10)
        body.addLayout(content,1)
        case_row = QtWidgets.QHBoxLayout()
        self.case_name = ElidedLabel('No volume loaded')
        self.case_name.setObjectName('fileTitle')
        case_row.addWidget(self.case_name,1)
        self.case_details=QtWidgets.QToolButton();self.case_details.setIcon(icon('info',size=18))
        self.case_details.setObjectName('smallTool');self.case_details.setToolTip('Scan details and full filename')
        self.case_details.clicked.connect(self.show_case_details);case_row.addWidget(self.case_details)
        self.run_badge=label('','chip');self.run_badge.hide();case_row.addWidget(self.run_badge)
        self.case_state = label('CT volume','chip')
        case_row.addWidget(self.case_state)
        self.case_state.hide()
        content.addLayout(case_row)
        self.info = ElidedLabel('Open a CT to begin.')
        self.info.setObjectName('subtle')
        content.addWidget(self.info)
        self.tabs = QtWidgets.QTabWidget()
        slice_page = QtWidgets.QWidget()
        slice_layout = QtWidgets.QHBoxLayout(slice_page)
        slice_layout.setContentsMargins(0,12,0,0)
        slice_layout.setSpacing(12)
        self.views = [SliceView('Axial',0,self.error_state,self.anatomy_state),
                      SliceView('Coronal',1,self.error_state,self.anatomy_state),
                      SliceView('Sagittal',2,self.error_state,self.anatomy_state)]
        for view in self.views:
            slice_layout.addWidget(view,1)
        self.tabs.addTab(slice_page,icon('slice',size=18),'2D slices')
        self.volume_view = VolumeView(self,self.error_state,self.anatomy_state)
        self.volume_view.anatomy_controls.import_requested.connect(self.choose_anatomy)
        sidebar_layout.insertWidget(0,self.volume_view.actions_panel)
        self.volume_view.actions_panel.hide()
        self.tabs.addTab(self.volume_view,icon('cube',size=18),'3D volume')
        self.controls_stack.addWidget(self.volume_view.controls_panel)
        self.comparison = ComparisonView(self.error_state,self)
        self.tabs.addTab(self.comparison,'Comparison')
        self.tabs.setTabEnabled(2,False)
        self.tabs.currentChanged.connect(self.switch_settings_tab)
        self.viewer_stack = QtWidgets.QStackedWidget()
        self.viewer_stack.addWidget(self.tabs)
        self.processing_preview = ProcessingPreview(self)
        self.processing_preview.warning.connect(self.log_preview_warning)
        self.viewer_stack.addWidget(self.processing_preview)
        self.anomaly_preview=AnomalyPreview(self)
        self.anomaly_preview.warning.connect(self.log_preview_warning)
        self.viewer_stack.addWidget(self.anomaly_preview)
        content.addWidget(self.viewer_stack,1)

        self.processing_panel = QtWidgets.QFrame()
        self.processing_panel.setObjectName('processingPanel')
        processing_layout = QtWidgets.QVBoxLayout(self.processing_panel)
        processing_layout.setContentsMargins(16,12,16,12)
        self.process_status = label('Ready','fieldLabel',True)
        process_top = QtWidgets.QHBoxLayout()
        process_top.addWidget(self.process_status,1)
        self.log_toggle = QtWidgets.QToolButton()
        self.log_toggle.setText('Show log')
        self.show_batch_button = QtWidgets.QPushButton('Batch queue / results…')
        self.show_batch_button.hide()
        self.show_batch_button.clicked.connect(self.show_batch_results)
        process_top.addWidget(self.show_batch_button)
        self.log_toggle.setCheckable(True)
        process_top.addWidget(self.log_toggle)
        self.open_results_button = QtWidgets.QPushButton('Open results')
        self.open_results_button.setEnabled(False)
        self.open_results_button.clicked.connect(self.open_results)
        process_top.addWidget(self.open_results_button)
        self.cancel_process = QtWidgets.QPushButton('Cancel')
        self.cancel_process.setEnabled(False)
        self.cancel_process.clicked.connect(self.cancel_pipeline)
        process_top.addWidget(self.cancel_process)
        processing_layout.addLayout(process_top)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0,1)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        processing_layout.addWidget(self.progress_bar)
        self.result_info = ElidedLabel('')
        self.result_info.setObjectName('subtle')
        self.result_info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        processing_layout.addWidget(self.result_info)
        self.run_anomaly_after_prepare = QtWidgets.QPushButton('Run anomaly detection')
        self.run_anomaly_after_prepare.setProperty('primary',True)
        self.run_anomaly_after_prepare.setEnabled(False)
        self.run_anomaly_after_prepare.clicked.connect(self.choose_anomaly)
        processing_layout.addWidget(self.run_anomaly_after_prepare,0,QtCore.Qt.AlignmentFlag.AlignLeft)
        self.log_box = QtWidgets.QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(1500)
        self.log_box.setMaximumHeight(140)
        self.log_box.hide()
        self.log_toggle.toggled.connect(self.log_box.setVisible)
        self.log_toggle.toggled.connect(lambda checked:self.log_toggle.setText('Hide log' if checked else 'Show log'))
        processing_layout.addWidget(self.log_box)
        content.addWidget(self.processing_panel)
        self.processing_panel.hide()
        self.preset.currentIndexChanged.connect(self.set_preset)
        self.level.valueChanged.connect(self.update_window)
        self.width.valueChanged.connect(self.update_window)
        self.statusBar().setStyleSheet('QStatusBar {background:white; color:#71829A; font-size:11px; border-top:1px solid #E0E7F0;}')
        self.statusBar().showMessage('Ready')
        self.statusBar().hide()
        self.inspector=LayerInspector(self,body,sidebar_layout)
        apply_theme(self)
        home.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        home.setFocus()

    def show_case_details(self):
        text=self.case_name.full_text+'\n\n'+self.info.full_text
        if self.source_ct_path:text+='\n\nSource: '+self.source_ct_path
        if self.case_directory:text+='\nCase folder: '+self.case_directory
        QtWidgets.QMessageBox.information(self,'Scan details',text)

    def sync_case_badge(self):
        report=self.anomaly_run_metadata
        known=isinstance(report.get('noise_level'),int)
        self.run_badge.setText(f'Diffusion · t{report.get("noise_level")} · epoch {report.get("epoch","—")}' if known else '')
        self.run_badge.setVisible(known)

    def save_current_scene(self):
        if self.scene_path:self.save_scene(self.scene_path)
        else:self.choose_save_scene()

    def choose_save_scene(self):
        if self.image is None or (self.worker is not None and self.worker.isRunning()):return
        default=self.scene_path or str(Path(__file__).resolve().parents[1]/'heart_scene.heartscene')
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'Save Heart CT scene',default,'Heart CT scene (*.heartscene)')
        if not path:return
        if not path.lower().endswith('.heartscene'):path+='.heartscene'
        self.save_scene(path)

    def save_scene(self,path):
        if self.image is None or (self.worker is not None and self.worker.isRunning()):return
        try:snapshot=scenes.capture(self)
        except Exception as exc:
            self.scene_error(str(exc));return
        self.set_busy(True)
        self.statusBar().showMessage('Saving self-contained scene…')
        self.worker=scenes.SceneWorker(path,snapshot,self)
        self.worker.saved.connect(self.scene_saved)
        self.worker.failed.connect(self.scene_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def scene_saved(self,path):
        self.scene_path=str(Path(path).absolute())
        self.statusBar().showMessage('Scene saved: '+path)

    def choose_scene(self):
        if self.worker is not None and self.worker.isRunning():return
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'Load Heart CT scene',self.scene_path or '',
                                                   'Heart CT scene (*.heartscene)')
        if path:self.load_scene(path)

    def load_scene(self,path):
        if self.worker is not None and self.worker.isRunning():return
        self.set_busy(True)
        self.statusBar().show();self.statusBar().showMessage('Loading scene data…')
        self.worker=scenes.SceneWorker(path,parent=self)
        self.worker.loaded.connect(self.scene_loaded)
        self.worker.failed.connect(self.scene_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def scene_loaded(self,result):
        try:
            scenes.apply(self,result)
            self.scene_path=str(Path(self.worker.path).absolute())
        except Exception as exc:self.scene_error(str(exc))

    def scene_error(self,message):
        self.statusBar().showMessage('Unable to save or load scene')
        QtWidgets.QMessageBox.critical(self,'Scene error',message)

    def remember_sidebar_scroll(self,value):
        if not self.sidebar_restoring:self.sidebar_positions[self.sidebar_tab]=value

    def sidebar_range_changed(self,*_):
        if self.sidebar_restoring:
            self.settings_scroll.verticalScrollBar().setValue(self.sidebar_positions[self.sidebar_tab])

    def switch_settings_tab(self,index):
        if not self.sidebar_restoring:
            self.sidebar_positions[self.sidebar_tab]=self.settings_scroll.verticalScrollBar().value()
        self.sidebar_restoring=True
        self.sidebar_tab=index
        self.sidebar_restore_token+=1
        token=self.sidebar_restore_token
        self.controls_stack.setCurrentIndex(1 if index==1 else 0)
        if hasattr(self,'inspector'):self.inspector.context_changed(index)
        self.volume_view.actions_panel.setVisible(index==1)
        self.controls_stack.updateGeometry()
        # Changing pages and the pinned toolbar generates deferred layout requests.
        # Keep the requested offset separate from temporary scrollbar clamps.
        def restore(final=False):
            if token!=self.sidebar_restore_token:return
            bar=self.settings_scroll.verticalScrollBar()
            bar.setValue(self.sidebar_positions[index])
            if final:
                self.sidebar_restoring=False
                self.sidebar_positions[index]=bar.value()
            else:QtCore.QTimer.singleShot(0,lambda:restore(True))
        QtCore.QTimer.singleShot(0,restore)

    def update_2d_visibility(self,*_):
        visible=self.show_ct_2d.isChecked()
        for view in self.views:view.set_ct_visible(visible)
        # Keep the two comparison references visible; hide the error panel's CT.
        self.comparison.views[2].set_ct_visible(visible)

    def reset_2d_navigation(self):
        for view in self.views+self.comparison.views:view.reset_navigation()

    def launch_from_home(self, action):
        previous_worker = self.worker
        self.stack.setCurrentIndex(1)
        self.statusBar().show()
        action()
        # Cancelling a picker brings the user back to the uncluttered start screen.
        if self.worker is previous_worker:
            self.go_home()

    def go_home(self):
        if self.worker is not None and self.worker.isRunning():
            return
        self.stack.setCurrentIndex(0)
        self.statusBar().hide()


    def resume_viewer(self):
        if self.image is not None:
            self.stack.setCurrentIndex(1)
            self.statusBar().show()

    def open_results(self):
        if self.current_results_dir and Path(self.current_results_dir).is_dir():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.current_results_dir))

    def log_preview_warning(self,text):
        self.log_box.appendPlainText(text)

    def stop_processing_preview(self):
        self.processing_preview.stop()
        self.viewer_stack.setCurrentIndex(0)
        self.sidebar.show()
        if self.image is not None:
            self.case_name.setText(self.resume_caption.full_text)
            self.info.setText(getattr(self,'_prior_case_info',''))
            normalized = self.array.min()>=0 and self.array.max()<=1.01
            self.case_state.setText('Normalized · 0–1' if normalized else 'CT intensities')
        else:
            self.case_name.setText('No volume loaded')
            self.info.setText('Open a CT to begin.')
            self.case_state.setText('CT volume')

    def choose_pipeline(self):
        dialog = PipelineDialog(self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        sources = dialog.sources or [dialog.options['source']]
        batch = len(sources)>1
        self.show_batch_button.setVisible(batch)
        if batch:
            if self.batch_dialog is not None: self.batch_dialog.close(); self.batch_dialog.deleteLater()
            self.batch_dialog = BatchResultsDialog(sources, self)
            self.batch_dialog.open_case.connect(self.open_batch_case)
        self.processing_panel.show()
        self.log_box.clear()
        self.log_toggle.setChecked(False)
        self.current_results_dir = None
        self.open_results_button.setEnabled(False)
        self.result_info.setText('')
        self.viewer_stack.setCurrentIndex(1)
        self.sidebar.hide()
        self._prior_case_info = self.info.full_text
        self.info.setText('Original CT · −100 to 200 HU preview · automatic Z-axis rotation')
        self.case_name.setText(f'Preparing {len(sources)} CT scans' if batch else Path(dialog.options['source']).name)
        self.case_state.setText('Preparing')
        self.processing_preview.begin()
        self.progress_bar.setRange(0,len(sources) if batch else 0)
        self.progress_bar.setValue(0)
        self.cancel_process.setEnabled(True)
        self.set_busy(True)
        self.worker = (BatchPipelineWorker(dialog.options, sources, parent=self) if batch
                       else PipelineWorker(dialog.options, parent=self))
        self.worker.progress.connect(self.set_process_stage)
        self.worker.preview_ready.connect(self.processing_preview.set_data)
        self.worker.log.connect(self.log_box.appendPlainText)
        if batch:
            self.worker.item_changed.connect(self.batch_item_changed)
            self.worker.batch_finished.connect(self.batch_completed)
        else:
            self.worker.completed.connect(self.pipeline_completed)
        self.worker.failed.connect(self.batch_failed if batch else self.pipeline_failed)
        self.worker.cancelled.connect(self.pipeline_cancelled)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def show_batch_results(self):
        if self.batch_dialog is not None:
            self.batch_dialog.show();self.batch_dialog.raise_();self.batch_dialog.activateWindow()

    def batch_item_changed(self, index, row):
        if self.batch_dialog is None: return
        self.batch_dialog.update_item(index,row)
        if row['status']=='running':
            self.case_name.setText(f"[{index+1}/{len(self.batch_dialog.rows)}] {Path(row['source']).name}")
            self.processing_preview.begin()
        self.progress_bar.setValue(sum(r['status'] not in ('pending','running','not_started') for r in self.batch_dialog.rows))

    def batch_completed(self, report, payload):
        if payload is not None: self.pipeline_completed(payload)
        else: self.stop_processing_preview()
        self.batch_dialog.finish(report)
        self.progress_bar.setRange(0,len(report['cases']))
        self.progress_bar.setValue(sum(r['status'] not in ('pending','running','not_started') for r in report['cases']))
        self.set_process_stage(self.batch_dialog.summary.text())
        self.current_results_dir=report['report_dir']
        self.open_results_button.setEnabled(True)
        self.open_results_button.setToolTip(report['report_dir'])
        self.result_info.setText('Batch reports: '+report['report_dir']+' · use Batch queue / results to open a case.')
        self.show_batch_results()

    def batch_failed(self, message):
        self.pipeline_failed(message)
        if self.batch_dialog is not None:
            for index,row in enumerate(self.batch_dialog.rows):
                if row['status'] in ('pending','running'):
                    row=dict(row,status='failed' if row['status']=='running' else 'not_started',error=message)
                    self.batch_dialog.update_item(index,row)
            self.batch_dialog.summary.setText('Batch stopped · see details/log')
            self.batch_dialog.set_running(False)
            self.show_batch_results()

    def open_batch_case(self, outputs):
        if self.worker is not None and self.worker.isRunning():return
        self.batch_dialog.hide();self.batch_dialog.set_running(True)
        self.set_busy(True)
        self.statusBar().showMessage('Loading selected prepared case…')
        self.worker=PreparedCaseLoader(outputs,parent=self)
        self.worker.completed.connect(self.pipeline_completed)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.finished.connect(lambda:self.batch_dialog.set_running(False))
        self.worker.start()

    def set_process_stage(self, message):
        self.process_status.setText(message)
        self.processing_preview.set_stage(message)
        self.statusBar().showMessage(message)

    def cancel_pipeline(self):
        if isinstance(self.worker, AnomalyWorker) and self.worker.isRunning():
            self.worker.cancel_event.set()
            self.cancel_process.setEnabled(False)
            self.process_status.setText('Stopping anomaly inference…')
            return
        if isinstance(self.worker, PipelineWorker) and self.worker.isRunning():
            self.worker.cancel_event.set()
            self.cancel_process.setEnabled(False)
            self.set_process_stage('Stopping segmentation; preparation finishes safely if already started…')

    def pipeline_completed(self, result):
        self.stop_processing_preview()
        outputs = result['outputs']
        self.set_volume(result['image'], result['array'], Path(outputs['normalized_output']).name, native_image=result.get('native_image'))
        self.source_ct_path=outputs['normalized_output']
        self.case_directory=outputs['run_dir']
        self.set_mask(result['mask'], Path(outputs['mask_output']).name, native_mask=result.get('native_mask'))
        if result.get('heart_parts'):
            self.set_anatomy(result['heart_parts'],native_images=result.get('native_heart_parts'))
        self.progress_bar.setRange(0,1)
        self.progress_bar.setValue(1)
        actions = list(outputs.get('steps', {}).values())
        if actions and all(action == 'reused' for action in actions):
            self.set_process_stage('Completed — all selected outputs reused')
        elif 'reused' in actions:
            self.set_process_stage('Completed — existing outputs reused; missing results generated')
        else:
            self.set_process_stage('Completed — prepared CT and masks loaded')
        self.current_results_dir = outputs['run_dir']
        self.open_results_button.setEnabled(True)
        self.open_results_button.setToolTip(self.current_results_dir)
        self.result_info.setText('Saved results: ' + self.current_results_dir)
        effusion = outputs.get('pericardial_effusion')
        if effusion:
            status = ('No effusion voxels predicted; empty masks saved.' if not effusion['raw_voxels'] else
                      f"Effusion voxels: {effusion['raw_voxels']} original / {effusion['prepared_voxels']} prepared.")
            self.result_info.setText('Saved results: ' + self.current_results_dir + '\n' + status +
                                     '\nPrepared effusion mask: ' + effusion['prepared_output'])
        if outputs.get('heartchambers_highres'):
            path = str(Path(next(iter(outputs['heartchambers_highres'].values()))['prepared_output']).parent)
            self.result_info.setText(self.result_info.full_text + '\nHeart parts loaded · prepared masks: ' + path)

    def choose_anatomy(self):
        if self.image is None or (self.worker is not None and self.worker.isRunning()): return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'Select heartchambers_highres masks folder', '')
        if not folder: return
        cases = mask_cases(folder)
        selected = None
        if len(cases) > 1:
            selected, accepted = QtWidgets.QInputDialog.getItem(
                self, 'Select CT scan', 'This folder contains several scans. Import masks for:', cases, 0, False)
            if not accepted: return
        self.set_busy(True)
        self.statusBar().showMessage('Loading and aligning heart-part masks…')
        self.worker = AnatomyLoader(folder, self.image, self, scan_stem=selected)
        self.worker.loaded.connect(self.loaded_anatomy)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def loaded_anatomy(self, arrays):
        self.set_anatomy(arrays,native_images=self.worker.native_images)

    def set_anatomy(self, arrays, native_images=None):
        if any(a.shape != self.array.shape or not np.isin(a, (0, 1)).all() for a in arrays.values()):
            raise ValueError('Anatomy masks must be binary and aligned to the loaded CT.')
        self.native_heart_parts = {key:sitk.Image(value) for key,value in (native_images or {}).items()}
        # Older scenes store only display arrays. They are usable for inference
        # only when the display and native grids are exactly the same.
        if native_images is None and same_grid(self.image,self.native_image):
            for key,array in arrays.items():
                native=sitk.GetImageFromArray(array.astype(np.uint8));native.CopyInformation(self.native_image)
                self.native_heart_parts[key]=native
        try:
            validate_heart_images(self.native_heart_parts,self.native_image)
            self.anomaly_mask_error=''
        except ValueError as exc:self.anomaly_mask_error=str(exc)
        self.anatomy_state.set_layers(arrays)
        if hasattr(self,'inspector'):self.inspector.select('anatomy')
        self.anatomy_section.set_expanded(bool(arrays))
        self.volume_view.anatomy_section.set_expanded(bool(arrays))
        self.statusBar().showMessage(f'{len(arrays)} colored anatomy layers loaded · Heart parts & effusion settings')

    def pipeline_failed(self, message):
        self.stop_processing_preview()
        self.log_toggle.setChecked(True)
        self.log_box.appendPlainText('ERROR: ' + message)
        self.set_process_stage('Processing failed — see log')
        self.progress_bar.setRange(0,1)
        self.progress_bar.setValue(0)
        QtWidgets.QMessageBox.critical(self, 'Processing failed', message)

    def pipeline_cancelled(self, message):
        self.stop_processing_preview()
        self.log_box.appendPlainText(message)
        self.set_process_stage('Cancelled — partial results retained')
        self.progress_bar.setRange(0,1)
        self.progress_bar.setValue(0)

    def choose_anomaly(self):
        if not self.prepared_input_eligible:return
        if self.worker is not None and self.worker.isRunning():return
        project=Path(__file__).resolve().parents[1]
        output_root=anomaly_root(self.source_ct_path,self.case_directory,self.case_name.full_text,project)
        settings=QtCore.QSettings('Semesterarbeit','HeartCTViewer')
        roots=[output_root,project/'Interface_Results/anomaly']
        legacy=settings.value('anomaly/output_root','')
        if legacy:roots.append(Path(str(legacy)))
        if self.current_results_dir:roots.append(Path(self.current_results_dir))
        self.set_busy(True)
        self.statusBar().showMessage('Finding previous anomaly runs for this CT…')
        worker=HistoryWorker(roots,self.native_image,self.case_name.full_text,self)
        self.worker=worker
        def finished():
            self.load_finished()
            if worker.error:self.show_error(worker.error);return
            self.present_anomaly_history(worker.rows,output_root)
        worker.finished.connect(finished);worker.start()

    def present_anomaly_history(self,rows,output_root):
        can_run=self.native_mask is not None and not self.anomaly_mask_error
        reason=self.anomaly_mask_error if self.native_mask is not None else 'Import the matching pericardium and seven prepared heart masks.'
        history=RunHistoryDialog(rows,output_root,can_run,reason,self)
        if history.exec()!=QtWidgets.QDialog.DialogCode.Accepted:return
        if history.action=='view':
            self.open_anomaly_run(history.run_dir);return
        dialog = AnomalyDialog(self,output_root=output_root)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:return
        self.start_anomaly(dialog.options)

    def open_anomaly_run(self,path):
        if self.worker is not None and self.worker.isRunning():return
        self.set_busy(True);self.statusBar().showMessage('Loading saved anomaly run…')
        self.worker=SavedRunLoader(path,self.native_image,self.image,self)
        self.worker.completed.connect(self.anomaly_completed)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def start_anomaly(self,options):
        if not self.prepared_input_eligible or self.native_mask is None or self.anomaly_mask_error:return
        if self.worker is not None and self.worker.isRunning():return
        self.processing_panel.show()
        self.log_box.clear()
        self.log_toggle.setChecked(False)
        self.progress_bar.setRange(0,0)
        self.process_status.setText('Starting frozen-model anomaly detection…')
        self.set_busy(True)
        self.cancel_process.setEnabled(True)
        self.anomaly_preview.begin(self.native_heart_parts,options)
        self.viewer_stack.setCurrentWidget(self.anomaly_preview);self.sidebar.hide()
        # The waiting page has its own progress; keep log/cancel controls pinned.
        self.progress_bar.hide();self.result_info.hide();self.run_anomaly_after_prepare.hide()
        self.worker = AnomalyWorker(options,self.native_image,self.native_mask,
                                    self.case_name.full_text,self.image,self,heart_masks=self.native_heart_parts)
        self.worker.created.connect(self.anomaly_created)
        self.worker.progress.connect(self.anomaly_progress)
        self.worker.log.connect(self.log_box.appendPlainText)
        self.worker.completed.connect(self.anomaly_completed)
        self.worker.failed.connect(self.anomaly_failed)
        self.worker.cancelled.connect(self.anomaly_cancelled)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def anomaly_created(self,path):
        self.current_results_dir=path
        self.open_results_button.setEnabled(True)
        self.open_results_button.setToolTip(path)
        self.result_info.setText('Anomaly results: '+path)

    def anomaly_progress(self,payload):
        self.anomaly_preview.update_progress(payload)
        stage=str(payload.get('stage','Running anomaly inference'))
        self.process_status.setText(stage)
        self.statusBar().showMessage(stage)
        total=int(payload.get('total',0))
        self.progress_bar.setRange(0,max(0,total))
        if total:self.progress_bar.setValue(int(payload.get('done',0)))

    def stop_anomaly_preview(self):
        if not self.anomaly_preview.active:return
        self.anomaly_preview.stop()
        self.viewer_stack.setCurrentIndex(0);self.sidebar.show()
        self.progress_bar.show();self.result_info.show();self.run_anomaly_after_prepare.show()

    def anomaly_completed(self,result):
        self.stop_anomaly_preview()
        self.anomaly_run_metadata=result['report']
        self.sync_case_badge()
        self.anomaly_maps=result['maps']
        self.anomaly_reconstructions=result['reconstructions']
        self.anomaly_map_choice.setCurrentIndex(0)
        self.set_reconstruction(result['reconstruction'],'Diffusion mean reconstruction',result['reconstruction_metadata'],run_metadata=self.anomaly_run_metadata)
        self.set_error_map(result['error'],'Diffusion mean absolute error',result['error_metadata'])
        self.tabs.setCurrentIndex(0)
        self.case_state.setText('Frozen-model error map')
        report=result['report']
        model_kind='Mask-conditioned diffusion · 7 heart masks' if report.get('conditioning_method')=='channel_concatenation' else 'Diffusion (earlier model)'
        model_note=f'{model_kind} · epoch {report.get("epoch","unknown")} · {run_summary(report)}'
        self.current_results_dir=result['run_dir']
        self.open_results_button.setEnabled(True);self.open_results_button.setToolTip(result['run_dir'])
        self.processing_panel.show()
        self.result_info.setText('Anomaly results: '+result['run_dir']+'\n'+model_note)
        self.log_box.appendPlainText(model_note)
        self.anomaly_section.set_expanded(True)
        self.progress_bar.setRange(0,1);self.progress_bar.setValue(1)
        self.process_status.setText('Run loaded — '+run_summary(report))
        self.statusBar().showMessage('Reconstruction and error maps loaded • '+run_summary(report))

    def anomaly_failed(self,message):
        self.stop_anomaly_preview()
        self.progress_bar.setRange(0,1);self.progress_bar.setValue(0)
        self.log_toggle.setChecked(True)
        self.log_box.appendPlainText('ERROR: '+message)
        self.process_status.setText('Anomaly inference failed — see log')
        QtWidgets.QMessageBox.critical(self,'Anomaly inference failed',message)

    def anomaly_cancelled(self,message):
        self.stop_anomaly_preview()
        self.progress_bar.setRange(0,1);self.progress_bar.setValue(0)
        self.log_box.appendPlainText(message)
        self.process_status.setText('Anomaly inference cancelled — partial results retained')

    def load_anomaly_map(self,index):
        keys=['error','error_pericardium','ae_error','variability']
        path=self.anomaly_maps.get(keys[index])
        if not path or (self.worker is not None and self.worker.isRunning()):return
        self.set_busy(True)
        reconstruction=self.anomaly_reconstructions['ae_reconstruction' if index==2 else 'reconstruction']
        self.worker=AnomalyMapLoader(path,reconstruction,self.image,self)
        self.worker.loaded.connect(self.anomaly_selection_loaded)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def anomaly_selection_loaded(self,result):
        self.set_reconstruction(result['reconstruction'],'Matching reconstruction',result['reconstruction_metadata'],
                                run_metadata=self.anomaly_run_metadata,baseline=self.anomaly_map_choice.currentIndex()==2)
        self.set_error_map(result['error'],result['name'],result['error_metadata'])
        self.tabs.setCurrentIndex(0)

    def choose_nifti(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Select volume', '', 'NIfTI (*.nii *.nii.gz)')
        if path:
            self.start_load(path=path)

    def choose_dicom(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'Select folder directly containing DICOM files')
        if not folder:
            return
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(folder) or []
                candidates = []
                for uid in ids:
                    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder, uid)
                    header = sitk.ImageFileReader()
                    header.SetFileName(files[0])
                    header.ReadImageInformation()
                    def tag(key):
                        return header.GetMetaData(key).strip() if header.HasMetaDataKey(key) else ''
                    if tag('0008|0060') != 'CT':
                        continue
                    label = f'{len(candidates)+1}. {tag("0008|103e") or "CT series"} | {len(files)} files | {uid[-16:]}'
                    candidates.append((label, list(files)))
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            if not candidates:
                raise ValueError('No CT series found. Choose the folder containing the CT DICOM files directly. Nested folders are not scanned.')
            labels = [item[0] for item in candidates]
            choice, ok = QtWidgets.QInputDialog.getItem(self, 'Choose CT series', 'Series:', labels, 0, False)
            if ok:
                self.start_load(path=folder, files=candidates[labels.index(choice)][1])
        except Exception as exc:
            self.show_error(str(exc))

    def choose_scalar(self,kind):
        if self.image is None or (self.worker is not None and self.worker.isRunning()):return
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'Select '+kind+' NIfTI','','NIfTI (*.nii *.nii.gz)')
        if not path:return
        self.set_busy(True)
        self.statusBar().showMessage('Loading '+kind+' and aligning physical coordinates…')
        self.worker=ScalarLoader(path,self.image,kind,self)
        self.worker.loaded.connect(self.set_error_map if kind=='error' else self.set_reconstruction)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def set_error_map(self,array,name,metadata):
        self.error_state.set_map(array,name,metadata)
        if hasattr(self,'inspector'):self.inspector.select('error')
        self.heatmap_section.set_expanded(True)
        self.volume_view.heatmap_section.set_expanded(True)
        self.remove_error.setEnabled(True)
        self.volume_view.density.setValue(15)
        self.case_state.setText('CT + reconstruction error')
        self.statusBar().showMessage('Error map loaded • Adjust threshold, color maximum and opacity • 3D shares the same error range')

    def clear_error(self):
        self.error_state.reset(self.array)
        self.heatmap_section.set_expanded(False)
        self.volume_view.heatmap_section.set_expanded(False)
        self.error_state.set_mask(self.mask_array)
        self.remove_error.setEnabled(False)
        self.case_state.setText('CT volume')

    def set_reconstruction(self,array,name,metadata,run_metadata=None,baseline=False):
        self.reconstruction=array
        self.comparison_run_metadata=dict(run_metadata or {})
        self.comparison_baseline=bool(baseline)
        self.comparison.run_info.setText(run_summary(self.comparison_run_metadata,baseline))
        self.reconstruction_section.set_expanded(True)
        self.comparison.set_data(self.array,array,self.image.GetSpacing(),self.image.GetOrigin())
        self.comparison.set_window(self.level.value(),self.width.value())
        self.tabs.setTabEnabled(2,True)
        self.tabs.setTabToolTip(2,name)
        self.tabs.setCurrentIndex(2)
        self.statusBar().showMessage('Reconstruction loaded • Slice navigation is linked across the three comparison panels')

    def choose_mask(self):
        if self.image is None or (self.worker is not None and self.worker.isRunning()):
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Select binary pericardium mask', '', 'NIfTI mask (*.nii *.nii.gz)')
        if not path:
            return
        self.set_busy(True)
        self.statusBar().showMessage('Loading mask and aligning to CT display grid…')
        self.worker = MaskLoader(path, self.image, parent=self)
        self.worker.loaded.connect(self.loaded_native_mask)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def loaded_native_mask(self,array,name):
        self.set_mask(array,name,native_mask=self.worker.native_mask)

    def set_mask(self, array, name, native_mask=None):
        if native_mask is None:
            native_mask=sitk.GetImageFromArray(array.astype(np.uint8));native_mask.CopyInformation(self.image)
        self.native_mask=sitk.Image(native_mask)
        self.mask_array = array
        self.mask_section.set_expanded(True)
        self.error_state.set_mask(array)
        self.volume_view.set_mask(array)
        self.show_mask.setChecked(True)
        for view in self.views:
            view.set_mask(array)
        self.update_mask_style()
        self.mask_info.setText(name)
        self.center_on_mask()
        self.statusBar().showMessage('Mask loaded • Inspect alignment in all three views')
        if hasattr(self,'inspector'):self.inspector.select('mask');self.inspector.sync()

    def update_mask_style(self, *_):
        self.opacity_label.setText(f'{self.opacity.value()}%')
        for view in self.views:
            view.set_mask_style(self.show_mask.isChecked(), self.opacity.value()/100)

    def center_on_mask(self):
        if self.mask_array is None:
            return
        # Use per-axis occupancy to avoid allocating coordinates for every voxel.
        for axis, view in enumerate(self.views):
            occupied = np.flatnonzero(np.any(self.mask_array, axis=tuple(a for a in range(3) if a != axis)))
            view.slider.setValue(int((occupied[0]+occupied[-1])//2))

    def clear_mask(self):
        self.native_mask = None
        self.mask_array = None
        self.error_state.set_mask(None)
        self.volume_view.set_mask(None)
        for view in self.views:
            view.set_mask(None)
        self.mask_info.setText('No mask loaded')
        self.mask_section.set_expanded(False)
        self.set_busy(False)

    def set_busy(self, busy):
        self.ui_busy=busy
        self.load_scene_action.setEnabled(not busy)
        self.save_scene_action.setEnabled(not busy and self.image is not None)
        self.save_scene_as_action.setEnabled(not busy and self.image is not None)
        self.home_button.setEnabled(not busy)
        for card in self.home_cards:
            card.setEnabled(not busy)
        for button in (self.open_nii, self.open_dicom, self.demo, self.process_ct):
            button.setEnabled(not busy)
        self.import_mask.setEnabled(not busy and self.image is not None)
        self.import_error.setEnabled(not busy and self.image is not None)
        self.import_reconstruction.setEnabled(not busy and self.image is not None)
        self.anatomy_controls.import_button.setEnabled(not busy and self.image is not None)
        self.volume_view.anatomy_controls.import_button.setEnabled(not busy and self.image is not None)
        self.remove_error.setEnabled(not busy and self.error_state.array is not None)
        ready=self.prepared_input_eligible and self.native_mask is not None and not self.anomaly_mask_error
        self.anomaly_button.setEnabled(bool(not busy and self.prepared_input_eligible))
        self.run_anomaly_after_prepare.setEnabled(bool(not busy and self.prepared_input_eligible))
        self.anomaly_map_choice.setEnabled(not busy and bool(self.anomaly_maps))
        self.anomaly_hint.setText('Ready · prepared CT, pericardium and 7/7 heart masks · new mask-conditioned model.' if ready else
            ('Prepare or open a normalized 208³ CT at 1 mm and import its pericardium mask.'
             if not self.prepared_input_eligible or self.native_mask is None else self.anomaly_mask_error))
        self.anomaly_button.setToolTip('View saved runs, or start a new run. '+self.anomaly_hint.text())
        self.run_anomaly_after_prepare.setToolTip(self.anomaly_button.toolTip())
        if hasattr(self,'inspector'):self.inspector.sync()
        for control in (self.show_mask, self.opacity, self.center_mask, self.remove_mask):
            control.setEnabled(not busy and self.mask_array is not None)

    def start_load(self, **kwargs):
        self.stack.setCurrentIndex(1)
        self.statusBar().show()
        if self.worker is not None and self.worker.isRunning():
            return
        self.set_busy(True)
        self.statusBar().showMessage('Loading and orienting volume…')
        self.worker = Loader(parent=self, **kwargs)
        self.worker.loaded.connect(self.loaded_native_volume)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.load_finished)
        self.worker.start()

    def load_finished(self):
        self.set_busy(False)
        self.cancel_process.setEnabled(False)

    def show_error(self, message):
        self.statusBar().showMessage('Load failed')
        QtWidgets.QMessageBox.critical(self, 'Unable to load image', message)

    def loaded_native_volume(self,image,array,name):
        self.set_volume(image,array,name,native_image=self.worker.native_image)
        if self.worker.path and Path(self.worker.path).is_file():self.source_ct_path=str(Path(self.worker.path).resolve())

    def set_volume(self, image, array, name, native_image=None):
        self.stop_anomaly_preview()
        if self.scene_cache is not None:
            self.scene_cache.cleanup()
            self.scene_cache=None
        self.scene_path=None
        self.source_ct_path=self.case_directory=None
        self.anomaly_run_metadata={};self.comparison_run_metadata={};self.comparison_baseline=False
        self.run_badge.hide()
        self.comparison.run_info.setText('Noise timestep: unknown · imported reconstruction')
        self.native_image=sitk.Image(native_image if native_image is not None else image)
        self.native_mask=None
        self.native_heart_parts={}
        self.anomaly_mask_error='Prepare or import all seven heart masks.'
        values=sitk.GetArrayViewFromImage(self.native_image)
        self.prepared_input_eligible=(self.native_image.GetSize()==(208,208,208)
            and np.allclose(self.native_image.GetSpacing(),(1,1,1),rtol=0,atol=1e-5)
            and np.isfinite(values).all() and values.min()>=0 and values.max()<=1 and values.max()>values.min())
        self.anomaly_maps={}
        self.anomaly_reconstructions={}
        self.anomaly_map_choice.setEnabled(False)
        self.image, self.array = image, array
        self.volume_view.set_volume(image,array)
        self.anatomy_state.reset(image.GetSpacing())
        self.anatomy_section.set_expanded(False)
        self.volume_view.anatomy_section.set_expanded(False)
        self.error_state.reset(array)
        for group in (self.heatmap_section,self.mask_section,self.reconstruction_section):
            group.set_expanded(False)
        self.reconstruction=None
        self.comparison.ct=self.comparison.reconstruction=None
        for view in self.comparison.views:
            view.end_drag()
            view.home_limits=None
            view.array=None
            view.ax.clear()
            view.artist=view.error_artist=None
            view.position.setText('')
            view.canvas.draw_idle()
        self.tabs.setTabEnabled(2,False)
        self.remove_error.setEnabled(False)
        self.mask_array = None
        self.mask_info.setText('No mask loaded')
        spacing = image.GetSpacing()
        self.show_ct_2d.blockSignals(True)
        self.show_ct_2d.setChecked(True)
        self.show_ct_2d.blockSignals(False)
        self.comparison.views[2].ct_visible=True
        for view in self.views:
            view.ct_visible=True
            view.set_volume(array, spacing, image.GetOrigin())
        normalized = array.min() >= 0 and array.max() <= 1.01
        self.preset.setCurrentIndex(3 if normalized else 0)
        self.set_preset(self.preset.currentIndex())
        self.case_name.setText(name)
        self.resume_caption.setText(name)
        self.resume_bar.show()
        self.case_state.setText('Normalized · 0–1' if normalized else 'CT intensities')
        dimensions = ' × '.join(str(v) for v in image.GetSize())
        physical = ' × '.join(f'{v:.2f}' for v in spacing)
        self.info.setText(f'{dimensions} voxels   ·   {physical} mm spacing   ·   Radiological orientation')
        self.stack.setCurrentIndex(1)
        self.statusBar().show()
        self.statusBar().showMessage('Loaded • Radiological display • R/L/A/P/S/I refer to physical orientation')
        if hasattr(self,'inspector'):self.inspector.select('ct');self.inspector.sync()

    def set_preset(self, index):
        level, width = [(40,350),(-600,1500),(400,1800),(0.5,1.0)][index]
        self.level.blockSignals(True)
        self.width.blockSignals(True)
        self.level.setValue(level)
        self.width.setValue(width)
        self.level.blockSignals(False)
        self.width.blockSignals(False)
        self.update_window()

    def update_window(self, *_):
        for view in self.views:
            view.set_window(self.level.value(), self.width.value())
        self.comparison.set_window(self.level.value(),self.width.value())

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.statusBar().showMessage('Please wait for the current task to finish (or cancel processing) before closing.')
            event.ignore()
        else:
            self.anomaly_preview.stop(wait=True)
            self.processing_preview.stop()
            self.volume_view.shutdown()
            if self.scene_cache is not None:self.scene_cache.cleanup()
            event.accept()


