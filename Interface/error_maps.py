"""Aligned scalar overlays and shared reconstruction-error display controls."""
import numpy as np
import SimpleITK as sitk
from matplotlib import colormaps
from PySide6 import QtCore,QtGui,QtWidgets
from ui_theme import CompactSpinBox, SafeComboBox, fold, label,field,percentage,SlimSlider,ElidedLabel

from palettes import (CMAPS,DEFAULT_STOPS,sample_palette,validate_palette,PaletteButton,
                      GradientEditor,ReadableSpinBox,palette_presets,save_palette_preset,gradient_pixmap)
import copy
from display_updates import affects, slice_array, stops_key, OverlayCache


def brighten(rgb,gain=1.):
    """Bounded exposure adjustment; gain=1 preserves the palette exactly."""
    return 1.-np.power(1.-np.clip(np.asarray(rgb),0.,1.),gain)


def align_scalar(image,reference,kind='error'):
    if image.GetDimension()!=3 or image.GetNumberOfComponentsPerPixel()!=1:
        raise ValueError('Select a scalar 3D NIfTI image.')
    source=sitk.GetArrayViewFromImage(image)
    if not np.isfinite(source).all():
        raise ValueError('The selected image contains NaN or infinite values.')
    signed=kind=='error' and bool(np.any(source<0))
    image=sitk.Cast(sitk.Abs(image) if signed else image,sitk.sitkFloat32)
    same=(image.GetSize()==reference.GetSize() and
          np.allclose(image.GetSpacing(),reference.GetSpacing(),atol=1e-5,rtol=0) and
          np.allclose(image.GetOrigin(),reference.GetOrigin(),atol=1e-5,rtol=0) and
          np.allclose(image.GetDirection(),reference.GetDirection(),atol=1e-5,rtol=0))
    fraction=1.
    if not same:
        coverage=sitk.Image(image.GetSize(),sitk.sitkUInt8)
        coverage.CopyInformation(image)
        coverage=coverage+1
        coverage=sitk.Resample(coverage,reference,sitk.Transform(3,sitk.sitkIdentity),
                               sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
        fraction=float(np.count_nonzero(sitk.GetArrayViewFromImage(coverage)))/np.prod(reference.GetSize())
        if fraction==0:
            raise ValueError('The image does not overlap the loaded CT in physical coordinates. Check the case and NIfTI geometry.')
        image=sitk.Resample(image,reference,sitk.Transform(3,sitk.sitkIdentity),
                            sitk.sitkLinear,0,sitk.sitkFloat32)
    return sitk.GetArrayFromImage(image),dict(resampled=not same,coverage=fraction,signed=signed)


class ScalarLoader(QtCore.QThread):
    loaded=QtCore.Signal(object,str,object)
    failed=QtCore.Signal(str)
    def __init__(self,path,reference,kind,parent=None):
        super().__init__(parent)
        self.path,self.reference,self.kind=path,reference,kind
    def run(self):
        try:
            from pathlib import Path
            values,metadata=align_scalar(sitk.ReadImage(self.path),self.reference,self.kind)
            self.loaded.emit(values,Path(self.path).name,metadata)
        except Exception as exc:
            self.failed.emit(str(exc))


class ErrorState(QtCore.QObject):
    changed=QtCore.Signal(str)
    def __init__(self,parent=None):
        super().__init__(parent)
        self.array=self.ct=self.mask=self.display_array=None
        self.name='No error map loaded'
        self.metadata={}
        self.roi='Whole volume'
        self.cmap='Inferno'
        self.custom_stops=copy.deepcopy(DEFAULT_STOPS)
        self.reverse=False
        self.low_alpha=.15
        self.low,self.high,self.gamma=0.,1.,1.
        self.opacity2d,self.opacity3d=.65,.40
        self.brightness3d=1.
        self.visible2d=self.visible3d=True
        self.maximum=1.
        self._slice_cache=OverlayCache()
        self.changed.connect(self._invalidate_slices)
    def _invalidate_slices(self,reason):
        if reason in ('data','roi'):
            self._slice_cache.clear()

    def slice_style_key(self):
        return (self.low,self.high,self.gamma,self.opacity2d,self.low_alpha,
                self.cmap,self.reverse,stops_key(self.custom_stops))

    def slice_rgba(self,plane,index):
        key=(id(self.display_array),plane,index,self.slice_style_key())
        cached=self._slice_cache.get(key)
        if cached is not None:return cached
        rgba=self.rgba(slice_array(self.display_array,plane,index))
        return self._slice_cache.put(key,rgba)

    def reset(self,ct):
        self.array=self.display_array=None
        self.ct,self.mask=ct,None
        self.name='No error map loaded'
        self.metadata={}
        self.roi='CT foreground (>0)' if ct.min()>=0 and ct.max()<=1.01 else 'Whole volume'
        self.low,self.high,self.maximum=0.,1.,1.
        self.changed.emit('data')
    def set_map(self,array,name,metadata):
        self.array=np.asarray(array,dtype=np.float32)
        self.name,self.metadata=name,metadata
        self.maximum=max(float(self.array.max()),1e-6)
        self.visible2d=self.visible3d=True
        self.refresh_support()
        self.blockSignals(True)
        self.auto_contrast(75)
        self.blockSignals(False)
        self.changed.emit('data')
    def set_mask(self,mask):
        self.mask=mask
        if self.roi=='Pericardium mask' and mask is None:
            self.roi='Whole volume'
        self.refresh_support()
        self.changed.emit('roi')
    def refresh_support(self):
        if self.array is None:
            self.display_array=None
        elif self.roi=='CT foreground (>0)':
            self.display_array=np.where(self.ct>0,self.array,0).astype(np.float32)
        elif self.roi=='Pericardium mask' and self.mask is not None:
            self.display_array=np.where(self.mask>0,self.array,0).astype(np.float32)
        else:
            self.display_array=self.array
    def set_roi(self,value):
        if value==self.roi:return
        self.roi=value
        self.refresh_support()
        self.changed.emit('roi')
    def auto_contrast(self,percentile=75):
        if self.display_array is None:return
        values=self.display_array[self.display_array>0]
        if values.size:
            # Only the initial display window uses percentiles; stored scores are unchanged.
            sample=values[::max(1,values.size//250000)]
            self.low=float(np.percentile(sample,percentile))
            self.high=float(np.percentile(sample,99.5 if percentile<90 else 99.9))
            if self.high<=self.low:
                self.low=0.
                self.high=max(float(sample.max()),1e-6)
        else:self.low,self.high=0.,max(self.maximum,1e-6)
        self.changed.emit('style')
    def update(self,key,value):
        if key=='low':value=min(float(value),self.high-max(1e-8,self.maximum*1e-7))
        if key=='high':value=max(float(value),self.low+max(1e-8,self.maximum*1e-7))
        if getattr(self,key)==value:return
        setattr(self,key,value)
        mode='2d' if key in ('opacity2d','visible2d') else '3d' if key in ('opacity3d','visible3d','brightness3d') else None
        self.changed.emit('style:'+mode if mode else 'style')
    def rgba(self,values,opacity=None):
        t=np.clip((np.asarray(values)-self.low)/max(self.high-self.low,1e-8),0,1)**self.gamma
        rgba=np.asarray(self.sample_colors(t),dtype=np.float32)
        rgba[...,3]=(self.opacity2d if opacity is None else opacity)*(self.low_alpha+(1-self.low_alpha)*t)
        rgba[...,3][(np.asarray(values)<=self.low)|(np.asarray(values)<=0)]=0
        return rgba

    def sample_colors(self,t):
        return sample_palette(self.cmap,t,self.custom_stops,self.reverse)

    def palette_settings(self):
        return validate_palette(dict(cmap=self.cmap,custom_stops=self.custom_stops,reverse=self.reverse,low_alpha=self.low_alpha))

    def apply_palette(self,settings):
        for key,value in validate_palette(settings).items():setattr(self,key,value)
        self.changed.emit('style')


class ErrorControls(QtWidgets.QWidget):
    def __init__(self,state,dimension='2d',parent=None):
        super().__init__(parent)
        self.state,self.dimension=state,dimension;self.syncing=False
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0);layout.setSpacing(10)
        self.name=ElidedLabel('No error map loaded');self.name.setObjectName('subtle');layout.addWidget(self.name)
        # Kept as the shared visibility controller; the layer eye is its visible UI.
        self.visible=QtWidgets.QCheckBox('Show error heatmap',self);self.visible.setChecked(True)
        self.visible.toggled.connect(lambda v:self.change('visible'+dimension,v));self.visible.hide()
        self.opacity=SlimSlider(QtCore.Qt.Orientation.Horizontal);self.opacity.setRange(0,100)
        self.opacity_number=ReadableSpinBox();self.opacity_number.setDecimals(0);self.opacity_number.setRange(0,100);self.opacity_number.setSuffix('%')
        self.add_numeric(layout,'Opacity',self.opacity_number,self.opacity)
        self.opacity.valueChanged.connect(lambda v:self.change('opacity'+dimension,v/100))
        self.opacity_number.valueChanged.connect(lambda v:self.change('opacity'+dimension,v/100))
        if dimension=='3d':
            self.brightness=SlimSlider(QtCore.Qt.Orientation.Horizontal);self.brightness.setRange(25,400)
            self.brightness_number=ReadableSpinBox();self.brightness_number.setDecimals(0);self.brightness_number.setRange(25,400);self.brightness_number.setSuffix('%')
            self.add_numeric(layout,'Brightness',self.brightness_number,self.brightness)
            self.brightness.valueChanged.connect(lambda v:self.change('brightness3d',v/100))
            self.brightness_number.valueChanged.connect(lambda v:self.change('brightness3d',v/100))
        self.threshold,self.upper=ReadableSpinBox(),ReadableSpinBox()
        for control in (self.threshold,self.upper):control.setRange(0,1000000);control.setSingleStep(.001)
        self.threshold.valueChanged.connect(lambda v:self.change('low',v))
        self.upper.valueChanged.connect(lambda v:self.change('high',v))
        self.threshold_slider=SlimSlider(QtCore.Qt.Orientation.Horizontal);self.threshold_slider.setRange(0,1000)
        self.threshold_slider.valueChanged.connect(lambda v:self.change('low',v/1000*max(self.state.high,1e-8)))
        self.upper_slider=SlimSlider(QtCore.Qt.Orientation.Horizontal);self.upper_slider.setRange(0,1000)
        self.upper_slider.valueChanged.connect(lambda v:self.change('high',v/1000*max(self.state.maximum,self.state.high,1e-8)))
        self.add_numeric(layout,'Error threshold',self.threshold,self.threshold_slider)
        self.add_numeric(layout,'Color maximum',self.upper,self.upper_slider)
        palette_header=QtWidgets.QHBoxLayout();self.palette_label=label('Palette','fieldLabel');palette_header.addWidget(self.palette_label,1);layout.addLayout(palette_header)
        swatches=QtWidgets.QHBoxLayout();swatches.setSpacing(3);layout.addLayout(swatches)
        self.palette_buttons={}
        for name in ('Inferno','Viridis','Cyan','Custom'):
            button=PaletteButton(name);self.palette_buttons[name]=button;swatches.addWidget(button,1)
            button.clicked.connect(lambda checked=False,n=name:self.choose_palette(n))
        self.colormap=SafeComboBox(self);self.colormap.addItems(list(CMAPS));self.colormap.hide()
        self.colormap.currentTextChanged.connect(lambda v:self.change('cmap',v))
        more=QtWidgets.QToolButton();self.more_palettes=more;more.setText('More');more.setObjectName('smallTool');more.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu=QtWidgets.QMenu(more)
        for name in ('Cividis','Turbo','Magma'):menu.addAction(name,lambda checked=False,n=name:self.choose_palette(n))
        more.setMenu(menu);palette_header.addWidget(more)
        layout.addWidget(label('Region','fieldLabel'))
        row=QtWidgets.QHBoxLayout();row.setSpacing(0);layout.addLayout(row)
        self.region_buttons={}
        for text,value in [('Whole CT','Whole volume'),('Foreground','CT foreground (>0)'),('Mask','Pericardium mask')]:
            button=QtWidgets.QPushButton(text);button.setCheckable(True);button.setObjectName('segmentButton')
            button.clicked.connect(lambda checked=False,v=value:self.change_roi(v))
            row.addWidget(button,1);self.region_buttons[value]=button
        self.roi=SafeComboBox(self);self.roi.addItems(list(self.region_buttons));self.roi.hide()
        self.roi.currentTextChanged.connect(self.change_roi)
        presets=QtWidgets.QHBoxLayout()
        auto=QtWidgets.QPushButton('Auto range');auto.clicked.connect(lambda:state.auto_contrast(75));presets.addWidget(auto)
        hotspots=QtWidgets.QPushButton('Hotspots');hotspots.clicked.connect(lambda:state.auto_contrast(95));presets.addWidget(hotspots)
        layout.addLayout(presets)
        self.legend=QtWidgets.QLabel();self.legend.setFixedHeight(10);self.legend.setMinimumWidth(0)
        self.legend.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Fixed);layout.addWidget(self.legend)
        self.range_label=label('','fieldHint');layout.addWidget(self.range_label)
        self.note=label('','fieldHint',True);layout.addWidget(self.note)
        self.range_section=fold(layout,'Advanced settings')
        advanced=self.range_section.body_layout
        self.gamma=ReadableSpinBox();self.gamma.setRange(.2,5.);self.gamma.setSingleStep(.1)
        self.gamma.valueChanged.connect(lambda v:self.change('gamma',v))
        self.add_numeric(advanced,'Contrast / gamma',self.gamma)
        self.reverse=QtWidgets.QCheckBox('Reverse colors');self.reverse.toggled.connect(lambda v:self.change('reverse',v));advanced.addWidget(self.reverse)
        self.low_alpha=SlimSlider(QtCore.Qt.Orientation.Horizontal);self.low_alpha.setRange(0,100)
        self.low_alpha_number=ReadableSpinBox();self.low_alpha_number.setDecimals(0);self.low_alpha_number.setRange(0,100);self.low_alpha_number.setSuffix('%')
        self.add_numeric(advanced,'Low-error opacity',self.low_alpha_number,self.low_alpha)
        self.low_alpha.valueChanged.connect(lambda v:self.change('low_alpha',v/100))
        self.low_alpha_number.valueChanged.connect(lambda v:self.change('low_alpha',v/100))
        advanced.addWidget(label('Custom gradient','fieldLabel'))
        self.gradient=GradientEditor();self.gradient.changed.connect(self.edit_gradient);advanced.addWidget(self.gradient)
        row=QtWidgets.QHBoxLayout();advanced.addLayout(row)
        save=QtWidgets.QPushButton('Save preset…');save.clicked.connect(self.save_preset);row.addWidget(save)
        load=QtWidgets.QPushButton('Load preset…');load.clicked.connect(self.load_preset);row.addWidget(load)
        state.changed.connect(self.state_changed);self.sync()

    @staticmethod
    def add_numeric(layout,title,control,slider=None):
        container=QtWidgets.QWidget();box=QtWidgets.QVBoxLayout(container);box.setContentsMargins(0,0,0,0);box.setSpacing(0)
        row=QtWidgets.QHBoxLayout();row.addWidget(label(title,'fieldLabel'),1);row.addWidget(control)
        box.addLayout(row)
        if slider is not None:slider.setFixedHeight(22);box.addWidget(slider)
        layout.addWidget(container)

    def choose_palette(self,name):
        self.change('cmap',name)
        self.sync()
        if name=='Custom':self.range_section.set_expanded(True)

    def edit_gradient(self,stops):
        if not self.syncing:self.state.apply_palette(dict(self.state.palette_settings(),cmap='Custom',custom_stops=stops))

    def save_preset(self):
        name,ok=QtWidgets.QInputDialog.getText(self,'Save palette preset','Preset name:')
        if ok and name.strip():save_palette_preset(name.strip()[:80],self.state.palette_settings())

    def load_preset(self):
        presets=palette_presets()
        if not presets:
            QtWidgets.QMessageBox.information(self,'Palette presets','No custom presets saved yet.');return
        name,ok=QtWidgets.QInputDialog.getItem(self,'Load palette preset','Preset:',sorted(presets),0,False)
        if ok:self.state.apply_palette(presets[name])

    def change(self,key,value):
        if not self.syncing:self.state.update(key,value)

    def change_roi(self,value):
        if not self.syncing:
            self.state.set_roi(value);self.sync()

    def state_changed(self,reason):
        if affects(reason,self.dimension):self.sync()

    def sync(self,*_):
        self.syncing=True;state=self.state;self.setEnabled(state.array is not None)
        self.name.setText(state.name)
        self.visible.setChecked(getattr(state,'visible'+self.dimension))
        value=int(round(getattr(state,'opacity'+self.dimension)*100));self.opacity.setValue(value);self.opacity_number.setValue(value)
        if self.dimension=='3d':
            value=int(round(state.brightness3d*100));self.brightness.setValue(value);self.brightness_number.setValue(value)
        self.colormap.setCurrentText(state.cmap)
        self.more_palettes.setText(state.cmap if state.cmap not in self.palette_buttons else 'More')
        self.palette_label.setText('Palette · reversed' if state.reverse else 'Palette')
        for name,button in self.palette_buttons.items():
            button.setChecked(name==state.cmap)
            button.set_palette(state.custom_stops,state.reverse)
        self.threshold.setValue(state.low);self.upper.setValue(state.high)
        self.threshold.setToolTip(f'{state.low:.12g}');self.upper.setToolTip(f'{state.high:.12g}')
        step=max(state.high/100,1e-6);self.threshold.setSingleStep(step);self.upper.setSingleStep(step)
        self.threshold_slider.setValue(int(min(1000,state.low/max(state.high,1e-8)*1000)))
        self.upper_slider.setValue(int(min(1000,state.high/max(state.maximum,state.high,1e-8)*1000)))
        self.gamma.setValue(state.gamma);self.reverse.setChecked(state.reverse)
        self.low_alpha.setValue(round(state.low_alpha*100));self.low_alpha_number.setValue(round(state.low_alpha*100))
        self.gradient.set_stops(state.custom_stops)
        self.roi.setCurrentText(state.roi);self.roi.model().item(2).setEnabled(state.mask is not None)
        for value,button in self.region_buttons.items():
            button.setChecked(value==state.roi);button.setEnabled(value!='Pericardium mask' or state.mask is not None)
        self.region_buttons['Pericardium mask'].setToolTip('Restrict display to the pericardium mask.' if state.mask is not None else 'Import a pericardium mask to enable this region.')
        self.range_label.setText(f'{state.low:.3g}   —   {state.high:.3g} error units')
        notes=[]
        if state.metadata.get('signed'):notes.append('Signed map shown as magnitude')
        if state.metadata.get('coverage',1)<.999:notes.append(f'{state.metadata["coverage"]:.0%} spatial coverage')
        self.note.setText(' · '.join(notes));self.note.setVisible(bool(notes))
        self.name.setToolTip(state.name+'\n'+state.metadata.get('map_label','Reconstruction error')+' · Not HU. Values above the color maximum saturate.')
        self.legend.setPixmap(gradient_pixmap(256,10,state.cmap,state.custom_stops,state.reverse,
                                             state.gamma,state.brightness3d if self.dimension=='3d' else 1.))
        self.legend.setScaledContents(True)
        self.syncing=False
