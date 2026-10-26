"""Aligned scalar overlays and shared reconstruction-error display controls."""
import numpy as np
import SimpleITK as sitk
from matplotlib import colormaps
from PySide6 import QtCore,QtGui,QtWidgets
from ui_theme import CompactSpinBox, SafeComboBox, fold, label,field,percentage,SlimSlider,ElidedLabel

CMAPS = {'Inferno':'inferno','Magma':'magma','Turbo':'turbo'}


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
        self.low,self.high,self.gamma=0.,1.,1.
        self.opacity2d,self.opacity3d=.65,.40
        self.brightness3d=1.
        self.visible2d=self.visible3d=True
        self.maximum=1.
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
        self.changed.emit('style')
    def rgba(self,values,opacity=None):
        t=np.clip((np.asarray(values)-self.low)/max(self.high-self.low,1e-8),0,1)**self.gamma
        rgba=np.asarray(colormaps[CMAPS[self.cmap]](t),dtype=np.float32)
        rgba[...,3]=(self.opacity2d if opacity is None else opacity)*(.15+.85*t)
        rgba[...,3][(np.asarray(values)<=self.low)|(np.asarray(values)<=0)]=0
        return rgba


class ErrorControls(QtWidgets.QWidget):
    def __init__(self,state,dimension='2d',parent=None):
        super().__init__(parent)
        self.state,self.dimension=state,dimension
        self.syncing=False
        layout=QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(9)
        self.name=ElidedLabel('No error map loaded')
        self.name.setObjectName('subtle')
        layout.addWidget(self.name)
        self.visible=QtWidgets.QCheckBox('Show error heatmap')
        self.visible.setChecked(True)
        self.visible.toggled.connect(lambda v:self.change('visible'+dimension,v))
        layout.addWidget(self.visible)
        self.opacity,_=percentage(layout,'Heatmap opacity',65 if dimension=='2d' else 40)
        self.opacity.valueChanged.connect(lambda v:self.change('opacity'+dimension,v/100))
        if dimension=='3d':
            self.brightness,_=percentage(layout,'Heatmap brightness',100)
            self.brightness.setRange(25,400)
            self.brightness.setValue(100)
            self.brightness.setToolTip('Brightens heatmap colors independently of CT brightness and heatmap opacity. 100% is the original palette.')
            self.brightness.valueChanged.connect(lambda v:self.change('brightness3d',v/100))
        self.range_section=fold(layout,'Color & error range')
        advanced=self.range_section.body_layout
        self.colormap=SafeComboBox()
        self.colormap.addItems(list(CMAPS))
        self.colormap.currentTextChanged.connect(lambda v:self.change('cmap',v))
        field(advanced,'Color palette',self.colormap)
        self.threshold=CompactSpinBox()
        self.upper=CompactSpinBox()
        for control in (self.threshold,self.upper):
            control.setDecimals(6)
            control.setRange(0,1000000)
            control.setSingleStep(.001)
        self.threshold.valueChanged.connect(lambda v:self.change('low',v))
        self.upper.valueChanged.connect(lambda v:self.change('high',v))
        field(advanced,'Lower error threshold',self.threshold)
        self.threshold_slider=SlimSlider(QtCore.Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(0,1000)
        self.threshold_slider.setFixedHeight(24)
        self.threshold_slider.valueChanged.connect(lambda v:self.change('low',v/1000*max(self.state.high,1e-8)))
        advanced.addWidget(self.threshold_slider)
        field(advanced,'Color maximum (saturation)',self.upper)
        self.gamma=CompactSpinBox()
        self.gamma.setRange(.2,5.)
        self.gamma.setSingleStep(.1)
        self.gamma.setValue(1.)
        self.gamma.valueChanged.connect(lambda v:self.change('gamma',v))
        field(advanced,'Contrast / gamma',self.gamma)
        self.roi=SafeComboBox()
        self.roi.addItems(['Whole volume','CT foreground (>0)','Pericardium mask'])
        self.roi.currentTextChanged.connect(self.change_roi)
        field(advanced,'Show errors inside',self.roi)
        presets=QtWidgets.QHBoxLayout()
        auto=QtWidgets.QPushButton('Auto range')
        auto.clicked.connect(lambda:state.auto_contrast(75))
        high=QtWidgets.QPushButton('Hotspots')
        high.clicked.connect(lambda:state.auto_contrast(95))
        presets.addWidget(auto)
        presets.addWidget(high)
        advanced.addLayout(presets)
        self.legend=QtWidgets.QLabel()
        self.legend.setFixedHeight(12)
        self.legend.setMinimumWidth(0)
        self.legend.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Fixed)
        layout.addWidget(self.legend)
        self.range_label=label('','fieldHint',True)
        layout.addWidget(self.range_label)
        self.note=label('Reconstruction error · display values are not HU.','fieldHint',True)
        layout.addWidget(self.note)
        state.changed.connect(self.sync)
        self.sync()
    def change(self,key,value):
        if not self.syncing:self.state.update(key,value)
    def change_roi(self,value):
        if not self.syncing:self.state.set_roi(value)
    def sync(self,*_):
        self.syncing=True
        state=self.state
        active=state.array is not None
        self.setEnabled(active)
        self.name.setText(state.name)
        self.visible.setChecked(getattr(state,'visible'+self.dimension))
        self.opacity.setValue(int(round(getattr(state,'opacity'+self.dimension)*100)))
        if self.dimension=='3d':self.brightness.setValue(int(round(state.brightness3d*100)))
        self.colormap.setCurrentText(state.cmap)
        self.threshold.setValue(state.low)
        self.upper.setValue(state.high)
        step=max(state.high/100,1e-6)
        self.threshold.setSingleStep(step)
        self.upper.setSingleStep(step)
        self.threshold_slider.setValue(int(min(1000,state.low/max(state.high,1e-8)*1000)))
        self.gamma.setValue(state.gamma)
        self.roi.setCurrentText(state.roi)
        self.roi.model().item(2).setEnabled(state.mask is not None)
        self.range_label.setText(f'{state.low:.5g} → {state.high:.5g} error units')
        suffix=' · signed map shown as magnitude' if state.metadata.get('signed') else ''
        coverage=state.metadata.get('coverage',1)
        if coverage<.999:suffix+=f' · {coverage:.0%} spatial coverage'
        self.note.setText(state.metadata.get('map_label','Reconstruction error')+suffix+'\nValues above the color maximum saturate.')
        pixmap=QtGui.QPixmap(256,12)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter=QtGui.QPainter(pixmap)
        gradient=QtGui.QLinearGradient(0,0,256,0)
        cmap=colormaps[CMAPS[state.cmap]]
        for i in range(25):
            t=i/24
            c=cmap(t**state.gamma)
            if self.dimension=='3d':c=brighten(c[:3],state.brightness3d)
            gradient.setColorAt(t,QtGui.QColor.fromRgbF(float(c[0]),float(c[1]),float(c[2])))
        painter.fillRect(pixmap.rect(),gradient)
        painter.end()
        self.legend.setPixmap(pixmap)
        self.legend.setScaledContents(True)
        self.syncing=False
