"""Shared heatmap palettes, portable gradient settings, and compact Qt editors."""
import copy
from functools import lru_cache
from display_updates import stops_key
import json
import math
import re
import numpy as np
from matplotlib import colormaps
from PySide6 import QtCore, QtGui, QtWidgets
from ui_theme import CompactSpinBox, scroll_panel, label

# Magma remains available for old scenes, but is no longer a primary swatch.
CMAPS={'Inferno':'inferno','Viridis':'viridis','Cyan':None,'Custom':None,
       'Cividis':'cividis','Turbo':'turbo','Magma':'magma'}
DEFAULT_STOPS=[[0.,'#180D36'],[.5,'#D94B32'],[1.,'#FCFFA4']]
CYAN_STOPS=[[0.,'#00264D'],[.55,'#00BCD9'],[1.,'#D6FFFF']]


def validate_palette(settings):
    if not isinstance(settings,dict):raise ValueError('Invalid palette settings.')
    if settings.get('cmap','Custom') not in CMAPS:raise ValueError('Unknown palette.')
    if type(settings.get('reverse',False)) is not bool:raise ValueError('Invalid palette direction.')
    alpha=settings.get('low_alpha',.15)
    if type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<=alpha<=1:raise ValueError('Invalid low-error opacity.')
    stops=settings.get('custom_stops',DEFAULT_STOPS)
    if not isinstance(stops,list) or not 2<=len(stops)<=8:raise ValueError('A gradient needs 2–8 stops.')
    previous=-1.
    for stop in stops:
        if (not isinstance(stop,list) or len(stop)!=2 or type(stop[0]) not in (int,float)
                or not math.isfinite(stop[0]) or not 0<=stop[0]<=1 or stop[0]<=previous
                or not isinstance(stop[1],str) or not re.fullmatch(r'#[0-9a-fA-F]{6}',stop[1])):
            raise ValueError('Invalid gradient stop.')
        previous=stop[0]
    if stops[0][0]!=0 or stops[-1][0]!=1:raise ValueError('Gradient endpoints must be 0 and 1.')
    return copy.deepcopy(dict(cmap=settings.get('cmap','Custom'),reverse=settings.get('reverse',False),
                              low_alpha=float(alpha),custom_stops=stops))


@lru_cache(maxsize=32)
def _colormap(name):
    return colormaps[CMAPS[name]]


def sample_palette(name,t,stops=None,reverse=False):
    values=np.clip(np.asarray(t,dtype=float),0,1)
    if reverse:values=1-values
    if CMAPS[name] is not None:return np.asarray(_colormap(name)(values))
    points=CYAN_STOPS if name=='Cyan' else (stops or DEFAULT_STOPS)
    positions=[p[0] for p in points]
    rgb=np.asarray([[int(p[1][i:i+2],16)/255 for i in (1,3,5)] for p in points])
    result=np.ones((*values.shape,4),dtype=float)
    for channel in range(3):result[...,channel]=np.interp(values,positions,rgb[:,channel])
    return result


@lru_cache(maxsize=64)
def _gradient_colors(name,stops,reverse,gamma,brightness):
    colors=sample_palette(name,np.asarray([(i/64)**gamma for i in range(65)]),stops,reverse)[:,:3]
    if brightness!=1.:
        colors=1.-np.power(1.-np.clip(colors,0.,1.),brightness)
    return tuple(tuple(map(float,row)) for row in colors)


def paint_gradient(painter,rect,name,stops=None,reverse=False,gamma=1.,brightness=1.):
    gradient=QtGui.QLinearGradient(rect.left(),0,rect.right(),0)
    colors=_gradient_colors(name,stops_key(stops or DEFAULT_STOPS),reverse,gamma,brightness)
    for i,color in enumerate(colors):
        gradient.setColorAt(i/64,QtGui.QColor.fromRgbF(*color))
    painter.fillRect(rect,gradient)


@lru_cache(maxsize=64)
def _gradient_pixmap(width,height,name,stops,reverse,gamma,brightness):
    pixmap=QtGui.QPixmap(width,height)
    painter=QtGui.QPainter(pixmap)
    try:paint_gradient(painter,QtCore.QRectF(0,0,width,height),name,stops,reverse,gamma,brightness)
    finally:painter.end()
    return pixmap


def gradient_pixmap(width,height,name,stops=None,reverse=False,gamma=1.,brightness=1.):
    return _gradient_pixmap(width,height,name,stops_key(stops or DEFAULT_STOPS),reverse,gamma,brightness)


class ReadableSpinBox(CompactSpinBox):
    """Three significant digits while idle; full precision throughout editing.

    Restore the exact edit buffer on focus before Qt interprets any text. Merely
    focusing and leaving a rounded display must never change the stored value.
    """
    def __init__(self,parent=None):
        self.editing_full=False
        super().__init__(parent);self.setDecimals(12)
        self.setObjectName('compactValue')
        self.setFixedWidth(92)
    def textFromValue(self,value):
        if self.editing_full:return super().textFromValue(value)
        digits=max(0,min(12,2-int(math.floor(math.log10(abs(value)))))) if value else 0
        text=f'{value:.{digits}f}'
        if '.' in text:text=text.rstrip('0').rstrip('.')
        return text.replace('.',self.locale().decimalPoint())
    def focusInEvent(self,event):
        self.editing_full=True;super().focusInEvent(event)
        self.lineEdit().setText(super().textFromValue(self.value()))
        self.lineEdit().selectAll()
    def focusOutEvent(self,event):
        super().focusOutEvent(event)
        self.editing_full=False;self.lineEdit().setText(self.textFromValue(self.value()))
    def interpretText(self):
        if self.editing_full:super().interpretText()
    def stepBy(self,steps):
        if not self.editing_full:self.lineEdit().setText(super().textFromValue(self.value()))
        super().stepBy(steps)
        if not self.editing_full:self.lineEdit().setText(self.textFromValue(self.value()))


class PaletteButton(QtWidgets.QAbstractButton):
    def __init__(self,name,parent=None):
        super().__init__(parent);self.name=name;self.stops=DEFAULT_STOPS;self.reverse=False
        self.setCheckable(True);self.setAccessibleName(name+' palette');self.setToolTip(name)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus);self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setMinimumWidth(45);self.setFixedHeight(53)
    def set_palette(self,stops,reverse):
        key=(stops_key(stops),bool(reverse))
        if key!=getattr(self,'_palette_key',None):
            self._palette_key=key;self.stops=stops;self.reverse=reverse;self.update()
    def sizeHint(self):return QtCore.QSize(64,53)
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        rect=QtCore.QRectF(3,3,self.width()-6,29)
        p.setPen(QtGui.QPen(QtGui.QColor('#3268DF' if self.isChecked() else '#DFE6F0'),2 if self.isChecked() else 1))
        p.setBrush(QtGui.QColor('white'));p.drawRoundedRect(rect.adjusted(-1,-1,1,1),6,6)
        path=QtGui.QPainterPath();path.addRoundedRect(rect.adjusted(2,2,-2,-2),3,3)
        p.save();p.setClipPath(path);paint_gradient(p,rect,self.name,self.stops,self.reverse);p.restore()
        p.setPen(QtGui.QColor('#285CC8' if self.isChecked() else '#52647D'))
        p.drawText(QtCore.QRect(0,36,self.width(),17),QtCore.Qt.AlignmentFlag.AlignCenter,self.name)
        if self.hasFocus():p.setPen(QtGui.QPen(QtGui.QColor('#3268DF'),1,QtCore.Qt.PenStyle.DotLine));p.drawRect(self.rect().adjusted(1,1,-2,-2))
    def wheelEvent(self,event):scroll_panel(self,event)


class GradientBar(QtWidgets.QWidget):
    changed=QtCore.Signal(object)
    selected=QtCore.Signal(int)
    def __init__(self,parent=None):
        super().__init__(parent);self.stops=copy.deepcopy(DEFAULT_STOPS);self.index=1;self.dragging=False
        self.setMinimumWidth(100);self.setFixedHeight(52);self.setToolTip('Click a stop to select it. Drag interior stops to move them. Double-click to choose a color.')
    def position(self,x):return max(0.,min(1.,(x-9)/max(1,self.width()-18)))
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        rect=QtCore.QRectF(9,5,self.width()-18,24);paint_gradient(p,rect,'Custom',self.stops)
        for i,(value,color) in enumerate(self.stops):
            x=9+value*(self.width()-18)
            p.setPen(QtGui.QPen(QtGui.QColor('#3268DF' if i==self.index else '#8B9BB0'),2 if i==self.index else 1))
            p.setBrush(QtGui.QColor(color));p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x,29),QtCore.QPointF(x-6,42),QtCore.QPointF(x+6,42)]))
    def mousePressEvent(self,event):
        if event.button()!=QtCore.Qt.MouseButton.LeftButton:return
        self.index=min(range(len(self.stops)),key=lambda i:abs(self.stops[i][0]-self.position(event.position().x())))
        self.dragging=True;self.selected.emit(self.index);self.update()
    def mouseMoveEvent(self,event):
        if not self.dragging or self.index in (0,len(self.stops)-1):return
        lo=self.stops[self.index-1][0]+.005;hi=self.stops[self.index+1][0]-.005
        self.stops[self.index][0]=float(np.clip(self.position(event.position().x()),lo,hi))
        self.changed.emit(copy.deepcopy(self.stops));self.selected.emit(self.index);self.update()
    def mouseReleaseEvent(self,event):self.dragging=False
    def mouseDoubleClickEvent(self,event):self.parent().choose_color()
    def wheelEvent(self,event):scroll_panel(self,event)


class GradientEditor(QtWidgets.QWidget):
    changed=QtCore.Signal(object)
    def __init__(self,parent=None):
        super().__init__(parent);layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0);layout.setSpacing(6)
        self.bar=GradientBar(self);layout.addWidget(self.bar)
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.color=QtWidgets.QPushButton('Stop color…');self.color.clicked.connect(self.choose_color);row.addWidget(self.color,1)
        self.position=ReadableSpinBox();self.position.setRange(0,1);self.position.setSingleStep(.01)
        self.position.setToolTip('Stop position: 0 is the lower end of the displayed range; 1 is the upper end.')
        self.position.valueChanged.connect(self.move_stop);row.addWidget(self.position)
        tools=QtWidgets.QHBoxLayout();layout.addLayout(tools)
        add=QtWidgets.QPushButton('+ Add stop');add.clicked.connect(self.add_stop);tools.addWidget(add)
        remove=QtWidgets.QPushButton('Remove stop');remove.clicked.connect(self.remove_stop);tools.addWidget(remove)
        self.bar.changed.connect(self.changed);self.bar.selected.connect(self.sync_selection);self.sync_selection()
    def set_stops(self,stops):
        if self.bar.stops==stops:return
        self.bar.stops=copy.deepcopy(stops);self.bar.index=min(self.bar.index,len(stops)-1)
        self.bar.update();self.sync_selection()
    def sync_selection(self,*_):
        value,color=self.bar.stops[self.bar.index]
        old=self.position.blockSignals(True);self.position.setValue(value);self.position.blockSignals(old)
        self.position.setEnabled(self.bar.index not in (0,len(self.bar.stops)-1))
        self.color.setToolTip(color)
        self.color.setStyleSheet(f'QPushButton {{border-left:8px solid {color};}}')
    def choose_color(self):
        color=QtWidgets.QColorDialog.getColor(QtGui.QColor(self.bar.stops[self.bar.index][1]),self,'Gradient stop color')
        if color.isValid():
            self.bar.stops[self.bar.index][1]=color.name();self.bar.update();self.sync_selection();self.changed.emit(copy.deepcopy(self.bar.stops))
    def move_stop(self,value):
        i=self.bar.index
        if i in (0,len(self.bar.stops)-1):return
        self.bar.stops[i][0]=float(np.clip(value,self.bar.stops[i-1][0]+.005,self.bar.stops[i+1][0]-.005))
        self.bar.update();self.changed.emit(copy.deepcopy(self.bar.stops))
    def add_stop(self):
        stops=self.bar.stops
        if len(stops)>=8:return
        i=max(range(len(stops)-1),key=lambda k:stops[k+1][0]-stops[k][0])
        t=(stops[i][0]+stops[i+1][0])/2
        rgb=sample_palette('Custom',t,stops)
        color=QtGui.QColor.fromRgbF(*map(float,rgb)).name()
        stops.insert(i+1,[t,color]);self.bar.index=i+1;self.bar.update();self.sync_selection();self.changed.emit(copy.deepcopy(stops))
    def remove_stop(self):
        i=self.bar.index
        if i in (0,len(self.bar.stops)-1):return
        self.bar.stops.pop(i);self.bar.index=min(i,len(self.bar.stops)-2)
        self.bar.update();self.sync_selection();self.changed.emit(copy.deepcopy(self.bar.stops))


def palette_presets():
    settings=QtCore.QSettings('Semesterarbeit','HeartCTViewer')
    try:
        data=json.loads(str(settings.value('palettes/user_presets','{}')))
        if not isinstance(data,dict):return {}
        result={}
        for name,value in data.items():
            try:result[str(name)]=validate_palette(value)
            except (TypeError,ValueError):continue
        return result
    except (ValueError,TypeError):return {}


def save_palette_preset(name,value):
    presets=palette_presets();presets[name]=validate_palette(value)
    QtCore.QSettings('Semesterarbeit','HeartCTViewer').setValue('palettes/user_presets',json.dumps(presets))
