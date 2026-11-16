"""Shared Qt styling and vector icons for the desktop interface."""
from pathlib import Path
from functools import lru_cache
from PySide6 import QtCore, QtGui, QtWidgets

ICONS = {
    'eye': '<path d="M2 16s5-9 14-9 14 9 14 9-5 9-14 9S2 16 2 16z"/><circle cx="16" cy="16" r="4"/>',
    'eye_off': '<path d="M4 4l24 24M12 8c10-4 18 8 18 8s-2 4-6 6M19 24C9 27 2 16 2 16s2-4 6-6"/>',
    'info': '<circle cx="16" cy="16" r="12"/><path d="M16 14v9M16 9v1"/>',
    'save': '<path d="M5 4h19l4 5v19H5zM10 4v9h13V4M10 28V18h13v10"/>',
    'nifti': '<path d="M7 3h9l5 5v18H7z"/><path d="M16 3v6h5M11 14h6M11 18h6M11 22h4"/><path d="M3 8v21h15"/>',
    'dicom': '<path d="M3 8h10l3 3h13v15H3z"/><path d="M3 8V5h9l3 3h11v3"/><rect x="9" y="15" width="6" height="6" rx="1"/><path d="M19 16h6M19 20h6"/>',
    'prepare': '<path d="M16 27S4 20 4 12a7 7 0 0 1 12-5 7 7 0 0 1 12 5c0 8-12 15-12 15z"/><path d="M8 16h5l2-5 3 10 2-5h4"/>',
    'prepare_layers': '<g transform="translate(-1 -1) scale(.76)"><path d="M16 27S4 20 4 12a7 7 0 0 1 12-5 7 7 0 0 1 12 5c0 8-12 15-12 15z"/><path d="M8 16h5l2-5 3 10 2-5h4"/></g><path d="m22 17 8 4-8 4-8-4zM14 25l8 4 8-4M18 29l4 2 8-4"/>',
    'back': '<path d="M27 16H6m8-8-8 8 8 8"/>',
    'home': '<path d="M4 14 16 4l12 10M7 12v16h7v-9h4v9h7V12"/>',
    'mask': '<path d="M8 6c5-3 13-1 16 4s3 13-2 17-14 0-17-6S3 10 8 6z"/><path d="m10 16 4 4 8-9"/>',
    'effusion': '<path d="M16 3C13 8 5 16 5 22a11 9 0 0 0 22 0C27 16 19 8 16 3z"/>',
    'pericardium': '<path d="M16 29S2 21 2 11a8 8 0 0 1 14-5 8 8 0 0 1 14 5c0 10-14 18-14 18z" stroke="#E34F66" fill="none"/><path d="M16 23s-8-5-8-11a4.5 4.5 0 0 1 8-3 4.5 4.5 0 0 1 8 3c0 6-8 11-8 11z" fill="#929CA9" stroke="none"/>',
    'heart_parts': '<path d="M15 8C12 2 3 3 3 10c0 2 .4 3 .8 4 4.2 2 7.2-2 10.7.5C13 12 13 10 15 8z"/><path d="M17 8c3-6 12-5 12 2 0 2-.4 3-.8 4-4.2-2-7.2 3-11.2 1-1-3-2-5 0-7z"/><path d="M5 17c4 1.5 7-3 9.5 0 1.5 3-1.5 6 .2 10C10 23.5 6.5 20.5 5 17z"/><path d="M18 18c3 1 6-3.5 9-1-1.5 3.5-5 6.5-9.7 10C16 23 19 21 18 18z"/>',
    'center': '<path d="M3 12V5h7M22 5h7v7M29 22v7h-7M10 29H3v-7M16 10v12M10 16h12"/>',
    'arrow': '<path d="M5 16h21m-8-8 8 8-8 8"/>',
    'cube': '<path d="m16 3 12 7v13l-12 7-12-7V10zM4 10l12 7 12-7M16 17v13M10 6l12 7"/>',
    'slice': '<rect x="4" y="4" width="24" height="24" rx="4"/><path d="M4 12h24M12 12v16"/>',
}


@lru_cache(maxsize=128)
def icon(kind, color='#3268DF', size=24):
    from PySide6 import QtSvg
    paths = ICONS.get(kind, ICONS['nifti'])
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none" stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>'
    pixmap = QtGui.QPixmap(size*2,size*2)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode()))
    painter = QtGui.QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return QtGui.QIcon(pixmap)


def brand_icon(size=32):
    """Approved anatomical heart/hotspot mark, clipped to a rounded blue tile."""
    source = QtGui.QImage(str(Path(__file__).parent/'assets/heart_ct_app.png'))
    if source.isNull():return icon('prepare',size=size)
    pixels = size*2
    pixmap = QtGui.QPixmap(pixels,pixels)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
    clip = QtGui.QPainterPath()
    clip.addRoundedRect(QtCore.QRectF(0,0,pixels,pixels),pixels*.26,pixels*.26)
    painter.setClipPath(clip)
    painter.drawImage(QtCore.QRectF(0,0,pixels,pixels),source)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return QtGui.QIcon(pixmap)


def label(text, name=None, wrap=False):
    widget = QtWidgets.QLabel(text)
    widget.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    if name:
        widget.setObjectName(name)
    return widget


class ElidedLabel(QtWidgets.QLabel):
    """Keep long CT filenames readable without forcing the window wider."""
    def __init__(self, text='', parent=None):
        super().__init__(parent)
        self.full_text = ''
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text):
        self.full_text = text
        self.setToolTip(text)
        self._update()

    def _update(self):
        text=self.formatter(self.full_text) if callable(getattr(self,'formatter',None)) else self.full_text
        super().setText(self.fontMetrics().elidedText(text,QtCore.Qt.TextElideMode.ElideMiddle,max(20,self.width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update()


def section(layout, title):
    heading = label(title,'sectionTitle')
    layout.addSpacing(10)
    layout.addWidget(heading)
    return heading


def field(layout, title, control):
    layout.addWidget(label(title,'fieldLabel'))
    layout.addWidget(control)


def scroll_panel(widget,event):
    """Route wheel motion past settings inputs to the enclosing scroll area."""
    parent=widget.parentWidget()
    while parent is not None:
        if isinstance(parent,QtWidgets.QAbstractScrollArea):
            viewport=parent.viewport()
            position=viewport.mapFromGlobal(event.globalPosition().toPoint())
            forwarded=QtGui.QWheelEvent(QtCore.QPointF(position),event.globalPosition(),
                event.pixelDelta(),event.angleDelta(),event.buttons(),event.modifiers(),
                event.phase(),event.inverted(),event.source())
            QtWidgets.QApplication.sendEvent(viewport,forwarded)
            event.accept()
            return
        parent=parent.parentWidget()
    event.ignore()


class CompactSpinBox(QtWidgets.QDoubleSpinBox):
    """Editable precision without padded decimals or accidental wheel changes."""
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.lineEdit().installEventFilter(self)

    def textFromValue(self,value):
        text=super().textFromValue(value)
        point=self.locale().decimalPoint()
        if point in text:
            text=text.rstrip(self.locale().zeroDigit()).rstrip(point)
        return text

    def wheelEvent(self,event):
        scroll_panel(self,event)

    def eventFilter(self,watched,event):
        if watched is self.lineEdit() and event.type()==QtCore.QEvent.Type.Wheel:
            scroll_panel(self,event)
            return True
        return super().eventFilter(watched,event)


class SafeComboBox(QtWidgets.QComboBox):
    """Scrolling a closed dropdown scrolls its containing panel."""
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self,event):
        scroll_panel(self,event)


class CollapsibleSection(QtWidgets.QWidget):
    def __init__(self,title,expanded=False,parent=None):
        super().__init__(parent)
        layout=QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        self.header=QtWidgets.QToolButton()
        self.header.setObjectName('sectionToggle')
        self.header.setText(title.replace('&','&&'))
        self.header.setAccessibleName(title)
        self.header.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setCheckable(True)
        self.header.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,QtWidgets.QSizePolicy.Policy.Fixed)
        self.header.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.header)
        self.body=QtWidgets.QWidget()
        self.body_layout=QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0,12,0,10)
        self.body_layout.setSpacing(9)
        layout.addWidget(self.body)
        self.header.toggled.connect(self.set_expanded)
        self.set_expanded(expanded)

    def set_expanded(self,expanded):
        self.header.setChecked(expanded)
        self.header.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow)
        self.header.setAccessibleDescription('Expanded' if expanded else 'Collapsed')
        if not getattr(self,'detached',False):self.body.setVisible(expanded)
        self.updateGeometry()

    def is_expanded(self):
        return self.header.isChecked()

    def take_body(self):
        """Keep old fold state for scenes while moving controls into an inspector."""
        self.detached=True;self.layout().removeWidget(self.body);self.body.setParent(None)
        self.body_layout.setContentsMargins(0,0,0,0);self.body.show()
        return self.body


def fold(layout,title,expanded=False):
    group=CollapsibleSection(title,expanded)
    layout.addWidget(group)
    return group


class SlimSlider(QtWidgets.QSlider):
    """Paint a consistent thin slider while preserving Qt's input behavior."""
    def wheelEvent(self,event):
        scroll_panel(self,event)

    def sizeHint(self):
        return QtCore.QSize(160,24)

    def paintEvent(self, event):
        option = QtWidgets.QStyleOptionSlider()
        self.initStyleOption(option)
        dark = bool(self.property('dark'))
        enabled = self.isEnabled()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        track = QtCore.QRectF(9,self.height()/2-2,max(1,self.width()-18),4)
        position = QtWidgets.QStyle.sliderPositionFromValue(self.minimum(),self.maximum(),
            self.value(),int(track.width()),option.upsideDown)
        color = QtGui.QColor('#71A9F7' if dark else '#3268DF') if enabled else QtGui.QColor('#BBC8D9')
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor('#2A3B50' if dark else '#E1E8F1'))
        painter.drawRoundedRect(track,2,2)
        painter.setBrush(color)
        filled = QtCore.QRectF(track)
        if option.upsideDown:
            filled.setLeft(track.left()+position)
        else:
            filled.setRight(track.left()+position)
        painter.drawRoundedRect(filled,2,2)
        center = QtCore.QPointF(track.left()+position,self.height()/2)
        if self.hasFocus():
            glow = QtGui.QColor(color)
            glow.setAlpha(45)
            painter.setBrush(glow)
            painter.drawEllipse(center,11,11)
        painter.setPen(QtGui.QPen(QtGui.QColor('#101B29' if dark else '#FFFFFF'),2))
        painter.setBrush(color)
        painter.drawEllipse(center,7,7)


class AdaptiveStack(QtWidgets.QStackedWidget):
    """Let each settings page scroll according to its own contents."""
    def __init__(self,parent=None):
        super().__init__(parent)
        self.currentChanged.connect(lambda _:self.updateGeometry())

    def sizeHint(self):
        return self.currentWidget().sizeHint() if self.currentWidget() else super().sizeHint()

    def minimumSizeHint(self):
        return self.currentWidget().minimumSizeHint() if self.currentWidget() else super().minimumSizeHint()


class PercentSpinBox(CompactSpinBox):
    def __init__(self,parent=None):
        super().__init__(parent);self.setDecimals(0);self.setRange(0,100);self.setSuffix('%')
        self.setFixedWidth(76);self.setObjectName('compactValue')
    def setText(self,text):self.setValue(float(text.strip().rstrip('%')))


def percentage(layout, title, value):
    row = QtWidgets.QHBoxLayout()
    row.addWidget(label(title,'fieldLabel'))
    row.addStretch()
    number = PercentSpinBox();number.setValue(value)
    row.addWidget(number)
    layout.addLayout(row)
    slider = SlimSlider(QtCore.Qt.Orientation.Horizontal)
    slider.setFixedHeight(24)
    slider.setRange(0,100)
    slider.setValue(value)
    slider.valueChanged.connect(lambda v:number.setText(f'{v}%'))
    slider.rangeChanged.connect(number.setRange)
    number.valueChanged.connect(lambda v:slider.setValue(int(v)))
    layout.addWidget(slider)
    return slider,number


class LaunchCard(QtWidgets.QPushButton):
    def __init__(self, title, description, action, kind, tone='blue', parent=None, primary=False):
        super().__init__(parent)
        self.setObjectName('launchCard')
        self.setProperty('tone',tone)
        self.setProperty('primary',primary)
        self.setAccessibleName(title)
        self.setAccessibleDescription(description)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setMinimumWidth(308 if primary else 236)
        self.setMaximumWidth(420 if primary else 332)
        self.setFixedHeight(326 if primary else 286)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,QtWidgets.QSizePolicy.Policy.Fixed)
        colors={'blue':'#3268DF','teal':'#167F86','violet':'#7660C5'}
        box=QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(28,26,28,24) if primary else box.setContentsMargins(24,24,24,22)
        box.setSpacing(0)
        tile=QtWidgets.QLabel()
        tile.setObjectName('cardIcon')
        tile.setProperty('tone',tone)
        tile.setFixedSize(76,76) if primary else tile.setFixedSize(64,64)
        tile.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        glyph=48 if primary else 36
        tile.setPixmap(icon(kind,'white' if primary else colors[tone],glyph).pixmap(glyph,glyph))
        box.addWidget(tile)
        box.addSpacing(18)
        self.title_label=label(title,'cardTitle',True)
        box.addWidget(self.title_label)
        box.addSpacing(10)
        self.description_label=label(description,'cardDescription',True)
        box.addWidget(self.description_label)
        box.addStretch(1)
        if primary:
            cta=QtWidgets.QFrame();cta.setObjectName('cardCta');cta.setFixedHeight(48)
            row=QtWidgets.QHBoxLayout(cta);row.setContentsMargins(16,0,16,0);row.setSpacing(12)
            row.addStretch(1)
        else:
            row=QtWidgets.QHBoxLayout();row.setContentsMargins(0,0,0,0);row.setSpacing(10)
        row.addWidget(label(action,'cardAction'))
        arrow=QtWidgets.QLabel()
        arrow.setPixmap(icon('arrow','#0646DF' if primary else colors[tone],21).pixmap(21,21))
        row.addWidget(arrow)
        row.addStretch(1)
        if primary:box.addWidget(cta)
        else:box.addLayout(row)
        if primary:
            shadow=QtWidgets.QGraphicsDropShadowEffect(self)
            shadow.setBlurRadius(28);shadow.setOffset(0,7);shadow.setColor(QtGui.QColor(30,85,215,42))
            self.setGraphicsEffect(shadow)
        # The complete card is one keyboard- and mouse-accessible button.
        for child in self.findChildren(QtWidgets.QWidget):
            child.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)


def apply_theme(window):
    asset_dir = (Path(__file__).parent/'assets').as_posix()
    window.setStyleSheet('''
        QWidget { color:#233249; font-family:"Inter","Noto Sans","DejaVu Sans",sans-serif; font-size:13px; }
        QMainWindow, QWidget#appRoot, QWidget#homePage { background:#F4F7FB; }
        QDialog { background:#F7F9FC; }
        QMenuBar { background:white; border-bottom:1px solid #E0E7F0; }
        QMenuBar::item { padding:5px 12px; }
        QMenuBar::item:selected { background:#ECF2FF; }
        QMenu { background:white; border:1px solid #D6DFEB; padding:5px; }
        QMenu::item { padding:8px 24px; }
        QMenu::item:selected { background:#ECF2FF; color:#285CC8; }
        QWidget#workspace { background:#F4F7FB; }
        QFrame#header { background:white; border-bottom:1px solid #DEE5EE; }
        QLabel#brand { font-size:17px; font-weight:700; color:#14263F; }
        QLabel#heading { font-size:19px; font-weight:650; color:#14263F; }
        QLabel#subtle, QLabel#fieldHint { color:#63748C; font-size:12px; }
        QLabel#sectionTitle { font-size:13px; font-weight:700; color:#283D58; padding-top:4px; padding-bottom:5px; }
        QLabel#fieldLabel { color:#52647D; font-size:12px; }
        QLabel#valueLabel { color:#3268DF; font-size:12px; font-weight:600; }
        QLabel#chip { background:#EBF1F8; color:#48607D; border-radius:5px; padding:5px 9px; font-size:11px; }
        QLabel#fileTitle { color:#20334E; font-size:14px; font-weight:600; }
        QLabel#error { color:#B64042; }
        QFrame#sidebar { background:white; border:1px solid #E0E6EF; border-radius:12px; }
        QScrollArea { background:transparent; border:none; }
        QScrollArea > QWidget > QWidget { background:transparent; }
        QPushButton, QToolButton { background:white; border:1px solid #D6DFEB; border-radius:7px;
            padding:8px 12px; min-height:18px; color:#334A68; font-weight:500; }
        QPushButton:hover, QToolButton:hover { background:#F0F5FF; border-color:#94B2EC; color:#244C99; }
        QPushButton:pressed, QToolButton:pressed { background:#E6EEFC; }
        QPushButton:focus, QToolButton:focus { border:2px solid #3268DF; padding:7px 11px; }
        QPushButton:disabled, QToolButton:disabled { color:#9AA8BA; background:#F5F7FA; border-color:#E4EAF2; }
        QPushButton[primary="true"] { background:#3268DF; border-color:#3268DF; color:white; }
        QPushButton[primary="true"]:hover { background:#2558C6; border-color:#2558C6; }
        QPushButton[primary="true"]:disabled { background:#D9E3F7; border-color:#D9E3F7; color:#879BBF; }
        QPushButton[danger="true"] { color:#A84C55; }
        QToolButton#sectionToggle { text-align:left; background:#F5F8FC; border:1px solid #E3EAF3;
            color:#29405F; font-size:13px; font-weight:600; padding:10px 8px; border-radius:7px; }
        QToolButton#sectionToggle:hover { background:#EEF3FC; border-color:#B8CDED; }
        QToolButton#sectionToggle:checked { background:#ECF2FF; border-color:#CCDAF3; color:#285CC8; }
        QToolButton#sectionToggle:focus { border-color:#3268DF; }
        QToolButton#sectionToggle { background:transparent; border:0; border-top:1px solid #E4EAF2;
            border-radius:0; padding:11px 2px; color:#52647D; font-weight:500; }
        QToolButton#sectionToggle:checked { background:transparent; border:0; border-top:1px solid #E4EAF2; color:#285CC8; }
        QToolButton#sectionToggle:hover { background:#F6F9FE; border:0; border-top:1px solid #E4EAF2; }
        QPushButton#segmentButton { padding:6px 2px; font-size:11px; border-radius:4px; min-width:0; }
        QPushButton#segmentButton:checked { background:#3268DF; color:white; border-color:#3268DF; }
        QFrame#layerRow { border:0; border-radius:7px; background:transparent; }
        QFrame#layerRow[selected="true"] { background:#EAF0FF; border-left:3px solid #3268DF; }
        QPushButton#layerSelect { background:transparent; border:0; text-align:left; padding:7px 4px; font-weight:500; }
        QToolButton#layerEye { background:transparent; border:0; padding:5px; }
        QToolButton#smallTool { padding:5px 8px; font-size:12px; }
        QDoubleSpinBox { padding:5px 7px; padding-right:23px; }
        QDoubleSpinBox#compactValue { padding:5px 7px; color:#285CC8; }
        QAbstractSpinBox QLineEdit { border:none; padding:0; min-height:0; background:transparent; }
        QDoubleSpinBox#compactValue::up-button, QDoubleSpinBox#compactValue::down-button {width:0; height:0; border:none;}
        QDoubleSpinBox#compactValue::up-arrow, QDoubleSpinBox#compactValue::down-arrow {image:none; width:0; height:0;}
        QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width:18px; }
        QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox { background:white; color:#233249;
            border:1px solid #D6DFEB; border-radius:6px; min-height:18px; padding:8px; selection-background-color:#3268DF; }
        QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color:#3268DF; }
        QComboBox::drop-down { width:23px; border:none; }
        QComboBox::down-arrow { image:url(@assets@/chevron_down.svg); width:12px; height:12px; }
        QDoubleSpinBox { padding-right:25px; }
        QDoubleSpinBox::up-button { subcontrol-origin:border; subcontrol-position:top right; width:22px; border:none; background:transparent; }
        QDoubleSpinBox::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:22px; border:none; background:transparent; }
        QDoubleSpinBox::up-arrow { image:url(@assets@/chevron_up.svg); width:12px; height:12px; }
        QDoubleSpinBox::down-arrow { image:url(@assets@/chevron_down.svg); width:12px; height:12px; }
        QComboBox QAbstractItemView { background:white; color:#233249; selection-background-color:#E6EEFC; selection-color:#244C99; padding:5px; }
        QCheckBox { color:#334A68; spacing:8px; min-height:24px; }
        QCheckBox::indicator { width:16px; height:16px; border:1px solid #BCCADE; border-radius:4px; background:white; }
        QCheckBox::indicator:checked { border-color:#3268DF; background:#3268DF; image:url(@assets@/check.svg); }
        QCheckBox::indicator:disabled { background:#EEF2F7; border-color:#D7E0EC; }
        QSlider { background:transparent; border:none; }
        QSlider::groove:horizontal { background:#E1E8F1; height:4px; min-height:4px; max-height:4px; border-radius:2px; }
        QSlider::sub-page:horizontal { background:#3268DF; height:4px; border-radius:2px; }
        QSlider::add-page:horizontal { background:#E1E8F1; height:4px; border-radius:2px; }
        QSlider::handle:horizontal { background:#3268DF; border:2px solid white; width:13px; height:13px; margin:-6px 0; border-radius:8px; }
        QSlider::handle:horizontal:hover { background:#184BB6; }
        QSlider:disabled::groove:horizontal { background:#EDF1F6; }
        QSlider:disabled::handle:horizontal { background:#B9C6D7; }
        QTabWidget::pane { border:none; background:transparent; }
        QTabBar::tab { background:transparent; color:#64748C; padding:12px 19px; border-bottom:3px solid transparent; font-weight:600; }
        QTabBar::tab:selected { color:#285CC8; border-bottom:3px solid #3268DF; }
        QTabBar::tab:hover { background:#EBF1FB; }
        QWidget#slicePanel { background:#101B29; border:1px solid #223247; border-radius:9px; }
        QWidget#slicePanel QLabel { color:#DCE6F2; background:transparent; border:none; }
        QWidget#slicePanel QSlider::groove:horizontal { background:#2A3B50; }
        QWidget#slicePanel QSlider::handle:horizontal { border-color:#101B29; background:#71A9F7; }
        QLabel#sliceTitle { font-size:12px; font-weight:600; padding:5px 0; }
        QWidget#slicePanel QLabel#slicePosition { color:#81B4CB; font-size:11px; }
        QFrame#processingPanel { background:white; border:1px solid #E0E6EF; border-radius:10px; }
        QPlainTextEdit { background:#F9FBFE; color:#344760; border:1px solid #DFE6F0; border-radius:6px; padding:8px; font-family:"DejaVu Sans Mono",monospace; font-size:11px; }
        QProgressBar { background:#E7EDF7; border:none; border-radius:3px; height:5px; max-height:5px; color:transparent; }
        QProgressBar::chunk { background:#3268DF; border-radius:3px; }
        QScrollBar:vertical { background:transparent; width:8px; margin:2px; }
        QScrollBar::handle:vertical { background:#CCD6E4; border-radius:3px; min-height:24px; }
        QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0; }
        QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical { background:transparent; }
        QToolTip { background:#20334E; color:white; border:none; padding:7px; }
        QLabel#welcomeIcon { background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #1559F0,stop:1 #0640D4); border-radius:23px; }
        QWidget#preparationPage, QWidget#preparationProgressPage { background:#F4F7FB; }
        QFrame#preparationBrand { background:white; border-bottom:1px solid #DEE6F2; }
        QLabel#preparationTitle { font-size:28px; font-weight:700; color:#10213D; }
        QFrame#preparationPanel { background:white; border:1px solid #D8E2F0; border-radius:15px; }
        QLabel#preparationSection { font-size:21px; font-weight:700; color:#152641; background:transparent; }
        QLabel#preparationMaskTitle { font-size:15px; font-weight:650; color:#20324E; }
        QLabel#preparationBadge { border:0; border-radius:9px; background:#EDF0F5; color:#56657B; padding:5px 9px; font-size:11px; }
        QLabel#preparationBadge[required="true"] { background:#E5EDFF; color:#2053C4; }
        QFrame#preparationDivider { background:#E2E8F2; border:0; }
        QFrame#scanDropArea { background:#F0F5FF; border:1px dashed #6D99ED; border-radius:10px; }
        QFrame#scanDropArea QLabel { background:transparent; border:0; }
        QLabel#dropTitle { font-size:17px; font-weight:650; color:#20385B; }
        QListWidget#preparationScans { background:white; border:1px solid #D8E2F0; border-radius:7px; padding:2px; }
        QListWidget#preparationScans::item { border-bottom:1px solid #EDF1F7; }
        QFrame#preparationFooter { background:white; border-top:1px solid #D8E2F0; }
        QPushButton#startPreparation { font-size:15px; font-weight:650; min-height:25px; padding:12px 20px; }
        QPushButton#prepPolicyButton { font-size:12px; padding:8px 10px; }
        QPushButton#prepPolicyButton:checked { background:#E4ECFF; color:#2053C4; border-color:#ADC5F3; }
        QLabel#welcomeTitle { font-size:48px; font-weight:750; color:#10213D; background:transparent; }
        QLabel#welcomeSubtitle { font-size:19px; color:#61738D; background:transparent; }
        QPushButton#launchCard { min-height:286px; max-height:286px; background:white; border:1px solid #D5E0F0; border-radius:19px; padding:0; }
        QPushButton#launchCard:hover { border-color:#91AEE8; background:#FBFDFF; }
        QPushButton#launchCard:pressed { background:#EEF4FF; border-color:#3268DF; }
        QPushButton#launchCard:focus { border:2px solid #3268DF; padding:0; }
        QPushButton#launchCard QLabel { background:transparent; border:none; }
        QPushButton#launchCard QLabel#cardIcon { border-radius:15px; background:#EBF1FF; }
        QPushButton#launchCard QLabel#cardIcon[tone="teal"] { background:#E7F4F2; }
        QPushButton#launchCard QLabel#cardIcon[tone="violet"] { background:#F0EDFB; }
        QLabel#cardTitle { font-size:22px; font-weight:700; color:#1B2D48; }
        QLabel#cardDescription { font-size:14px; color:#5E7089; }
        QLabel#cardAction { font-size:14px; font-weight:650; color:#3268DF; }
        QPushButton#launchCard[tone="teal"] QLabel#cardAction { color:#167F86; }
        QPushButton#launchCard[primary="true"] { min-height:326px; max-height:326px; background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #1458EF,stop:1 #0641D9); border:1px solid #1454EB; border-radius:21px; }
        QPushButton#launchCard[primary="true"]:hover { background:#1556E8; border-color:#3E72F1; }
        QPushButton#launchCard[primary="true"]:pressed { background:#0639C6; border-color:#0633AD; }
        QPushButton#launchCard[primary="true"]:focus { border:2px solid #082D9E; }
        QPushButton#launchCard[primary="true"] QLabel#cardIcon { background:#3E72F2; border-radius:18px; }
        QPushButton#launchCard[primary="true"] QLabel#cardTitle { font-size:26px; font-weight:750; color:white; }
        QPushButton#launchCard[primary="true"] QLabel#cardDescription { font-size:16px; color:#E8EFFF; }
        QPushButton#launchCard[primary="true"] QFrame#cardCta { background:white; border:0; border-radius:11px; }
        QPushButton#launchCard[primary="true"] QFrame#cardCta QLabel { color:#0646DF; font-size:16px; font-weight:700; }
    '''.replace('@assets@',asset_dir))
