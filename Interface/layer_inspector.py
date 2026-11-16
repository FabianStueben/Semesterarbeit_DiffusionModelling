"""Layer selection plus one contextual inspector; existing controllers stay intact."""
import re
from PySide6 import QtCore,QtGui,QtWidgets
import numpy as np
from display_updates import affects, stops_key
from palettes import paint_gradient
from anatomy import EffusionControls
from anatomy_data import HEART_PARTS
from ui_theme import AdaptiveStack,icon,label

TITLES={'ct':'CT volume','error':'Error map','anatomy':'Heart parts','effusion':'Pericardial effusion','mask':'Pericardium',
        'tools':'View tools','results':'Reconstruction & runs'}


def short_case_title(name):
    text=re.sub(r'\.nii(?:\.gz)?$','',name,flags=re.I)
    text=re.sub(r'^CT_','',text)
    return re.sub(r'_cardiac_\d+x\d+x\d+_\w+mm.*$','',text)


def short_geometry(text):
    match=re.match(r'(.+?) voxels\s*·\s*(.+?) mm spacing\s*·',text)
    if not match:return text
    try:
        spacing=[float(v.strip()) for v in match[2].split('×')]
        description=f'{spacing[0]:g}' if len(set(spacing))==1 else ' × '.join(f'{v:g}' for v in spacing)
        return match[1]+' · '+description+' mm'
    except ValueError:return text


class SidebarHandle(QtWidgets.QFrame):
    def __init__(self,viewer):
        super().__init__(viewer);self.viewer=viewer;self.setFixedWidth(5)
        self.setCursor(QtCore.Qt.CursorShape.SplitHCursor);self.setToolTip('Drag to resize the layer inspector')
        self.setStyleSheet('QFrame:hover {background:#CCDAEF; border-radius:2px;}')
    def mousePressEvent(self,event):
        self.start=event.globalPosition().x();self.initial=self.viewer.sidebar.width()
    def mouseMoveEvent(self,event):
        if event.buttons()&QtCore.Qt.MouseButton.LeftButton:
            width=int(self.initial+event.globalPosition().x()-self.start)
            self.viewer.sidebar.setFixedWidth(max(264,min(480,self.viewer.size().width()-650,width)))


class LayerRow(QtWidgets.QFrame):
    def __init__(self,key,select,toggle,parent=None):
        super().__init__(parent);self.setObjectName('layerRow');self.setFixedHeight(40)
        row=QtWidgets.QHBoxLayout(self);row.setContentsMargins(8,2,6,2);row.setSpacing(8)
        self.swatch=QtWidgets.QLabel();self.swatch.setFixedSize(34,24);row.addWidget(self.swatch)
        self.button=QtWidgets.QPushButton(TITLES[key]);self.button.setObjectName('layerSelect')
        self.button.clicked.connect(lambda:select(key));row.addWidget(self.button,1)
        self.eye=QtWidgets.QToolButton();self.eye.setObjectName('layerEye');self.eye.setCheckable(True)
        self.eye.setIconSize(QtCore.QSize(20,20));self.eye.clicked.connect(lambda checked:toggle(key,checked))
        self.eye.setAccessibleName('Show '+TITLES[key]);row.addWidget(self.eye)
    def sync(self,selected,visible,enabled):
        if self.property('selected')!=selected:
            self.setProperty('selected',selected);self.style().unpolish(self);self.style().polish(self)
        style=(bool(visible),bool(enabled))
        if style!=getattr(self,'_eye_style',None):
            self._eye_style=style
            old=self.eye.blockSignals(True);self.eye.setChecked(bool(visible));self.eye.blockSignals(old)
            self.eye.setEnabled(bool(enabled));self.eye.setIcon(icon('eye' if visible else 'eye_off','#3268DF' if visible and enabled else '#91A1B7',20))
            self.eye.setToolTip(('Hide ' if visible else 'Show ')+self.button.text())



class LayerInspector(QtCore.QObject):
    def __init__(self,viewer,body,sidebar_layout):
        super().__init__(viewer);self.v=viewer;self.selected={0:'ct',1:'ct',2:'ct'};self.positions={};self.tab=0
        self.pages={};self.stacks={};self.ct_cache=None
        self.layer_panel=QtWidgets.QWidget();layers=QtWidgets.QVBoxLayout(self.layer_panel)
        layers.setContentsMargins(12,15,12,10);layers.setSpacing(2)
        header=QtWidgets.QHBoxLayout();header.addWidget(label('Layers','heading'),1)
        self.add_button=QtWidgets.QToolButton();self.add_button.setText('+');self.add_button.setObjectName('smallTool')
        self.add_button.setAccessibleName('Import layer');self.add_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.import_menu=QtWidgets.QMenu(self.add_button);self.import_actions=[]
        for title,slot in [('Error map',lambda:viewer.choose_scalar('error')),('Pericardium mask',viewer.choose_mask),
                           ('Heart masks folder',viewer.choose_anatomy),('Effusion mask',viewer.choose_effusion),('Reconstruction',lambda:viewer.choose_scalar('reconstruction'))]:
            self.import_actions.append(self.import_menu.addAction(title,slot))
        self.add_button.setMenu(self.import_menu);header.addWidget(self.add_button);layers.addLayout(header)
        self.rows={}
        for key in ('ct','error','anatomy','effusion','mask'):
            row=LayerRow(key,self.select,self.toggle);self.rows[key]=row;layers.addWidget(row)
        tools=QtWidgets.QHBoxLayout();layers.addLayout(tools)
        self.view_tools=QtWidgets.QPushButton('View tools');self.view_tools.setObjectName('segmentButton')
        self.view_tools.setCheckable(True)
        self.view_tools.clicked.connect(lambda:self.select('tools'));tools.addWidget(self.view_tools)
        self.results=QtWidgets.QPushButton('Results');self.results.setObjectName('segmentButton')
        self.results.setCheckable(True)
        self.results.clicked.connect(self.open_results);tools.addWidget(self.results)
        sidebar_layout.insertWidget(0,self.layer_panel)
        # Old panel containers remain hidden so old scene/fold attributes survive.
        self.old_panels=[]
        while viewer.controls_stack.count():
            panel=viewer.controls_stack.widget(0);viewer.controls_stack.removeWidget(panel)
            panel.setParent(viewer);panel.hide();self.old_panels.append(panel)
        v3=viewer.volume_view
        sources={0:dict(ct=viewer.window_section,error=viewer.heatmap_section,anatomy=viewer.anatomy_section,mask=viewer.mask_section),
                 1:dict(ct=v3.ct_section,error=v3.heatmap_section,anatomy=v3.anatomy_section,mask=v3.surface_section)}
        for mode in (0,1):
            stack=AdaptiveStack();self.stacks[mode]=stack;viewer.controls_stack.addWidget(stack)
            for key,section in sources[mode].items():
                page,layout=self.page(key,mode);layout.addWidget(section.take_body());layout.addStretch(1)
                stack.addWidget(page);self.pages[mode,key]=page
        self.effusion_controls={}
        for mode in (0,1):
            page,layout=self.page('effusion',mode)
            controls=EffusionControls(viewer.anatomy_state,'3d' if mode else '2d')
            controls.import_requested.connect(viewer.choose_effusion)
            controls.remove_requested.connect(viewer.clear_effusion)
            layout.addWidget(controls);layout.addStretch(1)
            self.stacks[mode].addWidget(page);self.pages[mode,'effusion']=page
            self.effusion_controls[mode]=controls
        page,layout=self.page('tools',1)
        for section in (v3.clipping_section,v3.focus_section,v3.camera_section,v3.renderer_section):
            layout.addWidget(section)
        layout.addStretch(1);self.stacks[1].addWidget(page);self.pages[1,'tools']=page
        page,layout=self.page('results',0)
        layout.addWidget(viewer.reconstruction_section.take_body())
        viewer.anomaly_section.body_layout.removeWidget(viewer.anomaly_button)
        layout.addWidget(viewer.anomaly_section.take_body());layout.addStretch(1)
        self.stacks[0].addWidget(page);self.pages[0,'results']=page
        # Visibility has one obvious controller: each layer's eye icon.
        for widget in (viewer.show_ct_2d,viewer.show_mask,viewer.error_controls.visible,viewer.anatomy_controls.show_layers,
                       v3.show_ct,v3.show_surface,v3.error_controls.visible,v3.anatomy_controls.show_layers):widget.hide()
        # Destructive/rare actions stay in the existing Advanced section.
        viewer.heatmap_section.body_layout.removeWidget(viewer.remove_error)
        viewer.error_controls.range_section.body_layout.addWidget(viewer.remove_error)
        bottom=QtWidgets.QWidget();bottom_layout=QtWidgets.QVBoxLayout(bottom);bottom_layout.setContentsMargins(16,10,16,14)
        bottom_layout.addWidget(viewer.anomaly_button);sidebar_layout.addWidget(bottom)
        self.handle=SidebarHandle(viewer);body.insertWidget(1,self.handle)
        viewer.sidebar.setFixedWidth(320)
        body.setSpacing(8)
        self.compact_fields(viewer.window_section.body_layout)
        self.compact_fields(v3.ct_section.body_layout)
        viewer.show_ct_2d.toggled.connect(self.sync);viewer.show_mask.toggled.connect(self.sync)
        v3.show_ct.toggled.connect(self.sync);v3.show_surface.toggled.connect(self.sync)
        viewer.error_state.changed.connect(self.sync);viewer.anatomy_state.changed.connect(self.sync)
        viewer.installEventFilter(self)
        viewer.sidebar.installEventFilter(self)
        self.install_toolbar()
        self.context_changed(0)

    def page(self,key,mode):
        widget=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(16,13,16,18);layout.setSpacing(14)
        header=QtWidgets.QHBoxLayout();header.addWidget(label(TITLES[key],'sectionTitle'),1)
        header.addWidget(label('3D' if mode else '2D','chip'));layout.addLayout(header)
        return widget,layout

    @staticmethod
    def compact_fields(layout):
        items=[]
        while layout.count():items.append(layout.takeAt(0))
        i=0
        while i<len(items):
            first=items[i].widget()
            control=items[i+1].widget() if i+1<len(items) else None
            if isinstance(first,QtWidgets.QLabel) and isinstance(control,QtWidgets.QDoubleSpinBox):
                row=QtWidgets.QHBoxLayout();row.addWidget(first,1);control.setFixedWidth(104);row.addWidget(control)
                layout.addLayout(row);i+=2
            else:layout.addItem(items[i]);i+=1

    def install_toolbar(self):
        v=self.v;head=v.home_button.parentWidget().layout()
        for widget in (v.open_nii,v.open_dicom,v.import_error):head.removeWidget(widget);widget.hide()
        head.removeWidget(v.process_ct)
        self.open_button=QtWidgets.QToolButton();self.open_button.setText('Open scan');self.open_button.setIcon(icon('dicom',size=18))
        self.open_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.open_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu=QtWidgets.QMenu(self.open_button);menu.addAction('NIfTI…',v.choose_nifti);menu.addAction('DICOM…',v.choose_dicom)
        self.open_button.setMenu(menu);head.addWidget(self.open_button)
        v.process_ct.setText('Prepare');head.addWidget(v.process_ct)
        self.import_button=QtWidgets.QToolButton();self.import_button.setText('Import');self.import_button.setIcon(icon('nifti',size=18))
        self.import_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.import_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.import_button.setMenu(self.import_menu);head.addWidget(self.import_button)
        self.save_button=QtWidgets.QPushButton('Save scene');self.save_button.setIcon(icon('save',size=18))
        self.save_button.clicked.connect(v.save_current_scene);head.addWidget(self.save_button)
        v.case_name.formatter=short_case_title;v.case_name._update()
        v.info.formatter=short_geometry;v.info._update()
        v.anatomy_controls.import_button.setText('Import heart masks…')
        v.volume_view.anatomy_controls.import_button.setText('Import heart masks…')

    def eventFilter(self,watched,event):
        if watched is self.v.sidebar and event.type() in (QtCore.QEvent.Type.Show,QtCore.QEvent.Type.Hide):
            self.handle.setVisible(event.type()==QtCore.QEvent.Type.Show)
        if watched is self.v and event.type()==QtCore.QEvent.Type.Resize:
            maximum=max(264,min(480,self.v.size().width()-650))
            if self.v.sidebar.width()>maximum:self.v.sidebar.setFixedWidth(maximum)
        return super().eventFilter(watched,event)

    def context_changed(self,index):
        if self.tab!=index:
            old_key=self.selected[self.tab]
            self.positions[f'{self.tab}:{old_key}']=int(self.v.sidebar_positions[self.tab])
        self.tab=index;mode=1 if index==1 else 0
        key=self.selected[index]
        if (mode,key) not in self.pages:key='ct';self.selected[index]=key
        self.stacks[mode].setCurrentWidget(self.pages[mode,key]);self.view_tools.setVisible(mode==1)
        self.sync()

    def select(self,key):
        v=self.v;tab=v.tabs.currentIndex();mode=1 if tab==1 else 0
        if (mode,key) not in self.pages:return
        old=self.selected[tab]
        if old==key:self.sync();return
        self.positions[f'{tab}:{old}']=v.settings_scroll.verticalScrollBar().value()
        self.selected[tab]=key;self.stacks[mode].setCurrentWidget(self.pages[mode,key]);self.sync()
        v.sidebar_restoring=True
        v.sidebar_positions[tab]=self.positions.get(f'{tab}:{key}',0)
        v.switch_settings_tab(tab)

    def open_results(self):
        if self.v.tabs.currentIndex()==1:self.v.tabs.setCurrentIndex(0)
        self.select('results')

    def toggle(self,key,checked):
        v=self.v;mode='3d' if self.tab==1 else '2d'
        if key=='ct':(v.volume_view.show_ct if mode=='3d' else v.show_ct_2d).setChecked(checked)
        elif key=='mask':(v.volume_view.show_surface if mode=='3d' else v.show_mask).setChecked(checked)
        elif key=='error':v.error_state.update('visible'+mode,checked)
        elif key=='effusion':
            state=v.anatomy_state
            migrated=checked and not state.visible.get('pericardial_effusion',True)
            if checked and not state.visible.get('pericardial_effusion',True):
                # Older scenes used a shared part-selection flag. Preserve the
                # other view's hidden appearance when enabling this view only.
                state.show_effusion2d=state.show_effusion3d=False
            if checked:state.visible['pericardial_effusion']=True
            setattr(state,'show_effusion'+mode,bool(checked))
            state.changed.emit('style' if migrated else 'style:'+mode)
        elif key=='anatomy':
            setattr(v.anatomy_state,'show'+mode,checked);v.anatomy_state.changed.emit('style:'+mode)
        self.sync()

    def sync(self,reason=None):
        if not affects(reason,'3d' if self.tab==1 else '2d'):return
        v=self.v;mode='3d' if self.tab==1 else '2d';busy=bool(getattr(v,'ui_busy',False))
        visible=dict(ct=(v.volume_view.show_ct if mode=='3d' else v.show_ct_2d).isChecked(),
                     mask=(v.volume_view.show_surface if mode=='3d' else v.show_mask).isChecked(),
                     error=getattr(v.error_state,'visible'+mode),anatomy=getattr(v.anatomy_state,'show'+mode),
                     effusion=v.anatomy_state.layer_visible('pericardial_effusion',mode))
        available=dict(ct=v.array is not None,mask=v.mask_array is not None,
                       error=v.error_state.array is not None,anatomy=any(k in v.anatomy_state.arrays for k in HEART_PARTS),
                       effusion='pericardial_effusion' in v.anatomy_state.arrays)
        for key,row in self.rows.items():
            row.button.setEnabled(not busy);row.sync(self.selected[self.tab]==key,visible[key],available[key] and not busy)
        for controls in self.effusion_controls.values():
            controls.setEnabled(not busy)
            controls.import_button.setEnabled(v.image is not None and not busy)
        for action in self.import_actions:action.setEnabled(v.image is not None and not busy)
        self.add_button.setEnabled(v.image is not None and not busy)
        self.import_button.setEnabled(v.image is not None and not busy)
        self.open_button.setEnabled(not busy);self.save_button.setEnabled(v.image is not None and not busy)
        self.view_tools.setEnabled(not busy);self.results.setEnabled(not busy)
        self.view_tools.setChecked(self.selected[self.tab]=='tools');self.results.setChecked(self.selected[self.tab]=='results')
        self.draw_swatches()

    def draw_swatches(self):
        v=self.v
        if v.array is not None and self.ct_cache is not v.array:
            array=v.array[v.array.shape[0]//2]
            array=array[::max(1,array.shape[0]//24),::max(1,array.shape[1]//34)]
            grey=np.ascontiguousarray(np.clip((array-array.min())/max(float(np.ptp(array)),1e-8)*255,0,255),dtype=np.uint8)
            image=QtGui.QImage(grey.data,grey.shape[1],grey.shape[0],grey.strides[0],QtGui.QImage.Format.Format_Grayscale8).copy()
            self.rows['ct'].swatch.setPixmap(QtGui.QPixmap.fromImage(image).scaled(34,24,QtCore.Qt.AspectRatioMode.KeepAspectRatio))
            self.ct_cache=v.array
        key=(v.error_state.cmap,stops_key(v.error_state.custom_stops),v.error_state.reverse)
        if key!=getattr(self,'_error_swatch_key',None):
            self._error_swatch_key=key
            pix=QtGui.QPixmap(34,24);pix.fill(QtCore.Qt.GlobalColor.transparent);p=QtGui.QPainter(pix)
            paint_gradient(p,QtCore.QRectF(1,3,32,18),*key);p.end()
            self.rows['error'].swatch.setPixmap(pix)
        if not getattr(self,'_static_swatches_ready',False):
            self._static_swatches_ready=True
            pix=QtGui.QPixmap(34,24);pix.fill(QtCore.Qt.GlobalColor.transparent);p=QtGui.QPainter(pix)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing);p.setPen(QtCore.Qt.PenStyle.NoPen)
            for i,color in enumerate(('#6599ED','#E76573','#77BD76')):p.setBrush(QtGui.QColor(color));p.drawEllipse(1+i*11,8,9,9)
            p.end();self.rows['anatomy'].swatch.setPixmap(pix)
            self.rows['effusion'].swatch.setPixmap(icon('effusion','#E4D154',24).pixmap(24,24))
            self.rows['mask'].swatch.setPixmap(icon('pericardium',size=24).pixmap(24,24))

    def snapshot(self):
        positions=dict(self.positions)
        if not self.v.sidebar_restoring:positions[f'{self.tab}:{self.selected[self.tab]}']=self.v.settings_scroll.verticalScrollBar().value()
        return dict(width=self.v.sidebar.width(),selected={str(k):v for k,v in self.selected.items()},positions=positions)

    def restore(self,settings):
        self.v.sidebar.setFixedWidth(max(264,min(settings.get('width',320),480,self.v.size().width()-650)))
        self.selected={i:settings.get('selected',{}).get(str(i),'ct') for i in (0,1,2)}
        self.positions=dict(settings.get('positions',{}));self.context_changed(self.v.tabs.currentIndex())
