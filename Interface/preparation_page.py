"""Dedicated preparation setup; selecting options never exposes the CT viewer."""
import shutil
from pathlib import Path

from PySide6 import QtCore, QtWidgets
from batch_preparation import SourceQueueDialog, source_paths
from ui_theme import SafeComboBox, ElidedLabel, fold, icon, brand_icon, label


class ScanDropArea(QtWidgets.QFrame):
    files_dropped = QtCore.Signal(object)
    select_requested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('scanDropArea'); self.setAcceptDrops(True)
        layout = QtWidgets.QVBoxLayout(self); layout.setContentsMargins(20,16,20,16)
        layout.setSpacing(7)
        mark = QtWidgets.QLabel(); mark.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        mark.setPixmap(icon('nifti',size=34).pixmap(34,34)); layout.addWidget(mark)
        title = label('Drop CT scans here','dropTitle'); title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        hint = label('Original CT in HU · .nii or .nii.gz','fieldHint')
        hint.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter); layout.addWidget(hint)
        self.select_button = QtWidgets.QPushButton('Select scans')
        self.select_button.clicked.connect(self.select_requested)
        layout.addWidget(self.select_button,0,QtCore.Qt.AlignmentFlag.AlignHCenter)

    @staticmethod
    def dropped_paths(mime):
        urls = mime.urls() if mime.hasUrls() else []
        if not urls or any(not url.isLocalFile() for url in urls): return []
        paths = [url.toLocalFile() for url in urls]
        return paths if all(Path(p).name.lower().endswith(('.nii','.nii.gz')) for p in paths) else []

    def dragEnterEvent(self,event):
        if self.dropped_paths(event.mimeData()): event.acceptProposedAction()
        else: event.ignore()

    def dropEvent(self,event):
        paths = self.dropped_paths(event.mimeData())
        if paths: self.files_dropped.emit(paths); event.acceptProposedAction()
        else: event.ignore()

    def dragMoveEvent(self,event):
        if self.dropped_paths(event.mimeData()): event.acceptProposedAction()
        else: event.ignore()


class PreparationPage(QtWidgets.QWidget):
    start_requested = QtCore.Signal(object,object)
    back_requested = QtCore.Signal()

    def __init__(self,parent=None):
        super().__init__(parent)
        self.setObjectName('preparationPage'); self.sources = []
        self.settings = QtCore.QSettings('Semesterarbeit','HeartCTViewer')
        project = Path(__file__).resolve().parents[1]
        outer = QtWidgets.QVBoxLayout(self); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        brand = QtWidgets.QFrame(); brand.setObjectName('preparationBrand')
        bar = QtWidgets.QHBoxLayout(brand); bar.setContentsMargins(28,14,28,14)
        mark = QtWidgets.QLabel(); mark.setPixmap(brand_icon(30).pixmap(30,30))
        bar.addWidget(mark); bar.addWidget(label('Heart CT','brand')); bar.addStretch()
        outer.addWidget(brand)
        heading = QtWidgets.QHBoxLayout(); heading.setContentsMargins(28,20,28,18); heading.setSpacing(20)
        self.back_button = QtWidgets.QPushButton('Back'); self.back_button.setIcon(icon('back',size=18))
        self.back_button.clicked.connect(self.back_requested); heading.addWidget(self.back_button,0,QtCore.Qt.AlignmentFlag.AlignVCenter)
        titles = QtWidgets.QVBoxLayout(); titles.setSpacing(4)
        titles.addWidget(label('Prepare CT & masks','preparationTitle'))
        titles.addWidget(label('Select scans, choose masks, and prepare your CT for analysis.','subtle',True))
        heading.addLayout(titles,1); outer.addLayout(heading)
        self.scroll = QtWidgets.QScrollArea(); self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QtWidgets.QWidget(); columns = QtWidgets.QHBoxLayout(body)
        columns.setContentsMargins(28,0,28,22); columns.setSpacing(20)
        self.left_panel,left = self.panel('Scans & destination')
        self.right_panel,right = self.panel('Segmentation')
        columns.addWidget(self.left_panel,6); columns.addWidget(self.right_panel,5)
        columns.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.scroll.setWidget(body); outer.addWidget(self.scroll,1)

        self.drop_area = ScanDropArea(); self.drop_area.select_requested.connect(self.select_scans)
        self.drop_area.files_dropped.connect(self.add_sources); left.addWidget(self.drop_area)
        queue_head = QtWidgets.QHBoxLayout()
        self.count_label = label('No scans selected','fieldLabel'); queue_head.addWidget(self.count_label,1)
        self.queue_button = QtWidgets.QPushButton('Edit queue…'); self.queue_button.clicked.connect(self.edit_sources)
        queue_head.addWidget(self.queue_button); left.addLayout(queue_head)
        self.scan_list = QtWidgets.QListWidget(); self.scan_list.setObjectName('preparationScans')
        self.scan_list.setMinimumHeight(76); self.scan_list.setMaximumHeight(116)
        self.scan_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left.addWidget(self.scan_list)
        left.addWidget(label('Save results under','fieldLabel'))
        self.output = QtWidgets.QLineEdit(str(self.settings.value('output_root',str(project/'Interface_Results'))))
        self.output.textChanged.connect(self.output.setToolTip); self.output.setToolTip(self.output.text())
        left.addWidget(self.path_picker(self.output,'Choose results directory',True))
        left.addWidget(label('A separate results folder is created for each scan.','fieldHint',True))
        left.addWidget(label('Existing results','fieldLabel'))
        policies = QtWidgets.QHBoxLayout(); policies.setSpacing(4)
        self.policy_group = QtWidgets.QButtonGroup(self); self.policy_group.setExclusive(True)
        self.reuse_button = QtWidgets.QPushButton('Reuse completed steps')
        self.overwrite_button = QtWidgets.QPushButton('Overwrite')
        for index,button in enumerate((self.reuse_button,self.overwrite_button)):
            button.setObjectName('prepPolicyButton'); button.setCheckable(True)
            self.policy_group.addButton(button,index); policies.addWidget(button,1)
        self.reuse_button.setChecked(True); left.addLayout(policies)
        self.reuse_button.setToolTip('Validate and reuse completed files; generate missing or invalid masks and CT outputs.')
        self.overwrite_button.setToolTip('Rerun selected tasks and replace their outputs. Original input scans are preserved.')
        left.addStretch(1)

        self.mask_row(right,'Pericardium','Heart boundary mask and prepared CT','pericardium','#E64A70',badge='Included')
        self.divider(right)
        self.heart_badge = self.mask_row(right,'Heart structures','Seven high-resolution heart masks','heart_parts','#3268DF')
        self.prepare_for_anomaly = QtWidgets.QCheckBox('Prepare for anomaly detection'); self.prepare_for_anomaly.setChecked(True)
        self.prepare_for_anomaly.setAccessibleName('Prepare heart structures for anomaly detection')
        self.prepare_for_anomaly.setToolTip('Clear this to skip all seven heart-structure masks. The effusion selection is unchanged.')
        right.addWidget(self.prepare_for_anomaly)
        self.requirement_hint = label('Uncheck to leave out the seven heart-structure masks.','fieldHint',True)
        right.addWidget(self.requirement_hint)
        self.divider(right)
        self.effusion_badge = self.mask_row(right,'Pericardial effusion','Saved on original and prepared CT grids','effusion','#8055D8')
        self.prepare_effusion_for_anomaly = QtWidgets.QCheckBox('Prepare for anomaly detection')
        self.prepare_effusion_for_anomaly.setAccessibleName('Prepare pericardial effusion for anomaly detection')
        self.prepare_effusion_for_anomaly.setChecked(True)
        self.prepare_effusion_for_anomaly.setToolTip('Clear this to skip effusion segmentation. Heart-structure selection is unchanged. An empty effusion prediction is valid.')
        right.addWidget(self.prepare_effusion_for_anomaly)
        right.addWidget(label('Uncheck to leave out the effusion mask.','fieldHint',True))
        self.prepare_for_anomaly.toggled.connect(self.update_requirements)
        self.prepare_effusion_for_anomaly.toggled.connect(self.update_requirements)

        advanced_layout = QtWidgets.QVBoxLayout(); right.addLayout(advanced_layout)
        self.advanced = fold(advanced_layout,'Advanced settings')
        self.advanced.header.setToolTip('TotalSegmentator location · GPU / CPU · license information')
        group = self.advanced.body_layout
        group.addWidget(label('TotalSegmentator executable','fieldLabel'))
        candidates = [shutil.which('TotalSegmentator'),str(project/'.venv-totalseg/bin/TotalSegmentator'),
                      str(Path.home()/'.venv/bin/TotalSegmentator'),str(project/'.venv/bin/TotalSegmentator')]
        default = next((p for p in candidates if p and Path(p).is_file()),'')
        self.executable = QtWidgets.QLineEdit(str(self.settings.value('totalseg_executable',default)))
        self.executable.setToolTip('Needed only for segmentation tasks that must run; complete cached results can be reused without it.')
        group.addWidget(self.path_picker(self.executable,'Select TotalSegmentator executable',False))
        group.addWidget(label('Device','fieldLabel')); self.device = SafeComboBox(); self.device.addItems(['gpu','cpu'])
        self.device.setCurrentText(str(self.settings.value('preparation_device','gpu'))); group.addWidget(self.device)
        hint = label('Heart structures require a TotalSegmentator license in the selected environment. '
                     '<a href="https://backend.totalsegmentator.com/license-academic/">Get academic license</a>',
                     'fieldHint',True)
        hint.setTextFormat(QtCore.Qt.TextFormat.RichText); hint.setOpenExternalLinks(True); group.addWidget(hint)
        group.addWidget(label('First use may download model weights. Scans run sequentially.','fieldHint',True))
        right.addWidget(label('Preparation preset','fieldLabel'))
        preset = label('208³ voxels · 1 mm spacing\n−200 to +150 HU · Normalized to 0–1','subtle',True)
        preset.setToolTip('208³ · 1 mm · 15 mm margin · 3 mm mask buffer · original training preparation settings')
        right.addWidget(preset); right.addStretch(1)

        footer = QtWidgets.QFrame(); footer.setObjectName('preparationFooter')
        bottom = QtWidgets.QHBoxLayout(footer); bottom.setContentsMargins(28,14,28,14); bottom.setSpacing(20)
        notes = QtWidgets.QVBoxLayout(); notes.setSpacing(4)
        self.ready_label = label('Select scans to begin','fieldLabel'); notes.addWidget(self.ready_label)
        notes.addWidget(label('Original scans are preserved.','fieldHint'))
        self.error = label('','error',True); self.error.hide(); notes.addWidget(self.error)
        bottom.addLayout(notes,1)
        self.generate_button = QtWidgets.QPushButton('Start preparation'); self.generate_button.setObjectName('startPreparation')
        self.generate_button.setProperty('primary',True); self.generate_button.setIcon(icon('arrow','white',20))
        self.generate_button.clicked.connect(self.validate); bottom.addWidget(self.generate_button)
        outer.addWidget(footer)
        self.update_requirements(); self.update_count()

    @staticmethod
    def panel(title):
        panel = QtWidgets.QFrame(); panel.setObjectName('preparationPanel'); panel.setMinimumWidth(330)
        layout = QtWidgets.QVBoxLayout(panel); layout.setContentsMargins(22,20,22,20); layout.setSpacing(12)
        layout.addWidget(label(title,'preparationSection'))
        return panel,layout

    @staticmethod
    def divider(layout):
        line = QtWidgets.QFrame(); line.setObjectName('preparationDivider'); line.setFixedHeight(1); layout.addWidget(line)

    @staticmethod
    def mask_row(layout,title,description,kind,color,checkbox=None,badge='Required'):
        row = QtWidgets.QHBoxLayout(); row.setSpacing(12)
        mark = QtWidgets.QLabel(); mark.setPixmap(icon(kind,color,30).pixmap(30,30)); row.addWidget(mark,0,QtCore.Qt.AlignmentFlag.AlignTop)
        text = QtWidgets.QVBoxLayout(); text.setSpacing(4)
        text.addWidget(label(title,'preparationMaskTitle')); text.addWidget(label(description,'fieldHint',True))
        if checkbox is not None:text.addWidget(checkbox)
        row.addLayout(text,1)
        state = label(badge,'preparationBadge'); state.setProperty('required',badge=='Required')
        row.addWidget(state,0,QtCore.Qt.AlignmentFlag.AlignVCenter); layout.addLayout(row)
        return state

    def path_picker(self,field,title,folder):
        row = QtWidgets.QWidget(); layout = QtWidgets.QHBoxLayout(row); layout.setContentsMargins(0,0,0,0); layout.setSpacing(8)
        field.setMinimumWidth(0); layout.addWidget(field,1)
        browse = QtWidgets.QPushButton('Browse…'); layout.addWidget(browse)
        def choose():
            if folder:path = QtWidgets.QFileDialog.getExistingDirectory(self,title,field.text())
            else:path,_ = QtWidgets.QFileDialog.getOpenFileName(self,title,field.text(),'All files (*)')
            if path:field.setText(path)
        browse.clicked.connect(choose); return row

    def update_requirements(self,*_):
        required = self.prepare_for_anomaly.isChecked()
        self.heart_badge.setText('Required' if required else 'Not selected'); self.heart_badge.setProperty('required',required)
        effusion = self.prepare_effusion_for_anomaly.isChecked()
        self.effusion_badge.setText('Required' if effusion else 'Not selected'); self.effusion_badge.setProperty('required',effusion)
        for badge in (self.heart_badge,self.effusion_badge):
            badge.style().unpolish(badge); badge.style().polish(badge)

    def select_scans(self):
        paths,_ = QtWidgets.QFileDialog.getOpenFileNames(self,'Select raw CT scans',self.sources[0] if self.sources else '',
                                                       'NIfTI (*.nii *.nii.gz)')
        if paths:self.add_sources(paths)

    def add_sources(self,paths):self.set_sources(self.sources+list(paths))

    def set_sources(self,paths):
        try:validated = source_paths(paths) if paths else []
        except ValueError as exc:self.show_error(str(exc)); return False
        self.sources = validated; self.scan_list.clear(); self.show_error('')
        for path in self.sources:
            item = QtWidgets.QListWidgetItem(); item.setData(QtCore.Qt.ItemDataRole.UserRole,path)
            item.setSizeHint(QtCore.QSize(0,38)); self.scan_list.addItem(item)
            row = QtWidgets.QWidget(); line = QtWidgets.QHBoxLayout(row); line.setContentsMargins(10,2,8,2); line.setSpacing(8)
            mark = QtWidgets.QLabel(); mark.setPixmap(icon('nifti',size=20).pixmap(20,20)); line.addWidget(mark)
            name = ElidedLabel(Path(path).name); name.setToolTip(path); line.addWidget(name,1)
            remove = QtWidgets.QToolButton(); remove.setText('×'); remove.setAccessibleName('Remove '+Path(path).name)
            remove.setToolTip('Remove this scan from the queue'); remove.clicked.connect(lambda checked=False,p=path:self.remove_source(p))
            line.addWidget(remove); self.scan_list.setItemWidget(item,row)
        self.update_count(); return True

    def remove_source(self,path):self.set_sources([p for p in self.sources if p!=path])

    def edit_sources(self):
        dialog = SourceQueueDialog(self.sources,self)
        if dialog.exec()==QtWidgets.QDialog.DialogCode.Accepted:self.set_sources(dialog.selected_sources)

    def update_count(self):
        count = len(self.sources); noun = 'scan' if count==1 else 'scans'
        self.count_label.setText(f'{count} {noun} selected' if count else 'No scans selected')
        self.ready_label.setText(f'{count} {noun} ready to prepare' if count else 'Select scans to begin')
        self.generate_button.setText(f'Start preparation · {count} {noun}' if count else 'Start preparation')
        self.generate_button.setEnabled(bool(count))

    def show_error(self,message):self.error.setText(message); self.error.setVisible(bool(message))

    def validate(self):
        try:
            sources = source_paths(self.sources); output = self.output.text().strip()
            if not output:raise ValueError('Choose a results directory.')
            if len(sources)>1 and (Path(output).expanduser()/'run.json').is_file():
                raise ValueError('For several scans, choose a parent results folder, not a single case folder.')
            self.update_requirements()
            options = dict(source=sources[0],output_root=output,executable=self.executable.text().strip(),device=self.device.currentText(),
                extract_pericardial_effusion=self.prepare_effusion_for_anomaly.isChecked(),extract_heartchambers=self.prepare_for_anomaly.isChecked(),
                require_heart_masks=self.prepare_for_anomaly.isChecked(),require_effusion_mask=self.prepare_effusion_for_anomaly.isChecked(),
                existing_policy='overwrite' if self.overwrite_button.isChecked() else 'skip')
            for key,value in (('totalseg_executable',options['executable']),('output_root',output),
                              ('extract_pericardial_effusion',options['extract_pericardial_effusion']),('preparation_device',options['device'])):
                self.settings.setValue(key,value)
            self.show_error(''); self.start_requested.emit(options,list(sources))
        except ValueError as exc:self.show_error(str(exc))
