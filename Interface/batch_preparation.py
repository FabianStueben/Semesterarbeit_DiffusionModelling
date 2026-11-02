"""Sequential preparation queue and its source/result dialogs."""
import csv
import os
import re
import tempfile
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from PySide6 import QtCore, QtGui, QtWidgets
from processing import run_pipeline, Cancelled
from preparation_cache import atomic_json
from ui_theme import label


def source_paths(paths, check_files=True):
    result, seen, stems = [], set(), {}
    for value in paths:
        path = Path(value).expanduser().resolve()
        if path in seen: continue
        seen.add(path)
        if not path.name.lower().endswith(('.nii', '.nii.gz')) or (check_files and not path.is_file()):
            raise ValueError('Select existing raw CT NIfTI files: ' + str(path))
        stem = path.name[:-7] if path.name.lower().endswith('.nii.gz') else path.name[:-4]
        if stem.casefold() in stems:
            raise ValueError('Different selected scans have the same filename. Rename them so each case is unique:\n'
                             + str(stems[stem.casefold()]) + '\n' + str(path))
        stems[stem.casefold()] = path
        result.append(str(path))
    if not result: raise ValueError('Select at least one original CT NIfTI file.')
    return result


def run_batch(options, sources, cancel=None, report=lambda text: None, stage=lambda text: None,
              preview=None, on_item=lambda index, row: None):
    """Persist status after every case; keep volumes out of the queue report."""
    sources = source_paths(sources)
    cancel = cancel if cancel is not None else threading.Event()
    output_root = Path(options['output_root']).expanduser().resolve()
    if (output_root / 'run.json').is_file():
        raise ValueError('For a batch, choose a common parent results folder, not a single case folder.')
    directory = output_root / 'batches' / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8])
    directory.mkdir(parents=True)
    rows = []
    for source in sources:
        name = Path(source).name
        match = re.search(r'IRM[_ -]?(\d{2})[-_](\d+)', name, re.I)
        rows.append(dict(source=source, scan_id='IRM_'+match[1]+'-'+match[2] if match else name,
                         status='pending', run_dir='', error='', outputs=None))
    summary = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                   report_dir=str(directory), settings={k:v for k,v in options.items() if k!='source'}, cases=rows)

    def save():
        atomic_json(directory / 'batch_report.json', summary)
        fd, temporary = tempfile.mkstemp(prefix='.batch-', suffix='.csv', dir=directory)
        try:
            with os.fdopen(fd, 'w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=['scan_id','source','status','run_dir','error'])
                writer.writeheader()
                writer.writerows({key:row[key] for key in writer.fieldnames} for row in rows)
            os.replace(temporary, directory / 'batch_report.csv')
        finally:
            if os.path.exists(temporary): os.unlink(temporary)
    save()
    report('Batch reports: ' + str(directory))
    try:
        for index, row in enumerate(rows):
            if cancel.is_set(): break
            prefix = f'[{index+1}/{len(rows)}] {Path(row["source"]).name}'
            row['status'] = 'running'; save(); on_item(index, dict(row))
            stage(prefix + ' · starting')
            try:
                case_options = dict(options, source=row['source'])
                outputs = run_pipeline(**case_options, cancel=cancel,
                    report=lambda text,p=prefix:report(p+' · '+text),
                    stage=lambda text,p=prefix:stage(p+' · '+text), preview=preview)
                reused = all(value=='reused' for value in outputs.get('steps',{}).values())
                row.update(status='reused' if reused else 'completed', run_dir=outputs['run_dir'], outputs=outputs)
            except Exception as exc:
                row.update(status='cancelled' if isinstance(exc,Cancelled) else 'failed', error=str(exc))
                if '\nRun folder: ' in row['error']:
                    row['run_dir'] = row['error'].rsplit('\nRun folder: ',1)[1]
                report(prefix + ' · ' + row['status'].upper() + ': ' + str(exc))
            save(); on_item(index, dict(row))
            if row['status']=='cancelled': cancel.set(); break
        for index, row in enumerate(rows):
            if row['status']=='pending':
                row['status']='not_started'; on_item(index,dict(row))
        summary['status'] = 'cancelled' if cancel.is_set() else 'completed_with_errors' if any(r['status']=='failed' for r in rows) else 'completed'
        summary['finished_utc'] = datetime.now(timezone.utc).isoformat()
        summary['counts'] = dict(Counter(row['status'] for row in rows))
        save()
        return summary
    except Exception as exc:
        summary.update(status='failed', error=str(exc), finished_utc=datetime.now(timezone.utc).isoformat())
        save()
        raise


class SourceQueueDialog(QtWidgets.QDialog):
    def __init__(self, paths=(), parent=None):
        super().__init__(parent)
        self.setWindowTitle('CT preparation queue');self.resize(800,480)
        layout=QtWidgets.QVBoxLayout(self)
        layout.addWidget(label('Select original CT NIfTI files in HU. One scan runs at a time.','fieldHint',True))
        self.list=QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(self.list,1)
        actions=QtWidgets.QHBoxLayout()
        for text,slot in [('Add files…',self.add_files),('Add folder…',self.add_folder),('Remove selected',self.remove_selected)]:
            button=QtWidgets.QPushButton(text);button.clicked.connect(slot);actions.addWidget(button)
        layout.addLayout(actions)
        self.error=label('','error',True);layout.addWidget(self.error)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.validate);buttons.rejected.connect(self.reject);layout.addWidget(buttons)
        self.add_paths(paths)

    def paths(self): return [self.list.item(i).text() for i in range(self.list.count())]
    def add_paths(self,paths):
        existing=set(self.paths())
        for value in paths:
            path=str(Path(value).expanduser().resolve())
            if path not in existing:self.list.addItem(path);existing.add(path)
    def add_files(self):
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,'Add raw CT scans','','NIfTI (*.nii *.nii.gz)')
        self.add_paths(paths)
    def add_folder(self):
        folder=QtWidgets.QFileDialog.getExistingDirectory(self,'Add NIfTI files from folder')
        if folder:
            self.add_paths(sorted(str(p) for p in Path(folder).iterdir() if p.is_file() and p.name.lower().endswith(('.nii','.nii.gz'))))
            self.error.setText('Review the list: include original CT scans only, and remove masks or prepared scans.')
    def remove_selected(self):
        for item in self.list.selectedItems():self.list.takeItem(self.list.row(item))
    def validate(self):
        try:self.selected_sources=source_paths(self.paths());self.accept()
        except ValueError as exc:self.error.setText(str(exc))


class BatchResultsDialog(QtWidgets.QDialog):
    open_case=QtCore.Signal(object)
    def __init__(self,sources,parent=None):
        super().__init__(parent)
        self.setWindowTitle('Preparation batch results');self.resize(980,520)
        self.rows=[dict(source=p,status='pending',run_dir='',error='',outputs=None) for p in sources]
        self.running=True;self.report_dir=None
        layout=QtWidgets.QVBoxLayout(self)
        self.summary=label('Preparing scans sequentially…','heading',True);layout.addWidget(self.summary)
        self.table=QtWidgets.QTableWidget(len(sources),4)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.setStyleSheet('QTableWidget {background:white; alternate-background-color:#F4F7FB; '
                                 'gridline-color:#E0E7F0; border:1px solid #D6DFEB;} '
                                 'QHeaderView::section {background:#EBF1F8; color:#283D58; '
                                 'padding:7px; border:0; border-right:1px solid #D6DFEB; font-weight:600;}')
        self.table.setHorizontalHeaderLabels(['CT scan','Status','Results folder','Details'])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0,290);self.table.setColumnWidth(1,110);self.table.setColumnWidth(2,210)
        layout.addWidget(self.table,1)
        self.details=QtWidgets.QPlainTextEdit();self.details.setReadOnly(True);self.details.setMaximumHeight(90)
        layout.addWidget(self.details)
        actions=QtWidgets.QHBoxLayout()
        self.open_button=QtWidgets.QPushButton('Open selected case');self.open_button.clicked.connect(self.open_selected)
        actions.addWidget(self.open_button)
        self.folder_button=QtWidgets.QPushButton('Open selected results folder');self.folder_button.clicked.connect(self.open_folder)
        actions.addWidget(self.folder_button)
        self.report_button=QtWidgets.QPushButton('Open batch report folder');self.report_button.clicked.connect(self.open_report)
        actions.addWidget(self.report_button);layout.addLayout(actions)
        close=QtWidgets.QPushButton('Close');close.clicked.connect(self.close);layout.addWidget(close)
        self.table.itemSelectionChanged.connect(self.selection_changed)
        self.table.itemDoubleClicked.connect(lambda _:self.open_selected())
        for i,row in enumerate(self.rows):self.update_item(i,row)
        self.selection_changed()

    def update_item(self,index,row):
        self.rows[index]=dict(row)
        values=[Path(row['source']).name,row['status'].replace('_',' '),row.get('run_dir',''),row.get('error','')]
        for column,text in enumerate(values):
            item=QtWidgets.QTableWidgetItem(text);item.setToolTip(row['source'] if column==0 else text)
            if column==1:
                colors={'completed':'#19754A','reused':'#3268DF','failed':'#C23949','cancelled':'#98631E',
                        'not_started':'#71829A','pending':'#71829A','running':'#3268DF'}
                item.setForeground(QtGui.QColor(colors.get(row['status'],'#233249')))
            self.table.setItem(index,column,item)
        self.selection_changed()
    def selected(self):
        index=self.table.currentRow()
        return self.rows[index] if 0<=index<len(self.rows) else None
    def selection_changed(self):
        row=self.selected()
        self.open_button.setEnabled(not self.running and bool(row and row.get('outputs')))
        self.folder_button.setEnabled(bool(row and row.get('run_dir') and Path(row['run_dir']).is_dir()))
        self.report_button.setEnabled(bool(self.report_dir))
        self.details.setPlainText((row['source']+'\n'+row.get('run_dir','')+'\n'+row.get('error','')) if row else '')
    def set_running(self,running):self.running=running;self.selection_changed()
    def finish(self,report):
        self.report_dir=report['report_dir'];counts=report['counts']
        good=counts.get('completed',0)+counts.get('reused',0)
        self.summary.setText(f"{report['status'].replace('_',' ').capitalize()} · {good} ready · {counts.get('failed',0)} failed · "
                             f"{counts.get('cancelled',0)+counts.get('not_started',0)} stopped/not started")
        self.set_running(False)
        ready=[index for index,row in enumerate(self.rows) if row.get('outputs')]
        if self.rows:self.table.selectRow(ready[-1] if ready else 0)
    def open_selected(self):
        row=self.selected()
        if not self.running and row and row.get('outputs'):self.open_case.emit(row['outputs'])
    def open_folder(self):
        row=self.selected()
        if row and row.get('run_dir'):QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(row['run_dir']))
    def open_report(self):
        if self.report_dir:QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.report_dir))
