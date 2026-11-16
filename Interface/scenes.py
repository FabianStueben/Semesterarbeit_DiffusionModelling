"""Portable Heart CT scenes: versioned JSON plus embedded image data; no pickle."""
import json
import math
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PySide6 import QtCore,QtWidgets
from anatomy_data import PARTS
from anomaly_runs import MAP_NAMES,RECON_NAMES,OPTIONAL_MAP_NAMES,OPTIONAL_RECON_NAMES
from palettes import CMAPS,validate_palette

FORMAT='heart-ct-scene'
VERSION=1
STYLE=('roi','cmap','low','high','gamma','opacity2d','opacity3d','brightness3d','visible2d','visible3d')
TWO_D=('preset','level','width','show_mask','opacity','show_ct_2d')
THREE_D=('backend','show_ct','show_surface','density','ct_palette','surface_opacity','lower','upper',
         'crop','inside_only','exclude_errors','clip_enabled','clip_axis','clip_position','flip','show_cut_slice','show_plane')
MAPS=tuple(MAP_NAMES)+tuple(OPTIONAL_MAP_NAMES)
RECONS=tuple(RECON_NAMES)+tuple(OPTIONAL_RECON_NAMES)
ASSETS={'image':'data/display_ct.mha','native_image':'data/native_ct.mha','native_mask':'data/native_mask.mha',
        'mask':'data/mask.npy','error':'data/error.npy','reconstruction':'data/reconstruction.npy'}
ASSETS.update({f'anatomy_{key}':f'data/anatomy_{key}.npy' for key in PARTS})
ASSETS.update({f'native_anatomy_{key}':f'data/native_anatomy_{key}.mha' for key in PARTS})
ALLOWED={'scene.json',*ASSETS.values(),*[f'generated/{key}.nii.gz' for key in MAPS+RECONS]}


def controls(owner,names):
    result={}
    for name in names:
        item=getattr(owner,name)
        if isinstance(item,QtWidgets.QCheckBox):result[name]=item.isChecked()
        elif isinstance(item,QtWidgets.QComboBox):result[name]=item.currentIndex()
        else:result[name]=item.value()
    return result


def restore_controls(owner,names,values):
    for name in names:
        if name not in values:continue
        item=getattr(owner,name);old=item.blockSignals(True)
        try:
            if isinstance(item,QtWidgets.QCheckBox):item.setChecked(values[name])
            elif isinstance(item,QtWidgets.QComboBox):item.setCurrentIndex(values[name])
            else:item.setValue(values[name])
        finally:item.blockSignals(old)


def folds(viewer):
    groups={}
    for prefix,owner,names in [
        ('2d',viewer,('heatmap_section','window_section','mask_section','anatomy_section','reconstruction_section','anomaly_section')),
        ('3d',viewer.volume_view,('heatmap_section','ct_section','surface_section','focus_section',
                                'clipping_section','camera_section','renderer_section','anatomy_section'))]:
        for name in names:groups[prefix+'.'+name]=getattr(owner,name)
    groups['2d.error_range']=viewer.error_controls.range_section
    groups['3d.error_range']=viewer.volume_view.error_controls.range_section
    return groups


def slice_state(view):
    return dict(index=view.slider.value(),xlim=list(view.ax.get_xlim()),ylim=list(view.ax.get_ylim()))


def restore_slice(view,state):
    if view.array is None:return
    view.slider.setValue(state['index'])
    view.ax.set_xlim(*state['xlim']);view.ax.set_ylim(*state['ylim'])
    view.canvas.draw_idle()


def camera_state(volume):
    if volume.volume is None or volume.renderer is None:return None
    camera=volume.renderer.GetActiveCamera()
    return dict(position=list(camera.GetPosition()),focal_point=list(camera.GetFocalPoint()),
                view_up=list(camera.GetViewUp()),view_angle=camera.GetViewAngle(),
                parallel_projection=bool(camera.GetParallelProjection()),parallel_scale=camera.GetParallelScale(),
                clipping_range=list(camera.GetClippingRange()))


def restore_camera(volume,state):
    if state is None or volume.volume is None:return
    camera=volume.renderer.GetActiveCamera()
    for key,setter in [('position','SetPosition'),('focal_point','SetFocalPoint'),('view_up','SetViewUp'),
                       ('clipping_range','SetClippingRange')]:getattr(camera,setter)(*state[key])
    camera.SetViewAngle(state['view_angle']);camera.SetParallelProjection(state['parallel_projection'])
    camera.SetParallelScale(state['parallel_scale']);volume.render()


def capture(viewer):
    # Finish edits before taking a consistent snapshot of data and controls.
    for spin in viewer.findChildren(QtWidgets.QAbstractSpinBox):spin.interpretText()
    viewer.volume_view.flush_updates(render=False)
    state=viewer.error_state
    offsets=dict(viewer.sidebar_positions)
    if not viewer.sidebar_restoring:offsets[viewer.sidebar_tab]=viewer.settings_scroll.verticalScrollBar().value()
    config=controls(viewer.volume_view,THREE_D)
    if config['upper']<=config['lower']:raise ValueError('Set the 3D CT intensity maximum greater than its minimum before saving.')
    comparison=(dict(orientation=viewer.comparison.orientation.currentIndex(),index=viewer.comparison.slider.value(),
                     views=[slice_state(v) for v in viewer.comparison.views]) if viewer.reconstruction is not None else
                dict(orientation=0,index=0,views=[dict(index=0,xlim=[0.,1.],ylim=[0.,1.]) for _ in range(3)]))
    document=dict(format=FORMAT,version=VERSION,case_name=viewer.case_name.full_text,
        mask_name=viewer.mask_info.full_text,error_name=state.name,error_metadata=state.metadata,
        reconstruction_name=viewer.tabs.tabToolTip(2) or 'Reconstruction',
        error_style={name:getattr(state,name) for name in STYLE},two_d=controls(viewer,TWO_D),three_d=config,
        slices=[slice_state(v) for v in viewer.views],
        comparison=comparison,
        volume_built=viewer.volume_view.volume is not None,camera=camera_state(viewer.volume_view),
        built_settings=getattr(viewer.volume_view,'built_settings',None),
        folds={key:group.is_expanded() for key,group in folds(viewer).items()},
        sidebar_positions={str(k):v for k,v in offsets.items()},tab=viewer.tabs.currentIndex(),
        window=dict(width=viewer.size().width(),height=viewer.size().height(),maximized=viewer.isMaximized()),
        generated_selection=viewer.anomaly_map_choice.currentIndex(),results_directory=viewer.current_results_dir)
    document.update(source_ct_path=viewer.source_ct_path,case_directory=viewer.case_directory,
                    anomaly_run_metadata=viewer.anomaly_run_metadata,
                    comparison_run_metadata=viewer.comparison_run_metadata,
                    comparison_baseline=viewer.comparison_baseline)
    document['error_palette']=state.palette_settings()
    document['inspector']=viewer.inspector.snapshot()
    data=dict(image=sitk.Image(viewer.image),native_image=sitk.Image(viewer.native_image),
              native_mask=sitk.Image(viewer.native_mask) if viewer.native_mask is not None else None,
              mask=np.array(viewer.mask_array,copy=True) if viewer.mask_array is not None else None,
              error=np.array(state.array,copy=True) if state.array is not None else None,
              reconstruction=np.array(viewer.reconstruction,copy=True) if viewer.reconstruction is not None else None)
    generated={**viewer.anomaly_maps,**viewer.anomaly_reconstructions}
    anatomy = viewer.anatomy_state
    document['anatomy'] = dict(visible=dict(anatomy.visible), show2d=anatomy.show2d, show3d=anatomy.show3d,
                               opacity2d=anatomy.opacity2d, opacity3d=anatomy.opacity3d)
    document['effusion_style']={key:getattr(anatomy,key.replace('show','show_effusion').replace('opacity','opacity_effusion')) for key in ('show2d','show3d','opacity2d','opacity3d')}
    data.update({f'anatomy_{key}':np.array(array,copy=True) for key,array in anatomy.arrays.items()})
    data.update({f'native_anatomy_{key}':sitk.Image(image) for key,image in viewer.native_heart_parts.items()})
    return document,data,dict(generated)


def save_scene(path,document,data,generated):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp_path=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=str(path.parent));os.close(fd)
    try:
        with tempfile.TemporaryDirectory(prefix='heart_scene_save_') as folder:
            folder=Path(folder);manifest=dict(document,assets={},generated={})
            with zipfile.ZipFile(temp_path,'w',allowZip64=True) as archive:
                for key,value in data.items():
                    if value is None:continue
                    name=ASSETS[key];target=folder/Path(name).name
                    if isinstance(value,sitk.Image):
                        sitk.WriteImage(value,str(target),True)
                        archive.write(target,name,compress_type=zipfile.ZIP_STORED)
                    else:
                        np.save(target,value,allow_pickle=False)
                        archive.write(target,name,compress_type=zipfile.ZIP_DEFLATED)
                    manifest['assets'][key]=name
                for key in MAPS+RECONS:
                    source=generated.get(key)
                    if source and Path(source).is_file():
                        name=f'generated/{key}.nii.gz'
                        archive.write(source,name,compress_type=zipfile.ZIP_STORED)
                        manifest['generated'][key]=name
                archive.writestr('scene.json',json.dumps(manifest,indent=2,allow_nan=False),compress_type=zipfile.ZIP_DEFLATED)
        os.replace(temp_path,path)
    finally:
        if os.path.exists(temp_path):os.unlink(temp_path)


def validate_document(doc):
    if not isinstance(doc,dict) or doc.get('format')!=FORMAT or doc.get('version')!=VERSION:
        raise ValueError('Unsupported Heart CT scene format or version.')
    def numeric_tree(value,depth=0):
        if depth>24:raise ValueError('Scene metadata is too deeply nested.')
        if isinstance(value,float) and not math.isfinite(value):raise ValueError('Non-finite scene setting.')
        if isinstance(value,dict):
            for v in value.values():numeric_tree(v,depth+1)
        elif isinstance(value,list):
            for v in value:numeric_tree(v,depth+1)
    numeric_tree(doc)
    for name in ('case_name','mask_name','error_name','reconstruction_name'):
        if not isinstance(doc.get(name),str):raise ValueError('Invalid scene name.')
    if not isinstance(doc.get('error_metadata'),dict):raise ValueError('Invalid error metadata.')
    metadata=doc['error_metadata']
    if 'map_label' in metadata and not isinstance(metadata['map_label'],str):raise ValueError('Invalid map label.')
    if 'coverage' in metadata and (not isinstance(metadata['coverage'],(int,float)) or not 0<=metadata['coverage']<=1):raise ValueError('Invalid spatial coverage.')
    if doc.get('results_directory') is not None and not isinstance(doc['results_directory'],str):raise ValueError('Invalid results directory.')
    for key in ('source_ct_path','case_directory'):
        if doc.get(key) is not None and not isinstance(doc[key],str):raise ValueError('Invalid scene case path.')
    for key in ('anomaly_run_metadata','comparison_run_metadata'):
        if not isinstance(doc.get(key,{}),dict):raise ValueError('Invalid anomaly run metadata.')
    if type(doc.get('comparison_baseline',False)) is not bool:raise ValueError('Invalid comparison method.')
    if type(doc.get('volume_built')) is not bool:raise ValueError('Invalid 3D scene state.')
    window=doc.get('window',{})
    if any(type(window.get(k)) is not int or not 1<=window[k]<=16384 for k in ('width','height')):
        raise ValueError('Invalid scene window size.')
    if type(window.get('maximized')) is not bool:raise ValueError('Invalid scene window state.')
    built=doc.get('built_settings')
    if built is not None and (set(built)!=set(('backend','crop','inside_only'))
        or type(built['backend']) is not int or built['backend'] not in (0,1)
        or type(built['crop']) is not bool or type(built['inside_only']) is not bool):raise ValueError('Invalid 3D build settings.')
    for group,names in [('two_d',TWO_D),('three_d',THREE_D)]:
        if not isinstance(doc.get(group),dict) or set(doc[group])!=set(names):raise ValueError('Incomplete scene controls.')
    bools=('show_mask','show_ct_2d','show_ct','show_surface','crop','inside_only','exclude_errors','clip_enabled','flip','show_cut_slice','show_plane')
    checks={**doc['two_d'],**doc['three_d']}
    for key,value in checks.items():
        if key in bools:
            if type(value) is not bool:raise ValueError('Invalid checkbox setting.')
        elif not isinstance(value,(int,float)) or isinstance(value,bool):raise ValueError('Invalid numeric setting.')
    for name,upper in [('preset',3),('backend',1),('ct_palette',1),('clip_axis',2)]:
        if type(checks[name]) is not int or not 0<=checks[name]<=upper:raise ValueError('Invalid selection setting.')
    for name in ('density','surface_opacity','opacity'):
        if type(checks[name]) is not int or not 0<=checks[name]<=100:raise ValueError('Invalid opacity setting.')
    if (type(checks['clip_position']) is not int or not 0<=checks['clip_position']<=1000
        or not .001<=checks['width']<=200000 or not -100000<=checks['level']<=100000
        or not -10000<=checks['lower']<checks['upper']<=10000):
        raise ValueError('Invalid display range.')
    if doc.get('tab') not in (0,1,2):raise ValueError('Invalid active scene tab.')
    style=doc.get('error_style',{})
    if set(style)!=set(STYLE) or style['cmap'] not in CMAPS or style['roi'] not in ('Whole volume','CT foreground (>0)','Pericardium mask'):
        raise ValueError('Invalid heatmap settings.')
    if 'error_palette' in doc:
        palette=validate_palette(doc['error_palette'])
        if palette['cmap']!=style['cmap']:raise ValueError('Conflicting scene palette settings.')
    if 'inspector' in doc:
        view=doc['inspector']
        if (not isinstance(view,dict) or type(view.get('width')) is not int or not 264<=view['width']<=480
                or not isinstance(view.get('selected'),dict)
                or any(k not in ('0','1','2') or v not in ('ct','error','anatomy','effusion','mask','tools','results') for k,v in view['selected'].items())
                or not isinstance(view.get('positions',{}),dict)
                or any(not isinstance(k,str) or type(v) is not int or not 0<=v<2**31 for k,v in view.get('positions',{}).items())):
            raise ValueError('Invalid layer inspector settings.')
    if not 0<=style['low']<style['high'] or not .2<=style['gamma']<=5 or not .25<=style['brightness3d']<=4:
        raise ValueError('Invalid heatmap range or contrast.')
    if any(not 0<=style[name]<=1 for name in ('opacity2d','opacity3d')):raise ValueError('Invalid heatmap opacity.')
    if any(type(style[name]) is not bool for name in ('visible2d','visible3d')):raise ValueError('Invalid heatmap visibility.')
    def view_valid(view):
        if type(view.get('index')) is not int or view['index']<0:raise ValueError('Invalid slice index.')
        for name in ('xlim','ylim'):
            values=view.get(name)
            if not isinstance(values,list) or len(values)!=2 or values[0]==values[1] or not all(isinstance(x,(int,float)) for x in values):
                raise ValueError('Invalid slice viewport.')
    if len(doc.get('slices',[]))!=3:raise ValueError('Expected three slice viewports.')
    for view in doc['slices']:view_valid(view)
    comp=doc.get('comparison',{})
    if comp.get('orientation') not in (0,1,2) or len(comp.get('views',[]))!=3:raise ValueError('Invalid comparison scene.')
    for view in comp['views']:view_valid(view)
    camera=doc.get('camera')
    if camera is not None:
        if type(camera.get('parallel_projection')) is not bool:raise ValueError('Invalid camera projection.')
        for key,n in [('position',3),('focal_point',3),('view_up',3),('clipping_range',2)]:
            if not isinstance(camera.get(key),list) or len(camera[key])!=n or not all(isinstance(x,(int,float)) for x in camera[key]):raise ValueError('Invalid camera.')
        if not 0<camera.get('view_angle',0)<180 or camera.get('parallel_scale',0)<=0:raise ValueError('Invalid camera scale.')
        if camera['clipping_range'][0]<=0 or camera['clipping_range'][1]<=camera['clipping_range'][0]:raise ValueError('Invalid camera clipping range.')
    if not isinstance(doc.get('folds'),dict) or any(type(x) is not bool for x in doc['folds'].values()):raise ValueError('Invalid panel state.')
    if not isinstance(doc.get('sidebar_positions'),dict) or any(type(v) is not int or v<0 for v in doc['sidebar_positions'].values()):raise ValueError('Invalid sidebar offset.')
    if doc.get('generated_selection') not in range(6):raise ValueError('Invalid generated map selection.')
    anatomy=doc.get('anatomy')
    if anatomy is not None:
        if not isinstance(anatomy,dict) or set(anatomy)!=set(('visible','show2d','show3d','opacity2d','opacity3d')):
            raise ValueError('Invalid anatomy settings.')
        if not isinstance(anatomy['visible'],dict) or set(anatomy['visible'])-set(PARTS):
            raise ValueError('Invalid anatomy labels.')
        if any(type(value) is not bool for value in [anatomy['show2d'],anatomy['show3d'],*anatomy['visible'].values()]):
            raise ValueError('Invalid anatomy visibility.')
        if any(type(anatomy[key]) not in (int,float) or not 0<=anatomy[key]<=1 for key in ('opacity2d','opacity3d')):
            raise ValueError('Invalid anatomy opacity.')
    if 'effusion_style' in doc:
        effusion=doc['effusion_style']
        if (not isinstance(effusion,dict) or set(effusion)!=set(('show2d','show3d','opacity2d','opacity3d'))
                or any(type(effusion[k]) is not bool for k in ('show2d','show3d'))
                or any(type(effusion[k]) not in (int,float) or not 0<=effusion[k]<=1 for k in ('opacity2d','opacity3d'))):
            raise ValueError('Invalid independent effusion style.')
    for key,name in doc.get('assets',{}).items():
        if ASSETS.get(key)!=name:raise ValueError('Invalid scene asset path.')
    if not {'image','native_image'}.issubset(doc.get('assets',{})):raise ValueError('Scene is missing its CT volumes.')
    for key,name in doc.get('generated',{}).items():
        if key not in MAPS+RECONS or name!=f'generated/{key}.nii.gz':raise ValueError('Invalid generated map path.')


def read_local_image(path):
    # MHA must contain its own pixels, never refer to an external data file.
    with Path(path).open('rb') as handle:
        found=False
        for _ in range(10000):
            line=handle.readline(1024*1024).strip()
            if not line:break
            if line.startswith(b'ElementDataFile'):
                if line.strip()!=b'ElementDataFile = LOCAL':raise ValueError('Scene image contains an external pixel-file reference.')
                found=True
                break
        else:raise ValueError('Invalid embedded image header.')
        if not found:raise ValueError('Embedded image is missing its local pixels.')
    image=sitk.ReadImage(str(path))
    if image.GetDimension()!=3 or image.GetNumberOfComponentsPerPixel()!=1 or not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
        raise ValueError('Scene contains an invalid scalar CT volume.')
    return image


def load_scene(path):
    cache=tempfile.TemporaryDirectory(prefix='heart_scene_')
    try:
        with zipfile.ZipFile(path) as archive:
            entries=archive.infolist();names=[entry.filename for entry in entries]
            if len(set(names))!=len(names) or any(name not in ALLOWED for name in names):raise ValueError('Unexpected or duplicate scene contents.')
            if sum(entry.file_size for entry in entries)>8*1024**3 or any(entry.file_size>2*1024**3 for entry in entries):raise ValueError('Scene is too large.')
            if archive.getinfo('scene.json').file_size>1024**2:raise ValueError('Scene metadata is too large.')
            doc=json.loads(archive.read('scene.json'))
            validate_document(doc)
            required=set(doc['assets'].values())|set(doc.get('generated',{}).values())
            if not required.issubset(names):raise ValueError('Scene is missing embedded data.')
            paths={}
            for name in required:
                target=Path(cache.name)/name;target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(name) as source,target.open('wb') as dest:shutil.copyfileobj(source,dest,1024*1024)
                paths[name]=str(target)
        data={}
        for key,name in doc['assets'].items():
            data[key]=read_local_image(paths[name]) if name.endswith('.mha') else np.load(paths[name],allow_pickle=False)
        image=data['image'];shape=tuple(reversed(image.GetSize()))
        if not np.allclose(image.GetDirection(),np.eye(3).ravel(),atol=1e-5,rtol=0):raise ValueError('Scene display grid must be axis-aligned LPS.')
        for key in ('mask','error','reconstruction'):
            value=data.get(key)
            if value is not None:
                if value.shape!=shape or value.dtype.kind not in 'biuf' or not np.isfinite(value).all():raise ValueError('Invalid embedded '+key+'.')
                if key=='mask' and (not np.isin(value,(0,1)).all() or not value.any()):raise ValueError('Invalid embedded mask.')
                if key=='error' and value.min()<0:raise ValueError('Invalid negative error values.')
        for key in PARTS:
            array=data.get('anatomy_'+key)
            if array is not None and (array.shape!=shape or array.dtype.kind not in 'biuf' or not np.isin(array,(0,1)).all()):
                raise ValueError('Invalid anatomy mask: '+key)
            native=data.get('native_anatomy_'+key)
            if native is not None and not np.isin(sitk.GetArrayViewFromImage(native),(0,1)).all():
                raise ValueError('Invalid native anatomy mask: '+key)
        native_mask=data.get('native_mask')
        if native_mask is not None:
            values=sitk.GetArrayViewFromImage(native_mask)
            if not np.isin(values,(0,1)).all() or not values.any():raise ValueError('Invalid native mask.')
        for axis,view in enumerate(doc['slices']):
            if view['index']>=shape[axis]:raise ValueError('Slice outside scene volume.')
        comp=doc['comparison']
        if comp.get('index',-1) not in range(shape[comp['orientation']]):raise ValueError('Comparison slice outside volume.')
        for view in comp['views']:
            if view['index']>=shape[comp['orientation']]:raise ValueError('Comparison viewport outside volume.')
        generated={key:paths[name] for key,name in doc.get('generated',{}).items()}
        return dict(document=doc,data=data,generated=generated,cache=cache)
    except Exception:
        cache.cleanup()
        raise


class SceneWorker(QtCore.QThread):
    loaded=QtCore.Signal(object)
    saved=QtCore.Signal(str)
    failed=QtCore.Signal(str)
    def __init__(self,path,snapshot=None,parent=None):
        super().__init__(parent);self.path=path;self.snapshot=snapshot
    def run(self):
        try:
            if self.snapshot is None:self.loaded.emit(load_scene(self.path))
            else:
                save_scene(self.path,*self.snapshot)
                self.saved.emit(str(self.path))
        except Exception as exc:self.failed.emit(str(exc))
        finally:self.snapshot=None


def apply(viewer,result):
    doc,data=result['document'],result['data']
    viewer.set_volume(data['image'],sitk.GetArrayFromImage(data['image']),doc['case_name'],native_image=data['native_image'])
    viewer.scene_cache=result['cache']
    if data.get('mask') is not None:viewer.set_mask(data['mask'],doc['mask_name'],native_mask=data.get('native_mask'))
    arrays={key:data['anatomy_'+key] for key in PARTS if 'anatomy_'+key in data}
    native={key:data['native_anatomy_'+key] for key in PARTS if 'native_anatomy_'+key in data}
    viewer.set_anatomy(arrays,native_images=native or None)
    anatomy=doc.get('anatomy',{})
    state=viewer.anatomy_state
    for key in ('show2d','show3d','opacity2d','opacity3d'):
        if key in anatomy:setattr(state,key,anatomy[key])
    for key in ('show2d','show3d','opacity2d','opacity3d'):
        target=key.replace('show','show_effusion').replace('opacity','opacity_effusion')
        setattr(state,target,doc.get('effusion_style',{}).get(key,anatomy.get(key,getattr(state,target))))
    state.visible={key:anatomy.get('visible',{}).get(key,True) for key in arrays}
    state.changed.emit('style')
    viewer.source_ct_path=doc.get('source_ct_path');viewer.case_directory=doc.get('case_directory')
    viewer.anomaly_run_metadata=doc.get('anomaly_run_metadata',{})
    if data.get('reconstruction') is not None:
        viewer.set_reconstruction(data['reconstruction'],doc['reconstruction_name'],{},
                                  run_metadata=doc.get('comparison_run_metadata'),baseline=doc.get('comparison_baseline',False))
    if data.get('error') is not None:viewer.set_error_map(data['error'],doc['error_name'],doc.get('error_metadata',{}))
    state=viewer.error_state
    for name in STYLE:setattr(state,name,doc['error_style'][name])
    for name,value in validate_palette(doc.get('error_palette',{'cmap':doc['error_style']['cmap']})).items():setattr(state,name,value)
    if state.roi=='Pericardium mask' and state.mask is None:state.roi='Whole volume'
    state.refresh_support();state.changed.emit('data')
    restore_controls(viewer,TWO_D,doc['two_d'])
    viewer.update_window();viewer.update_mask_style();viewer.update_2d_visibility()
    for view,saved in zip(viewer.views,doc['slices']):restore_slice(view,saved)
    if viewer.reconstruction is not None:
        viewer.comparison.orientation.setCurrentIndex(doc['comparison']['orientation'])
        viewer.comparison.move(doc['comparison']['index'])
        for view,saved in zip(viewer.comparison.views,doc['comparison']['views']):restore_slice(view,saved)
    volume=viewer.volume_view
    restore_controls(volume,THREE_D,doc['three_d'])
    volume.update_error_mask_status()
    if doc.get('volume_built'):
        restore_controls(volume,('backend','crop','inside_only'),doc.get('built_settings') or doc['three_d'])
        volume.build()
        restore_controls(volume,THREE_D,doc['three_d'])
        volume.update_appearance();volume.update_clip();volume.update_error_mask_status()
        volume.flush_updates(render=False)
        restore_camera(volume,doc.get('camera'))
        if doc.get('built_settings') and any(doc['built_settings'][k]!=doc['three_d'][k] for k in ('backend','crop','inside_only')):
            volume.mark_stale()
    for key,group in folds(viewer).items():
        if key in doc['folds']:group.set_expanded(doc['folds'][key])
    viewer.anomaly_maps={key:value for key,value in result['generated'].items() if key in MAPS}
    viewer.anomaly_reconstructions={key:value for key,value in result['generated'].items() if key in RECONS}
    if not set(RECON_NAMES).issubset(viewer.anomaly_reconstructions) or not set(MAP_NAMES).issubset(viewer.anomaly_maps):
        viewer.anomaly_maps={};viewer.anomaly_reconstructions={}
    viewer.configure_anomaly_results(viewer.anomaly_run_metadata)
    viewer.anomaly_map_choice.setCurrentIndex(min(doc['generated_selection'],viewer.anomaly_map_choice.count()-1))
    viewer.current_results_dir=doc.get('results_directory')
    viewer.open_results_button.setEnabled(bool(viewer.current_results_dir and Path(viewer.current_results_dir).is_dir()))
    viewer.processing_panel.hide()
    window=doc.get('window',{})
    viewer.showNormal()
    viewer.resize(max(1024,int(window.get('width',1440))),max(720,int(window.get('height',900))))
    if window.get('maximized'):viewer.showMaximized()
    viewer.sidebar_positions={index:int(doc['sidebar_positions'].get(str(index),0)) for index in (0,1,2)}
    viewer.sidebar_restoring=True
    viewer.inspector.restore(doc.get('inspector',{}))
    tab=doc['tab'] if doc['tab']!=2 or viewer.reconstruction is not None else 0
    viewer.tabs.setCurrentIndex(tab);viewer.switch_settings_tab(tab)
    viewer.sync_case_badge()
    viewer.stack.setCurrentIndex(1)
    viewer.statusBar().showMessage('Scene loaded · data and visualization settings restored')
