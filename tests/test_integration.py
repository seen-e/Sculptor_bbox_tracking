import copy
import json
from pathlib import Path
from unittest.mock import patch
import pytest

from sculptor.pipeline.io import read, write, file_hash
from sculptor.pipeline.contracts import normalize_manifest
from sculptor.pipeline.segmentation import execute
from sculptor.pipeline.runner import run
from sculptor.video_tracking.planning import make_plan
from sculptor.video_tracking.runner import process_release, signature

def task(root):
    video = root / 'video.mp4'; video.touch()
    return normalize_manifest({'tasks': [dict(dataset_id='sample', episode_index=0, frames=120, fps=30,
        camera='observation.images.cam0_focus', video_path=str(video), video_start_seconds=3)]}, root)['tasks'][0]

def annotation(root, t):
    path = root / 'approved.json'
    write(path, {'segments': [dict(phase='approach', start_frame=0, end_frame=20),
        dict(phase='adsorption', start_frame=20, end_frame=30),
        dict(phase='transport', start_frame=30, end_frame=60),
        dict(phase='release', start_frame=60, end_frame=75),
        dict(phase='robot_return', start_frame=75, end_frame=120)]})
    t['annotation_path'] = str(path)
    execute((t, {'mode':'existing'}, root / 'actions'))
    return root / 'actions/sample/episode_000000.json'

def tracking_fixture(root):
    t = task(root); ap = annotation(root, t)
    write(root/'manifest.json', {'tasks':[t]})
    result = dict(strategy='release_bbox_v3', status='model_accepted', width=256, height=256,
        selected_frame_index=90, sample=dict(annotation_sha256=file_hash(ap),camera=t['camera'],context_end_frame=100),
        targets=[dict(status='selected',target_id='box_1',bbox_xyxy=[10,20,80,90]),
                 dict(status='selected',target_id='box_2',bbox_xyxy=[90,20,150,90])])
    rp=root/'boxes/sample/episode_000000/release_000/result.json';write(rp,result)
    cfg=dict(manifest=str(root/'manifest.json'),annotation_root=str(root/'actions'),bbox_root=str(root/'boxes'),
             video_cache=str(root/'cache'),accepted_seed_statuses=['model_accepted'],sample_fps=10,
             previous_release_offset_seconds=.5,after_seed_seconds=1)
    return t,result,rp,cfg

def test_extended_release_seed_multiple_targets_and_integer_seconds(tmp_path):
    t,r,p,cfg=tracking_fixture(tmp_path)
    plan=make_plan(cfg);assert not plan['skipped']
    jobs=plan['episodes'][0]['jobs'];assert len(jobs)==2
    for j in jobs:
        assert j['seed_frame']==90 and j['release_end_frame']==75
        assert j['directions']['earlier_reverse'][0]==90
        assert j['directions']['earlier_reverse'][-1]==0
        assert {0,30,60,90}<=set(j['directions']['earlier_reverse'])
        assert j['directions']['later_forward'][-1]==99

@pytest.mark.parametrize('seed', [60,74,90,99])
def test_prompt_position_does_not_change_full_context_bounds(tmp_path, seed):
    _,r,p,cfg=tracking_fixture(tmp_path)
    r['selected_frame_index']=seed;write(p,r)
    j=make_plan(cfg)['episodes'][0]['jobs'][0]
    assert j['directions']['earlier_reverse'][0]==seed
    assert j['directions']['earlier_reverse'][-1]==0
    assert j['directions']['later_forward'][0]==seed
    assert j['directions']['later_forward'][-1]==99
    assert j['context_end_frame']==100 and j['interval_mode']=='release_context'
    assert j['end_seconds']==99/30
    assert all(0<=i<100 for values in j['directions'].values() for i in values)

def test_complete_later_cycle_starts_at_previous_release_end(tmp_path):
    _,r,p,cfg=tracking_fixture(tmp_path)
    ap=Path(cfg['annotation_root'])/'sample/episode_000000.json'
    a=read(ap)
    a['segments']=[dict(phase='release',start_frame=0,end_frame=12)]+a['segments']
    a['segments'][1]['start_frame']=12
    write(ap,a)
    r['sample']['annotation_sha256']=file_hash(ap)
    p.unlink();write(p.parent.parent/'release_001/result.json',r)
    j=make_plan(cfg)['episodes'][0]['jobs'][0]
    assert j['cycle_start_frame']==12
    assert j['directions']['earlier_reverse'][-1]==12  # no old +0.5s gap
    assert j['directions']['later_forward'][-1]==99

def test_context_clipped_at_video_end_and_legacy_missing_context(tmp_path):
    _,r,p,cfg=tracking_fixture(tmp_path)
    r['sample']['context_end_frame']=120;r['selected_frame_index']=119;write(p,r)
    j=make_plan(cfg)['episodes'][0]['jobs'][0]
    assert j['directions']['later_forward']==[119]
    assert j['end_seconds']==119/30
    r['sample'].pop('context_end_frame');r['selected_frame_index']=70;write(p,r)
    j=make_plan(cfg)['episodes'][0]['jobs'][0]
    assert j['directions']['later_forward'][-1]==74  # never invent an unrecorded extension

def test_explicit_legacy_seed_window_remains_available(tmp_path):
    _,_,_,cfg=tracking_fixture(tmp_path)
    cfg['interval_mode']='seed_window'
    j=make_plan(cfg)['episodes'][0]['jobs'][0]
    assert j['directions']['later_forward'][-1]==119

def test_unrecorded_context_and_camera_changes_reject_seed(tmp_path):
    _,r,p,cfg=tracking_fixture(tmp_path)
    r['sample'].pop('context_end_frame');write(p,r)
    assert not make_plan(cfg)['episodes']
    r['sample'].update(context_end_frame=100,camera='observation.images.cam1');write(p,r)
    assert 'camera mismatch' in make_plan(cfg)['skipped'][0]['reason']

def test_pending_review_never_becomes_tracking_seed(tmp_path):
    _,r,p,cfg=tracking_fixture(tmp_path);r['status']='pending_human_review';write(p,r)
    assert not make_plan(cfg)['episodes']

def test_changed_actions_invalidate_old_boxes(tmp_path):
    _,r,p,cfg=tracking_fixture(tmp_path)
    ap=Path(cfg['annotation_root'])/'sample/episode_000000.json'
    a=read(ap);a['audit']='changed';write(ap,a)
    assert 'fingerprint mismatch' in make_plan(cfg)['skipped'][0]['reason']

def test_existing_segmentation_keeps_boundaries_and_resumes(tmp_path):
    t=task(tmp_path);source=annotation(tmp_path,t);before=source.read_bytes()
    result=execute((t,{'mode':'existing'},tmp_path/'actions'))
    assert result['status']=='reused' and before==source.read_bytes()
    assert [s['phase'] for s in read(source)['segments']]==['approach','adsorption','transport','release','robot_return']

def test_signal_segmentation_polarity_and_input_integrity(tmp_path):
    t=task(tmp_path);signal=tmp_path/'signals.json';t['signals_json']=str(signal)
    data={'frame_index':list(range(120)),'timestamp':[i/30 for i in range(120)],
          'fluid_pressure':[-18]*30+[-40]*60+[0]*30,'suction_on':[0]*90+[1]*30}
    write(signal,data);result=execute((t,{'mode':'signals','release_value':1},tmp_path/'actions'))
    segments=read(result['path'])['segments']
    assert [(s['start_frame'],s['end_frame']) for s in segments if s['phase']=='release']==[(90,120)]
    data['frame_index'][-1]=118;write(signal,data)
    with pytest.raises(ValueError,match='exactly once'):execute((t,{'mode':'signals'},tmp_path/'bad'))

def test_bidirectional_dispatch_preserves_null_and_resume(tmp_path):
    _,_,_,cfg=tracking_fixture(tmp_path);plan=make_plan(cfg)
    t=plan['episodes'][0];j=t['jobs'][0]
    cfg.update(output_root=str(tmp_path/'tracking'),scratch_root=str(tmp_path/'scratch'),save_masks=False,approach_retry_enabled=False)
    Path(cfg['scratch_root']).mkdir()
    class FakeBackend:
        def track(self,directory,job,indices,fps,on_row,mask_dir=None):
            for i,frame in enumerate(indices):
                on_row(dict(local_frame_index=i,frame_index=frame,episode_seconds=frame/fps,
                    bbox_xyxy=None if frame==30 else [10,20,80,90],status='not_visible' if frame==30 else 'visible'))
    with patch('sculptor.video_tracking.runner.prepare_frames',return_value=str(tmp_path)) as prep:
        r=process_release(t,j,cfg,FakeBackend());assert r['status']=='complete';assert prep.call_count==2
        assert sum(f['frame_index']==90 for f in r['frames'])==1
        assert next(f for f in r['frames'] if f['frame_index']==30)['bbox_xyxy'] is None
        process_release(t,j,cfg,FakeBackend());assert prep.call_count==2
    assert signature(dict(t,frame_cache={0:'a'}),j,cfg)==signature(dict(t,frame_cache={0:'b'}),j,cfg)

def test_manifest_rejects_traversal_duplicate_and_bad_timestamps(tmp_path):
    t=task(tmp_path)
    with pytest.raises(ValueError):normalize_manifest({'tasks':[dict(t,dataset_id='../escape')]},tmp_path)
    with pytest.raises(ValueError):normalize_manifest({'tasks':[t,t]},tmp_path)
    with pytest.raises(ValueError):normalize_manifest({'tasks':[dict(t,fps=float('nan'))]},tmp_path)

def test_cli_dry_run_needs_no_api_gpu_and_writes_nothing(tmp_path):
    repo=Path(__file__).resolve().parents[1];c=read(repo/'configs/pipeline.example.json')
    t=task(tmp_path);write(tmp_path/'episodes.json',{'tasks':[t]})
    c.update(manifest='episodes.json',output_root='new_output');write(tmp_path/'config.json',c)
    r=run(tmp_path/'config.json',dry_run=True)
    assert r['tracking_model']=='sam3' and r['episodes']==1
    assert not (tmp_path/'new_output').exists()

def test_frame_cache_reorders_without_decoding_and_can_fallback(tmp_path):
    from sculptor.video_tracking.media import prepare_frames
    from PIL import Image
    cache={}
    for i in [0,3,6]:
        p=tmp_path/f'{i}.jpg';Image.new('RGB',(16,16),(i,0,0)).save(p);cache[i]=str(p)
    with patch('sculptor.video_tracking.media.decode_indices') as decode:
        result=Path(prepare_frames({'frame_cache':cache},[6,3,0],tmp_path/'rev'))
        decode.assert_not_called()
        assert (result/'00000000.jpg').read_bytes()==Path(cache[6]).read_bytes()
