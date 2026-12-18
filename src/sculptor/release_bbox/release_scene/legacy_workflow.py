import hashlib
import json
from pathlib import Path
from PIL import Image
from sculptor.release_bbox.agent.client import Client
from sculptor.release_bbox.sam_candidates.io import read_json,write_json
from .selection import select_frame
from .segmentation import segment_scene
from .choice import choose_targets
from .visuals import render_selected
from sculptor.release_bbox.grid_refinement.group import localize_group
from .review_status import apply_review_status


def assemble(selection,scene,choice):
    candidates={c['candidate_id']:c for c in scene['boxes']['candidates']};targets=[]
    descriptions={t['target_id']:t for t in selection['targets']}
    for row in choice['targets']:
        obj=dict(row,description=descriptions[row['target_id']],bbox_xyxy=None,mask_file=None)
        if row['status']=='selected':
            c=candidates[row['candidate_id']]
            obj.update(bbox_xyxy=c['bbox_xyxy'],mask_file=scene['boxes']['directory']+'/'+c['mask_file'],sam_score=c['score'],bbox_source='sam_candidate')
        targets.append(obj)
    selected=sum(t['status']=='selected' for t in targets)
    complete=(selected==len(targets) and selected>0 and selection['count_certain']
              and selection['status']=='located' and not choice['additional_target_suspected'])
    return dict(status='model_accepted' if complete else 'partial' if selected else 'unresolved',
        targets=targets,identified_target_count=len(targets),selected_target_count=selected,
        all_identified_targets_selected=selected==len(targets) and selected>0,
        additional_target_suspected=choice['additional_target_suspected'],
        additional_target_description=choice['additional_target_description'],conveyor=choice['conveyor'])


def process(sample,samples_root,out,config,resume=True,client_class=Client,segmenter=segment_scene):
    from sculptor.release_bbox.agent.workflow import key
    sample_id=key(sample) if all(k in sample for k in ('dataset_id','episode_index','release_index')) else sample['output_name']
    samples_root=Path(samples_root);dest=Path(out)/sample.get('output_name',sample_id);dest.mkdir(parents=True,exist_ok=True)
    strategy=config.get('strategy','sam_scene_three_round_v1')
    grid_enabled=strategy in ('group_grid_v1','sam_candidates_then_grid_v1','crop_directional_v5')
    if grid_enabled:strategy='group_grid_v1'
    hashes=[hashlib.sha256((samples_root/f['image']).read_bytes()).hexdigest() for f in sample['frames']]
    files=list(Path(__file__).parent.glob('*.py'))+list((Path(__file__).parent.parent/'sam_candidates').glob('*.py'))
    if grid_enabled:files+=list((Path(__file__).parent.parent/'grid_refinement').glob('*.py'))+list((Path(__file__).parent.parent/'agent').glob('*.py'))
    engine=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(files))).hexdigest()
    signature=hashlib.sha256(json.dumps(dict(sample=sample,config=config,images=hashes,engine=engine),sort_keys=True).encode()).hexdigest()
    path=dest/'result.json'
    if resume and path.exists():
        old=read_json(path)
        if old.get('signature')==signature and old.get('status') not in ('running','error') and not any(t.get('status')=='error' for t in old.get('targets',[])):return old
    client=client_class(config,dest)
    result=dict(schema_version=2,strategy=strategy,sample_id=sample_id,sample=sample,signature=signature,
        selection_policy=config.get('selection_policy','detach_above_conveyor_v2'),run_id=config.get('run_id'),api_name=config.get('api_name'),
        status='running',stage='selection',targets=[],bbox_xyxy=None,coordinate_system='original_pixels_xyxy',
        human_verified=False,route='group_grid' if grid_enabled else 'three_round_scene',bbox_mode='group' if grid_enabled else 'independent',bbox_source='group_grid_refinement' if grid_enabled else 'sam_scene_multitarget')
    def save():
        result['api_calls']=client.calls+result.get('grid_api_calls',0)
        apply_review_status(result);write_json(path,result)
    save()
    try:
        if sample['sampling_fps']!=config['context_fps']:raise ValueError('context FPS mismatch')
        frames={f['frame_index']:f for f in sample['frames']}
        context=[(f"episode frame={f['frame_index']}, time={f['episode_seconds']:.3f}s",samples_root/f['image']) for f in sample['frames']]
        selection=select_frame(client,frames,context);result['selection']=selection;save()
        if selection['status']=='no_suitable_frame':result.update(status='no_suitable_frame',stage='complete');save();return result
        index=selection['selected_frame_index'];source=samples_root/frames[index]['image']
        with Image.open(source) as image:
            original=dest/'selected_original.png';image.convert('RGB').save(original)
            result.update(selected_frame_index=index,episode_seconds=frames[index]['episode_seconds'],width=image.width,height=image.height)
        if grid_enabled:
            result['stage']='grid_refinement';save()
            localize_group(result,selection,original,context,dest,config,client_class)
            scene={'conveyor':dict(candidates=[])};choice={'conveyor':dict(candidate_ids=[])}
        else:
            result['stage']='segmentation';save()
            scene=segmenter(original,dest,config);result['scene_file']='02_scene.json'
            result['candidate_counts']={k:scene[k]['candidate_count'] for k in ('boxes','conveyor')}
            result['stage']='choice';save()
            choice=choose_targets(client,selection,scene,context,original,dest)
            write_json(dest/'03_choice.json',choice);result.update(assemble(selection,scene,choice))
        result['stage']='complete'
        render_selected(original,dest,result,scene,choice);save();return result
    except Exception as exc:
        result.update(status='error',error=type(exc).__name__+': '+str(exc));save();return result
