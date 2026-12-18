"""One enclosing rectangle for all identities from the shared first round."""
from pathlib import Path
from .workflow import locate


def localize_group(result,selection,original,context,dest,config,client_class):
    ids=[t['target_id'] for t in selection['targets']]
    target=dict(target_id='target_group',target_ids=ids,
        appearance='全部目标箱子的联合区域',approximate_position='包住第一轮targets中全部箱子的最小外接矩形',
        release_identity_evidence='; '.join(t['release_identity_evidence'] for t in selection['targets']))
    result.update(bbox_mode='group',identified_target_count=len(ids),selected_target_count=0,
        target_groups=[],targets=[dict(target_id=t['target_id'],description=t,status='group_member',bbox_xyxy=None) for t in selection['targets']])
    invisible=[t['target_id'] for t in selection['targets'] if t['visibility']=='not_visible']
    if invisible:
        result.update(status='unresolved',group_status='not_visible',reason='Selected frame cannot cover invisible targets: '+','.join(invisible));return
    grid=locate(target,selection,original,context,Path(dest)/'group',config,client_class)
    accepted=grid['status']=='model_accepted'
    group=dict(group_id='target_group',target_ids=ids,status=grid['status'],
        bbox_xyxy=grid['bbox_xyxy'] if accepted else None,
        candidate_bbox_xyxy=grid.get('bbox_xyxy') or grid.get('candidate_bbox_xyxy') or grid.get('initial_bbox_xyxy'),
        grid_result='group/result.json',max_refinement_reached=grid.get('max_refinement_reached',False))
    result.update(target_groups=[group],grid_api_calls=grid.get('api_calls',0),group_status=grid['status'],
        bbox_xyxy=group['bbox_xyxy'],group_bbox_xyxy=group['bbox_xyxy'],candidate_bbox_xyxy=group['candidate_bbox_xyxy'],
        selected_target_count=len(ids) if accepted else 0,all_identified_targets_selected=accepted)
    if grid.get('error'):result['error']=grid['error']
    result['status']='model_accepted' if accepted and selection['status']=='located' and selection['count_certain'] else 'partial' if accepted else 'error' if grid['status']=='error' else 'unresolved'
