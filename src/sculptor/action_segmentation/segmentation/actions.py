"""Merge adjacent adsorption/transport segments without changing detected boundaries."""
from copy import deepcopy

def merge_actions(segments):
    result=[]
    for original in segments:
        item=deepcopy(original)
        item['phase']='grasp_transport' if original['phase'] in ('adsorption','transport') else original['phase']
        item['components']=[deepcopy(original)]
        if result and item['phase']=='grasp_transport' and result[-1]['phase']==item['phase'] and result[-1]['end_frame']==item['start_frame'] and result[-1].get('cycle_id')==item.get('cycle_id'):
            previous=result[-1]
            for key in ('end_frame','end_time','source_last_frame','right_censored'):
                if key in item: previous[key]=item[key]
            previous['needs_review']=previous.get('needs_review',False) or item.get('needs_review',False)
            previous['components'].extend(item['components'])
        else: result.append(item)
    return result
