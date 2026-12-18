import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sculptor.release_bbox.sam_candidates.provider import propose
from sculptor.release_bbox.sam_candidates.io import write_json
from sculptor.release_bbox.agent.geometry import legal_box
from .visuals import render_candidates



def filter_box_candidates(candidates, threshold):
    if isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or not math.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('box_score_threshold must be finite and in [0,1]')
    return [c for c in candidates if c['score'] >= threshold]


def segment_scene(original,dest,config,provider=propose):
    dest=Path(dest);settings=config['sam_candidates'];scene=config['release_scene']
    from PIL import Image
    with Image.open(original) as image:w,h=image.size
    result={}
    queries=[('boxes',scene['box_prompt'],'C')]
    if scene.get('conveyor_mode','sam_candidates')=='reference_only':
        result['conveyor']=dict(prompt=None,candidate_count=0,candidates=[],directory='.',visualizations={},segmentation_enabled=False,source='current_frame_visual')
    else:
        queries.append(('conveyor',scene['conveyor_prompt'],'B'))
    def fetch(query):
        kind,prompt,_=query
        return provider(original,dest/'02_sam'/kind,settings,text_prompt=prompt)
    if settings.get('batch_size',1)>1:
        with ThreadPoolExecutor(max_workers=2) as pool:data_rows=list(pool.map(fetch,queries))
    else:data_rows=[fetch(q) for q in queries]
    for (kind,prompt,prefix),data in zip(queries,data_rows):
        folder=dest/'02_sam'/kind
        raw_count=len(data['candidates'])
        threshold=scene.get('box_score_threshold',0.0) if kind=='boxes' else 0.0
        if kind=='boxes':
            data=dict(data,candidates=filter_box_candidates(data['candidates'],threshold))
        seen=set()
        for c in data['candidates']:
            i=c['candidate_id']
            if type(i) is not int or i<1 or i in seen:raise ValueError('invalid SAM candidate IDs')
            seen.add(i);legal_box(c['bbox_xyxy'],w,h)
            with Image.open(folder/c['mask_file']) as mask:
                if mask.size!=(w,h) or list(mask.getbbox() or [])!=c['bbox_xyxy']:raise ValueError('candidate mask/bbox mismatch')
        views=render_candidates(original,folder,data['candidates'],prefix)
        result[kind]=dict(prompt=prompt,candidate_count=len(data['candidates']),
            raw_candidate_count=raw_count,postprocess_score_threshold=threshold,
            candidates=data['candidates'],directory=str(folder.relative_to(dest)),
            visualizations=views,detection_threshold=data['detection_threshold'],
            new_object_threshold=data['new_object_threshold'],max_num_objects=data['max_num_objects'])
    write_json(dest/'02_scene.json',result)
    return result
