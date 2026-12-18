import json,hashlib,shutil
from pathlib import Path
from PIL import Image
from sculptor.release_bbox.data.manifest import write_json
from .client import Client,ModelFormatError
from .geometry import legal_box,grid_to_original,crop_bounds,grid_image,draw_box
from .prompts import SELECT,COARSE,REFINE,VERIFY

def key(sample):return f"{sample['dataset_id']}_ep{sample['episode_index']:06d}_release{sample['release_index']:03d}"

def validate_action(value):
    if value.get('action') not in ['accept','refine','expand','wrong_target','unusable']:raise ValueError('invalid refinement action')

def process(sample,samples_root,out,config,resume=True,client_class=Client):
    dest=Path(out)/key(sample);dest.mkdir(parents=True,exist_ok=True);samples_root=Path(samples_root)
    hashes=[hashlib.sha256((samples_root/f['image']).read_bytes()).hexdigest() for f in sample['frames']]
    engine=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    signature=hashlib.sha256(json.dumps(dict(sample=sample,config=config,images=hashes,engine=engine),sort_keys=True).encode()).hexdigest()
    path=dest/'result.json'
    if resume and path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        if old.get('signature')==signature and old.get('status') not in ['error','running']:return old
    client=client_class(config,dest);result=dict(sample_id=key(sample),sample=sample,signature=signature,status='running',bbox_xyxy=None,history=[],max_refinement_reached=False,coordinate_system='original_pixels_xyxy',human_verified=False)
    def save():result['api_calls']=client.calls;write_json(path,result)
    save()
    try:
        frames={f['frame_index']:f for f in sample['frames']}
        def valid_selection(x):
            if x.get('selected_frame_index') is not None and x['selected_frame_index'] not in frames:raise ValueError('selected frame not in supplied frames')
            if 'selected_frame_index' not in x:raise ValueError('missing selected_frame_index')
        selection=client.ask('01_select',SELECT.format(indices=list(frames)),[(f"frame_index={f['frame_index']}, episode_seconds={f['episode_seconds']}",samples_root/f['image']) for f in sample['frames']],valid_selection)
        result['selection']=selection;index=selection['selected_frame_index'];save()
        if index is None:result['status']='no_suitable_frame';save();return result
        result['selected_frame_index']=index;result['episode_seconds']=frames[index]['episode_seconds']
        source=Image.open(samples_root/frames[index]['image']).convert('RGB');w,h=source.size
        original=dest/'selected_original.png';source.save(original);result.update(width=w,height=h)
        grid=dest/'coarse_grid.png';grid_image(source,config['coarse_grid'],config['display_size'],grid)
        def valid_coarse(x):
            if x.get('status') not in ['located','uncertain']:raise ValueError('invalid coarse status')
            if x['status']=='located':legal_box(x.get('grid_bbox'),config['coarse_grid'],config['coarse_grid'])
        coarse=client.ask('02_coarse',COARSE.format(target=selection.get('target_description',''),grid=config['coarse_grid']),[('original',original),('coarse_grid',grid)],valid_coarse)
        result['coarse']=coarse
        if coarse['status']!='located':result['status']='coarse_uncertain';save();return result
        box=grid_to_original(coarse['grid_bbox'],config['coarse_grid'],[0,0,w,h]);result['bbox_xyxy']=box
        draw_box(source,box,dest/'coarse_overlay.png');padding=config['crop_padding_fraction'];accepted=False;terminal=None
        for iteration in range(1,config['max_refinement_rounds']+1):
            roi=crop_bounds(box,w,h,padding);crop=source.crop(roi)
            raw=dest/f'refine_{iteration:02d}_crop.png';crop.resize((round(crop.width*config['display_size']/max(crop.size)),round(crop.height*config['display_size']/max(crop.size))),Image.Resampling.LANCZOS).save(raw)
            fine=dest/f'refine_{iteration:02d}_grid.png';grid_image(crop,config['refine_grid'],config['display_size'],fine)
            overlay=dest/f'refine_{iteration:02d}_before.png';draw_box(source,box,overlay)
            def validate_refine(x):
                validate_action(x)
                if x['action']=='refine':legal_box(x.get('grid_bbox'),config['refine_grid'],config['refine_grid'])
            response=client.ask(f'03_refine_{iteration:02d}',REFINE.format(target=selection.get('target_description',''),grid=config['refine_grid']),[('original',original),('current_green_bbox',overlay),('crop_original_enlarged',raw),('crop_fine_grid',fine)],validate_refine)
            record=dict(iteration=iteration,roi_xyxy=roi,bbox_before=box.copy(),response=response)
            action=response['action']
            if action=='accept':accepted=True
            elif action=='refine':box=grid_to_original(response['grid_bbox'],config['refine_grid'],roi);padding=config['crop_padding_fraction']
            elif action=='expand':padding=max(padding*2,1.)
            else:terminal=action
            record['bbox_after']=box.copy();result['history'].append(record);result['bbox_xyxy']=box;save()
            if accepted or terminal:break
        result['max_refinement_reached']=not accepted and terminal is None
        overlay=dest/'final_overlay.png';draw_box(source,box,overlay)
        def valid_verdict(x):
            if x.get('verdict') not in ['pass','adjust','wrong_target','uncertain']:raise ValueError('invalid verification verdict')
        verification=client.ask('04_verify',VERIFY,[(f"release_context frame={f['frame_index']} time={f['episode_seconds']}s",samples_root/f['image']) for f in sample['frames']]+[('selected_original',original),('candidate_bbox',overlay)],valid_verdict)
        result['verification']=verification
        if terminal in ['wrong_target','unusable'] or verification['verdict']=='wrong_target':
            result['status']='target_unresolved';result['candidate_bbox_xyxy']=box;result['bbox_xyxy']=None
        elif result['max_refinement_reached']:result['status']='max_refinement_reached'
        elif verification['verdict']=='pass':result['status']='model_verified'
        else:result['status']='needs_review'
        save();return result
    except Exception as e:
        result['status']='error';result['error']=type(e).__name__+': '+str(e);save();return result
