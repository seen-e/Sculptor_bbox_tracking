import json,hashlib,math
from pathlib import Path
from PIL import Image,ImageDraw
from sculptor.release_bbox.data.manifest import write_json
from .client import Client
from .geometry import grid_to_original,crop_bounds,draw_box
from .structured import numbered_grid,selection_schema,coarse_schema,refinement_schema,coarse_cells,cells_to_roi,refined_lines
from .prompts import VERIFY
from .workflow import key

def process(sample,samples_root,out,config,resume=True,client_class=Client):
    dest=Path(out)/key(sample);dest.mkdir(parents=True,exist_ok=True);samples_root=Path(samples_root)
    hashes=[hashlib.sha256((samples_root/f['image']).read_bytes()).hexdigest() for f in sample['frames']]
    engine=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    signature=hashlib.sha256(json.dumps(dict(sample=sample,config=config,images=hashes,engine=engine),sort_keys=True).encode()).hexdigest()
    path=dest/'result.json'
    if resume and path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        if old.get('signature')==signature and old.get('status') not in ['error','running']:return old
    client=client_class(config,dest)
    result=dict(sample_id=key(sample),sample=sample,signature=signature,strategy='structured_cells_v3',status='running',bbox_xyxy=None,history=[],coarse_history=[],max_refinement_reached=False,coordinate_system='original_pixels_xyxy',human_verified=False)
    def save():result['api_calls']=client.calls;write_json(path,result)
    save()
    try:
        if sample['sampling_fps']!=config['context_fps']:raise ValueError('sampling fps/config mismatch')
        frames={f['frame_index']:f for f in sample['frames']}
        context=[(f"frame_index={f['frame_index']}, episode_seconds={f['episode_seconds']}",samples_root/f['image']) for f in sample['frames']]
        def valid_selection(x):
            if x.get('status') not in ['located','no_suitable_frame']:raise ValueError('invalid selection status')
            if x['status']=='located':
                if x.get('selected_frame_index') not in frames:raise ValueError('selected frame not supplied')
                for k in ['appearance','approximate_position','release_identity_evidence']:
                    if not isinstance(x['target_description'][k],str):raise ValueError('target_description needs '+k)
            elif x.get('selected_frame_index') is not None:raise ValueError('no_suitable_frame requires null frame')
        prompt='识别释放序列中本次被吸盘放下的货箱，再选择最清晰、遮挡最少的一帧。允许吸盘已脱离，不要求仍接触。不是任意背景箱子。先描述外观、选中帧中的大概位置、前后帧能证明被释放的依据。无法确定则status=no_suitable_frame、selected_frame_index=null。只返回以下完整JSON结构，示例数字不是答案：\n'+json.dumps(selection_schema(),ensure_ascii=False)+'\n可选帧编号：'+str(list(frames))
        selection=client.ask('01_select',prompt,context,valid_selection);result['selection']=selection;save()
        if selection['status']!='located':result['status']='no_suitable_frame';save();return result
        index=selection['selected_frame_index'];result.update(selected_frame_index=index,episode_seconds=frames[index]['episode_seconds'])
        source=Image.open(samples_root/frames[index]['image']).convert('RGB');w,h=source.size;result.update(width=w,height=h)
        original=dest/'selected_original.png';source.save(original);n=config['coarse_grid'];size=config['display_size'];fine_n=config['refine_grid']
        plain=dest/'coarse_plain_grid.png';grid=dest/'coarse_grid.png'
        numbered_grid(source,n,size,plain,kind='cells',numbered=False);numbered_grid(source,n,size,grid,kind='cells',numbered=True)
        target=json.dumps(selection['target_description'],ensure_ascii=False)
        def locate(name,feedback=''):
            prompt=f'目标信息（来自第一轮）：{target}\n输入三张同一帧：原图、纯网格图、带四周双向编号的网格图。行列各{n}格，编号从1开始。数字位于格子中心，不是网格线：上轴从左数、下轴从右数、左轴从上数、右轴从下数。请分别判断目标可见部分上下左右最远进入哪格；只要可见箱体进入格子就算占用，吸盘、邻箱和背景不算。再给出最小外接区域四角格子，不是箱体物理顶点。同一位置正反编号之和必须为{n+1}，四角必须与极值一致。无法确定时两个位置字段为null，uncertainty.present=true。此轮只确定裁剪区域，不产生精确框，也不重复描述目标。\n'+feedback+'\n完整返回结构（数字仅示例）：\n'+json.dumps(coarse_schema(n),ensure_ascii=False)
            response=client.ask(name,prompt,[('original',original),('grid_without_numbers',plain),('grid_with_bidirectional_cell_numbers',grid)],lambda x:coarse_cells(x,n))
            cells=coarse_cells(response,n);result['coarse_history'].append(dict(stage=name,response=response));result['coarse']=response;save()
            return cells_to_roi(cells,n,w,h,config['coarse_margin_cells']) if cells is not None else None
        roi=locate('02_coarse')
        if roi is None:result['status']='coarse_uncertain';save();return result
        result['initial_crop_xyxy']=roi;draw_box(source,roi,dest/'coarse_overlay.png')
        box=None;last_valid=None;accepted=False;terminal=None;previous_feedback=''
        for iteration in range(1,config['max_refinement_rounds']+1):
            crop=source.crop(roi);raw=dest/f'refine_{iteration:02d}_crop.png'
            scale=size/max(crop.size);crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.LANCZOS).save(raw)
            fine=dest/f'refine_{iteration:02d}_grid.png';numbered_grid(crop,fine_n,size,fine,kind='lines',numbered=True)
            overlay=dest/f'refine_{iteration:02d}_before.png';draw_box(source,box if box is not None else roi,overlay)
            if box is None:
                im=Image.open(overlay);ImageDraw.Draw(im).text((4,4),'CROP REGION - NOT BBOX',fill='red');im.save(overlay)
            schema=refinement_schema(fine_n,iteration)
            if box is None:schema['current_bbox_review']=None
            prompt=f'第{iteration}轮细化。目标：{target}。输入完整原图、完整图加当前框、裁剪放大原图、同一裁剪的细网格。'+('当前没有精确Bbox，第2张绿色矩形仅为裁剪范围，不是目标框；current_bbox_review必须为null，不能accept，需先定位精确框。' if box is None else '第2张绿色框是当前候选Bbox，逐边检查后决定修正或接受。')+f'\n细网格编号是裁剪图边界线坐标0..{fine_n}，允许小数；上轴从左、下轴从右、左轴从上、右轴从下，同一条边的双向坐标之和为{fine_n}。仅输出局部网格坐标，禁止输出原图或放大图像素坐标。程序会负责映射。框覆盖箱体可见部分，排除吸盘与邻箱，不推测隐藏箱体；裁剪保留的背景不应框入。\n先检查目标身份和裁剪是否完整。refine:输出新局部框；accept:仅接受已有框；expand:目标被裁剪，指出clipped_sides；relocalize:目标位置选错，回全图重选格子；unusable:该帧无法定位。除refine外refined_bbox必须null。每个action均占用一次迭代，最多'+str(config['max_refinement_rounds'])+'轮。上一轮反馈：'+previous_feedback+'\n逐边assessment只能使用aligned、too_far_inside、too_far_outside、uncertain四种值；分别表示贴合、切入箱体、超出箱体、无法判断。不要返回too_far_left等其他名称。\n必须返回完整结构（示例坐标不是答案）：\n'+json.dumps(schema,ensure_ascii=False)
            has_box=box is not None
            response=client.ask(f'03_refine_{iteration:02d}',prompt,[('full_original',original),('current_bbox' if has_box else 'crop_region_NOT_bbox',overlay),('enlarged_crop_without_grid',raw),('same_crop_bidirectional_grid_lines',fine)],lambda x:refined_lines(x,fine_n,iteration,has_box))
            coords=refined_lines(response,fine_n,iteration,has_box)
            record=dict(iteration=iteration,roi_xyxy=roi.copy(),bbox_before=box.copy() if box is not None else None,response=response)
            action=response['action'];previous_feedback=json.dumps(response,ensure_ascii=False)
            if action=='refine':
                box=grid_to_original(coords,fine_n,roi);last_valid=box.copy();record['local_grid_bbox']=coords;record['mapped_original_bbox']=box.copy()
                draw_box(source,box,dest/f'refine_{iteration:02d}_after.png');roi=crop_bounds(box,w,h,config['crop_padding_fraction'])
            elif action=='accept':accepted=True
            elif action=='expand':roi=crop_bounds(roi,w,h,.4)
            elif action=='relocalize':
                box=None
                if iteration<config['max_refinement_rounds']:
                    roi=locate(f'02_relocalize_after_{iteration:02d}',feedback='前一轮发现位置不对，请重新看全图，不沿用旧格子：'+previous_feedback)
                    if roi is None:terminal='coarse_uncertain'
            else:terminal='unusable'
            record['bbox_after']=box.copy() if box is not None else None;result['history'].append(record);result['bbox_xyxy']=box;result['last_valid_candidate_bbox_xyxy']=last_valid;save()
            if accepted or terminal:break
        result['max_refinement_reached']=not accepted and terminal is None
        if box is None or terminal:
            result['status']='target_unresolved' if terminal!='coarse_uncertain' else 'coarse_uncertain';result['candidate_bbox_xyxy']=last_valid;result['bbox_xyxy']=None;save();return result
        overlay=dest/'final_overlay.png';draw_box(source,box,overlay)
        def valid_verdict(x):
            if x.get('verdict') not in ['pass','adjust','wrong_target','uncertain']:raise ValueError('invalid verification verdict')
        verification=client.ask('04_verify',VERIFY,context+[('selected_original',original),('candidate_bbox',overlay)],valid_verdict);result['verification']=verification
        if verification['verdict']=='wrong_target':result['status']='target_unresolved';result['candidate_bbox_xyxy']=box;result['bbox_xyxy']=None
        elif result['max_refinement_reached']:result['status']='max_refinement_reached'
        elif verification['verdict']=='pass':result['status']='model_verified'
        else:result['status']='needs_review'
        save();return result
    except Exception as e:
        result['status']='error';result['error']=type(e).__name__+': '+str(e);save();return result
