"""Group grid/crop engine; all target identities and frame come from shared selection."""
import json,math
from pathlib import Path
from PIL import Image,ImageDraw
from sculptor.release_bbox.sam_candidates.io import write_json
from sculptor.release_bbox.agent.client import Client
from sculptor.release_bbox.agent.geometry import draw_box
from sculptor.release_bbox.agent.structured import numbered_grid,coarse_schema,coarse_cells
from sculptor.release_bbox.agent.directional import schema,apply


def locate(target,selection,original,context,dest,config,client_class=Client):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    real=client_class(config,dest)
    class TargetClient:
        def ask(self,name,prompt,images,validator):
            identity='本轮对全部目标箱子输出一个联合大框。必须同时包含target_ids中的所有箱体可见部分，不能只选其中一个；框内允许包含目标间的间隙。这里非目标邻箱指不在target_ids中的背景箱子，同次释放的其他目标箱子必须包含。第一轮全部目标：'+json.dumps(selection['targets'],ensure_ascii=False)+'\n'
            def validate(value):
                if value.get('target_id')!=target['target_id']:raise ValueError('target_id must match current target')
                if value.get('target_ids')!=target['target_ids']:raise ValueError('target_ids must include every first-round target in order')
                validator(value)
            images=list(images)
            if name=='02_coarse':images=list(context)+images
            else:images=[('selected_full_frame_identity_reference',Path(original))]+images
            return real.ask(name,identity+prompt+'\n返回JSON必须额外包含target_id='+json.dumps(target['target_id'])+'和target_ids='+json.dumps(target['target_ids'])+'。target_check.is_correct_target表示全部目标都包含，而不是只找到其中一个。',images,validate)
    client=TargetClient()
    result=dict(target_id=target['target_id'],description=target,status='running',bbox_xyxy=None,
                history=[],coarse_history=[],max_refinement_reached=False,bbox_source='grid_refinement',
                selected_frame_index=selection['selected_frame_index'],selection=dict(target_description=target))
    def save():result['api_calls']=real.calls;write_json(dest/'result.json',result)
    try:
        if config['refine_grid']!=16 or config['crop_scale']!=1.5:raise ValueError('grid engine requires grid16/crop_scale1.5')
        if type(config['max_refinement_rounds']) is not int or config['max_refinement_rounds']<1:raise ValueError('max_refinement_rounds must be positive')
        source=Image.open(original).convert('RGB');w,h=source.size
        n=config['coarse_grid'];size=config['display_size']
        plain=dest/'coarse_plain_grid.png';grid=dest/'coarse_grid.png'
        numbered_grid(source,n,size,plain,kind='cells',numbered=False);numbered_grid(source,n,size,grid,kind='cells',numbered=True)
        target_description=json.dumps(target,ensure_ascii=False)
        def locate(name,feedback=''):
            prompt=f'目标信息（来自第一轮）：{target_description}\n输入三张同一帧：原图、纯网格图、带四周双向编号的网格图。行列各{n}格，编号从1开始。数字位于格子中心，不是网格线：上轴从左数、下轴从右数、左轴从上数、右轴从下数。请分别判断目标可见部分上下左右最远进入哪格；只要可见箱体进入格子就算占用，吸盘、非目标邻箱和背景不算。再给出最小外接区域四角格子，不是箱体物理顶点。同一位置正反编号之和必须为{n+1}，四角必须与极值一致。无法确定时两个位置字段为null，uncertainty.present=true。此轮只确定裁剪区域，不产生精确框，也不重复描述目标。\n'+feedback+'\n完整返回结构（数字仅示例）：\n'+json.dumps(coarse_schema(n),ensure_ascii=False)
            response=client.ask(name,prompt,[('original',original),('grid_without_numbers',plain),('grid_with_bidirectional_cell_numbers',grid)],lambda x:coarse_cells(x,n))
            cells=coarse_cells(response,n);result['coarse_history'].append(dict(stage=name,response=response));result['coarse']=response;save()
            return cells
        feedback=''
        if result.get('fallback_detail'):
            feedback='前置SAM候选未被采用，原因仅供识别目标参考，请仍独立从完整原图定位：'+result['fallback_detail']
        roi=locate('02_coarse',feedback)
        if roi is None:result['status']='coarse_uncertain';save();return result
        cells=coarse_cells(result['coarse'],n)
        l,t,r,b=cells
        box=[(l-1)*w/n,(t-1)*h/n,r*w/n,b*h/n]
        result['initial_bbox_xyxy']=box.copy()
        result['bbox_source']='grid_refinement'
        draw_box(source,box,dest/'initial_bbox.png')
        grid=config['refine_grid'];bw=box[2]-box[0];bh=box[3]-box[1]
        roi=[max(0,math.floor(box[0]-((config.get('crop_scale',1.5)-1)/2)*bw)),max(0,math.floor(box[1]-((config.get('crop_scale',1.5)-1)/2)*bh)),min(w,math.ceil(box[2]+((config.get('crop_scale',1.5)-1)/2)*bw)),min(h,math.ceil(box[3]+((config.get('crop_scale',1.5)-1)/2)*bh))]
        result['crop_xyxy']=roi;result['crop_scale']=config.get('crop_scale',1.5)
        crop=source.crop(roi);cw,ch=crop.size;crop.save(dest/'crop_original.png')
        accepted=False;terminal=False
        for iteration in range(1,config['max_refinement_rounds']+1):
         local=[box[0]-roi[0],box[1]-roi[1],box[2]-roi[0],box[3]-roi[1]]
         marked=dest/f'iteration_{iteration:02d}_grid_bbox.png'
         numbered_grid(crop,grid,size,marked,kind='lines',numbered=True)
         canvas=Image.open(marked);dw=canvas.width-76;dh=canvas.height-76
         ImageDraw.Draw(canvas).rectangle([38+local[0]*dw/cw,38+local[1]*dh/ch,38+local[2]*dw/cw,38+local[3]*dh/ch],outline=(255,40,40),width=3);canvas.save(marked)
         draw_box(source,box,dest/f'iteration_{iteration:02d}_before.png')
         current=[local[0]*grid/cw,local[1]*grid/ch,local[2]*grid/cw,local[3]*grid/ch]
         prompt='目标是释放过程中被吸盘放下的箱子，吸盘可以已脱离。目标描述：'+json.dumps(result['selection']['target_description'],ensure_ascii=False)+f'。这是第{iteration}次调整。两张图为同一裁剪区域：干净原图、16×16细网格叠加红色当前框。裁剪范围是第二轮框宽高各1.5倍，红框本身未扩大。白色编号边距不属于图像。请逐边观察红框是否在箱体外、切入箱体、或已贴合，在reason说明，然后决定移动方向与格数。不要默认四边都需要移动。左边切入箱体应向左，右边切入应向右，上边切入应向上，下边切入应向下；已贴合stay。目标为箱体可见部分的外接矩形，不含吸盘。左右边只能left/right/stay，上下边只能up/down/stay。distance_grid_units非负，可以是小数；stay为0。每格等于裁剪宽/16或高/16。当前裁剪网格坐标为'+json.dumps(current)+'。action为move/accept/unusable；accept须四边stay；无法识别目标或目标被裁剪截断则unusable且edge_adjustments=null。仅输出JSON：'+json.dumps(schema(iteration),ensure_ascii=False)
         response=client.ask(f'03_direction_{iteration:02d}',prompt,[('crop_original',dest/'crop_original.png'),('crop_grid_current_bbox',marked)],lambda v:apply(v,local,cw,ch,grid,iteration))
         updated=apply(response,local,cw,ch,grid,iteration)
         record=dict(iteration=iteration,bbox_before=box.copy(),crop_bbox_before=local,response=response)
         if response['action']=='unusable':terminal=True
         else:
          box=[updated[0]+roi[0],updated[1]+roi[1],updated[2]+roi[0],updated[3]+roi[1]]
          accepted=response['action']=='accept';draw_box(source,box,dest/f'iteration_{iteration:02d}_after.png')
         record['bbox_after']=box.copy();result['history'].append(record);result['bbox_xyxy']=box;save()
         if accepted or terminal:break
        result['max_refinement_reached']=not accepted and not terminal
        if terminal:result['status']='target_unresolved';result['candidate_bbox_xyxy']=box;result['bbox_xyxy']=None;save();return result
        overlay=dest/'final_overlay.png';draw_box(source,box,overlay)
        result['status']='model_accepted' if accepted else 'max_refinement_reached'
        result['verification_note']='Three-stage workflow; no independent fourth-stage verification'
        save();return result
    except Exception as e:
        result.update(status='error',error=type(e).__name__+': '+str(e),bbox_xyxy=None);save();return result


