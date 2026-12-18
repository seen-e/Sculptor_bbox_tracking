from pathlib import Path
from PIL import Image,ImageDraw
from sculptor.release_bbox.sam_candidates.render import font,COLORS


def label(draw,rect,text,color,width):
    draw.rectangle(rect,outline=color,width=3)
    tw=draw.textbbox((0,0),text,font=font(19))[2]+8
    x=min(max(0,rect[0]),width-tw);y=max(0,rect[1]-25)
    draw.rectangle((x,y,x+tw,y+25),fill=color)
    draw.text((x+4,y),text,font=font(19),fill='black')


def render_candidates(original,folder,candidates,prefix):
    folder=Path(folder)
    with Image.open(original) as im:source=im.convert('RGB')
    w,h=source.size;dw=768;dh=round(dw*h/w)
    boxes=source.resize((dw,dh));masks=boxes.copy().convert('RGBA')
    for c in candidates:
        color=COLORS[(c['candidate_id']-1)%len(COLORS)]
        with Image.open(folder/c['mask_file']) as m:mask=m.resize((dw,dh),Image.Resampling.NEAREST)
        layer=Image.new('RGBA',(dw,dh),color);layer.putalpha(mask.point(lambda v:round(v*.20)))
        masks=Image.alpha_composite(masks,layer)
    masks=masks.convert('RGB')
    for canvas in (boxes,masks):
        draw=ImageDraw.Draw(canvas)
        for c in candidates:
            b=c['bbox_xyxy'];rect=[b[0]*dw/w,b[1]*dh/h,b[2]*dw/w,b[3]*dh/h]
            label(draw,rect,prefix+str(c['candidate_id']),COLORS[(c['candidate_id']-1)%len(COLORS)],dw)
    boxes.save(folder/'scene_boxes.png');masks.save(folder/'scene_masks.png')
    pages=[]
    # Paginate rather than giving the VLM one very tall, downscaled contact sheet.
    for start in range(0,len(candidates),12):
        group=candidates[start:start+12];sheet=Image.new('RGB',(896,245*((len(group)+3)//4)),'#182638');draw=ImageDraw.Draw(sheet)
        for j,c in enumerate(group):
            b=c['bbox_xyxy'];pad=max(3,round(max(b[2]-b[0],b[3]-b[1])*.12))
            crop=(max(0,b[0]-pad),max(0,b[1]-pad),min(w,b[2]+pad),min(h,b[3]+pad))
            image=source.crop(crop);scale=min(210/image.width,200/image.height)
            image=image.resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))))
            x=j%4*224;y=j//4*245;px=x+(224-image.width)//2;py=y+33
            sheet.paste(image,(px,py))
            rect=[px+(b[0]-crop[0])*scale,py+(b[1]-crop[1])*scale,px+(b[2]-crop[0])*scale,py+(b[3]-crop[1])*scale]
            draw.rectangle(rect,outline='#ffda65',width=2)
            draw.text((x+7,y+4),f"{prefix}{c['candidate_id']}  {c['score']:.3f}",font=font(18),fill='white')
        filename=f'scene_crops_{start//12+1:02d}.png';sheet.save(folder/filename);pages.append(filename)
    return dict(boxes='scene_boxes.png',masks='scene_masks.png',crops=pages)


def render_selected(original,dest,result,scene,choice):
    dest=Path(dest)
    with Image.open(original) as im:source=im.convert('RGB')
    w,h=source.size;dw=768;dh=round(dw*h/w)
    final=source.resize((dw,dh));overlay=final.copy().convert('RGBA')
    selected_belts=set(choice['conveyor']['candidate_ids'])
    for c in scene['conveyor']['candidates']:
        if c['candidate_id'] not in selected_belts:continue
        with Image.open(dest/scene['conveyor']['directory']/c['mask_file']) as m:mask=m.resize((dw,dh),Image.Resampling.NEAREST)
        layer=Image.new('RGBA',(dw,dh),'#35c8ff');layer.putalpha(mask.point(lambda v:round(v*.28)))
        overlay=Image.alpha_composite(overlay,layer)
    overlay=overlay.convert('RGB')
    drawable=result.get('target_groups',[]) if result.get('bbox_mode')=='group' else result['targets']
    for i,target in enumerate(drawable):
        if target['status'] not in ('selected','model_accepted') or not target.get('bbox_xyxy'):continue
        b=target['bbox_xyxy'];rect=[b[0]*dw/w,b[1]*dh/h,b[2]*dw/w,b[3]*dh/h]
        for canvas in (final,overlay):
            suffix=' C'+str(target['candidate_id']) if target.get('candidate_id') is not None else ' GRID'
            label(ImageDraw.Draw(canvas),rect,target.get('target_id',target.get('group_id','group'))+suffix,COLORS[i%len(COLORS)],dw)
    final.save(dest/'final_overlay.png');overlay.save(dest/'final_with_conveyor.png')
