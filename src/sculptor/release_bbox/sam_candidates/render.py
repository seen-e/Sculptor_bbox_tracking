import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = ['#ff4040','#00cfff','#ffcd00','#aa60ff','#00e890','#ff70cd','#ff8c32','#5ca0ff','#ace340','#e6a8ff']


def font(size):
    for path in ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'C:/Windows/Fonts/arialbd.ttf', 'DejaVuSans-Bold.ttf']:
        try:return ImageFont.truetype(path, size)
        except OSError:pass
    return ImageFont.load_default(size=size)


def make_visuals(dest, candidates):
    dest = Path(dest)
    source = Image.open(dest / 'selected_original.png').convert('RGB')
    w, h = source.size
    dw = 768
    dh = round(dw * h / w)
    boxes = source.resize((dw, dh))
    masks = boxes.copy().convert('RGBA')
    for item in candidates:
        color = COLORS[(item['candidate_id'] - 1) % len(COLORS)]
        m = Image.open(dest / item['mask_file']).resize((dw, dh), Image.Resampling.NEAREST)
        alpha = m.point(lambda x: round(x * 0.28))
        layer = Image.new('RGBA', (dw, dh), color)
        layer.putalpha(alpha)
        masks = Image.alpha_composite(masks, layer)
    masks = masks.convert('RGB')
    for image in [boxes, masks]:
        draw = ImageDraw.Draw(image)
        for item in candidates:
            i = item['candidate_id']
            color = COLORS[(i - 1) % len(COLORS)]
            x1,y1,x2,y2 = item['bbox_xyxy']
            rect = [x1*dw/w,y1*dh/h,x2*dw/w,y2*dh/h]
            draw.rectangle(rect, outline=color, width=3)
            label=f'#{i}'
            tw=draw.textbbox((0,0),label,font=font(23))[2]+12
            lx=min(max(0,rect[0]),dw-tw);ly=max(0,rect[1]-31)
            draw.rectangle((lx,ly,lx+tw,ly+30),fill=color)
            draw.text((lx+5,ly),label,fill='black',font=font(23))
    boxes.save(dest/'candidates_boxes.png')
    masks.save(dest/'candidates_masks.png')
    columns=4;cellw=248;cellh=278
    sheet=Image.new('RGB',(columns*cellw,max(1,math.ceil(len(candidates)/columns))*cellh),'#17212d')
    draw=ImageDraw.Draw(sheet)
    for n,item in enumerate(candidates):
        x1,y1,x2,y2=item['bbox_xyxy'];pad=max(4,round(max(x2-x1,y2-y1)*.15))
        crop=(max(0,x1-pad),max(0,y1-pad),min(w,x2+pad),min(h,y2+pad))
        im=source.crop(crop);im.thumbnail((230,230))
        x=n%columns*cellw;y=n//columns*cellh
        sheet.paste(im,(x+(cellw-im.width)//2,y+36))
        draw.text((x+8,y+4),f"#{item['candidate_id']}  SAM {item['score']:.2f}",font=font(19),fill='white')
    sheet.save(dest/'candidate_crops.png')


def selected_overlay(dest, candidate):
    dest=Path(dest)
    source=Image.open(dest/'selected_original.png').convert('RGB')
    w,h=source.size
    dh=round(768*h/w)
    image=source.resize((768,dh))
    if candidate:
        w,h=Image.open(dest/'selected_original.png').size
        x1,y1,x2,y2=candidate['bbox_xyxy'];draw=ImageDraw.Draw(image)
        draw.rectangle([x1*768/w,y1*dh/h,x2*768/w,y2*dh/h],outline='#21ff7c',width=4)
        draw.text((8,8),f"Selected #{candidate['candidate_id']}",fill='#21ff7c',font=font(25),stroke_width=2,stroke_fill='black')
    image.save(dest/'selected_overlay.png')
