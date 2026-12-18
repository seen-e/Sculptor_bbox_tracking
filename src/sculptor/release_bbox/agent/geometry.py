import math
from PIL import Image,ImageDraw

def legal_box(box,width,height):
    if not isinstance(box,list) or len(box)!=4:raise ValueError('bbox must contain four coordinates')
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in box):raise ValueError('bbox coordinates must be finite numbers')
    x1,y1,x2,y2=box
    if not (0<=x1<x2<=width and 0<=y1<y2<=height):raise ValueError('bbox out of bounds or empty')
    return [float(x) for x in box]

def grid_to_original(box,grid,roi):
    legal_box(box,grid,grid)
    x,y,r,b=roi
    return [x+box[0]*(r-x)/grid,y+box[1]*(b-y)/grid,x+box[2]*(r-x)/grid,y+box[3]*(b-y)/grid]

def crop_bounds(box,width,height,padding=.25):
    x,y,r,b=legal_box(box,width,height);dx=max(4,(r-x)*padding);dy=max(4,(b-y)*padding)
    return [max(0,math.floor(x-dx)),max(0,math.floor(y-dy)),min(width,math.ceil(r+dx)),min(height,math.ceil(b+dy))]

def draw_box(source,box,dest):
    image=source.copy().convert('RGB');draw=ImageDraw.Draw(image)
    draw.rectangle(tuple(box),outline=(0,255,0),width=2)
    image.save(dest)

def grid_image(source,grid,size,dest):
    # Padding carries grid coordinate labels outside image content.
    width,height=source.size;scale=size/max(width,height)
    w,h=round(width*scale),round(height*scale);pad=36
    image=Image.new('RGB',(w+2*pad,h+2*pad),'white')
    image.paste(source.resize((w,h),Image.Resampling.LANCZOS),(pad,pad));d=ImageDraw.Draw(image)
    for i in range(grid+1):
        x=pad+round(i*w/grid);y=pad+round(i*h/grid)
        d.line((x,pad,x,pad+h),fill=(50,210,240),width=1)
        d.line((pad,y,pad+w,y),fill=(50,210,240),width=1)
        d.text((x-5,8),str(i),fill='black');d.text((x-5,pad+h+8),str(i),fill='black')
        d.text((5,y-5),str(i),fill='black');d.text((pad+w+8,y-5),str(i),fill='black')
    image.save(dest)
