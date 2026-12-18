import math
STATES={'visible','occluded','out_of_view','uncertain','no_target'}

def validate(item,width,height):
    if item.get('status') not in STATES:raise ValueError('invalid detection status')
    box=item.get('bbox_xyxy')
    if item['status']=='visible':
        if not isinstance(box,list) or len(box)!=4:raise ValueError('visible needs xyxy')
        if not all(isinstance(x,(float,int)) and math.isfinite(x) for x in box):raise ValueError('nonfinite box')
        x1,y1,x2,y2=box
        if not (0<=x1<x2<=width and 0<=y1<y2<=height):raise ValueError('bbox outside original frame')
    elif box is not None:raise ValueError('unseen/uncertain targets must not have fabricated boxes')
    confidence=item.get('confidence')
    if not isinstance(confidence,(int,float)) or not math.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('invalid confidence')
    return dict(status=item['status'],bbox_xyxy=box,confidence=confidence,reason=str(item.get('reason','')))
