import json,math
from PIL import Image,ImageDraw
from .geometry import legal_box

def numbered_grid(source,n,size,dest,kind='cells',numbered=True):
    scale=size/max(source.size);w,h=round(source.width*scale),round(source.height*scale);pad=38
    image=Image.new('RGB',(w+2*pad,h+2*pad),'white');image.paste(source.resize((w,h),Image.Resampling.LANCZOS),(pad,pad));draw=ImageDraw.Draw(image)
    for i in range(n+1):
        x=pad+round(i*w/n);y=pad+round(i*h/n)
        draw.line((x,pad,x,pad+h),fill=(40,210,240),width=1);draw.line((pad,y,pad+w,y),fill=(40,210,240),width=1)
    if numbered:
        numbers=range(1,n+1) if kind=='cells' else range(n+1)
        for i in numbers:
            position=i-.5 if kind=='cells' else i
            reverse=n+1-i if kind=='cells' else n-i
            x=pad+position*w/n;y=pad+position*h/n
            draw.text((x-4,8),str(i),fill='black');draw.text((x-4,pad+h+10),str(reverse),fill='black')
            draw.text((6,y-5),str(i),fill='black');draw.text((pad+w+8,y-5),str(reverse),fill='black')
    image.save(dest)

def selection_schema():
    return dict(status='located',selected_frame_index=0,target_description=dict(appearance='外观',approximate_position='在选中帧中的位置',release_identity_evidence='前后帧释放证据'),selection_reason='选帧理由')

def coarse_schema(n):
    left,right,top,bottom=2,n-1,2,n-1
    def col(c):return dict(column_from_left=c,column_from_right=n+1-c)
    def row(r):return dict(row_from_top=r,row_from_bottom=n+1-r)
    return dict(grid_definition=dict(rows=n,columns=n,index_base=1),outermost_occupied_cells=dict(leftmost=dict(**col(left),reason='左端占用'),rightmost=dict(**col(right),reason='右端占用'),topmost=dict(**row(top),reason='上端占用'),bottommost=dict(**row(bottom),reason='下端占用')),bounding_region_corner_cells={k:dict(**row(r),**col(c)) for k,r,c in [('top_left',top,left),('top_right',top,right),('bottom_left',bottom,left),('bottom_right',bottom,right)]},uncertainty=dict(present=False,description=''))

def refinement_schema(n,iteration):
    return dict(iteration=iteration,target_check=dict(is_correct_target=True,visible_target_fully_inside_crop=True,clipped_sides=[],reason='目标及裁剪完整性'),current_bbox_review={side:dict(assessment='aligned',reason='逐边依据') for side in ['left','right','top','bottom']},action='refine',refined_bbox=dict(coordinate_system='crop_grid_lines',grid_rows=n,grid_columns=n,left=dict(from_left=2.,from_right=n-2.),right=dict(from_left=n-2.,from_right=2.),top=dict(from_top=2.,from_bottom=n-2.),bottom=dict(from_top=n-2.,from_bottom=2.)),uncertainty=dict(present=False,description=''))

def pair(value,a,b,total,integer=False):
    x,y=value[a],value[b]
    for v in [x,y]:
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('invalid coordinate number')
        if integer and (not isinstance(v,int) or not 1<=v<total):raise ValueError('cell index must be integer 1..N')
        if not integer and not 0<=v<=total:raise ValueError('line coordinate outside 0..N')
    if abs(x+y-total)>1e-6:raise ValueError(f'inconsistent reverse indices: {a}+{b} must equal {total}')
    return x

def coarse_cells(value,n):
    gd=value['grid_definition']
    if gd!=dict(rows=n,columns=n,index_base=1):raise ValueError('wrong grid definition')
    uncertainty=value['uncertainty']
    if not isinstance(uncertainty.get('present'),bool):raise ValueError('uncertainty.present must be boolean')
    if value['outermost_occupied_cells'] is None:
        if not uncertainty['present'] or value['bounding_region_corner_cells'] is not None:raise ValueError('unresolved cells require uncertainty and null corners')
        return None
    e=value['outermost_occupied_cells'];corners=value['bounding_region_corner_cells']
    l=pair(e['leftmost'],'column_from_left','column_from_right',n+1,True);r=pair(e['rightmost'],'column_from_left','column_from_right',n+1,True)
    t=pair(e['topmost'],'row_from_top','row_from_bottom',n+1,True);b=pair(e['bottommost'],'row_from_top','row_from_bottom',n+1,True)
    if l>r or t>b:raise ValueError('unordered outermost cells')
    for name,row,col in [('top_left',t,l),('top_right',t,r),('bottom_left',b,l),('bottom_right',b,r)]:
        c=corners[name]
        if pair(c,'row_from_top','row_from_bottom',n+1,True)!=row or pair(c,'column_from_left','column_from_right',n+1,True)!=col:raise ValueError('corner inconsistent with extrema: '+name)
    return [l,t,r,b]

def cells_to_roi(cells,n,w,h,margin=.5):
    l,t,r,b=cells
    return [max(0,math.floor((l-1-margin)*w/n)),max(0,math.floor((t-1-margin)*h/n)),min(w,math.ceil((r+margin)*w/n)),min(h,math.ceil((b+margin)*h/n))]

def refined_lines(value,n,iteration,has_box):
    if value.get('iteration')!=iteration:raise ValueError(f'iteration must equal {iteration}')
    action=value['action']
    if action not in ['refine','accept','expand','relocalize','unusable']:raise ValueError('invalid action')
    check=value['target_check']
    for k in ['is_correct_target','visible_target_fully_inside_crop']:
        if not isinstance(check[k],bool):raise ValueError('target check must contain booleans')
    if not isinstance(check['clipped_sides'],list) or any(s not in ['left','right','top','bottom'] for s in check['clipped_sides']):raise ValueError('invalid clipped_sides')
    if not isinstance(value['uncertainty']['present'],bool):raise ValueError('invalid uncertainty')
    review=value['current_bbox_review']
    if not has_box and review is not None:raise ValueError('first fine localization has no current bbox: current_bbox_review must be null')
    if has_box:
        if not isinstance(review,dict):raise ValueError('current bbox requires four-side review')
        for side in ['left','right','top','bottom']:
            if review[side]['assessment'] not in ['aligned','too_far_inside','too_far_outside','uncertain']:raise ValueError('side assessment must be one of: aligned, too_far_inside, too_far_outside, uncertain')
    if action=='accept' and (not has_box or not check['is_correct_target'] or not check['visible_target_fully_inside_crop'] or check['clipped_sides']):raise ValueError('cannot accept absent/wrong/clipped bbox')
    if action!='refine':
        if value['refined_bbox'] is not None:raise ValueError('non-refine requires refined_bbox=null')
        return None
    if not check['is_correct_target']:raise ValueError('wrong target must relocalize, not refine')
    if not check['visible_target_fully_inside_crop'] or check['clipped_sides']:raise ValueError('clipped target must expand or relocalize')
    box=value['refined_bbox']
    if box['coordinate_system']!='crop_grid_lines' or box['grid_rows']!=n or box['grid_columns']!=n:raise ValueError('incorrect refined coordinate definition')
    coords=[pair(box['left'],'from_left','from_right',n),pair(box['top'],'from_top','from_bottom',n),pair(box['right'],'from_left','from_right',n),pair(box['bottom'],'from_top','from_bottom',n)]
    return legal_box(coords,n,n)
