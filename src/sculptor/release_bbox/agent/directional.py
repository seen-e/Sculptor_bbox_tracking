import math
from .geometry import legal_box

def schema(iteration):
 return dict(iteration=iteration,target_check=dict(is_correct_target=True,reason='目标身份'),action='move',edge_adjustments={k:dict(direction='stay',distance_grid_units=0,reason='逐边说明') for k in ['left','right','top','bottom']},uncertainty=dict(present=False,description=''))

def apply(value,box,width,height,grid,iteration):
 if value.get('iteration')!=iteration:raise ValueError(f'iteration must equal {iteration}')
 if value.get('action') not in ['move','accept','unusable']:raise ValueError('action must be move/accept/unusable')
 if not isinstance(value['target_check']['is_correct_target'],bool):raise ValueError('target check boolean required')
 if not isinstance(value['uncertainty']['present'],bool):raise ValueError('uncertainty boolean required')
 edges=value['edge_adjustments']
 if value['action']=='unusable':
  if edges is not None:raise ValueError('unusable requires null edge_adjustments')
  return None
 result=box.copy();changes=0
 for i,side in enumerate(['left','top','right','bottom']):
  e=edges[side];direction=e['direction'];distance=e['distance_grid_units']
  options=['left','right','stay'] if side in ['left','right'] else ['up','down','stay']
  if direction not in options:raise ValueError(side+' direction must be '+str(options))
  if isinstance(distance,bool) or not isinstance(distance,(int,float)) or not math.isfinite(distance) or not 0<=distance<=grid:raise ValueError('distance_grid_units must be finite 0..grid')
  if (direction=='stay')!=(distance==0):raise ValueError('stay requires zero, moving requires positive distance')
  if direction!='stay':
   changes+=1;sign=-1 if direction in ['left','up'] else 1
   result[i]+=sign*distance*(width if side in ['left','right'] else height)/grid
 if value['action']=='accept' and (changes or not value['target_check']['is_correct_target']):raise ValueError('accept requires correct target and all edges stay')
 if value['action']=='move' and not changes:raise ValueError('move requires nonzero movement')
 legal_box(result,width,height)
 return result
