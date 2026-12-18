import unittest,tempfile
from pathlib import Path
from PIL import Image
from sculptor.release_bbox.agent.structured import *
from sculptor.release_bbox.agent.workflow_v3 import process
class Fake:
 actions=['refine','accept']
 def __init__(self,c,d):self.calls=0
 def ask(self,name,prompt,images,validator):
  self.calls+=1
  if name=='01_select':r=selection_schema();r['selected_frame_index']=6
  elif name.startswith('02'):r=coarse_schema(8)
  elif name.startswith('03'):
   i=int(name[-2:]);r=refinement_schema(16,i);r['action']=self.actions[i-1]
   if i==1 or (i>1 and self.actions[i-2]=='relocalize'):r['current_bbox_review']=None
   if r['action']!='refine':r['refined_bbox']=None
  else:r=dict(verdict='pass')
  validator(r);return r
class Tests(unittest.TestCase):
 def test_cells_transform(self):
  self.assertEqual(cells_to_roi([3,4,5,6],8,256,256,.5),[48,80,176,208])
 def test_valid_extrema(self):self.assertEqual(coarse_cells(coarse_schema(8),8),[2,2,7,7])
 def test_inconsistent_reverse(self):
  x=coarse_schema(8);x['outermost_occupied_cells']['leftmost']['column_from_right']=1
  with self.assertRaises(ValueError):coarse_cells(x,8)
 def test_inconsistent_corner(self):
  x=coarse_schema(8);x['bounding_region_corner_cells']['top_left'].update(row_from_top=3,row_from_bottom=6)
  with self.assertRaises(ValueError):coarse_cells(x,8)
 def test_cannot_accept_crop_as_bbox(self):
  x=refinement_schema(16,1);x.update(action='accept',current_bbox_review=None,refined_bbox=None)
  with self.assertRaises(ValueError):refined_lines(x,16,1,False)
 def test_line_reverse(self):
  x=refinement_schema(16,2);x['refined_bbox']['left']['from_right']=1
  with self.assertRaises(ValueError):refined_lines(x,16,2,True)
 def run_case(self,actions):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);Image.new('RGB',(256,256),'white').save(root/'frame.png')
   config=dict(coarse_grid=8,refine_grid=16,display_size=256,crop_padding_fraction=.4,coarse_margin_cells=.5,max_refinement_rounds=3,context_fps=5)
   sample=dict(dataset_id='test',episode_index=0,release_index=0,sampling_fps=5,frames=[dict(frame_index=6,episode_seconds=.2,image='frame.png')])
   Fake.actions=actions;return process(sample,root,root/'out',config,client_class=Fake)
 def test_refine_accept(self):
  r=self.run_case(['refine','accept']);self.assertEqual(r['status'],'model_verified');self.assertIsNone(r['history'][0]['bbox_before']);self.assertEqual(len(r['history']),2)
 def test_relocalize_then_refine(self):
  r=self.run_case(['relocalize','refine','accept']);self.assertEqual(r['status'],'model_verified');self.assertEqual(len(r['coarse_history']),2);self.assertEqual(len(r['history']),3)
 def test_relocalization_counts_limit(self):
  r=self.run_case(['relocalize','relocalize','relocalize']);self.assertEqual(len(r['history']),3);self.assertEqual(len(r['coarse_history']),3);self.assertTrue(r['max_refinement_reached']);self.assertIsNone(r['bbox_xyxy'])
