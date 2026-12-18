"""Group-grid regression tests after replacing the single-target SAM-first path."""
import json,tempfile,unittest
from pathlib import Path
from PIL import Image
from sculptor.release_bbox.agent.workflow_crop import process
from sculptor.release_bbox.agent.structured import coarse_schema
from sculptor.release_bbox.agent.directional import schema

class GroupTests(unittest.TestCase):
 def run_case(self,root,mode='accept'):
  Image.new('RGB',(256,256)).save(root/'frame.png');calls=[]
  class Client:
   def __init__(self,config,dest):self.calls=0
   def ask(self,name,prompt,images,validator):
    self.calls+=1;calls.append(name)
    if name=='01_frame_selection':
     value=dict(status='located',selected_frame_index=0,count_certain=True,target_count=2,selection_reason='both clear',uncertainties=[],targets=[dict(target_id=f'box_{i}',appearance='red' if i==1 else 'green',approximate_position='left' if i==1 else 'right',release_identity_evidence='released together',visibility='not_visible' if mode=='invisible' and i==2 else 'clear') for i in (1,2)])
    else:
     assert '全部目标箱子' in prompt and 'box_1' in prompt and 'box_2' in prompt
     for _,path in images:assert Path(path).exists()
     if name=='02_coarse':value=coarse_schema(8)
     else:
      value=schema(int(name[-2:]));value['action']='accept'
      if mode=='limit':value['action']='move';value['edge_adjustments']['left'].update(direction='right',distance_grid_units=.1)
      if mode=='unusable':value.update(action='unusable',edge_adjustments=None)
     value.update(target_id='target_group',target_ids=['box_1','box_2'])
     if mode=='drop_target':value['target_ids']=['box_1']
    validator(value);return value
  config=json.loads((Path(__file__).parent/'fixtures/release_bbox_group_grid.json').read_text(encoding='utf-8'));config['max_refinement_rounds']=2
  sample=dict(dataset_id='test',episode_index=0,release_index=0,output_name='release_000',sampling_fps=5,frames=[dict(frame_index=0,episode_seconds=0,image='frame.png')])
  def no_sam(*a,**k):raise AssertionError('group grid must not call SAM')
  return process(sample,root,root/'out',config,client_class=Client,sam_provider=no_sam),calls
 def test_two_targets_one_coarse_one_refinement(self):
  with tempfile.TemporaryDirectory() as d:
   r,calls=self.run_case(Path(d));self.assertEqual(calls,['01_frame_selection','02_coarse','03_direction_01'])
   self.assertEqual(r['status'],'model_accepted');self.assertEqual(r['selected_target_count'],2)
   self.assertEqual(len(r['target_groups']),1);self.assertEqual(r['target_groups'][0]['target_ids'],['box_1','box_2'])
   self.assertEqual(r['bbox_xyxy'],[32,32,224,224]);self.assertTrue(all(t['bbox_xyxy'] is None for t in r['targets']))
 def test_no_silent_target_omission(self):
  with tempfile.TemporaryDirectory() as d:
   r,_=self.run_case(Path(d),'drop_target');self.assertEqual(r['status'],'error');self.assertIsNone(r['bbox_xyxy'])
 def test_bounded_iterations_keep_unaccepted_candidate(self):
  with tempfile.TemporaryDirectory() as d:
   r,calls=self.run_case(Path(d),'limit');self.assertEqual(calls[-2:],['03_direction_01','03_direction_02'])
   self.assertEqual(r['status'],'unresolved');self.assertIsNone(r['bbox_xyxy']);self.assertIsNotNone(r['candidate_bbox_xyxy'])
   self.assertTrue(r['target_groups'][0]['max_refinement_reached'])
 def test_unusable_crop_not_exported(self):
  with tempfile.TemporaryDirectory() as d:
   r,_=self.run_case(Path(d),'unusable');self.assertEqual(r['status'],'unresolved');self.assertIsNone(r['bbox_xyxy'])
 def test_invisible_target_prevents_incomplete_group(self):
  with tempfile.TemporaryDirectory() as d:
   r,calls=self.run_case(Path(d),'invisible');self.assertEqual(calls,['01_frame_selection']);self.assertEqual(r['status'],'unresolved')

if __name__=='__main__':unittest.main()
