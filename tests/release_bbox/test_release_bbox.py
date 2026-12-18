import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from sculptor.release_bbox.agent.workflow_crop import process
from sculptor.release_bbox.agent.structured import coarse_schema
from sculptor.release_bbox.agent.directional import schema
from sculptor.release_bbox.pipeline.release_bbox import run_episode
class Fake:
 def __init__(self,config,dest):self.calls=0
 def ask(self,name,prompt,images,validator):
  self.calls+=1
  if name=='01_frame_selection':value=dict(status='located',selected_frame_index=0,count_certain=True,target_count=1,targets=[dict(target_id='box_1',appearance='box',approximate_position='center',release_identity_evidence='released',visibility='clear')],selection_reason='clear',uncertainties=[])
  elif name=='02_coarse':value=coarse_schema(8)
  else:
   i=int(name[-2:]);value=schema(i)
   if i==1:value['edge_adjustments']['left'].update(direction='right',distance_grid_units=1)
   else:value['action']='accept'
  if name!='01_frame_selection':value.update(target_id='target_group',target_ids=['box_1'])
  validator(value);return value
class Tests(unittest.TestCase):
 def test_crop_mapping_and_resume(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);Image.new('RGB',(256,256)).save(p/'frame.png')
   config=json.loads((Path(__file__).parent/'fixtures/release_bbox.json').read_text(encoding='utf-8'))
   config['sam_candidates']['enabled']=False
   sample=dict(dataset_id='dvt27',episode_index=1,release_index=0,output_name='release_000',sampling_fps=5,frames=[dict(frame_index=0,episode_seconds=0,image='frame.png')])
   r=process(sample,p,p/'out',config,client_class=Fake)
   self.assertEqual(r['status'],'model_accepted');self.assertEqual(r['bbox_mode'],'group');self.assertEqual(r['bbox_xyxy'],[48,32,224,224]);self.assertEqual(r['api_calls'],4)
   grid=json.loads((p/'out/release_000/group/result.json').read_text(encoding='utf-8'));self.assertEqual(grid['crop_xyxy'],[0,0,256,256])
   self.assertTrue((p/'out/release_000/result.json').is_file())
   class Never:
    def __init__(self,*args):raise AssertionError('resume made request')
   self.assertEqual(process(sample,p,p/'out',config,client_class=Never)['bbox_xyxy'],r['bbox_xyxy'])
 def test_episode_release_paths_and_failure_isolation(self):
  with tempfile.TemporaryDirectory() as d:
   task=dict(dataset_id='dvt27',episode_index=9,episode_name='episode_000009',fps=30,camera='observation.images.cam1',annotation_sha256='test',releases=[dict(start_frame=0,end_frame=12),dict(start_frame=12,end_frame=24)])
   task['frames']=24
   seen=[]
   def fake(sample,sroot,out,config,resume):
    seen.append(sample['release_index'])
    if sample['release_index']==0:raise RuntimeError('test failure')
    self.assertEqual([f['frame_index'] for f in sample['frames']],[12,18]);return dict(status='model_accepted',bbox_xyxy=[0,0,10,10])
   with patch('sculptor.release_bbox.pipeline.release_bbox.read_frame',return_value=np.zeros((32,32,3),dtype=np.uint8)),patch('sculptor.release_bbox.pipeline.release_bbox.process',side_effect=fake):
    r=run_episode(task,d,dict(context_fps=5))
   self.assertEqual(seen,[0,1]);self.assertEqual(r['status_counts'],{'error':1,'model_accepted':1})
   self.assertTrue((Path(d)/'dvt27/episode_000009/release_000/result.json').exists())
   self.assertTrue((Path(d)/'dvt27/episode_000009/release_001/sample.json').exists())
