import unittest,tempfile
import numpy as np
from unittest.mock import patch
from sculptor.release_bbox.pipeline.runner import execute
from sculptor.release_bbox.data.manifest import read_json,group_segments
class Fake:
 def predict(self,task,segment,context,frames):
  return [dict(frame_index=f['frame_index'],status='visible',bbox_xyxy=[1,1,10,10],confidence=.8) for f in frames]
class PipelineTests(unittest.TestCase):
 def test_full_frame_and_return_coverage(self):
  task=dict(task_id='test',dataset_id='test',episode_index=0,frames=8,fps=30,segments=group_segments([dict(phase='approach',start_frame=0,end_frame=2),dict(phase='grasp_transport',start_frame=2,end_frame=4),dict(phase='release',start_frame=4,end_frame=6),dict(phase='robot_return',start_frame=6,end_frame=8)],'test'))
  with tempfile.TemporaryDirectory() as out,patch('sculptor.release_bbox.pipeline.runner.read_frame',return_value=np.zeros((20,20,3),np.uint8)):
   record=execute(task,out,1,2,Fake);r=read_json(record['path'])
   self.assertEqual([p['frame_index'] for p in r['predictions']],list(range(8)))
   self.assertTrue(all(p['status']=='no_target' for p in r['predictions'][-2:]))
   self.assertEqual(len(set(p['target_id'] for p in r['predictions'][:6])),1)
