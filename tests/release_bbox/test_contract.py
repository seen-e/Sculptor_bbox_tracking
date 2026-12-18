import unittest
from sculptor.release_bbox.detection.contracts import validate
from sculptor.release_bbox.data.manifest import group_segments
class Tests(unittest.TestCase):
 def test_wrong_coordinates_rejected(self):
  with self.assertRaises(ValueError):validate(dict(status='visible',bbox_xyxy=[0,0,200,10],confidence=.8),100,100)
 def test_uncertain_has_no_fake_box(self):
  with self.assertRaises(ValueError):validate(dict(status='uncertain',bbox_xyxy=[0,0,10,10],confidence=.1),100,100)
 def test_valid_box(self):
  self.assertEqual(validate(dict(status='visible',bbox_xyxy=[0,0,100,100],confidence=.8),100,100)['bbox_xyxy'],[0,0,100,100])
 def test_identity_shared_until_release(self):
  s=group_segments([dict(phase=p) for p in ['approach','grasp_transport','release','approach','grasp_transport','release','robot_return']],'t')
  self.assertEqual([x['target_id'] for x in s],['t:box:0']*3+['t:box:1']*3+[None])
