import unittest,math
from sculptor.release_bbox.release_scene.segmentation import filter_box_candidates
class ScoreFilterTest(unittest.TestCase):
 def test_boundary_ids_and_raw_unchanged(self):
  raw=[dict(candidate_id=i,score=s) for i,s in [(1,.147),(4,.09978),(6,.117),(12,.121),(20,.1)]]
  self.assertEqual([c['candidate_id'] for c in filter_box_candidates(raw,.1)],[1,6,12,20])
  self.assertEqual(len(raw),5)
  self.assertEqual(filter_box_candidates(raw,1),[])
  self.assertEqual(filter_box_candidates(raw,0),raw)
 def test_invalid_threshold(self):
  for t in [-1,2,float('nan'),float('inf'),True,'0.1']:
   with self.assertRaises(ValueError):filter_box_candidates([],t)
