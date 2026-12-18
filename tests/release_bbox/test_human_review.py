import unittest
from unittest.mock import patch
from sculptor.release_bbox.release_scene.review_status import apply_review_status
from sculptor.release_bbox.pipeline.release_bbox import process


class HumanReviewTests(unittest.TestCase):
 def test_partial_keeps_successful_bbox_and_flags_missing_target(self):
  r=dict(status='partial',selection=dict(targets=[dict(target_id='a'),dict(target_id='b')]),targets=[dict(target_id='a',status='selected',bbox_xyxy=[1,2,3,4]),dict(target_id='b',status='missing_candidate',bbox_xyxy=None)])
  apply_review_status(r)
  self.assertTrue(r['needs_human_review']);self.assertEqual(r['review_status'],'pending_human_review')
  self.assertEqual(r['review_reasons'],[dict(target_id='b',reason='missing_candidate')])
  self.assertFalse(r['targets'][0]['needs_human_review']);self.assertEqual(r['targets'][0]['bbox_xyxy'],[1,2,3,4])
 def test_all_accepted_not_queued(self):
  r=apply_review_status(dict(status='model_accepted',human_verified=False,targets=[]))
  self.assertFalse(r['needs_human_review']);self.assertFalse(r['human_verified'])
 def test_no_frame_and_execution_error_are_explicit(self):
  for status in ('no_suitable_frame','error'):
   r=apply_review_status(dict(status=status,stage='segmentation'))
   self.assertEqual(r['review_status'],'pending_human_review');self.assertTrue(r['review_reasons'])
 def test_uncertain_identity_with_selected_boxes_still_needs_review(self):
  r=apply_review_status(dict(status='partial',selection=dict(status='uncertain',count_certain=False,targets=[])))
  self.assertIn(dict(reason='target_identity_or_count_uncertain'),r['review_reasons'])
 def test_running_not_queued_prematurely(self):
  r=apply_review_status(dict(status='running'));self.assertFalse(r['needs_human_review']);self.assertEqual(r['review_status'],'pending_processing')
 def test_primary_does_not_fallback_when_sam_raises(self):
  with patch('sculptor.release_bbox.release_scene.workflow.process',side_effect=RuntimeError('SAM error')),patch('sculptor.release_bbox.agent.workflow_crop.process') as grid:
   with self.assertRaises(RuntimeError):process({},'.','.',dict(strategy='sam_scene_three_round_v1'))
   grid.assert_not_called()
 def test_unknown_strategy_cannot_silently_activate_old_path(self):
  with self.assertRaises(ValueError):process({},'.','.',dict(strategy='typo'))

if __name__=='__main__':unittest.main()
