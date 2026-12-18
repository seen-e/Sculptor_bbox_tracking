import unittest
from sculptor.video_tracking.compatibility import merge_instance_masks


class InstanceOutputTests(unittest.TestCase):
    def test_new_frame_preserves_prediction(self):
        mask = object()
        state = {'cached_frame_outputs': {}}
        self.assertIs(merge_instance_masks(None, state, 12, {0: mask})[0], mask)
        self.assertEqual(state['cached_frame_outputs'], {})

    def test_cached_frame_merges_without_mutation(self):
        old, other, new = object(), object(), object()
        state = {'cached_frame_outputs': {12: {0: old, 1: other}}}
        result = merge_instance_masks(None, state, 12, {0: new})
        self.assertEqual(result, {0: new, 1: other})
        self.assertIs(state['cached_frame_outputs'][12][0], old)

    def test_missing_prediction_is_not_invented(self):
        self.assertEqual(merge_instance_masks(None, {'cached_frame_outputs': {}}, 12), {})
