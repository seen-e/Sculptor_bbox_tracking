import unittest
from sculptor.video_tracking.planning import select_seed_box


class SeedTests(unittest.TestCase):
    def base(self):
        return dict(status='error', selection={'status': 'located'}, width=256, height=256,
                    initial_bbox_xyxy=[32, 32, 160, 160], history=[], error='invalid proposal')

    def step(self, iteration, box):
        return dict(iteration=iteration, bbox_after=box, response={'action': 'move'})

    def test_error_keeps_latest_valid_iteration(self):
        r = self.base()
        r['history'] = [self.step(1, [40, 40, 150, 150]), self.step(2, [42, 42, 145, 145])]
        box, source = select_seed_box(r, ['model_accepted', 'max_refinement_reached'])
        self.assertEqual(box, [42, 42, 145, 145])
        self.assertEqual((source['stage'], source['iteration']), (3, 2))

    def test_bad_later_box_falls_back_to_previous_valid(self):
        r = self.base()
        r['history'] = [self.step(1, [40, 40, 150, 150]), self.step(2, [-3, 42, 145, 145])]
        self.assertEqual(select_seed_box(r, [])[1]['iteration'], 1)

    def test_first_refinement_error_uses_coarse(self):
        r = self.base()
        self.assertEqual(select_seed_box(r, [])[0], r['initial_bbox_xyxy'])
        self.assertEqual(select_seed_box(r, [])[1]['stage'], 2)

    def test_pending_or_unresolved_is_not_a_valid_target(self):
        for status in ['running', 'target_unresolved', 'no_suitable_frame', 'coarse_uncertain']:
            r = self.base();r['status'] = status
            with self.assertRaises(ValueError):
                select_seed_box(r, ['model_accepted', 'max_refinement_reached'])

    def test_no_valid_box_stays_excluded(self):
        r = self.base();r['initial_bbox_xyxy'] = [0, 0, float('nan'), 1]
        with self.assertRaises(ValueError):
            select_seed_box(r, [])
