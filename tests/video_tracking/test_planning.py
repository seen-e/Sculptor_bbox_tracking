import unittest
from sculptor.video_tracking.planning import sample_direction, distribute


class PlanningTests(unittest.TestCase):
    def test_reverse_seed_offset_includes_seconds(self):
        frames = sample_direction(137, 0, 30, 300, 5, True)
        self.assertEqual(frames[0], 137)
        self.assertEqual(frames[-1], 0)
        self.assertEqual(frames, sorted(set(frames), reverse=True))
        for frame in [0, 30, 60, 90, 120]:
            self.assertIn(frame, frames)
        for frame in [137, 131, 125, 119]:
            self.assertIn(frame, frames)

    def test_previous_release_end_and_end_of_video(self):
        frames = sample_direction(137, 2.5, 30, 150, 5, True)
        self.assertEqual(frames[-1], 75)
        self.assertIn(90, frames)
        after = sample_direction(137, 137/30+1, 30, 150, 5, False)
        self.assertEqual(after, [137, 143, 149])

    def test_invalid_previous_release_bound(self):
        with self.assertRaises(ValueError):
            sample_direction(10, 2, 30, 300, 5, True)

    def test_even_episode_assignment(self):
        groups = distribute(list(range(11)), 3)
        self.assertEqual([len(g) for g in groups], [4, 4, 3])
        self.assertEqual(sorted(sum(groups, [])), list(range(11)))

    def test_seed_only_and_fractional_fps(self):
        self.assertEqual(sample_direction(0, 0, 30, 1, 5, True), [0])
        frames = sample_direction(125, 1.0, 29.97, 300, 5, True)
        for second in [2, 3, 4]:
            self.assertIn(round(second*29.97), frames)
