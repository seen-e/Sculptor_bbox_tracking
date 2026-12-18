import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from sculptor.video_tracking.runner import process_release
from sculptor.video_tracking.backend import SamBackend
import numpy as np


class FakeBackend:
    def __init__(self):
        self.calls = []

    def track(self, directory, job, indices, fps, on_row, mask_dir):
        self.calls.append(indices)
        for local, frame in enumerate(indices):
            on_row(dict(local_frame_index=local, frame_index=frame, episode_seconds=frame/fps,
                        bbox_xyxy=[2, 3, 10, 12], status='visible'))


class RunnerTests(unittest.TestCase):
    def test_bidirectional_merge_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            task = dict(dataset_id='sample', episode_name='episode_000001', episode_index=1, fps=30)
            job = dict(release_index=0, width=256, height=256,
                       directions={'earlier_reverse': [60, 30, 0], 'later_forward': [60, 90]})
            config = dict(output_root=d, scratch_root=d, save_masks=False)
            backend = FakeBackend()
            with patch('sculptor.video_tracking.runner.prepare_frames', side_effect=lambda task, indices, path: path):
                result = process_release(task, job, config, backend)
                self.assertEqual(result['status'], 'complete')
                self.assertEqual([r['frame_index'] for r in result['frames']], [0, 30, 60, 90])
                self.assertEqual(backend.calls, [[60, 30, 0], [60, 90]])
                process_release(task, job, config, backend)
                self.assertEqual(len(backend.calls), 2)
                self.assertTrue((Path(d)/'sample/episode_000001/release_000/earlier_reverse.json').exists())

    def test_mask_box_uses_selected_object_and_empty_is_null(self):
        backend = SamBackend.__new__(SamBackend)
        masks = np.zeros((2, 16, 16), dtype=bool)
        masks[0, 1:4, 2:5] = True
        masks[1, 7:11, 8:14] = True
        response = dict(frame_index=0, outputs=dict(out_obj_ids=np.array([9, 4]), out_binary_masks=masks))
        self.assertEqual(backend.rows(response, [61], 30, 4)['bbox_xyxy'], [8, 7, 14, 11])
        self.assertIsNone(backend.rows(response, [61], 30, 5)['bbox_xyxy'])
