import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from sculptor.video_tracking.approved import merge_targets, track_release, track_target


class ApprovedTrackingTests(unittest.TestCase):
    def test_merge_preserves_distinct_targets_and_absence(self):
        rows=merge_targets([({'target_id':'a'},{'frames':[dict(frame_index=30,episode_seconds=1,bbox_xyxy=[1,2,3,4],status='visible')]}),
                            ({'target_id':'b'},{'frames':[dict(frame_index=30,episode_seconds=1,bbox_xyxy=None,status='not_visible')]} )])
        self.assertEqual(len(rows),1)
        self.assertEqual([x['target_id'] for x in rows[0]['targets']],['a','b'])
        self.assertIsNone(rows[0]['targets'][1]['bbox_xyxy'])

    def test_release_writes_independent_target_results(self):
        with tempfile.TemporaryDirectory() as folder:
            task=dict(dataset_id='test',episode_name='episode_000001',episode_index=1)
            job=dict(sample_id='test_ep000001_release002',release_index=2,targets=[dict(target_id='a'),dict(target_id='b')])
            calls=[]
            def fake(task,job,target,config,backend,dest):
                calls.append(dest);return dict(status='complete',frames=[dict(frame_index=30,episode_seconds=1,bbox_xyxy=[1,2,3,4],status='visible')])
            with patch('sculptor.video_tracking.approved.track_target',side_effect=fake):r=track_release(task,job,dict(output_root=folder),None)
            self.assertEqual(r['status'],'complete');self.assertEqual(len(set(calls)),2)
            saved=json.loads((Path(folder)/'test/episode_000001/release_002/result.json').read_text(encoding='utf-8'))
            self.assertEqual(len(saved['frames'][0]['targets']),2)

    def test_target_failure_is_not_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            task=dict(dataset_id='test',episode_name='episode_000001',episode_index=1)
            job=dict(sample_id='s',release_index=0,targets=[dict(target_id='a')])
            with patch('sculptor.video_tracking.approved.track_target',return_value=dict(status='error',error='empty seed')):
                r=track_release(task,job,dict(output_root=folder),None)
            self.assertEqual(r['status'],'error')

    def test_invalid_earlier_bound_keeps_later_tracking_and_partial_status(self):
        class FakeBackend:
            def track(self,directory,job,indices,fps,callback,mask_dir):
                for i in indices:callback(dict(frame_index=i,episode_seconds=i/fps,bbox_xyxy=[1,2,3,4],status='visible'))
        with tempfile.TemporaryDirectory() as folder:
            task=dict(fps=30)
            job=dict(width=256,height=256,directions={'later_forward':[30,36,60]},unavailable_directions={'earlier_reverse':dict(reason='invalid_bound')})
            config=dict(scratch_root=folder,save_masks=False)
            with patch('sculptor.video_tracking.approved.prepare_frames',return_value=folder):
                r=track_target(task,job,dict(target_id='a',bbox_xyxy=[1,2,3,4]),config,FakeBackend(),Path(folder)/'target')
            self.assertEqual(r['status'],'partial_boundary')
            self.assertEqual([x['frame_index'] for x in r['frames']],[30,36,60])
            self.assertEqual(r['directions']['earlier_reverse']['status'],'invalid_time_range')

if __name__=='__main__':unittest.main()
