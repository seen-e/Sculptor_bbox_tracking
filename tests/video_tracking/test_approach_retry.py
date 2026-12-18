import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from sculptor.video_tracking.approach_retry import apply_retry, context, plan_retry
from sculptor.video_tracking.approved import track_target


BOX=[2,3,12,13]


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.task=dict(fps=30,frames=180,segments=[dict(phase='approach',start_frame=0,end_frame=60),dict(phase='adsorption',start_frame=60,end_frame=90),dict(phase='transport',start_frame=90,end_frame=120),dict(phase='release',start_frame=120,end_frame=150)])
        self.job=dict(seed_frame=120,width=32,height=32,directions={'earlier_reverse':list(range(120,14,-3)),'later_forward':[120,123]},release_start_frame=120,release_end_frame=150)
        self.config=dict(sample_fps=10,save_masks=False)

    def result(self, first=30):
        rows=[dict(frame_index=i,episode_seconds=i/30,bbox_xyxy=BOX[:] if i>=first else None,status='visible' if i>=first else 'not_visible') for i in self.job['directions']['earlier_reverse']]
        return dict(status='complete',directions={'earlier_reverse':dict(original_frame_indices=list(self.job['directions']['earlier_reverse']),frames=rows)},frames=sorted(copy.deepcopy(rows),key=lambda r:r['frame_index']))

    def test_reverse_seed_is_earliest_valid_approach_frame(self):
        p=plan_retry(self.task,self.job,self.result(),self.config)
        self.assertEqual(p['seed_frame'],30)
        self.assertEqual(p['indices'],list(range(30,-1,-3)))

    def test_not_reached_approach_and_missing_actions_skip(self):
        self.assertEqual(plan_retry(self.task,self.job,self.result(90),self.config)['reason'],'not_reached_approach')
        self.assertEqual(context(self.task,dict(self.job,action_segments=None),self.config)['reason'],'missing_action_segments')
        self.assertEqual(context({},self.job,self.config)['reason'],'missing_action_segments')

    def test_full_approach_is_noop_but_unsampled_start_is_extended(self):
        r=self.result(0)
        self.assertEqual(plan_retry(self.task,self.job,r,self.config)['seed_frame'],15)
        row=dict(frame_index=0,episode_seconds=0,bbox_xyxy=BOX,status='visible')
        r['directions']['earlier_reverse']['frames'].append(row)
        self.assertEqual(plan_retry(self.task,self.job,r,self.config)['reason'],'already_reached_approach_start')

    def test_kalman_cannot_trigger_retry(self):
        r=self.result(90)
        for row in r['directions']['earlier_reverse']['frames']:
            if row['frame_index']<90:row.update(bbox_xyxy=BOX,bbox_source='kalman',status='estimated')
        self.assertEqual(plan_retry(self.task,self.job,r,self.config)['reason'],'not_reached_approach')

    def test_once_merge_preserves_existing_boxes_and_new_missing_frames(self):
        class Backend:
            calls=[]
            def track(inner,directory,job,indices,fps,callback,masks):
                inner.calls.append((job,indices))
                for n,i in enumerate(indices):callback(dict(frame_index=i,local_frame_index=n,episode_seconds=i/fps,bbox_xyxy=[4,4,20,20] if i>=6 else None))
        backend=Backend();r=self.result();before=copy.deepcopy(r['frames'])
        with tempfile.TemporaryDirectory() as folder:
            config=dict(self.config,scratch_root=folder)
            apply_retry(self.task,self.job,r,config,backend,Path(folder),lambda *args:folder)
        self.assertEqual(len(backend.calls),1)
        self.assertEqual(backend.calls[0][0]['seed_frame'],30)
        by={x['frame_index']:x for x in r['frames']}
        for row in before:
            if row['bbox_xyxy']:self.assertEqual(by[row['frame_index']]['bbox_xyxy'],row['bbox_xyxy'])
        self.assertEqual(by[27]['prediction_source'],'approach_retry_sam')
        self.assertIsNone(by[0]['bbox_xyxy'])
        self.assertFalse(r['approach_retry']['reached_approach_start'])

    def test_failed_retry_does_not_mutate_original_frames(self):
        class Bad:
            def track(self,*args):raise RuntimeError('SAM failure')
        r=self.result();before=copy.deepcopy(r)
        with tempfile.TemporaryDirectory() as folder:
            apply_retry(self.task,self.job,r,dict(self.config,scratch_root=folder),Bad(),Path(folder),lambda *args:folder)
        self.assertEqual(r['frames'],before['frames']);self.assertEqual(r['directions'],before['directions'])
        self.assertEqual(r['approach_retry']['status'],'error')

    def test_cycle_scope_and_integer_seconds(self):
        task=copy.deepcopy(self.task)
        task['segments']=[dict(phase='approach',start_frame=0,end_frame=20),dict(phase='release',start_frame=20,end_frame=30),dict(phase='approach',start_frame=30,end_frame=60),dict(phase='release',start_frame=120,end_frame=150)]
        ctx=context(task,self.job,dict(self.config,sample_fps=7))
        self.assertEqual(ctx['approach_start_frame'],30)
        self.assertTrue({30,60,90,120}.issubset(ctx['full_reverse_indices']))
        self.assertGreaterEqual(min(ctx['full_reverse_indices']),30)

    def test_track_target_integration_and_cached_reentry(self):
        class Backend:
            def __init__(self):self.calls=[]
            def track(inner,directory,job,indices,fps,callback,masks):
                inner.calls.append(indices)
                for i in indices:callback(dict(frame_index=i,episode_seconds=i/fps,bbox_xyxy=BOX[:] if len(inner.calls)>2 or i>=30 else None,status='visible'))
        with tempfile.TemporaryDirectory() as folder:
            config=dict(self.config,scratch_root=folder);backend=Backend();dest=Path(folder)/'target'
            with patch('sculptor.video_tracking.approved.prepare_frames',return_value=folder):
                r=track_target(self.task,self.job,dict(target_id='box_1',bbox_xyxy=BOX),config,backend,dest)
                again=track_target(self.task,self.job,dict(target_id='box_1',bbox_xyxy=BOX),config,backend,dest)
            self.assertEqual(r['status'],'complete');self.assertEqual(len(backend.calls),3)
            self.assertTrue(r['approach_retry']['reached_approach_start'])
            self.assertEqual(again,r)


if __name__=='__main__':unittest.main()
