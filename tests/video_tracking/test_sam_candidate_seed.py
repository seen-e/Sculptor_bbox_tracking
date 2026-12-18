import copy
import unittest
from sculptor.video_tracking.planning import select_seed_box


def seed():
    box=[5,10,100,150]
    assessment=dict(decision='accept',candidate_id=3,released_target_count=1,rejection_reason='none',
        quality_checks={k:True for k in ('correct_target','complete_visible_box','excludes_other_objects','tight_enough')})
    return dict(status='model_accepted',selection=dict(status='located'),width=256,height=256,
        route='sam_direct',bbox_source='sam_candidate',bbox_xyxy=box,
        sam_candidate_decision=dict(decision='accept',candidate_id=3,bbox_xyxy=box,assessment=assessment))


class SamSeedTests(unittest.TestCase):
    def test_direct_candidate_is_tracking_seed(self):
        r=seed();box,source=select_seed_box(r,['model_accepted'])
        self.assertEqual(box,r['bbox_xyxy']);self.assertEqual(source['stage'],'sam_candidates')
        self.assertEqual(source['candidate_id'],3)

    def test_mismatched_or_unaccepted_candidate_not_used(self):
        cases=[]
        r=seed();r['bbox_xyxy']=[0,0,9,9];cases.append(r)
        r=seed();r['sam_candidate_decision']['assessment']['quality_checks']['tight_enough']=False;cases.append(r)
        r=seed();r['sam_candidate_decision']['assessment']['released_target_count']=2;cases.append(r)
        r=seed();r['sam_candidate_decision']['decision']='fallback';cases.append(r)
        r=seed();r['status']='error';cases.append(r)
        for r in cases:
            # A stale legacy coarse bbox must not rescue an invalid direct-SAM result.
            r['initial_bbox_xyxy']=[1,1,20,20]
            with self.subTest(result=r),self.assertRaises(ValueError):select_seed_box(r,['model_accepted'])
