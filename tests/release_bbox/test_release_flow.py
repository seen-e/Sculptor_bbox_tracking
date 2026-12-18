import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from . import test_midpoint_scene as fixtures
from .test_midpoint_scene import review_value
from sculptor.release_bbox.release_flow.workflow import process
from sculptor.release_bbox.release_flow.options import options
from sculptor.release_bbox.release_flow.localization import validate_group_review


class ReleaseFlowTests(unittest.TestCase):
    def fixture(self, modes, mode='vlm', **kwargs):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        sample, config, base_client, segmenter, calls, indices = fixtures.MidpointTests().fixture(root, modes, **kwargs)
        config.update(strategy='release_bbox_v3', frame_selection_mode=mode,
                      localization_mode='sam_candidates', max_frame_attempts=kwargs.get('maximum', 3))

        class Client(base_client):
            def __init__(self, config, folder):
                self.calls=0
                self.attempt=int(folder.name[-3:]) if folder.name.startswith('attempt_') else 0

            def ask(self, name, prompt, images, validator):
                if name=='01_frame_selection':
                    self.calls+=1
                    calls.append(name)
                    assert len(images)==5
                    value=review_value(9)['selection']
                    validator(value)
                    return value
                return super().ask(name, prompt, images, validator)
        return root, sample, config, Client, segmenter, calls, indices

    def test_default_vlm_then_sam_multibox_and_resume(self):
        root,s,c,client,segment,calls,indices=self.fixture(['success'])
        r=process(s,root,root/'out',c,client_class=client,segmenter=segment)
        self.assertEqual(r['status'],'model_accepted',r)
        self.assertEqual(indices,[9])
        self.assertEqual(calls,['01_frame_selection','02_spatial_filter','03_target_review'])
        self.assertEqual(r['selected_target_count'],2)
        self.assertEqual(r['attempts'][0]['excluded_candidate_ids'],[3])
        self.assertFalse(r['human_verified'])
        for t in r['targets']:
            self.assertTrue((root/'out/release_000'/t['mask_file']).is_file())
        class Never:
            def __init__(self,*args):raise AssertionError('resume must not call VLM')
        self.assertEqual(process(s,root,root/'out',c,client_class=Never),r)

    def test_midpoint_empty_final_review_reselects_and_resegments(self):
        root,s,c,client,segment,calls,indices=self.fixture(['no_frame','success'],mode='midpoint')
        r=process(s,root,root/'out',c,client_class=client,segmenter=segment)
        self.assertEqual(r['status'],'model_accepted',r)
        self.assertEqual(indices,[6,0])
        self.assertNotIn('01_frame_selection',calls)
        self.assertEqual(calls.count('03_target_review'),2)
        self.assertEqual(r['selected_frame_index'],0)

    def test_vlm_failed_frame_reselects(self):
        root,s,c,client,segment,calls,indices=self.fixture(['missing','success'])
        r=process(s,root,root/'out',c,client_class=client,segmenter=segment)
        self.assertEqual(r['status'],'model_accepted',r)
        self.assertEqual(indices,[9,0])

    def test_attempt_limit_and_no_more_frames_require_review(self):
        for kwargs,termination in ((dict(maximum=1),'max_frame_attempts_reached'),
                                   (dict(reselect_none=True),'vlm_no_suitable_remaining_frame')):
            with self.subTest(kwargs=kwargs):
                root,s,c,client,segment,_,_=self.fixture(['missing'],**kwargs)
                r=process(s,root,root/'out',c,client_class=client,segmenter=segment)
                self.assertTrue(r['needs_human_review'],r)
                self.assertEqual(r['termination_reason'],termination)

    def test_initial_no_frame_never_calls_sam(self):
        root,s,c,_,_,_,_=self.fixture(['success'])
        class NoFrame:
            def __init__(self,*args):self.calls=0
            def ask(self,name,prompt,images,validator):
                self.calls+=1
                value=review_value(9,'no_frame')['selection']
                validator(value)
                return value
        def forbidden(*args):raise AssertionError('must not segment without a frame')
        r=process(s,root,root/'out',c,client_class=NoFrame,segmenter=forbidden)
        self.assertEqual(r['status'],'no_suitable_frame',r)
        self.assertEqual(r['attempt_count'],0)
        self.assertTrue(r['needs_human_review'])

    def test_service_error_not_reported_as_no_box(self):
        root,s,c,client,segment,_,_=self.fixture(['success'],fail_stage='03_target_review')
        r=process(s,root,root/'out',c,client_class=client,segmenter=segment)
        self.assertEqual(r['status'],'error',r)
        self.assertIn('synthetic service failure',r['error'])

    def test_four_combinations_and_invalid_configuration(self):
        for mode in ('vlm','midpoint'):
            for method in ('sam_candidates','grid_refinement'):
                self.assertEqual(options(dict(frame_selection_mode=mode,localization_mode=method)),(mode,method,3))
        self.assertEqual(options({}),('vlm','sam_candidates',3))
        for cfg in (dict(frame_selection_mode='bad'),dict(localization_mode='bad'),dict(max_frame_attempts=0),dict(max_frame_attempts=True)):
            with self.assertRaises(ValueError):options(cfg)

    def test_grid_final_review_failure_reselects_for_both_initial_modes(self):
        for mode in ('vlm','midpoint'):
            with self.subTest(mode=mode):
                root,s,c,base,_,calls,_=self.fixture(['success'],mode=mode)
                c['localization_mode']='grid_refinement'
                identities=[]
                class GridClient(base):
                    def ask(self,name,prompt,images,validator):
                        if name=='02_current_identity':
                            index=6 if self.attempt==0 else 0
                            value=review_value(index)['selection']
                        elif name=='04_group_final_review':
                            self.assert_sequence(images)
                            index=(9 if mode=='vlm' else 6) if self.attempt==0 else 0
                            value=dict(decision='target_not_visible' if self.attempt==0 else 'accept',
                                       selection=review_value(index,'no_frame' if self.attempt==0 else 'success')['selection'],
                                       reason='current frame invisible' if self.attempt==0 else 'group covers both boxes')
                        else:return super().ask(name,prompt,images,validator)
                        self.calls+=1
                        calls.append(name)
                        validator(value)
                        return value
                    @staticmethod
                    def assert_sequence(images):
                        assert sum(label.startswith('episode frame=') for label,_ in images)==5
                        assert all(Path(p).is_file() for _,p in images)
                def group(result,selection,original,context,folder,config,client_class):
                    identities.append(selection['selected_frame_index'])
                    (folder/'group').mkdir()
                    (folder/'group/result.json').write_text('{}', encoding='utf-8')
                    result.update(status='model_accepted',selected_target_count=2,identified_target_count=2,
                                  bbox_xyxy=[1,1,25,25],group_bbox_xyxy=[1,1,25,25],grid_api_calls=2,
                                  target_groups=[dict(group_id='target_group',target_ids=['box_1','box_2'],
                                  status='model_accepted',bbox_xyxy=[1,1,25,25],grid_result='group/result.json')])
                def forbidden(*args):raise AssertionError('grid path must not run SAM')
                with patch('sculptor.release_bbox.release_flow.localization.localize_group',side_effect=group):
                    r=process(s,root,root/'out',c,client_class=GridClient,segmenter=forbidden)
                self.assertEqual(r['status'],'model_accepted',r)
                self.assertEqual(identities,[9 if mode=='vlm' else 6,0])
                self.assertEqual(r['bbox_xyxy'],[1,1,25,25])
                self.assertTrue((root/'out/release_000'/r['target_groups'][0]['grid_result']).is_file())
                self.assertEqual(r['attempt_count'],2)

    def test_final_group_review_cannot_accept_wrong_group_or_invalid_box(self):
        selection=review_value(9)['selection']
        proposed=dict(status='model_accepted',width=32,height=32,bbox_xyxy=[1,1,25,25],selection=selection)
        value=dict(decision='accept',selection=copy.deepcopy(selection),reason='clear')
        validate_group_review(value,9,proposed)
        value['selection']['targets'][0]['target_id']='wrong'
        with self.assertRaises(ValueError):validate_group_review(value,9,proposed)
        value['selection']=selection
        proposed['bbox_xyxy']=[1,1,99,25]
        with self.assertRaises(ValueError):validate_group_review(value,9,proposed)


if __name__=='__main__':unittest.main()
