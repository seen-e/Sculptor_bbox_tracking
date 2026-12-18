import copy
import json
import re
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from PIL import Image, ImageDraw
from sculptor.release_bbox.midpoint_scene.frames import midpoint_index, initial_frame
from sculptor.release_bbox.midpoint_scene.spatial import validate_spatial
from sculptor.release_bbox.midpoint_scene.review import validate_review, reselect_frame
from sculptor.release_bbox.release_scene.segmentation import segment_scene
from sculptor.release_bbox.release_scene.workflow import process


def review_value(index, mode='success'):
    targets=[dict(target_id=f'box_{i}',appearance='carton',approximate_position='above rollers',
             release_identity_evidence='moves with gripper',visibility='clear') for i in (1,2)]
    selection=dict(status='located',selected_frame_index=index,target_count=2,count_certain=True,
                   targets=targets,selection_reason='both visible while held',uncertainties=[])
    rows=[dict(target_id=t['target_id'],status='selected',candidate_id=i,conveyor_relation='above_surface',
          bbox_quality=dict(complete_visible_box=True,excludes_neighbor_boxes=True,tight_enough=True),
          reason='full independent box',release_identity_evidence='moves with gripper') for i,t in enumerate(targets,1)]
    if mode in ('missing','partial'):
        for row in rows if mode=='missing' else rows[1:]:
            row.update(status='missing_candidate',candidate_id=None)
    if mode=='no_frame':
        selection.update(status='no_suitable_frame',selected_frame_index=None,target_count=None,count_certain=False,targets=[])
        rows=[]
    return dict(selection=selection,choice=dict(conveyor=dict(status='located',candidate_ids=[1],reason='rollers'),
                targets=rows,additional_target_suspected=False,additional_target_description=''))


class MidpointTests(unittest.TestCase):
    def fixture(self, root, modes, reselect_none=False, maximum=3, fail_stage=None):
        sample=dict(dataset_id='dvt',episode_index=1,release_index=0,output_name='release_000',sampling_fps=5,
                    start_frame=0,end_frame=13,frames=[])
        for i in (0,3,6,9,12):
            Image.new('RGB',(32,32),(i,0,0)).save(root/f'f{i}.png')
            sample['frames'].append(dict(frame_index=i,episode_seconds=i/30,image=f'f{i}.png'))
        config=dict(context_fps=5,sam_candidates={},release_scene=dict(box_prompt='box',conveyor_prompt='belt'),
                    midpoint_scene=dict(max_frame_attempts=maximum))
        calls=[];attempt_indices=[]
        def provider(image,dest,settings,text_prompt):
            dest.mkdir(parents=True,exist_ok=True);rows=[]
            for i in range(1,4 if text_prompt=='box' else 2):
                box=[i*3,2,i*3+5,20];mask=Image.new('L',(32,32));ImageDraw.Draw(mask).rectangle((box[0],box[1],box[2]-1,box[3]-1),fill=255)
                name=f'mask_{i}.png';mask.save(dest/name)
                rows.append(dict(candidate_id=i,bbox_xyxy=box,mask_file=name,score=.01))
            return dict(candidates=rows,detection_threshold=0,new_object_threshold=0,max_num_objects=128)
        def segment(image,dest,config):
            attempt_indices.append(Image.open(image).getpixel((0,0))[0])
            return segment_scene(image,dest,config,provider=provider)
        class FakeClient:
            def __init__(self,config,folder):self.calls=0;self.attempt=int(folder.name[-3:])
            def ask(self,name,prompt,images,validator):
                self.calls+=1;calls.append(name)
                if name==fail_stage:raise RuntimeError('synthetic service failure')
                for _,path in images:assert Path(path).is_file(),path
                if name=='02_spatial_filter':
                    value=dict(conveyor=dict(status='located',candidate_ids=[1],reason='rollers'),
                         boxes=[dict(candidate_id=i,relation='outside' if i==3 else 'above_surface',reason='perspective and support surface') for i in (1,2,3)])
                elif name=='03_target_review':
                    # Entire sequence is present in every review, not just current image.
                    assert len([label for label,_ in images if label.startswith('episode frame=')])==5
                    assert '仍被吸盘吸附' in prompt
                    index=int(re.search(r'当前帧号：(\d+)',prompt).group(1))
                    value=review_value(index,modes[min(self.attempt,len(modes)-1)])
                else:
                    assert name=='04_reselect_frame'
                    value=dict(status='no_suitable_frame' if reselect_none else 'selected',
                               selected_frame_index=None if reselect_none else [0,3][self.attempt],reason='remaining frame clearer' if not reselect_none else 'all remaining sampled frames occluded')
                validator(value);return value
        return sample,config,FakeClient,segment,calls,attempt_indices

    def run_fixture(self, modes, **kwargs):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup);root=Path(temporary.name)
        sample,config,client,segment,calls,indices=self.fixture(root,modes,**kwargs)
        result=process(sample,root,root/'out',config,client_class=client,segmenter=segment)
        self.assertNotEqual(result['status'],'error',result)
        return root,sample,config,result,calls,indices

    def test_midpoint_first_multibox_and_resume(self):
        root,sample,config,r,calls,indices=self.run_fixture(['success'])
        self.assertEqual(indices,[6]);self.assertEqual(calls,['02_spatial_filter','03_target_review'])
        self.assertEqual(r['status'],'model_accepted');self.assertFalse(r['needs_human_review'])
        self.assertEqual(r['attempts'][0]['excluded_candidate_ids'],[3]);self.assertEqual(r['selected_target_count'],2)
        for t in r['targets']:self.assertTrue((root/'out/release_000'/t['mask_file']).is_file())
        class Never:
            def __init__(self,*args):raise AssertionError('resume must not call model')
        self.assertEqual(process(sample,root,root/'out',config,client_class=Never),r)

    def test_failed_midpoint_reselects_and_succeeds(self):
        _,_,_,r,calls,indices=self.run_fixture(['missing','success'])
        self.assertEqual(indices,[6,0]);self.assertEqual(r['selected_frame_index'],0)
        self.assertEqual(r['attempt_count'],2);self.assertEqual(r['status'],'model_accepted')
        self.assertEqual(calls.count('04_reselect_frame'),1)

    def test_no_frame_anywhere_requires_human(self):
        _,_,_,r,_,indices=self.run_fixture(['no_frame'],reselect_none=True)
        self.assertEqual(indices,[6]);self.assertTrue(r['needs_human_review'])
        self.assertEqual(r['termination_reason'],'vlm_no_suitable_remaining_frame')

    def test_retry_limit_not_misreported_as_no_frames(self):
        _,_,_,r,_,indices=self.run_fixture(['missing'],maximum=2)
        self.assertEqual(indices,[6,0]);self.assertTrue(r['needs_human_review'])
        self.assertEqual(r['termination_reason'],'max_frame_attempts_reached')

    def test_best_partial_retained_when_later_frame_worse(self):
        _,_,_,r,_,_=self.run_fixture(['partial','missing'],maximum=2)
        self.assertEqual(r['selected_frame_index'],6);self.assertEqual(r['selected_target_count'],1)
        self.assertEqual(r['final_attempt_index'],0);self.assertTrue(r['needs_human_review'])

    def test_service_failure_is_error_not_visual_absence(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);s,c,client,segment,_,_=self.fixture(root,['success'],fail_stage='03_target_review')
            r=process(s,root,root/'out',c,client_class=client,segmenter=segment)
            self.assertEqual(r['status'],'error');self.assertTrue(r['needs_human_review'])
            self.assertIn('synthetic service failure',r['error'])

    def test_short_clip_and_exact_midpoint_required(self):
        self.assertEqual(midpoint_index(10,11),10)
        self.assertEqual(midpoint_index(0,12),6)
        with self.assertRaises(ValueError):midpoint_index(3,3)
        with self.assertRaises(ValueError):initial_frame(dict(start_frame=0,end_frame=12,frames=[dict(frame_index=0,episode_seconds=0)]))

    def test_filter_cannot_drop_unknown_space_or_omit_candidates(self):
        scene=dict(boxes=dict(candidates=[dict(candidate_id=1)]),conveyor=dict(candidates=[]))
        value=dict(conveyor=dict(status='not_detected',candidate_ids=[],reason='hidden'),boxes=[dict(candidate_id=1,relation='uncertain',reason='cannot tell')])
        validate_spatial(value,scene)
        value['boxes'][0]['relation']='outside'
        with self.assertRaises(ValueError):validate_spatial(value,scene)
        value['boxes']=[]
        with self.assertRaises(ValueError):validate_spatial(value,scene)

    def test_review_rejects_filtered_ids_and_unknown_position(self):
        scene=dict(boxes=dict(candidates=[dict(candidate_id=i) for i in (1,2)]),conveyor=dict(candidates=[dict(candidate_id=1)]))
        value=review_value(6);validate_review(value,6,scene)
        value['choice']['targets'][0]['candidate_id']=3
        with self.assertRaises(ValueError):validate_review(value,6,scene)
        value=review_value(6);value['choice']['targets'][0]['conveyor_relation']='uncertain'
        with self.assertRaises(ValueError):validate_review(value,6,scene)

    def test_reselection_cannot_repeat(self):
        class Fake:
            def ask(self,name,prompt,images,validate):validate(dict(status='selected',selected_frame_index=6,reason='clear'))
        with self.assertRaises(ValueError):reselect_frame(Fake(),[],{0,6},[6],[])

    def test_preparation_decodes_exact_midpoint_once(self):
        import numpy as np
        from sculptor.release_bbox.midpoint_scene.prepare import ensure_midpoint
        with tempfile.TemporaryDirectory() as temp:
            sample=dict(start_frame=10,end_frame=21,output_name='release_002',frames=[dict(frame_index=10,episode_seconds=.4,image='release_002/f10.png')])
            with patch('sculptor.release_bbox.data.video.read_frame',return_value=np.zeros((8,8,3),dtype=np.uint8)) as decode:
                ensure_midpoint(sample,Path(temp),dict(fps=25))
                ensure_midpoint(sample,Path(temp),dict(fps=25))
            self.assertEqual(decode.call_count,1)
            self.assertEqual(sample['midpoint_frame_index'],15)
            self.assertEqual(sample['frames'][1]['episode_seconds'],.6)
            self.assertTrue((Path(temp)/sample['frames'][1]['image']).is_file())

    def test_old_sam_strategy_name_also_uses_new_default(self):
        with patch('sculptor.release_bbox.midpoint_scene.workflow.process',return_value={'new':True}) as run:
            self.assertEqual(process({},'.','.',dict(strategy='sam_scene_three_round_v1')),{'new':True})
            run.assert_called_once()


if __name__=='__main__':unittest.main()
