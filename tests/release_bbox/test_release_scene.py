import copy
import unittest
from sculptor.release_bbox.release_scene.contracts import validate_selection,validate_choice,QUALITY
from sculptor.release_bbox.release_scene.workflow import assemble

class SceneContracts(unittest.TestCase):
    def setUp(self):
        self.selection=dict(status='located',selected_frame_index=3,count_certain=True,target_count=2,selection_reason='both visible',uncertainties=[],targets=[dict(target_id=f'box_{i}',appearance='carton',approximate_position='center',release_identity_evidence='released together',visibility='clear') for i in (1,2)])
        self.choice=dict(conveyor=dict(status='located',candidate_ids=[1],reason='rollers'),additional_target_suspected=False,additional_target_description='',targets=[dict(target_id=f'box_{i}',status='selected',candidate_id=i,bbox_quality={k:True for k in QUALITY},conveyor_relation='above_surface',reason='matches carton',release_identity_evidence='released together') for i in (1,2)])
        self.scene=dict(boxes=dict(directory='02_sam/boxes',candidates=[dict(candidate_id=i,bbox_xyxy=[i,2,i+10,20],mask_file=f'masks/{i}.png',score=.01) for i in (1,2)]))
    def validate(self):validate_choice(self.choice,self.selection,{1,2},{1})
    def test_two_independent_boxes(self):
        validate_selection(self.selection,{3});self.validate();result=assemble(self.selection,self.scene,self.choice)
        self.assertEqual(result['status'],'model_accepted');self.assertEqual(result['selected_target_count'],2)
        self.assertEqual([t['bbox_xyxy'] for t in result['targets']],[[1,2,11,20],[2,2,12,20]])
    def test_one_missing_preserves_other(self):
        self.choice['targets'][1].update(status='missing_candidate',candidate_id=None)
        self.validate();result=assemble(self.selection,self.scene,self.choice)
        self.assertEqual(result['status'],'partial');self.assertIsNone(result['targets'][1]['bbox_xyxy'])
    def test_same_candidate_cannot_represent_two_cartons(self):
        self.choice['targets'][1]['candidate_id']=1
        with self.assertRaises(ValueError):self.validate()
    def test_unrecognized_candidate(self):
        self.choice['targets'][0]['candidate_id']=99
        with self.assertRaises(ValueError):self.validate()
    def test_quality_failure_not_accepted(self):
        self.choice['targets'][0]['bbox_quality']['complete_visible_box']=False
        with self.assertRaises(ValueError):self.validate()
    def test_missing_target_not_silently_dropped(self):
        self.choice['targets'].pop()
        with self.assertRaises(ValueError):self.validate()
    def test_additional_target_requires_review(self):
        self.choice['additional_target_suspected']=True;self.validate()
        self.assertEqual(assemble(self.selection,self.scene,self.choice)['status'],'partial')
    def test_unknown_conveyor_can_still_select(self):
        self.choice['conveyor'].update(status='not_detected',candidate_ids=[])
        for row in self.choice['targets']:row['conveyor_relation']='uncertain'
        self.validate()
    def test_selection_count_mismatch(self):
        self.selection['target_count']=1
        with self.assertRaises(ValueError):validate_selection(self.selection,{3})
    def test_selection_frame_must_be_input(self):
        with self.assertRaises(ValueError):validate_selection(self.selection,{9})

if __name__=='__main__':unittest.main()
