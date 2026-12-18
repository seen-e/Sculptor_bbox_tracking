import unittest,tempfile,json
from pathlib import Path
from PIL import Image
from sculptor.release_bbox.agent.geometry import grid_to_original,crop_bounds,legal_box
from sculptor.release_bbox.agent.client import parse_object
from sculptor.release_bbox.agent.workflow import process
class FakeClient:
    actions=['refine','refine']
    def __init__(self,config,directory):self.calls=0
    def ask(self,name,prompt,images,validator):
        self.calls+=1
        if name=='01_select':r=dict(selected_frame_index=6,target_description='test box')
        elif name=='02_coarse':r=dict(status='located',grid_bbox=[2,2,6,6])
        elif name.startswith('03'):
            action=self.actions[int(name[-2:])-1];r=dict(action=action,grid_bbox=[3,3,13,13])
        else:r=dict(verdict='pass')
        validator(r);return r
class Tests(unittest.TestCase):
    def test_coordinate_transform(self):
        self.assertEqual(grid_to_original([4,4,12,12],16,[32,64,160,192]),[64,96,128,160])
    def test_invalid_box(self):
        with self.assertRaises(ValueError):legal_box([0,0,float('nan'),5],16,16)
    def test_parse_fenced_json(self):
        self.assertEqual(parse_object('```json\n{"x":1}\n```'),{'x':1})
    def run_case(self,actions):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);Image.new('RGB',(256,256),'white').save(root/'frame.png')
            config=dict(coarse_grid=8,refine_grid=16,display_size=256,crop_padding_fraction=.25,max_refinement_rounds=2)
            sample=dict(dataset_id='test',episode_index=0,release_index=0,frames=[dict(frame_index=6,episode_seconds=.2,image='frame.png')])
            FakeClient.actions=actions
            return process(sample,root,root/'out',config,client_class=FakeClient)
    def test_limit_is_not_verified(self):
        r=self.run_case(['refine','refine']);self.assertEqual(r['status'],'max_refinement_reached');self.assertEqual(len(r['history']),2);self.assertIsNotNone(r['bbox_xyxy'])
    def test_accept_early_exit(self):
        r=self.run_case(['accept']);self.assertEqual(r['status'],'model_verified');self.assertEqual(len(r['history']),1)
    def test_wrong_target_not_exported_as_box(self):
        r=self.run_case(['wrong_target']);self.assertEqual(r['status'],'target_unresolved');self.assertIsNone(r['bbox_xyxy'])
