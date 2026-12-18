import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
from sculptor.release_bbox.release_scene.segmentation import segment_scene
from sculptor.release_bbox.release_scene.legacy_workflow import process
from sculptor.release_bbox.sam_candidates import provider
from . import test_release_scene


class SceneIntegration(unittest.TestCase):
    def test_two_prompts_masks_and_three_stage_workflow(self):
        fixture=test_release_scene.SceneContracts();fixture.setUp();prompts=[];calls=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);Image.new('RGB',(32,32),'white').save(root/'frame.png')
            config=dict(context_fps=5,sam_candidates={},release_scene=dict(box_prompt='cardboard box',conveyor_prompt='roller conveyor'))
            def fake_provider(image,dest,settings,text_prompt):
                prompts.append(text_prompt);dest.mkdir(parents=True,exist_ok=True);candidates=[]
                count=2 if text_prompt=='cardboard box' else 1
                for i in range(1,count+1):
                    bbox=[i,2,i+10,20];mask=Image.new('L',(32,32));ImageDraw.Draw(mask).rectangle((i,2,i+9,19),fill=255)
                    name=f'mask_{i}.png';mask.save(dest/name)
                    candidates.append(dict(candidate_id=i,bbox_xyxy=bbox,mask_file=name,score=.01))
                return dict(candidates=candidates,detection_threshold=0,new_object_threshold=0,max_num_objects=128)
            class Client:
                def __init__(self,*args):self.calls=0
                def ask(self,name,prompt,images,validator):
                    calls.append(name);self.calls+=1
                    value=fixture.selection if name=='01_frame_selection' else fixture.choice
                    for _,path in images:assert Path(path).is_file()
                    validator(value);return value
            def segment(image,dest,config):return segment_scene(image,dest,config,provider=fake_provider)
            sample=dict(output_name='release_000',sampling_fps=5,frames=[dict(frame_index=3,episode_seconds=.1,image='frame.png')])
            result=process(sample,root,root/'out',config,client_class=Client,segmenter=segment)
            self.assertEqual(result['status'],'model_accepted',result)
            self.assertEqual(calls,['01_frame_selection','03_target_choice'])
            self.assertEqual(prompts,['cardboard box','roller conveyor'])
            self.assertEqual(result['selected_target_count'],2)
            self.assertTrue((root/'out/release_000/final_with_conveyor.png').exists())
            resumed=process(sample,root,root/'out',config,client_class=Client,segmenter=segment)
            self.assertEqual(resumed,result);self.assertEqual(len(calls),2)

    def test_prompt_override_reuses_model_but_changes_request_fingerprint(self):
        seen=[];settings=dict(text_prompt='cardboard box')
        class Worker:
            def __init__(self,config):self.config=config
            def request(self,request):seen.append(request);return request
            def close(self):pass
        with tempfile.TemporaryDirectory() as temp,patch.object(provider,'_workers',{}),patch.object(provider,'Worker',Worker),patch.object(provider,'fingerprint',side_effect=lambda image,c:c['text_prompt']):
            a=provider.propose('a.png',Path(temp)/'boxes',settings,text_prompt='cardboard box')
            b=provider.propose('a.png',Path(temp)/'belt',settings,text_prompt='roller conveyor')
            self.assertEqual(len(provider._workers),1)
            self.assertNotEqual(a['signature'],b['signature'])
            self.assertEqual([v['text_prompt'] for v in seen],['cardboard box','roller conveyor'])

if __name__=='__main__':unittest.main()
