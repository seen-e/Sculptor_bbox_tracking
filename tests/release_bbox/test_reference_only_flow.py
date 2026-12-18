import copy,json,re,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from .test_release_flow import ReleaseFlowTests
from .test_midpoint_scene import review_value
from sculptor.release_bbox.release_flow.workflow import process
from sculptor.release_bbox.release_flow.reference_review import validate_reference_review
from sculptor.release_bbox.agent.conveyor_references import add_references

class ReferenceOnlyTests(unittest.TestCase):
 def fixture(self,modes,maximum=3):
  helper=ReleaseFlowTests();self.addCleanup(helper.doCleanups)
  root,s,c,base,segment,calls,indices=helper.fixture(modes,maximum=maximum)
  s['camera']='observation.images.cam0_focus'
  c['release_scene']['box_score_threshold']=0.0  # Keep synthetic low-score fixtures for workflow-only tests.
  requests=[]
  class Client(base):
   def __init__(self,config,folder):
    super().__init__(config,folder);self.config=config
   def ask(self,name,prompt,images,validator):
    if name=='02_spatial_filter':raise AssertionError('spatial-only API must not run')
    if name!='03_target_review':return super().ask(name,prompt,images,validator)
    self.calls+=1;calls.append(name)
    prompt2,images2=add_references(self.config,name,prompt,images)
    requests.append((prompt2,images2))
    assert not any(label.startswith('conveyor ') for label,_ in images2)
    assert sum(label.startswith('传送带参考示例') for label,_ in images2)==2
    assert sum(label.startswith('episode frame=') for label,_ in images2)==5
    assert all(Path(p).is_file() for _,p in images2)
    index=int(re.search(r'当前帧号：(\d+)',prompt).group(1));v=review_value(index,modes[min(self.attempt,len(modes)-1)])
    v['choice']['conveyor'].update(candidate_ids=[],source='current_frame_visual')
    validator(v);return v
  return root,s,c,Client,segment,calls,indices,requests
 def test_multibox_box_only_no_spatial_request_resume(self):
  root,s,c,client,segment,calls,indices,req=self.fixture(['success'])
  r=process(s,root,root/'out',c,client_class=client,segmenter=segment)
  self.assertEqual(r['status'],'model_accepted',r)
  self.assertEqual(calls,['01_frame_selection','03_target_review'])
  self.assertEqual(r['conveyor_mode'],'reference_only');self.assertEqual(r['selected_target_count'],2)
  folder=root/'out/release_000';self.assertFalse((folder/'attempts/attempt_000/02_sam/conveyor').exists())
  self.assertEqual(r['candidate_counts']['conveyor'],0);self.assertEqual(r['excluded_candidate_ids'],[])
  self.assertEqual(r['conveyor']['candidate_ids'],[]);self.assertEqual(r['conveyor']['source'],'current_frame_visual')
  for t in r['targets']:self.assertTrue((folder/t['mask_file']).is_file())
  self.assertTrue((folder/'final_with_conveyor.png').is_file())
  self.assertNotIn('conveyor_mode',c['release_scene'])
  class Never:
   def __init__(self,*args):raise AssertionError('resume should not infer')
  self.assertEqual(process(s,root,root/'out',c,client_class=Never),r)
 def test_failure_reselection_and_limit(self):
  for modes,max_attempts,status in [(['missing','success'],3,'model_accepted'),(['no_frame','success'],3,'model_accepted'),(['missing'],1,'unresolved')]:
   with self.subTest(modes=modes):
    root,s,c,client,segment,calls,indices,req=self.fixture(modes,max_attempts)
    r=process(s,root,root/'out',c,client_class=client,segmenter=segment)
    self.assertEqual(r['status'],status,r);self.assertNotIn('02_spatial_filter',calls)
    self.assertEqual(indices,[9,0] if len(modes)>1 else [9])
    if max_attempts==1:self.assertTrue(r['needs_human_review'])
 def test_no_invented_conveyor_ids_or_uncertain_acceptance(self):
  scene={'boxes':{'candidates':[{'candidate_id':1},{'candidate_id':2}]}}
  v=review_value(9);v['choice']['conveyor'].update(candidate_ids=[],source='current_frame_visual')
  validate_reference_review(v,9,scene)
  for change in ['id','uncertain','relation','source']:
   bad=copy.deepcopy(v)
   if change=='id':bad['choice']['conveyor']['candidate_ids']=[1]
   if change=='uncertain':bad['choice']['conveyor']['status']='uncertain'
   if change=='relation':bad['choice']['targets'][0]['conveyor_relation']='uncertain'
   if change=='source':bad['choice']['conveyor']['source']='reference_image'
   with self.assertRaises(ValueError):validate_reference_review(bad,9,scene)
if __name__=='__main__':unittest.main()
