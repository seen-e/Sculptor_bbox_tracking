import copy,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from sculptor.release_bbox.agent.conveyor_references import bind_references,add_references,STAGES,ROOT
from sculptor.release_bbox.agent.client import Client

class ReferencesTest(unittest.TestCase):
 def test_scope_and_order(self):
  original={'nested':{'x':1}};cfg=bind_references(original,'observation.images.cam0_focus')
  self.assertEqual(original,{'nested':{'x':1}});self.assertEqual(len(cfg['_conveyor_reference_images']),2)
  for name in STAGES:
   prompt,images=add_references(cfg,name,'TASK',[('CURRENT',Path('current.png'))])
   self.assertEqual(images[-1][0],'CURRENT');self.assertEqual(len(images),3);self.assertIn('不是当前片段',images[0][0]);self.assertTrue(prompt.endswith('TASK'))
  for camera in [None,'observation.images.cam1']:
   self.assertNotIn('_conveyor_reference_images',bind_references(cfg,camera))
  self.assertNotIn('_conveyor_reference_images',bind_references({'conveyor_references':{'enabled':False}},'observation.images.cam0_focus'))
  self.assertEqual(add_references(cfg,'unrelated','TASK',[]),('TASK',[]))
 def test_transport_and_cache(self):
  cfg=bind_references(dict(api_key_env='TEST_CONVEYOR_KEY',model='test',temperature=0,max_tokens=10,max_format_retries=0,max_transport_retries=0,base_url='http://invalid.test',timeout_seconds=1),'observation.images.cam0_focus')
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'TEST_CONVEYOR_KEY':'dummy-test-only'}):
   client=Client(cfg,tmp)
   response=type('Response',(),{'status_code':200,'ok':True,'json':lambda self:{'choices':[{'message':{'content':'{"valid":true}'}}]}})()
   original=ROOT/'assets/conveyor_references/focus_v1/ref_01/original.png'
   with patch.object(client.session,'post',return_value=response) as post:
    result=client.ask('03_target_review','TASK',[('CURRENT',original)],lambda v:None)
    self.assertTrue(result['valid']);content=post.call_args.kwargs['json']['messages'][1]['content']
    self.assertEqual(sum(x['type']=='image_url' for x in content),3)
    request=json.loads((Path(tmp)/'03_target_review_attempt0_request.json').read_text(encoding='utf-8'))
    self.assertEqual(request['images'][-1]['label'],'CURRENT');self.assertEqual(len(request['images']),3)
    client.ask('03_target_review','TASK',[('CURRENT',original)],lambda v:None)
    self.assertEqual(post.call_count,1)
 def test_integrity(self):
  data=json.loads((ROOT/'assets/conveyor_references/focus_v1/manifest.json').read_text(encoding='utf-8'))
  data['references'][0]['sha256']='broken'
  for r in data['references']:r['image']=str(ROOT/'assets/conveyor_references/focus_v1'/r['image'])
  with tempfile.TemporaryDirectory() as tmp:
   manifest=Path(tmp)/'manifest.json';manifest.write_text(json.dumps(data), encoding='utf-8')
   with self.assertRaisesRegex(ValueError,'checksum'):
    bind_references({'conveyor_references':{'manifest':str(manifest)}},data['camera'])
if __name__=='__main__':unittest.main()
