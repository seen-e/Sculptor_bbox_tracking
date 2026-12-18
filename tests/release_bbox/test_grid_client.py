import unittest,tempfile,os
from unittest.mock import patch,Mock
from sculptor.release_bbox.agent.client import Client
from pathlib import Path
class CacheTests(unittest.TestCase):
 def test_shared_selection_across_strategy_output_folders(self):
  cfg=dict(api_key_env='TEST_ONLY_VLM_KEY',model='test',temperature=0,max_tokens=10,max_format_retries=1,max_transport_retries=0,base_url='http://unused',timeout_seconds=1)
  response=Mock(ok=True,status_code=200);response.json.return_value={'choices':[{'message':{'content':'{"selected_frame_index":3,"targets":["red","green"]}'}}]}
  with tempfile.TemporaryDirectory() as out,patch.dict(os.environ,{'TEST_ONLY_VLM_KEY':'dummy'}):
   root=Path(out);cfg['selection_cache_dir']=str(root/'shared')
   for name in ('sam','grid'):(root/name).mkdir()
   a=Client(dict(cfg,strategy='sam_scene_three_round_v1'),root/'sam')
   b=Client(dict(cfg,strategy='group_grid_v1'),root/'grid')
   with patch.object(a.session,'post',return_value=response) as post_a,patch.object(b.session,'post',return_value=response) as post_b:
    first=a.ask('01_frame_selection','same release',[],lambda x:None)
    second=b.ask('01_frame_selection','same release',[],lambda x:None)
    self.assertEqual(first,second);self.assertEqual(post_a.call_count,1);self.assertEqual(post_b.call_count,0)
    self.assertTrue((root/'grid/01_frame_selection_validated.json').exists())
    b.ask('01_frame_selection','changed release',[],lambda x:None);self.assertEqual(post_b.call_count,1)
 def test_cache_reuses_identical_request(self):
  cfg=dict(api_key_env='TEST_ONLY_VLM_KEY',model='test',temperature=0,max_tokens=10,max_format_retries=1,max_transport_retries=0,base_url='http://unused',timeout_seconds=1)
  response=Mock(ok=True,status_code=200);response.json.return_value={'choices':[{'message':{'content':'{"ok":true}'}}]}
  with tempfile.TemporaryDirectory() as out,patch.dict(os.environ,{'TEST_ONLY_VLM_KEY':'dummy'}):
   c=Client(cfg,out)
   with patch.object(c.session,'post',return_value=response) as post:
    a=c.ask('test','prompt',[],lambda x:None)
    b=c.ask('test','prompt',[],lambda x:None)
    self.assertEqual(a,b);self.assertEqual(post.call_count,1)
    c.ask('test','changed prompt',[],lambda x:None)
    self.assertEqual(post.call_count,2)
 def test_format_retry_is_bounded(self):
  cfg=dict(api_key_env='TEST_ONLY_VLM_KEY',model='test',temperature=0,max_tokens=10,max_format_retries=1,max_transport_retries=0,base_url='http://unused',timeout_seconds=1)
  response=Mock(ok=True,status_code=200);response.json.return_value={'choices':[{'message':{'content':'not json'}}]}
  with tempfile.TemporaryDirectory() as out,patch.dict(os.environ,{'TEST_ONLY_VLM_KEY':'dummy'}):
   c=Client(cfg,out)
   with patch.object(c.session,'post',return_value=response) as post:
    with self.assertRaises(ValueError):c.ask('test','prompt',[],lambda x:None)
    self.assertEqual(post.call_count,2)
