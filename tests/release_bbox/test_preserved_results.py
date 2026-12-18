import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from sculptor.release_bbox.pipeline.release_bbox import run_episode


class PreservedResultsTests(unittest.TestCase):
    def setup_case(self,root):
        folder=root/'dataset'/'episode_000001'/'release_000';folder.mkdir(parents=True)
        path=folder/'result.json'
        path.write_text(json.dumps(dict(status='partial',needs_human_review=True,targets=[],selected_frame_index=5)), encoding='utf-8')
        content=path.read_bytes()
        task=dict(dataset_id='dataset',episode_name='episode_000001',episode_index=1,releases=[{}])
        return task,path,content,{str(path):hashlib.sha256(content).hexdigest()}

    def test_complete_pending_review_is_retained_without_decode_or_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);task,path,content,preserved=self.setup_case(root);events=[]
            with patch('sculptor.release_bbox.pipeline.release_bbox.read_frame',side_effect=AssertionError('must not decode')), \
                 patch('sculptor.release_bbox.pipeline.release_bbox.process',side_effect=AssertionError('must not infer')):
                result=run_episode(task,root,{},on_release=lambda t,r:events.append(r),preserved=preserved)
            self.assertEqual(path.read_bytes(),content)
            self.assertEqual(result['status_counts'],{'partial':1})
            self.assertEqual(len(events),1)

    def test_changed_checkpoint_fails_without_overwriting_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);task,path,content,preserved=self.setup_case(root)
            path.write_text('{"status":"model_accepted"}', encoding='utf-8')
            changed=path.read_bytes()
            with self.assertRaises(ValueError):run_episode(task,root,{},preserved=preserved)
            self.assertEqual(path.read_bytes(),changed)
