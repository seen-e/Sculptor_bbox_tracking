import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from sculptor.release_bbox.pipeline.release_bbox import run_episode
from sculptor.release_bbox.pipeline.recheck import partition


class RecheckTests(unittest.TestCase):
    def test_only_selected_releases_keep_original_indices(self):
        task=dict(task_id='d_ep000001',dataset_id='d',episode_index=1,episode_name='episode_000001',
                  fps=30,camera='cam1',annotation_sha256='x',
                  releases=[dict(start_frame=i*12,end_frame=(i+1)*12) for i in range(4)],selected_release_indices=[1,3])
        task['frames']=48
        seen=[]
        def fake(sample,*args):
            seen.append(sample['release_index'])
            return dict(status='model_accepted',needs_human_review=False)
        with tempfile.TemporaryDirectory() as temp,patch('sculptor.release_bbox.pipeline.release_bbox.read_frame',return_value=np.zeros((8,8,3),dtype=np.uint8)),patch('sculptor.release_bbox.pipeline.release_bbox.process',side_effect=fake):
            result=run_episode(task,temp,dict(context_fps=5))
            self.assertEqual(seen,[1,3]);self.assertEqual(result['releases'],2)
            self.assertFalse((Path(temp)/'d/episode_000001/release_000').exists())
            self.assertFalse((Path(temp)/'d/episode_000001/release_002').exists())
            self.assertTrue((Path(temp)/'d/episode_000001/release_003/sample.json').is_file())

    def test_invalid_subset_rejected(self):
        task=dict(dataset_id='d',episode_name='episode_000001',releases=[{}],selected_release_indices=[1])
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):run_episode(task,temp,{})

    def test_shards_preserve_episode_exclusivity_and_selected_load(self):
        tasks=[dict(task_id=str(i),selected_release_indices=list(range(n))) for i,n in enumerate([5,3,2,1,1])]
        shards=partition(tasks)
        self.assertEqual(sorted(t['task_id'] for s in shards for t in s),['0','1','2','3','4'])
        self.assertEqual([sum(len(t['selected_release_indices']) for t in s) for s in shards],[6,6])


if __name__=='__main__':unittest.main()
