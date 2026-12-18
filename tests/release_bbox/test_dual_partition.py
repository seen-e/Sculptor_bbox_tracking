import unittest
from sculptor.release_bbox.pipeline.dual_release_bbox import partition


class PartitionTests(unittest.TestCase):
    def test_disjoint_release_balanced_shards(self):
        tasks=[dict(task_id=str(i),releases=[None]*n) for i,n in enumerate([8,7,6,5,4,3,2,1])]
        shards=partition(tasks)
        self.assertEqual(sorted(t['task_id'] for s in shards for t in s),[str(i) for i in range(8)])
        self.assertEqual([sum(len(t['releases']) for t in s) for s in shards],[18,18])

    def test_duplicate_episode_rejected(self):
        with self.assertRaises(ValueError):partition([dict(task_id='a',releases=[None])]*2)
