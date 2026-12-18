import unittest
from concurrent.futures import ThreadPoolExecutor
from sculptor.release_bbox.sam_candidates.batching import BatchQueue


class BatchingTests(unittest.TestCase):
    def test_multiple_full_batches_and_tail_preserve_identity(self):
        seen=[]
        def execute(values):
            seen.append(list(values))
            return [v*7 for v in values]
        batch=BatchQueue(execute,24,.05)
        try:
            with ThreadPoolExecutor(max_workers=48) as pool:
                self.assertEqual(list(pool.map(batch.request,range(53))),[v*7 for v in range(53)])
            self.assertEqual(sorted(v for values in seen for v in values),list(range(53)))
            self.assertTrue(all(len(values)<=24 for values in seen))
            self.assertIn(24,[len(values) for values in seen])
        finally:batch.close()

    def test_single_request_flushes_without_waiting_for_full_batch(self):
        batch=BatchQueue(lambda values: values,24,.01)
        try:self.assertEqual(batch.request('tail'),'tail')
        finally:batch.close()
        with self.assertRaises(RuntimeError):batch.request('closed')

    def test_per_item_error_does_not_fail_siblings(self):
        batch=BatchQueue(lambda values:[ValueError('bad') if v==2 else v for v in values],4,.02)
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures=[pool.submit(batch.request,i) for i in range(4)]
                self.assertEqual(futures[0].result(),0)
                with self.assertRaises(ValueError):futures[2].result()
                self.assertEqual(futures[3].result(),3)
        finally:batch.close()

    def test_batch_error_reaches_all_waiters(self):
        def fail(values):raise RuntimeError('batch failure')
        batch=BatchQueue(fail,4,.01)
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures=[pool.submit(batch.request,i) for i in range(4)]
                for future in futures:
                    with self.assertRaises(RuntimeError):future.result()
        finally:batch.close()
