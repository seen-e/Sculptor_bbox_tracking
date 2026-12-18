"""Bounded dynamic batching of independent synchronous requests."""
import queue
import threading
import time
from concurrent.futures import Future


class BatchQueue:
    def __init__(self, execute, size, wait_seconds):
        if size < 1 or wait_seconds < 0:
            raise ValueError('invalid batch settings')
        self.execute = execute
        self.size = size
        self.wait = wait_seconds
        self.pending = queue.Queue()
        self.lock = threading.Lock()
        self.closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def request(self, value):
        future = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError('batch queue closed')
            self.pending.put((value, future))
        return future.result()

    def _run(self):
        while True:
            first = self.pending.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + self.wait
            closing = False
            while len(batch) < self.size:
                try:
                    item = self.pending.get(timeout=max(0, deadline-time.monotonic()))
                except queue.Empty:
                    break
                if item is None:
                    closing = True
                    break
                batch.append(item)
            try:
                outputs = self.execute([v for v, _ in batch])
                if len(outputs) != len(batch):
                    raise RuntimeError('batch response count mismatch')
                for (_, future), output in zip(batch, outputs):
                    if isinstance(output, Exception):
                        future.set_exception(output)
                    else:
                        future.set_result(output)
            except Exception as exc:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)
            if closing:
                return

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.pending.put(None)
        self.thread.join()
