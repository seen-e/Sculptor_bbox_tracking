"""One lazy SAM subprocess per CLI process, shared by episode threads."""
import atexit
import hashlib
import json
import os
import queue
import subprocess
import threading
from pathlib import Path
from .io import read_json

_workers={}
_workers_lock=threading.Lock()


def fingerprint(image, settings):
    root=Path(__file__).resolve().parents[2] / 'video_tracking'
    files=[*sorted(Path(__file__).parent.glob('*.py')),
           root/'backend.py',root/'compatibility.py',Path(settings['backend_config'])]
    backend=read_json(settings['backend_config'])
    weight=Path(backend['checkpoint']).stat()
    digest=hashlib.sha256(Path(image).read_bytes())
    digest.update(json.dumps(dict(settings=settings,checkpoint_size=weight.st_size,
                                  checkpoint_mtime_ns=weight.st_mtime_ns),sort_keys=True).encode())
    for file in files:digest.update(file.read_bytes())
    return digest.hexdigest()


class Worker:
    def __init__(self, settings):
        self.settings=settings;self.lock=threading.Lock();self.process=None;self.failure=None;self.log=None
        self.batcher=None
        if settings.get('batch_size',1)>1:
            from .batching import BatchQueue
            self.batcher=BatchQueue(self.request_batch,settings['batch_size'],settings.get('batch_wait_seconds',1.0))

    def _start(self):
        root=Path(__file__).resolve().parents[3]
        log=Path(self.settings['log_path']);log.parent.mkdir(parents=True,exist_ok=True)
        self.log=log.open('a')
        # No VLM credential is needed in the GPU subprocess.
        env={k:v for k,v in os.environ.items() if not k.startswith('SCULPTOR_VLM_API_KEY')}
        paths=[str(root)]
        if self.settings.get('sam_source'):paths.append(self.settings['sam_source'])
        if env.get('PYTHONPATH'):paths.append(env['PYTHONPATH'])
        env['PYTHONPATH']=os.pathsep.join(paths)
        self.process=subprocess.Popen([self.settings['python'],'-u','-m','sculptor.release_bbox.sam_candidates.worker',
            json.dumps(self.settings)],cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=self.log,text=True,bufsize=1)
        self.messages=queue.Queue()
        stream=self.process.stdout
        def receive():
            try:
                for line in stream:self.messages.put(line)
            finally:self.messages.put(None)
        self.reader=threading.Thread(target=receive,daemon=True);self.reader.start()

    def exchange(self, request):
        with self.lock:
            if self.failure:raise RuntimeError(self.failure)
            try:
                if self.process is None:self._start()
                self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()
                response=self.messages.get(timeout=self.settings.get('request_timeout_seconds',240))
                if response is None:raise RuntimeError('SAM worker exited; see '+self.settings['log_path'])
                result=json.loads(response)
            except Exception as exc:
                self.failure='SAM worker unavailable: '+type(exc).__name__+': '+str(exc)
                self._close_process();raise RuntimeError(self.failure) from exc
            return result

    def request(self, request):
        if self.batcher:return self.batcher.request(request)
        result=self.exchange(request)
        if not result.get('ok'):raise RuntimeError(result.get('error','SAM generation failed'))
        return result['proposals']

    def request_batch(self, requests):
        result=self.exchange(dict(requests=requests))
        if not result.get('ok'):raise RuntimeError(result.get('error','SAM batch failed'))
        return [v['proposals'] if v.get('ok') else RuntimeError(v.get('error','SAM generation failed')) for v in result['results']]

    def close(self):
        if self.batcher:self.batcher.close()
        self._close_process()

    def _close_process(self):
        if self.process:
            if self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            for stream in (self.process.stdin,self.process.stdout):
                if stream:stream.close()
            self.process=None
        if self.log:self.log.close();self.log=None


def propose(image, dest, settings, text_prompt=None):
    dest=Path(dest).resolve();dest.mkdir(parents=True,exist_ok=True)
    effective=dict(settings)
    if text_prompt is not None:effective['text_prompt']=text_prompt
    signature=fingerprint(image,effective)
    cache=dest/'candidates.json'
    if cache.exists():
        saved=read_json(cache)
        artifacts=['selected_original.png','candidates_boxes.png','candidates_masks.png','candidate_crops.png']
        artifacts += [c['mask_file'] for c in saved.get('candidates',[])]
        if saved.get('signature')==signature and all((dest/f).is_file() for f in artifacts):return saved
    key=json.dumps(settings,sort_keys=True)
    with _workers_lock:
        if key not in _workers:_workers[key]=Worker(settings)
        worker=_workers[key]
    return worker.request(dict(image=str(Path(image).resolve()),dest=str(dest),signature=signature,text_prompt=effective['text_prompt']))


def close_workers():
    with _workers_lock:
        for worker in _workers.values():worker.close()
        _workers.clear()


atexit.register(close_workers)
