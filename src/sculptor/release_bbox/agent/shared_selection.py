"""Serialize first-round requests across runs on the Linux inference host."""
import hashlib,json,os,time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def lock(config,prompt,images):
    root=Path(config['selection_cache_dir']);root.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(prompt.encode())
    for label,path in images:
        digest.update(label.encode());digest.update(Path(path).read_bytes())
    digest.update(json.dumps({k:config.get(k) for k in ('base_url','model','temperature','max_tokens','enable_thinking')},sort_keys=True).encode())
    with (root/(digest.hexdigest()+'.lock')).open('a+b') as file:
        if os.name == 'nt':
            import msvcrt
            file.seek(0,2)
            if file.tell()==0:file.write(b'0');file.flush()
            while True:
                file.seek(0)
                try:msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1);break
                except OSError:time.sleep(.1)
            try:yield
            finally:
                file.seek(0);msvcrt.locking(file.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(file,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(file,fcntl.LOCK_UN)
