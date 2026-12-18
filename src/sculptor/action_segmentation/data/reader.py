from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

def episode_data(path):
    """v2 episode files and v3 multi-episode files; only two signal columns read."""
    columns = ['episode_index', 'frame_index', 'timestamp', 'observation.state', 'action']
    parts = {}
    for f in sorted(Path(path).glob('data/**/*.parquet')):
        tab = pq.read_table(f, columns=columns)
        ids = tab['episode_index'].to_numpy()
        for ep in np.unique(ids):
            sub = tab.filter(__import__('pyarrow').array(ids == ep)).to_pydict()
            parts.setdefault(int(ep), []).append(sub)
    for ep, chunks in sorted(parts.items()):
        data = {k: sum((c[k] for c in chunks), []) for k in columns}
        order = np.argsort(data['frame_index'], kind='stable')
        frames = np.asarray(data['frame_index'])[order]
        if len(np.unique(frames)) != len(frames):
            raise ValueError(f'duplicate frames in episode {ep}')
        states = data['observation.state']
        actions = data['action']
        p = np.array([r[10] if r is not None and len(r) > 10 else np.nan for r in states])[order]
        u = np.array([r[6] if r is not None and len(r) > 6 else np.nan for r in actions])[order]
        yield (ep, frames, np.array(data['timestamp'], float)[order], p, u)
