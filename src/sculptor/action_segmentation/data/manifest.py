import json, time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sculptor.action_segmentation.utils.files import atomic_json

def build(collection, output):
    source = json.loads(Path(collection).read_text(encoding='utf-8'))
    tasks = []
    datasets = []
    cache = Path(output).resolve().parent / 'signal_cache'
    cache.mkdir(exist_ok=True)
    for d in source['datasets']:
        root = Path(d['full_path'].replace('oss://ali-pai-oss-seene/dataset_serve/', '/mnt/data_serve/').replace('oss://ali-pai-oss-seene/seen-e-model/', '/mnt/data/'))
        info = json.loads((root / 'meta/info.json').read_text(encoding='utf-8'))
        assert info['features']['observation.state']['names'][10] == 'fluid_pressure'
        assert info['features']['action']['names'][6] == 'suction_on'
        eps = {}
        for file_number, file in enumerate(sorted(root.glob('data/**/*.parquet'))):
            tab = pq.read_table(file, columns=['episode_index', 'frame_index', 'timestamp', 'observation.state', 'action'])
            ids = tab['episode_index'].to_numpy()
            frames = tab['frame_index'].to_numpy()
            st = file.stat()
            for ep in np.unique(ids):
                f = frames[ids == ep]
                entry = eps.setdefault(int(ep), {'rows': 0, 'files': [], 'min_frame': int(f.min()), 'max_frame': int(f.max())})
                entry['rows'] += len(f)
                entry['min_frame'] = min(entry['min_frame'], int(f.min()))
                entry['max_frame'] = max(entry['max_frame'], int(f.max()))
                sub = tab.filter(pa.array(ids == ep)).to_pydict()
                target = cache / str(d['id']) / f'episode_{int(ep):06d}_part{file_number:04d}.parquet'
                target.parent.mkdir(parents=True, exist_ok=True)
                light = pa.table({'frame_index': pa.array(sub['frame_index'], type=pa.int64()), 'timestamp': pa.array(sub['timestamp'], type=pa.float64()), 'fluid_pressure': pa.array([x[10] if x is not None and len(x) > 10 else None for x in sub['observation.state']], type=pa.float64()), 'suction_on': pa.array([x[6] if x is not None and len(x) > 6 else None for x in sub['action']], type=pa.float64())})
                tmp = target.with_suffix('.tmp')
                pq.write_table(light, tmp, compression='zstd')
                tmp.replace(target)
                cached = target.stat()
                entry['files'].append({'path': str(target), 'size': cached.st_size, 'mtime_ns': cached.st_mtime_ns, 'source_path': str(file), 'source_size': st.st_size, 'source_mtime_ns': st.st_mtime_ns})
        for ep, entry in sorted(eps.items()):
            tasks.append({'task_id': f"{d['id']}_ep{ep:06d}", 'dataset_id': d['id'], 'dataset_name': d['name'], 'dataset_path': str(root), 'episode_index': ep, 'fps': info['fps'], 'lerobot_version': info['codebase_version'], 'reference_only': info.get('reference_only', False), 'expected_frames': entry['rows'], 'source_frame_min': entry['min_frame'], 'source_frame_max': entry['max_frame'], 'files': entry['files']})
        datasets.append({'id': d['id'], 'name': d['name'], 'expected_episodes': d['episode_count'], 'actual_episodes': len(eps)})
        print(f"indexed {d['id']}: {len(eps)} episodes", flush=True)
    result = {'schema_version': 2, 'signal_columns': ['frame_index', 'timestamp', 'fluid_pressure', 'suction_on'], 'created_unix': time.time(), 'source_collection': str(Path(collection).resolve()), 'dataset_count': len(datasets), 'task_count': len(tasks), 'datasets': datasets, 'tasks': tasks}
    atomic_json(output, result)
    print(f'{len(tasks)} tasks -> {output}', flush=True)
