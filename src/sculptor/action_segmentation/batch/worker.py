import json, hashlib, traceback, os
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sculptor.action_segmentation.config.settings import Config
from sculptor.action_segmentation.segmentation.engine import classify
from sculptor.action_segmentation.visualization.plots import plot_episode
from sculptor.action_segmentation.utils.files import atomic_json

def execute(task, cfg_dict, out, plots, resume, engine_hash):
    key = task['task_id']
    ep = task['episode_index']
    dest = Path(out) / str(task['dataset_id'])
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f'episode_{ep:06d}.json'
    picture = path.with_suffix('.png')
    signature = hashlib.sha256(json.dumps({'task': task, 'config': cfg_dict, 'engine': engine_hash}, sort_keys=True).encode()).hexdigest()
    try:
        for f in task['files']:
            stat = Path(f['path']).stat()
            if stat.st_size != f['size'] or stat.st_mtime_ns != f['mtime_ns']:
                raise ValueError('Source changed; rebuild manifest: ' + f['path'])
        if resume and path.exists():
            prior = json.loads(path.read_text(encoding='utf-8'))
            if prior.get('task_signature') == signature and (not plots or picture.exists()):
                return {'task_id': key, 'status': 'skipped', 'output': str(path), 'unknown_frames': sum((s['end_frame'] - s['start_frame'] for s in prior['segments'] if s['phase'] == 'unknown'))}
        columns = ['frame_index', 'timestamp', 'fluid_pressure', 'suction_on']
        tables = [pq.read_table(f['path'], columns=columns, use_threads=False) for f in task['files']]
        data = pa.concat_tables(tables).to_pydict()
        order = np.argsort(data['frame_index'], kind='stable')
        frames = np.asarray(data['frame_index'])[order]
        if len(frames) != task['expected_frames'] or len(np.unique(frames)) != len(frames):
            raise ValueError('Frame count mismatch or duplicate frame indices')
        p = np.array(data['fluid_pressure'], dtype=float)[order]
        u = np.array(data['suction_on'], dtype=float)[order]
        t = np.array(data['timestamp'], float)[order]
        result, q = classify(p, u, t, task['fps'], Config(**cfg_dict))
        for segment in result['segments']:
            segment['source_start_frame'] = int(frames[segment['start_frame']])
            segment['source_last_frame'] = int(frames[segment['end_frame'] - 1])
        result.update(schema_version=1, task_id=key, task_signature=signature, dataset_id=task['dataset_id'], dataset_name=task['dataset_name'], source_path=task['dataset_path'], episode_index=ep, fps=task['fps'], reference_only=task['reference_only'], config=cfg_dict, signal_sha256=hashlib.sha256(np.c_[p, u, t].tobytes()).hexdigest())
        if plots:
            temp = picture.with_name(picture.stem + f'.{os.getpid()}.tmp.png')
            plot_episode(temp, t, p, q, u, result)
            temp.replace(picture)
        atomic_json(path, result)
        return {'task_id': key, 'status': 'completed', 'output': str(path), 'frames': len(p), 'unknown_frames': sum((s['end_frame'] - s['start_frame'] for s in result['segments'] if s['phase'] == 'unknown')), 'flag_count': len(result['flags'])}
    except Exception:
        return {'task_id': key, 'status': 'failed', 'error': traceback.format_exc()}
