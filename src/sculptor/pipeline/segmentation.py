from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .io import read, write, digest, file_hash
from .contracts import validate_segments

def execute(payload):
    task, settings, output = payload
    destination = Path(output) / task['dataset_id'] / (task['episode_name'] + '.json')
    mode = settings['mode']
    source = None
    if mode == 'existing':
        source = task.get('annotation_path')
        if not source:
            source = Path(settings['existing_root']) / task['dataset_id'] / (task['episode_name'] + '.json')
        original = read(source); segments = original['segments']
        provenance = {'mode': mode, 'source': str(source), 'source_sha256': file_hash(source)}
    else:
        import numpy as np
        from sculptor.action_segmentation.config.settings import Config
        from sculptor.action_segmentation.segmentation.engine import classify
        if task.get('signals_json'):
            data = read(task['signals_json']); files = [task['signals_json']]
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq
            files = task['signal_files']
            if not files:
                raise ValueError('signals mode requires signals_json or signal_files')
            tables = [pq.read_table(p, columns=['frame_index', 'timestamp', 'fluid_pressure', 'suction_on']) for p in files]
            data = pa.concat_tables(tables).to_pydict()
        order = np.argsort(data['frame_index'], kind='stable')
        frames = np.asarray(data['frame_index'])[order]
        if not np.array_equal(frames, np.arange(task['frames'])):
            raise ValueError('signal frame_index must cover the episode exactly once, starting at 0')
        p = np.asarray(data['fluid_pressure'], float)[order]; u = np.asarray(data['suction_on'], float)[order]
        times = np.asarray(data['timestamp'], float)[order]
        if not (np.isfinite(times).all() and np.all(np.diff(times) > 0)):
            raise ValueError('timestamps must be finite and strictly increasing')
        release_value = settings.get('release_value', 0)
        if release_value not in (0, 1):
            raise ValueError('release_value must be 0 or 1')
        if release_value == 1:
            u = 1 - u
        original, _ = classify(p, u, times, task['fps'], Config(**settings.get('parameters', {})))
        segments = original['segments']
        provenance = {'mode': mode, 'engine': 'restored_signal_v1', 'sources': {str(p): file_hash(p) for p in files}}
    validate_segments(segments, task['frames'])
    # All downstream times are calculated from episode frame indices, not global video PTS.
    segments = [dict(s, start_time=s['start_frame']/task['fps'], end_time=s['end_frame']/task['fps']) for s in segments]
    signature = digest({'task': task, 'settings': settings, 'provenance': provenance, 'segments': segments})
    if destination.exists() and read(destination).get('pipeline_signature') == signature:
        return {'task_id': task['task_id'], 'status': 'reused', 'path': str(destination)}
    value = dict(original, segments=segments, dataset_id=task['dataset_id'], episode_index=task['episode_index'],
                 fps=task['fps'], frames=task['frames'], provenance=provenance, pipeline_signature=signature)
    write(destination, value)
    return {'task_id': task['task_id'], 'status': 'complete', 'path': str(destination),
            'release_count': sum(s['phase'] == 'release' for s in segments)}

def run(tasks, settings, output):
    payloads = [(t, settings, output) for t in tasks]
    workers = min(settings.get('workers', 24), len(tasks))
    if workers == 1:
        return [execute(p) for p in payloads]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(execute, payloads))
