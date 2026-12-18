import os
import subprocess
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from .config import load, stage_configs, runtime_env
from .contracts import normalize_manifest
from .io import read, write

def run(config_path, stage='all', dry_run=False, limit=None):
    config = load(config_path)
    manifest = normalize_manifest(read(config['manifest']), Path(config['manifest']).parent)
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be positive')
        manifest['tasks'] = manifest['tasks'][:limit]
    tasks = manifest['tasks']; root = Path(config['output_root'])
    bbox, backend, tracking = stage_configs(config)
    stages = ['segmentation', 'release-bbox', 'tracking'] if stage == 'all' else [stage]
    report = {'stages': stages, 'episodes': len(tasks), 'cameras': sorted({t['camera'] for t in tasks}),
              'segmentation_mode': config['segmentation']['mode'], 'tracking_model': tracking.get('model_type', 'sam3'),
              'output_root': str(root), 'dry_run': dry_run}
    if dry_run:
        report['missing_videos'] = [t['task_id'] for t in tasks if not Path(t['video_path']).is_file()]
        return report
    root.mkdir(parents=True, exist_ok=True)
    lock = root / '.pipeline.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    state = dict(report, started_at=time.time(), stage_results={}, status='running')
    try:
        write(root / 'run/episodes.json', manifest)
        write(root / 'run/config.json', config)
        write(root / 'run/candidate_backend.json', backend)
        write(root / 'run/tracking.json', tracking)
        for current in stages:
            state['current_stage'] = current; write(root / 'run/status.json', state)
            if current == 'segmentation':
                from .segmentation import run as segment
                result = segment(tasks, config['segmentation'], root / 'action_segmentation')
            elif current == 'release-bbox':
                result = localize(manifest, root, bbox)
            else:
                result = subprocess.run([config['runtime']['tracking_python'], '-m', 'sculptor.video_tracking.runner',
                                         '--config', str(root / 'run/tracking.json')], env=runtime_env(config), check=True)
                result = {'status': 'complete', 'output': str(root / 'video_tracking')}
            state['stage_results'][current] = result
        state.update(status='complete', finished_at=time.time())
    except Exception as exc:
        state.update(status='error', error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        write(root / 'run/status.json', state)
        lock.unlink()
    return state

def localize(manifest, root, config):
    from sculptor.release_bbox.pipeline.release_bbox import plan, run_episode
    from sculptor.release_bbox.sam_candidates.provider import close_workers
    tasks, missing, excluded = plan(manifest, root / 'action_segmentation')
    if missing:
        raise FileNotFoundError('Missing source videos: ' + ', '.join(missing))
    if not tasks:
        return {'episodes': [], 'excluded_no_release': excluded}
    if not os.environ.get(config['api_key_env']):
        raise ValueError('Missing API credential environment variable: ' + config['api_key_env'])
    records = []
    try:
        with ThreadPoolExecutor(max_workers=config.get('workers', 24)) as pool:
            futures = [pool.submit(run_episode, t, root / 'release_bbox', config, True) for t in tasks]
            for f in as_completed(futures):
                records.append(f.result())
                write(root / 'release_bbox/stage_summary.json', {'episodes': records, 'excluded_no_release': excluded})
    finally:
        close_workers()
    if any(r['status_counts'].get('error', 0) for r in records):
        raise RuntimeError('Release localization has execution errors; inspect release_bbox/stage_summary.json and rerun the stage')
    return {'episodes': records, 'excluded_no_release': excluded}
