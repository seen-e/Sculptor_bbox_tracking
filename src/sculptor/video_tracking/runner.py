import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from .planning import read, write, make_plan, distribute
from .media import prepare_frames, decode_indices
from .approach_retry import attach_actions, apply_retry


def signature(task, job, config):
    code = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    task = {k:v for k,v in task.items() if k != 'frame_cache'}
    return hashlib.sha256(json.dumps(dict(task=task, job=job, config=config, code=code), sort_keys=True).encode()).hexdigest()


def process_release(task, job, config, backend):
    job=attach_actions(task,job)
    dest = Path(config['output_root']) / str(task['dataset_id']) / task['episode_name'] / f"release_{job['release_index']:03d}"
    if job.get('target_id') is not None:
        dest = dest / str(job['target_id'])
    dest.mkdir(parents=True, exist_ok=True)
    digest = signature(task, job, config)
    result_path = dest / 'result.json'
    if result_path.exists():
        old = read(result_path)
        if old.get('signature') == digest and old.get('status') == 'complete':
            return old
    result = dict(status='running', signature=digest, seed=job, directions={}, coordinate_system='original_pixels_xyxy',
                  model_pid=os.getpid(), dataset_id=task['dataset_id'], episode_index=task['episode_index'])
    write(result_path, result)
    try:
        media_task = dict(task, seed_width=job['width'], seed_height=job['height'])
        for direction, indices in job['directions'].items():
            path = dest / (direction + '.json')
            if path.exists():
                cached = read(path)
                if cached.get('signature') == digest and cached.get('status') == 'complete':
                    result['directions'][direction] = cached; continue
            rows = []
            part = dict(signature=digest, status='running', direction=direction, original_frame_indices=indices, frames=rows)
            write(path, part)
            with tempfile.TemporaryDirectory(prefix='segment_', dir=config['scratch_root']) as scratch:
                directory = prepare_frames(media_task, indices, scratch)
                def save_row(row):
                    rows.append(row)
                    write(path, part)
                backend.track(directory, job, indices, task['fps'], save_row,
                              dest / direction / 'masks' if config['save_masks'] else None)
            part['status'] = 'complete';write(path, part)
            result['directions'][direction] = part
        # Both directions include the seed; use one entry in the chronological merge.
        merged = {}
        for name in ['later_forward', 'earlier_reverse']:
            for row in result['directions'][name]['frames']:
                merged[row['frame_index']] = row
        result['frames'] = [merged[k] for k in sorted(merged)]
        result['status'] = 'complete'
        apply_retry(task,job,result,config,backend,dest,prepare_frames)
        if result['approach_retry']['status']=='error':
            result.update(status='error',error='approach retry failed: '+result['approach_retry']['error'])
    except Exception as exc:
        result.update(status='error', error=type(exc).__name__ + ': ' + str(exc), traceback=traceback.format_exc())
    write(result_path, result)
    return result


def worker(index, episodes, config, run_dir):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config['gpu_ids'][index % len(config['gpu_ids'])])
    os.environ['OMP_NUM_THREADS'] = '2'
    run_dir = Path(run_dir)
    report_path = run_dir / f'model_{index:02d}.json'
    report = dict(model_index=index, pid=os.getpid(), assigned_episodes=len(episodes), completed_episodes=0,
                  status='loading', episodes=[])
    write(report_path, report)
    try:
        import torch
        torch.set_num_threads(2)
        from .backend import SamBackend
        backend = SamBackend(config, run_dir / f'model_{index:02d}_load.log')
        report['status'] = 'running';write(report_path, report)
        for task in episodes:
            completed = []
            from .approach_retry import context as retry_context
            indices = set()
            for job in task['jobs']:
                for values in job['directions'].values():indices.update(values)
                retry = retry_context(task, job, config)
                indices.update(retry.get('full_reverse_indices', []))
            job = task['jobs'][0]
            media_task = dict(task, seed_width=job['width'], seed_height=job['height'])
            with tempfile.TemporaryDirectory(prefix='episode_', dir=config['scratch_root']) as episode_cache:
                task = dict(task, frame_cache=decode_indices(media_task, indices, episode_cache))
                with ThreadPoolExecutor(max_workers=config['segments_per_model']) as pool:
                    futures = [pool.submit(process_release, task, job, config, backend) for job in task['jobs']]
                    for future in as_completed(futures):
                        r = future.result()
                        completed.append(dict(release_index=r['seed']['release_index'],
                                              target_id=r['seed'].get('target_id'),
                                              status=r['status'], error=r.get('error')))
                        write(Path(config['output_root']) / str(task['dataset_id']) / task['episode_name'] / 'summary.json',
                              dict(model_index=index, planned_releases=len(task['jobs']), completed=completed))
            report['completed_episodes'] += 1
            report['episodes'].append(dict(dataset_id=task['dataset_id'], episode=task['episode_name'], releases=completed))
            write(report_path, report)
        if any(r['status']=='error' for e in report['episodes'] for r in e['releases']):
            raise RuntimeError('One or more tracking targets failed; inspect per-release result.json')
        report['status'] = 'complete'
    except Exception:
        report.update(status='error', traceback=traceback.format_exc())
        write(report_path, report)
        raise
    write(report_path, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--models', type=int)
    parser.add_argument('--segments-per-model', type=int)
    parser.add_argument('--limit-episodes', type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = read(args.config)
    if args.models is not None:config['models'] = args.models
    if args.segments_per_model is not None:config['segments_per_model'] = args.segments_per_model
    if config['models'] < 1 or config['segments_per_model'] < 1 or config['sample_fps'] <= 0 or not config['gpu_ids']:
        raise ValueError('model count, segment concurrency, sampling rate and GPU list must be positive')
    plan = make_plan(config, args.limit_episodes)
    ready = [t for t in plan['episodes'] if t['video_ready']]
    groups = distribute(ready, config['models'])
    stats = dict(episodes_with_seeds=len(plan['episodes']), video_ready_episodes=len(ready),
                 releases=sum(len(t['jobs']) for t in ready), assignments=[len(g) for g in groups],
                 skipped_releases=len(plan['skipped']))
    print(json.dumps(stats), flush=True)
    if args.dry_run:return
    if not ready:
        write(Path(config['output_root']) / 'summary.json', dict(status='no_ready_seeds', **stats, skipped=plan['skipped']))
        return
    root = Path(config['output_root']);root.mkdir(parents=True, exist_ok=True)
    lock = root / '.run.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    run_dir = root / 'runs' / (time.strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid()))
    run_dir.mkdir(parents=True)
    Path(config['scratch_root']).mkdir(parents=True, exist_ok=True)
    write(run_dir / 'plan.json', plan);write(run_dir / 'config.json', config)
    write(run_dir / 'assignments.json', [[dict(dataset_id=t['dataset_id'], episode=t['episode_name']) for t in g] for g in groups])
    processes = []
    try:
        context = mp.get_context('spawn')
        for i, group in enumerate(groups):
            if group:
                process = context.Process(target=worker, args=(i, group, config, str(run_dir)))
                process.start();processes.append(process)
        for process in processes:process.join()
        if any(p.exitcode for p in processes):raise RuntimeError('A model worker failed; inspect run reports')
    finally:
        for process in processes:
            if process.is_alive():process.terminate();process.join()
        lock.unlink()


if __name__ == '__main__':
    main()
