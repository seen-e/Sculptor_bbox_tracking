"""Resume disjoint episode shards into a shared output, with one SAM service."""
import argparse
import datetime
import hashlib
import os
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from sculptor.release_bbox.sam_candidates.io import read_json, write_json
from sculptor.release_bbox.sam_candidates.provider import close_workers
from .release_bbox import run_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--credentials', default='/root/.config/sculptor_release_bbox/apis.json')
    args = parser.parse_args()
    state = args.state.resolve()
    report = read_json(state/'plan.json')
    output = Path(report['output_root'])
    apis = {a['api_name']: a for a in read_json(args.credentials)}
    jobs = []
    identities = set()
    preserved = {}
    for shard in report['shards']:
        folder = Path(shard['state_directory'])
        config = read_json(folder/'config.json')
        assert config['output_root'] == str(output)
        api = apis[config['api_name']]
        assert api['base_url'] == config['base_url']
        os.environ[config['api_key_env']] = api['api_key']
        tasks = read_json(folder/'tasks.json')
        for task in tasks:
            identity = (task['dataset_id'], task['episode_name'])
            if identity in identities:
                raise ValueError('overlapping episode shards')
            identities.add(identity)
            for ri in range(len(task['releases'])):
                path = output/task['dataset_id']/task['episode_name']/f'release_{ri:03d}'/'result.json'
                if not path.exists():
                    continue
                value = read_json(path)
                if value.get('status') in (None, 'running', 'error'):
                    continue
                sample = value.get('sample', {})
                if (sample.get('dataset_id'), sample.get('episode_index'), sample.get('release_index')) != (task['dataset_id'], task['episode_index'], ri):
                    raise ValueError('result identity mismatch: '+str(path))
                if sample.get('annotation_sha256') != task['annotation_sha256']:
                    raise ValueError('annotation fingerprint mismatch: '+str(path))
                preserved[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        jobs.append((config, tasks))
    assert len({__import__('json').dumps(c['sam_candidates'], sort_keys=True) for c,_ in jobs}) == 1
    progress = dict(report, status='running', pid=os.getpid(), completed_releases=0,
                    completed_episodes=0, status_counts={}, pending_human_review_releases=0,
                    episode_errors=0, episodes=[], retained_releases=len(preserved))
    mutex = threading.Lock()
    seen = set()
    lock = output/'.run.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))

    def save():
        progress['updated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(state/'progress.json', progress)
        write_json(output/(report['run_id']+'_progress.json'), progress)

    def done(task, record):
        with mutex:
            key = task['task_id'], record['release_index']
            if key in seen:
                return
            seen.add(key)
            status = record['status']
            progress['completed_releases'] += 1
            progress['status_counts'][status] = progress['status_counts'].get(status, 0)+1
            progress['pending_human_review_releases'] += int(bool(record.get('needs_human_review')))
            save()

    def queue(config, tasks):
        with ThreadPoolExecutor(max_workers=config['workers']) as pool:
            futures = {pool.submit(run_episode, task, output, config, True, done, preserved): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = dict(task_id=task['task_id'], error=str(exc))
                with mutex:
                    progress['completed_episodes'] += 1
                    progress['episode_errors'] += int('error' in result)
                    progress['episodes'].append(result)
                    save()
    try:
        save()
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(queue, config, tasks) for config,tasks in jobs]
            for future in futures:
                future.result()
        if progress['completed_episodes'] != report['planned_episodes'] or progress['completed_releases'] != report['planned_releases']:
            raise RuntimeError('incomplete task coverage')
        progress['status'] = 'finished_with_errors' if progress['episode_errors'] or progress['status_counts'].get('error') else 'finished'
        save()
    except Exception as exc:
        progress.update(status='failed', error=str(exc))
        save()
        raise
    finally:
        close_workers()
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
