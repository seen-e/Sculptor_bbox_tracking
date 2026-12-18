import os, json, hashlib, traceback
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from sculptor.action_segmentation.config.settings import Config
from sculptor.action_segmentation.utils.files import atomic_json
from sculptor.action_segmentation.batch.worker import execute

def run(args):
    manifest = json.loads(args.tasks.read_text(encoding='utf-8'))
    tasks = manifest['tasks']
    if args.dataset_ids:
        tasks = [t for t in tasks if t['dataset_id'] in args.dataset_ids]
    if args.limit is not None:
        tasks = tasks[:args.limit]
    ids = [t['task_id'] for t in tasks]
    outputs = [(t['dataset_id'], t['episode_index']) for t in tasks]
    if len(set(ids)) != len(ids) or len(set(outputs)) != len(outputs):
        raise ValueError('Duplicate task/output identifiers')
    cfg = asdict(Config(**json.loads(args.config.read_text(encoding='utf-8')))) if args.config else asdict(Config())
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.batch.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Output directory is locked by another run; use a different output directory. Remove stale lock only after verifying no run is active.')
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    results = []
    package_root = Path(__file__).resolve().parents[1]
    engine = hashlib.sha256(b''.join((p.relative_to(package_root).as_posix().encode() + p.read_bytes() for p in sorted(package_root.rglob('*.py'))))).hexdigest()
    try:
        atomic_json(args.output / 'run_config.json', {'config': cfg, 'workers': args.workers, 'task_count': len(tasks), 'manifest': str(args.tasks.resolve()), 'engine_hash': engine})
        with (args.output / 'progress.jsonl').open('a', encoding='utf-8') as log:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(execute, t, cfg, str(args.output), args.plots, args.resume, engine): t['task_id'] for t in tasks}
                for future in as_completed(futures):
                    try:
                        result = future.result()
                    except Exception:
                        result = {'task_id': futures[future], 'status': 'failed', 'error': traceback.format_exc()}
                    results.append(result)
                    log.write(json.dumps(result, ensure_ascii=False) + '\n')
                    log.flush()
                    print(f"{len(results)}/{len(tasks)} {result['task_id']} {result['status']}", flush=True)
        atomic_json(args.output / 'summary.json', sorted(results, key=lambda x: x['task_id']))
        failed = [r['task_id'] for r in results if r['status'] == 'failed']
        atomic_json(args.output / 'failed_tasks.json', {'tasks': [t for t in tasks if t['task_id'] in failed]})
        if failed:
            raise SystemExit(1)
    finally:
        lock.unlink(missing_ok=True)
