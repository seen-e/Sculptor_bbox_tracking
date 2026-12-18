"""Run on 1019, which can read /mnt/data_system; cache videos on shared OSS."""
import argparse
import shutil
from pathlib import Path
from .planning import read, make_plan, video_cache_path, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--limit-episodes', type=int)
    args = parser.parse_args()
    config = read(args.config)
    plan = make_plan(config, args.limit_episodes)
    records = []
    for task in plan['episodes']:
        source = Path(task['video_path']);dest = video_cache_path(task, config['video_cache'])
        try:
            source_stat = source.stat()
            sidecar = dest.with_suffix('.json')
            expected = dict(source=str(source), size=source_stat.st_size, mtime_ns=source_stat.st_mtime_ns)
            if not (dest.exists() and sidecar.exists() and read(sidecar) == expected and dest.stat().st_size == source_stat.st_size):
                dest.parent.mkdir(parents=True, exist_ok=True)
                temporary = dest.with_suffix('.partial')
                shutil.copyfile(source, temporary)
                if temporary.stat().st_size != source_stat.st_size:raise IOError('incomplete video copy')
                temporary.replace(dest);write(sidecar, expected)
            records.append(dict(task_id=task['task_id'], status='ready', path=str(dest)))
        except Exception as exc:
            records.append(dict(task_id=task['task_id'], status='error', error=str(exc)))
        print(records[-1], flush=True)
    write(Path(config['video_cache']) / 'stage_report.json', records)


if __name__ == '__main__':
    main()
