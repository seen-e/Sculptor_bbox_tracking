import argparse
from pathlib import Path
from sculptor.action_segmentation.data.manifest import build
from sculptor.action_segmentation.batch.runner import run

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--collection', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    r = sub.add_parser('run')
    r.add_argument('--tasks', type=Path, required=True)
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--workers', type=int, default=4)
    r.add_argument('--config', type=Path)
    r.add_argument('--plots', action='store_true')
    r.add_argument('--resume', action='store_true')
    r.add_argument('--dataset-ids', type=int, nargs='+')
    r.add_argument('--limit', type=int)
    args = ap.parse_args()
    if args.command == 'build':
        build(args.collection, args.output)
    else:
        if args.workers < 1:
            ap.error('--workers must be positive')
        run(args)
