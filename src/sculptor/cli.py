import argparse
import json
from .pipeline.runner import run

def main():
    p = argparse.ArgumentParser(description='Sculptor: segmentation -> release Bbox -> bidirectional tracking')
    p.add_argument('--config', required=True)
    p.add_argument('--stage', choices=['all', 'segmentation', 'release-bbox', 'tracking'], default='all')
    p.add_argument('--dry-run', action='store_true', help='Validate manifest and show scope; do not load a model or call an API')
    p.add_argument('--limit-episodes', type=int)
    a = p.parse_args()
    print(json.dumps(run(a.config, a.stage, a.dry_run, a.limit_episodes), ensure_ascii=False, indent=2))
