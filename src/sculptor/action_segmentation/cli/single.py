import argparse, json, hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from sculptor.action_segmentation.config.settings import Config
from sculptor.action_segmentation.data.reader import episode_data
from sculptor.action_segmentation.segmentation.engine import classify
from sculptor.action_segmentation.visualization.plots import plot_episode

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--dataset', type=Path)
    ap.add_argument('--dataset-ids', type=int, nargs='+')
    ap.add_argument('--episodes', type=int, nargs='+')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--plots', type=int, default=5)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--reference', type=Path, help='Reviewed high/low JSON reference, used only if episode has none')
    args = ap.parse_args()
    cfg = Config(**json.loads(args.config.read_text(encoding='utf-8'))) if args.config else Config()
    fallback = json.loads(args.reference.read_text(encoding='utf-8')) if args.reference else None
    if fallback and (not (np.isfinite(fallback['high']) and np.isfinite(fallback['low']) and (fallback['high'] - fallback['low'] >= cfg.min_pressure_gap))):
        raise ValueError('invalid reference')
    if args.manifest:
        ds = json.loads(args.manifest.read_text(encoding='utf-8'))['datasets']
        jobs = [(str(d['id']), Path(d['full_path'].replace('oss://ali-pai-oss-seene/dataset_serve/', '/mnt/data_serve/').replace('oss://ali-pai-oss-seene/seen-e-model/', '/mnt/data/')), d['name']) for d in ds if not args.dataset_ids or d['id'] in args.dataset_ids]
    elif args.dataset:
        jobs = [(args.dataset.name, args.dataset, args.dataset.name)]
    else:
        ap.error('--manifest or --dataset required')
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for did, path, name in jobs:
        info = json.loads((path / 'meta/info.json').read_text(encoding='utf-8'))
        fps = info['fps']
        if info['features']['observation.state']['names'][10] != 'fluid_pressure' or info['features']['action']['names'][6] != 'suction_on':
            raise ValueError('feature index mismatch')
        dest = args.output / did
        dest.mkdir(exist_ok=True)
        count = 0
        for ep, frames, t, p, u in episode_data(path):
            if args.episodes and ep not in args.episodes:
                continue
            if args.limit is not None and count >= args.limit:
                break
            result, q = classify(p, u, t, fps, cfg, fallback)
            for s in result['segments']:
                s['source_start_frame'] = int(frames[s['start_frame']])
                s['source_last_frame'] = int(frames[s['end_frame'] - 1])
            result.update(dataset_id=did, dataset_name=name, source_path=str(path), episode_index=ep, fps=fps, config=asdict(cfg), reference_only=info.get('reference_only', False), schema_version=1, signal_sha256=hashlib.sha256(np.c_[p, u, t].tobytes()).hexdigest())
            (dest / f'episode_{ep:06d}.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
            if count < args.plots:
                plot_episode(dest / f'episode_{ep:06d}.png', t, p, q, u, result)
            summary.append({'dataset': did, 'episode': ep, 'frames': len(p), 'unknown_frames': sum((s['end_frame'] - s['start_frame'] for s in result['segments'] if s['phase'] == 'unknown')), 'flags': result['flags'], 'reference_only': result['reference_only']})
            count += 1
        print(f'{did}: {count} episodes', flush=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    (args.output / 'run_config.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
