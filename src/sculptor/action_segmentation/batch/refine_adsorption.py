"""Refine frozen v7 annotations with cached pressure, preserving outer boundaries."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import traceback
import numpy as np
import pyarrow.parquet as pq
from sculptor.action_segmentation.segmentation.refine_adsorption import split_actions


def execute(job):
    task, source, output = job
    try:
        raw = Path(source).read_bytes()
        old = json.loads(raw)
        parts = [pq.read_table(f['path'], columns=['frame_index', 'timestamp', 'fluid_pressure', 'suction_on']).to_pydict() for f in task['files']]
        data = {k: sum((p[k] for p in parts), []) for k in parts[0]}
        order = np.argsort(data['frame_index'])
        frame = np.asarray(data['frame_index'])[order]
        assert len(frame) == task['expected_frames'] and np.array_equal(frame, np.arange(len(frame)))
        p, u, t = [np.asarray(data[k], float)[order] for k in ['fluid_pressure', 'suction_on', 'timestamp']]
        assert hashlib.sha256(np.c_[p, u, t].tobytes()).hexdigest() == old['signal_sha256'], 'cached signals differ from v7'
        segments, diagnostics = split_actions(old['segments'], p, task['fps'])
        assert segments[0]['start_frame'] == 0 and segments[-1]['end_frame'] == len(p)
        assert all(x['end_frame'] == y['start_frame'] for x, y in zip(segments, segments[1:]))
        assert all(s['start_frame'] < s['end_frame'] for s in segments)
        assert [s for s in segments if s['phase'] not in ['adsorption','transport']] == [s for s in old['segments'] if s['phase'] != 'grasp_transport']
        for parent in [s for s in old['segments'] if s['phase']=='grasp_transport']:
            children=[s for s in segments if s.get('parent_start_frame')==parent['start_frame']]
            assert children[0]['start_frame']==parent['start_frame'] and children[-1]['end_frame']==parent['end_frame']
        old.update(segments=segments, phase_scheme='approach_adsorption_transport_release_robot_return',
                   refinement=dict(version=8, source=source, source_sha256=hashlib.sha256(raw).hexdigest(),
                                   stable_seconds=.4, band_fraction=.15, minimum_band=.35, max_mad=1.5,
                                   diagnostics=diagnostics))
        # Old events describe the baseline; do not expose stale adsorption boundaries as v8 events.
        old['baseline_events']=old.get('events', [])
        old['events']=[e for e in old.get('events',[]) if e.get('event') not in ['adsorption_start','adsorption_stable']]
        for d in diagnostics:
            if d['split_frame'] is not None:
                old['events'].extend([dict(frame=d['start_frame'],event='adsorption_start'),dict(frame=d['split_frame'],event='adsorption_stable')])
        old['events'].sort(key=lambda e:e['frame'])
        dest=Path(output)/task['dataset_id']/('episode_%06d.json'%task['episode_index'])
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(old,ensure_ascii=False,indent=2), encoding='utf-8');temp.replace(dest)
        return dict(task_id=task['task_id'],status='complete',cycles=len(diagnostics),split=sum(d['split_frame'] is not None for d in diagnostics),reasons=dict(Counter(d['reason'] for d in diagnostics)))
    except Exception:
        return dict(task_id=task['task_id'],status='error',error=traceback.format_exc())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--source',required=True);parser.add_argument('--output',required=True);parser.add_argument('--workers',type=int,default=24);args=parser.parse_args()
    tasks=json.loads(Path(args.manifest).read_text(encoding='utf-8'))['tasks'];out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    jobs=[(t,str(Path(args.source)/t['dataset_id']/('episode_%06d.json'%t['episode_index'])),str(out)) for t in tasks]
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(execute,j) for j in jobs]):
            r=f.result();results.append(r);print(json.dumps(r),flush=True)
    summary=dict(episodes=len(results),completed=sum(r['status']=='complete' for r in results),failed=sum(r['status']=='error' for r in results),cycles=sum(r.get('cycles',0) for r in results),split_cycles=sum(r.get('split',0) for r in results),results=results)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2), encoding='utf-8')
    if summary['failed']:raise SystemExit(1)


if __name__=='__main__':main()
