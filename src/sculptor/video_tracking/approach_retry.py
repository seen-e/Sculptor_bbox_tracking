"""One optional raw-SAM reseed for an unfinished approach tail, per target."""
import copy
import math
import tempfile
from pathlib import Path
from .planning import read, sample_direction, write


def attach_actions(task, job):
    """Explicit job input (including None) overrides optional episode annotations."""
    if 'action_segments' in job:
        return job
    segments = task.get('segments')
    if segments is None and task.get('annotation_path'):
        try:
            segments = read(task['annotation_path']).get('segments')
        except (OSError, ValueError):
            segments = None
    return dict(job, action_segments=segments)


def raw_box(row, width, height):
    box = row.get('raw_bbox_xyxy', row.get('bbox_xyxy'))
    if 'raw_bbox_xyxy' not in row and (row.get('bbox_source') == 'kalman' or row.get('status') == 'estimated'):
        return None
    if (isinstance(box, (list, tuple)) and len(box) == 4
        and all(type(v) in (int, float) and math.isfinite(v) for v in box)
        and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        return list(box)
    return None


def context(task, job, config):
    if not config.get('approach_retry_enabled', True):
        return dict(status='skipped', reason='disabled')
    job = attach_actions(task, job)
    segments = job.get('action_segments')
    if not segments:
        return dict(status='skipped', reason='missing_action_segments')
    try:
        for s in segments:
            assert type(s['start_frame']) is int and type(s['end_frame']) is int
            assert 0 <= s['start_frame'] < s['end_frame'] <= task['frames']
        releases = sorted((s for s in segments if s['phase'] == 'release'), key=lambda s:s['start_frame'])
        start, end = job.get('release_start_frame'), job.get('release_end_frame')
        if start is None or end is None:
            rel = next(s for s in releases if s['start_frame'] <= job['seed_frame'] < s['end_frame'])
            start, end = rel['start_frame'], rel['end_frame']
        lower = max([job.get('cycle_start_frame', 0)] + [s['end_frame'] for s in releases if s['end_frame'] <= start])
        apps = [[max(lower,s['start_frame']), min(start,s['end_frame'])] for s in segments
                if s['phase']=='approach' and s['start_frame']<start and s['end_frame']>lower]
        if not apps:
            return dict(status='skipped', reason='no_approach_phase')
        if not job.get('directions', {}).get('earlier_reverse'):
            return dict(status='skipped', reason='no_earlier_direction')
        first = min(a for a,b in apps)
        assert first <= job['seed_frame']
        grid = sample_direction(job['seed_frame'], first/task['fps'], task['fps'], task['frames'], config.get('sample_fps',10), True)
        grid = sorted(set(grid) | {i for i in job['directions']['earlier_reverse'] if first <= i <= job['seed_frame']}, reverse=True)
        return dict(status='ready', approach_intervals=apps, release_interval=[start,end], full_reverse_indices=grid, approach_start_frame=first)
    except (KeyError, TypeError, ValueError, AssertionError, StopIteration) as exc:
        return dict(status='skipped', reason='invalid_action_segments', error=type(exc).__name__)


def plan_retry(task, job, result, config):
    ctx = context(task, job, config)
    if ctx['status'] != 'ready':
        return ctx
    rows = result.get('directions',{}).get('earlier_reverse',{}).get('frames',[])
    by = {r['frame_index']:r for r in rows}
    valid = {i:raw_box(r,job['width'],job['height']) for i,r in by.items()}
    # Do not use Kalman boxes or a different target as a seed.
    release_rows = result.get('frames',rows)
    a,b = ctx['release_interval']
    if not any(a<=r['frame_index']<b and raw_box(r,job['width'],job['height']) for r in release_rows):
        return dict(ctx, status='skipped', reason='no_raw_bbox_in_release')
    margin = config.get('approach_retry_seed_margin_pixels', 0)
    good = sorted(i for i,box in valid.items() if box and any(a<=i<b for a,b in ctx['approach_intervals'])
                  and min(box[0], box[1], job['width']-box[2], job['height']-box[3]) >= margin)
    if not good:
        return dict(ctx, status='skipped', reason='not_reached_approach')
    # The last valid frame in reverse order is the earliest original frame.
    seed = good[0]
    if seed <= ctx['approach_start_frame']:
        return dict(ctx, status='skipped', reason='already_reached_approach_start')
    indices = [seed] + [i for i in ctx['full_reverse_indices'] if i < seed]
    return dict(ctx, status='pending', seed_frame=seed, seed_seconds=seed/task['fps'], bbox_xyxy=valid[seed], indices=indices)


def apply_retry(task, job, result, config, backend, dest, prepare_frames):
    """Merge only new valid raw boxes; no recursive retry or synthetic filling."""
    event = plan_retry(task, job, result, config)
    result['approach_retry'] = event
    if event['status'] != 'pending':
        return result
    dest = Path(dest)
    event.update(status='running', target_id=job.get('target_id'), max_attempts=1)
    write(dest/'approach_retry.json',event)
    try:
        rows=[]; indices=event['indices']
        with tempfile.TemporaryDirectory(prefix='approach_retry_',dir=config['scratch_root']) as scratch:
            directory=prepare_frames(dict(task,seed_width=job['width'],seed_height=job['height']),indices,Path(scratch)/'frames')
            retry_job=dict(job,seed_frame=event['seed_frame'],bbox_xyxy=event['bbox_xyxy'])
            backend.track(directory,retry_job,indices,task['fps'],rows.append,dest/'approach_retry_masks' if config.get('save_masks') else None)
        if len(rows)!=len(indices) or {r['frame_index'] for r in rows}!=set(indices):
            raise ValueError('retry frame coverage mismatch')
        # Validate the complete response before mutating the original result.
        for r in rows:
            if abs(r['episode_seconds']-r['frame_index']/task['fps'])>1e-5:
                raise ValueError('retry timestamp mismatch')
        part=copy.deepcopy(result['directions']['earlier_reverse'])
        original={r['frame_index']:r for r in part['frames']}
        merged={r['frame_index']:r for r in result['frames']}
        added=0
        for r in rows:
            i=r['frame_index']
            if i==event['seed_frame'] or raw_box(merged.get(i,{}),job['width'],job['height']):
                continue
            b=raw_box(r,job['width'],job['height'])
            if b is None and i in merged:
                continue
            new=dict(r,bbox_xyxy=b,raw_bbox_xyxy=b,bbox_source='sam' if b else None,bbox_origin='observed' if b else None,
                     prediction_source='approach_retry_sam',approach_retry_seed_frame=event['seed_frame'],status='visible' if b else 'not_visible')
            original[i]=new;merged[i]=new;added+=int(b is not None)
        # New frames are restricted to this cycle's approach tail.
        order=sorted(original,reverse=True)
        part['original_frame_indices']=order
        part['frames']=[dict(original[i],local_frame_index=n) for n,i in enumerate(order)]
        reached=raw_box(merged.get(event['approach_start_frame'],{}),job['width'],job['height']) is not None
        event.update(status='complete',recovered_frames=added,predicted_frames=len(rows)-1,reached_approach_start=reached)
        part['approach_retry']=copy.deepcopy(event)
        result['directions']['earlier_reverse']=part
        result['frames']=[merged[i] for i in sorted(merged)]
        write(dest/'earlier_reverse.json',part)
        write(dest/'approach_retry_predictions.json',dict(event=event,frames=rows))
    except Exception as exc:
        event.update(status='error',error=type(exc).__name__+': '+str(exc))
    write(dest/'approach_retry.json',event)
    return result
