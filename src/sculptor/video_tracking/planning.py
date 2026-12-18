import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def video_cache_path(task, root):
    digest = hashlib.sha256(task['video_path'].encode()).hexdigest()
    return Path(root) / (digest + '.mp4')


def select_seed_box(result, accepted_statuses):
    status = result.get('status', 'unknown')
    if status not in set(accepted_statuses) | {'error'}:
        raise ValueError('bbox_status:' + status)
    if result.get('selection', {}).get('status') != 'located':
        raise ValueError('no identified target frame')
    width, height = result['width'], result['height']

    def valid(box):
        return (isinstance(box, (list, tuple)) and len(box) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box)
                and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)

    if result.get('bbox_source')=='sam_candidate':
        decision=result.get('sam_candidate_decision',{})
        assessment=decision.get('assessment',{})
        checks=assessment.get('quality_checks',{})
        box=result.get('bbox_xyxy')
        keys=('correct_target','complete_visible_box','excludes_other_objects','tight_enough')
        if (status!='model_accepted' or result.get('route')!='sam_direct'
                or decision.get('decision')!='accept' or assessment.get('decision')!='accept'
                or assessment.get('released_target_count')!=1
                or assessment.get('rejection_reason')!='none'
                or any(checks.get(k) is not True for k in keys)
                or type(decision.get('candidate_id')) is not int
                or decision['candidate_id']!=assessment.get('candidate_id')
                or not valid(box) or box!=decision.get('bbox_xyxy')):
            raise ValueError('SAM candidate was not fully accepted or bbox metadata disagrees')
        return list(box),dict(stage='sam_candidates',iteration=None,field='bbox_xyxy',
            candidate_id=decision['candidate_id'],upstream_status=status)

    # History only contains iterations that passed the upstream validator.
    # Never use an invalid proposal from the raw response or silently clamp it.
    for step in reversed(result.get('history', [])):
        response = step.get('response', {})
        if response.get('action') not in ['move', 'accept', 'refine']:
            continue
        if response.get('target_check', {}).get('is_correct_target') is False:
            continue
        box = step.get('bbox_after')
        if valid(box):
            return list(box), dict(stage=3, iteration=step['iteration'],
                                   field='history.bbox_after', upstream_status=status,
                                   upstream_error=result.get('error'))
    box = result.get('initial_bbox_xyxy')
    if valid(box):
        return list(box), dict(stage=2, iteration=None, field='initial_bbox_xyxy',
                               upstream_status=status, upstream_error=result.get('error'),
                               fallback_reason='no_valid_third_round_bbox')
    raise ValueError('no valid bbox in third-round history or second-round coarse result')


def select_seed_boxes(result, accepted_statuses):
    """Return one independently tracked seed for each accepted v3 target."""
    if result.get('strategy') != 'release_bbox_v3':
        box, source = select_seed_box(result, accepted_statuses)
        return [(None, box, source)]
    if result.get('status') not in accepted_statuses:
        raise ValueError('bbox_status:' + str(result.get('status')))
    width, height = result['width'], result['height']
    selected = []
    seen = set()
    for target in result.get('targets', []):
        if target.get('status') != 'selected':
            continue
        target_id = str(target['target_id'])
        if target_id in seen or '/' in target_id or target_id in ('.', '..'):
            raise ValueError('duplicate or invalid target_id:' + target_id)
        seen.add(target_id)
        box = target.get('bbox_xyxy')
        if not (isinstance(box, (list, tuple)) and len(box) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box)
                and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError('invalid target bbox:' + target_id)
        selected.append((target_id, list(box), dict(stage='release_bbox_v3',
                        field='targets.bbox_xyxy', upstream_status=result['status'],
                        candidate_id=target.get('candidate_id'))))
    if not selected:
        raise ValueError('no selected target bbox')
    return selected


def sample_direction(seed, bound, fps, total_frames, sample_fps, reverse):
    """Seed-anchored 5Hz plus absolute integer seconds, endpoints included."""
    seed_t = seed / fps
    lo, hi = (bound, seed_t) if reverse else (seed_t, bound)
    lo = max(0., lo)
    hi = min((total_frames - 1) / fps, hi)
    if lo > hi + 1e-8:
        raise ValueError('previous release end + offset is after seed frame')
    first = math.ceil(lo * fps - 1e-8)
    last = math.floor(hi * fps + 1e-8)
    result = {seed, first, last}
    count = math.floor((hi - lo) * sample_fps + 1e-8)
    sign = -1 if reverse else 1
    for k in range(count + 1):
        result.add(round((seed_t + sign * k / sample_fps) * fps))
    for second in range(math.ceil(lo - 1e-8), math.floor(hi + 1e-8) + 1):
        result.add(round(second * fps))
    return sorted((i for i in result if first <= i <= last), reverse=reverse)


def make_plan(config, limit=None):
    interval_mode = config.get('interval_mode', 'release_context')
    if interval_mode not in ('release_context', 'seed_window'):
        raise ValueError('interval_mode must be release_context or seed_window')
    manifest = read(config['manifest'])
    episodes, skipped = [], []
    for task in manifest['tasks']:
        did = str(task['dataset_id'])
        episode = f"episode_{task['episode_index']:06d}"
        annotation_path = Path(config['annotation_root']) / did / (episode + '.json')
        annotation_bytes = annotation_path.read_bytes()
        annotation = json.loads(annotation_bytes)
        annotation_hash = hashlib.sha256(annotation_bytes).hexdigest()
        releases = [s for s in annotation['segments'] if s['phase'] == 'release']
        jobs = []
        for ri, release in enumerate(releases):
            if task.get('selected_release_indices') is not None and ri not in task['selected_release_indices']:
                continue
            seed_path = Path(config['bbox_root']) / did / episode / f'release_{ri:03d}' / 'result.json'
            identity = f'{did}/{episode}/release_{ri:03d}'
            if not seed_path.exists():
                skipped.append(dict(id=identity, reason='bbox_pending')); continue
            seed_bytes = seed_path.read_bytes()
            try:
                result = json.loads(seed_bytes)
                seeds = select_seed_boxes(result, config['accepted_seed_statuses'])
                width, height = result['width'], result['height']
                seed = result['selected_frame_index']
                sample = result.get('sample', {})
                # VLM may select a frame in the explicitly sampled post-release context.
                context_end = sample.get('context_end_frame', release['end_frame'])
                if (type(seed) is not int or type(context_end) is not int
                        or not release['end_frame'] <= context_end <= task['frames']
                        or not release['start_frame'] <= seed < context_end):
                    raise ValueError('seed outside annotated release and recorded context')
                if sample.get('camera', task['camera']) != task['camera']:
                    raise ValueError('seed camera mismatch')
                if sample.get('annotation_sha256') != annotation_hash:
                    raise ValueError('seed annotation fingerprint mismatch')
                fps = task['fps']
                cycle_start = 0 if ri == 0 else releases[ri - 1]['end_frame']
                if interval_mode == 'release_context':
                    # Reuse the actual upstream context, already clipped to the video.
                    # Its end is exclusive; the prompt only splits this fixed interval.
                    begin = cycle_start / fps
                    end = (context_end - 1) / fps
                else:
                    # Explicit compatibility mode for historical seed-relative runs.
                    begin = 0 if ri == 0 else cycle_start / fps + config['previous_release_offset_seconds']
                    end = min(seed / fps + config['after_seed_seconds'], (task['frames'] - 1) / fps)
                earlier = sample_direction(seed, begin, fps, task['frames'], config['sample_fps'], True)
                later = sample_direction(seed, end, fps, task['frames'], config['sample_fps'], False)
                for target_id, box, seed_source in seeds:
                    jobs.append(dict(release_index=ri, target_id=target_id, seed_frame=seed,
                                     interval_mode=interval_mode, cycle_start_frame=cycle_start,
                                     context_end_frame=context_end,
                                     release_start_frame=release['start_frame'], release_end_frame=release['end_frame'],
                                     bbox_xyxy=box, width=width, height=height,
                                     seed_path=str(seed_path), seed_sha256=hashlib.sha256(seed_bytes).hexdigest(),
                                     seed_status=result['status'], human_verified=result.get('human_verified', False),
                                     seed_bbox_source=seed_source,
                                     start_seconds=begin, end_seconds=end,
                                     directions={'earlier_reverse': earlier, 'later_forward': later}))
            except (ValueError, KeyError, TypeError) as exc:
                skipped.append(dict(id=identity, reason=str(exc)))
        if jobs:
            item = dict(task)
            item.update(episode_name=episode, jobs=jobs, segments=annotation['segments'])
            source = Path(task['video_path'])
            if not source.exists():
                source = video_cache_path(task, config['video_cache'])
            item['resolved_video_path'] = str(source)
            item['video_ready'] = source.is_file()
            episodes.append(item)
            if limit is not None and len(episodes) >= limit:
                break
    if limit is not None:
        episodes = episodes[:limit]
    return dict(episodes=episodes, skipped=skipped, manifest_unavailable=manifest.get('unavailable', []),
                manifest_excluded=manifest.get('excluded', []))


def distribute(episodes, models):
    if models < 1:
        raise ValueError('models must be positive')
    return [episodes[i::models] for i in range(models)]
