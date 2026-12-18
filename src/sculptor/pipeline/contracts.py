"""All frame intervals are episode-relative, half-open [start, end)."""
import math
import re
from pathlib import Path

PHASES = {'approach', 'adsorption', 'transport', 'grasp_transport', 'release', 'robot_return', 'unknown'}

def validate_segments(segments, frames):
    if not isinstance(segments, list):
        raise ValueError('segments must be a list')
    previous = 0
    for s in segments:
        a, b = s.get('start_frame'), s.get('end_frame')
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= frames:
            raise ValueError('invalid action frame interval')
        if a < previous:
            raise ValueError('action intervals overlap or are out of order')
        if s.get('phase') not in PHASES:
            raise ValueError('unsupported action phase: ' + str(s.get('phase')))
        previous = b

def normalize_manifest(value, base):
    result = []; seen = set()
    for raw in value.get('tasks', []):
        t = dict(raw); ds = str(t['dataset_id']); ep = t['episode_index']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', ds) or ds in ('.', '..'):
            raise ValueError('unsafe dataset_id')
        if type(ep) is not int or ep < 0 or (ds, ep) in seen:
            raise ValueError('invalid or duplicate episode')
        seen.add((ds, ep))
        if type(t['frames']) is not int or t['frames'] < 1:
            raise ValueError('frames must be a positive integer')
        fps = float(t['fps']); offset = float(t.get('video_start_seconds', 0))
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(offset) or offset < 0:
            raise ValueError('invalid fps or video_start_seconds')
        t.update(dataset_id=ds, episode_name=f'episode_{ep:06d}', task_id=f'{ds}_ep{ep:06d}', fps=fps, video_start_seconds=offset)
        for key in ('video_path', 'signals_json', 'annotation_path'):
            if t.get(key):
                p = Path(t[key]); t[key] = str(p if p.is_absolute() else (base / p).resolve())
        t['signal_files'] = [str(Path(p) if Path(p).is_absolute() else (base / p).resolve()) for p in t.get('signal_files', [])]
        selected = t.get('selected_release_indices')
        if selected is not None and (not isinstance(selected, list) or any(type(i) is not int or i < 0 for i in selected) or len(set(selected)) != len(selected)):
            raise ValueError('invalid selected_release_indices')
        if not t.get('video_path') or not t.get('camera'):
            raise ValueError('video_path and camera are required')
        result.append(t)
    if not result:
        raise ValueError('manifest has no tasks; fill inputs/episodes.example.json first')
    return {'schema_version': 1, 'tasks': result}
