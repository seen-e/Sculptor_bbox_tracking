import copy
import os
import sys
from pathlib import Path
from .io import read

def load(path):
    path = Path(path).resolve(); c = read(path); base = path.parent
    def reject_secrets(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.lower() in ('api_key', 'token', 'password', 'authorization'):
                    raise ValueError('Use api_key_env; literal credentials must not be stored in pipeline config')
                reject_secrets(item)
        elif isinstance(value, list):
            for item in value:reject_secrets(item)
    reject_secrets(c)
    def resolve(value):
        value = os.path.expandvars(str(value)); p = Path(value).expanduser()
        return str(p if p.is_absolute() else (base / p).resolve())
    for key in ('manifest', 'output_root'):
        c[key] = resolve(c[key])
    for section, keys in [('runtime', ['sam_source', 'sam_python', 'tracking_python']), ('segmentation', ['existing_root']),
                          ('tracking', ['checkpoint']), ('candidate_model', ['checkpoint'])]:
        for key in keys:
            if c.get(section, {}).get(key):
                c[section][key] = resolve(c[section][key])
    c.setdefault('runtime', {}).setdefault('sam_python', sys.executable)
    c['runtime'].setdefault('tracking_python', c['runtime']['sam_python'])
    c.setdefault('segmentation', {}).setdefault('mode', 'existing')
    if c['segmentation']['mode'] not in ('existing', 'signals'):
        raise ValueError('segmentation.mode must be existing or signals')
    if c.get('tracking', {}).get('model_type', 'sam3') not in ('sam3', 'sam3.1'):
        raise ValueError('tracking.model_type must be sam3 or sam3.1')
    if c.get('tracking', {}).get('interval_mode', 'release_context') not in ('release_context', 'seed_window'):
        raise ValueError('tracking.interval_mode must be release_context or seed_window')
    for section in ('release_bbox', 'segmentation'):
        if c.get(section, {}).get('workers', 1) < 1:
            raise ValueError(section + '.workers must be positive')
    return c

def runtime_env(config):
    env = dict(os.environ)
    package_root = str(Path(__file__).resolve().parents[2])
    paths = [package_root]
    if config['runtime'].get('sam_source'):
        paths.append(config['runtime']['sam_source'])
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    return env

def stage_configs(config):
    c = copy.deepcopy(config); root = Path(c['output_root'])
    bbox = c['release_bbox']
    bbox.update(strategy='release_bbox_v3', selection_cache_dir=str(root / 'cache/frame_selection'))
    backend = dict(c['candidate_model'], scratch_root=str(root / 'cache/candidates'))
    # Text-candidate batching currently uses the multiplex SAM3.1 backend.
    if backend.get('model_type', 'sam3.1') != 'sam3.1':
        raise ValueError('candidate_model requires sam3.1; tracking can independently use sam3')
    backend['model_type'] = 'sam3.1'
    settings = bbox.setdefault('sam_candidates', {})
    settings.update(enabled=True, python=c['runtime']['sam_python'], backend_config=str(root / 'run/candidate_backend.json'),
                    log_path=str(root / 'logs/sam_candidates.log'), sam_source=c['runtime'].get('sam_source'))
    tracking = dict(c['tracking'])
    tracking.setdefault('interval_mode', 'release_context')
    tracking.update(manifest=str(root / 'run/episodes.json'), annotation_root=str(root / 'action_segmentation'),
                    bbox_root=str(root / 'release_bbox'), output_root=str(root / 'video_tracking'),
                    scratch_root=str(root / 'cache/tracking'), video_cache=str(root / 'cache/videos'),
                    sam_source=c['runtime'].get('sam_source'))
    return bbox, backend, tracking
