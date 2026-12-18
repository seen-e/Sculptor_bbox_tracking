"""Decode requested episode frames once and reuse them for both directions."""
import os
import shutil
import subprocess
from pathlib import Path
from PIL import Image

def decode_indices(task, indices, directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    ascending = sorted(set(indices))
    if not ascending:
        return {}
    first = ascending[0]
    expression = '+'.join('eq(n\\,%d)' % (i-first) for i in ascending)
    script = directory / 'select.filter'
    script.write_text('select=' + expression, encoding='utf-8')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-threads', '1',
        '-ss', f"{task['video_start_seconds'] + first/task['fps']:.12f}",
        '-i', task['resolved_video_path'], '-filter_script:v', str(script),
        '-frames:v', str(len(ascending)), '-vsync', '0', '-q:v', '1', '-threads', '1',
        '-start_number', '0', str(directory / '%08d.jpg')], check=True, capture_output=True)
    files = sorted(directory.glob('*.jpg'))
    if len(files) != len(ascending):
        raise ValueError('Decoded frame count does not match the requested episode frames')
    with Image.open(files[0]) as im:
        if im.size != (task['seed_width'], task['seed_height']):
            raise ValueError('video resolution differs from bbox seed')
    return {index: str(file) for index, file in zip(ascending, files)}

def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)

def prepare_frames(task, indices, directory):
    """SAM sees propagation-order JPEGs; 00000000 is always the seed."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    cache = dict(task.get('frame_cache', {}))
    missing = [i for i in indices if i not in cache]
    if missing:
        cache.update(decode_indices(task, missing, directory / 'decoded'))
    for local, original in enumerate(indices):
        link_or_copy(cache[original], directory / f'{local:08d}.jpg')
    return str(directory)
