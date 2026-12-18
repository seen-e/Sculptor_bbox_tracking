"""Add the exact midpoint image to an existing 5 FPS release sample."""
from pathlib import Path
from .frames import midpoint_index


def ensure_midpoint(sample, episode_root, task):
    import cv2
    from sculptor.release_bbox.data.video import read_frame
    index = midpoint_index(sample['start_frame'], sample['end_frame'])
    if not any(f['frame_index'] == index for f in sample['frames']):
        relative = Path(sample['output_name'])/f'frame_{index:06d}.png'
        file = Path(episode_root)/relative
        file.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(file), read_frame(task, index)):
            raise IOError('cannot save midpoint frame')
        sample['frames'].append(dict(frame_index=index,episode_seconds=index/task['fps'],image=relative.as_posix()))
        sample['frames'].sort(key=lambda f:f['frame_index'])
    sample['midpoint_frame_index'] = index
    return sample
