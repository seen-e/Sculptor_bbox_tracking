"""Episode-relative frame selection; release end boundaries are exclusive."""
def midpoint_index(start, end):
    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        raise ValueError('invalid release frame interval')
    return min(end - 1, (start + end) // 2)


def initial_frame(sample):
    frames = {f['frame_index']: f for f in sample['frames']}
    if not frames:
        raise ValueError('release has no input frames')
    if 'start_frame' in sample and 'end_frame' in sample:
        index = midpoint_index(sample['start_frame'], sample['end_frame'])
        if index not in frames:
            raise ValueError('exact midpoint frame missing; prepare sample with midpoint_frame first')
        return index
    # Existing standalone experiments may lack interval boundaries.
    center = (min(f['episode_seconds'] for f in frames.values()) + max(f['episode_seconds'] for f in frames.values())) / 2
    return min(frames, key=lambda i: (abs(frames[i]['episode_seconds'] - center), i))
