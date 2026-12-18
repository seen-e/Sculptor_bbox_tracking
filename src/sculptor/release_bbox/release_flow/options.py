STRATEGY = 'release_bbox_v3'


def options(config):
    selection = config.get('frame_selection_mode', 'vlm')
    localization = config.get('localization_mode', 'sam_candidates')
    maximum = config.get('max_frame_attempts', 3)
    if selection not in ('vlm', 'midpoint'):
        raise ValueError('frame_selection_mode must be vlm or midpoint')
    if localization not in ('sam_candidates', 'grid_refinement'):
        raise ValueError('localization_mode must be sam_candidates or grid_refinement')
    if type(maximum) is not int or maximum < 1:
        raise ValueError('max_frame_attempts must be a positive integer')
    if config.get('release_scene',{}).get('conveyor_mode','sam_candidates') not in ('sam_candidates','reference_only'):
        raise ValueError('release_scene.conveyor_mode must be sam_candidates or reference_only')
    return selection, localization, maximum
