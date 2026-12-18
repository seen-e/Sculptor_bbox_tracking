"""Scene entry with explicit legacy compatibility and configurable release flow."""
from sculptor.release_bbox.agent.client import Client
from .segmentation import segment_scene
from .legacy_workflow import assemble


def process(sample, samples_root, out, config, resume=True, client_class=Client, segmenter=segment_scene):
    strategy = config.get('strategy', 'sam_scene_midpoint_v2')
    if strategy == 'release_bbox_v3':
        from sculptor.release_bbox.release_flow.workflow import process as run
    elif strategy in ('group_grid_v1', 'sam_candidates_then_grid_v1', 'crop_directional_v5', 'sam_scene_legacy_v1'):
        from .legacy_workflow import process as run
    elif strategy in ('sam_scene_midpoint_v2', 'sam_scene_three_round_v1'):
        from sculptor.release_bbox.midpoint_scene.workflow import process as run
    else:
        raise ValueError('Unknown scene strategy: '+str(strategy))
    return run(sample, samples_root, out, config, resume, client_class=client_class, segmenter=segmenter)
