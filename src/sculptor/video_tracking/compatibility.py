"""Narrow compatibility fixes for the installed SAM 3.1 interaction API."""
import types


def merge_instance_masks(model, inference_state, frame_idx, refined_obj_id_to_mask=None):
    """Keep new instance predictions even before a VG cache exists for the frame.

    Upstream _build_sam2_output returns {} early for an uncached frame, discarding
    the supplied masks. This affects both the first point/box interaction and
    subsequent instance-only propagation. Do not alter masks or visibility.
    """
    result = inference_state['cached_frame_outputs'].get(frame_idx, {}).copy()
    if refined_obj_id_to_mask is not None:
        for object_id, mask in refined_obj_id_to_mask.items():
            if mask is None:
                raise ValueError('Refined instance mask must not be None')
            result[object_id] = mask
    return result


def install_instance_output_fix(model):
    if not callable(getattr(model, '_build_sam2_output', None)):
        raise RuntimeError('Unsupported SAM version: instance output merge API missing')
    model._build_sam2_output = types.MethodType(merge_instance_masks, model)
