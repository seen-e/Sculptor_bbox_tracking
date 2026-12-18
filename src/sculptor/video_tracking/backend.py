import contextlib
import copy
import threading
import time
import uuid
from pathlib import Path
import numpy as np


class SamBackend:
    """One model per process; independent sessions, guarded shared SAM buffers."""
    def __init__(self, config, load_log):
        import sys
        if config.get('sam_source'):
            sys.path.insert(0, config['sam_source'])
        import torch
        self.torch = torch
        self.lock = threading.RLock()
        self.config = config
        model_type = config.get('model_type', 'sam3.1')
        if model_type == 'sam3':
            from sam3.model.sam3_video_predictor import Sam3VideoPredictor
            with Path(load_log).open('w') as log, contextlib.redirect_stdout(log):
                self.predictor = Sam3VideoPredictor(checkpoint_path=config['checkpoint'],
                    strict_state_dict_loading=True, compile=False, async_loading_frames=False)
            return
        if model_type != 'sam3.1':
            raise ValueError('model_type must be sam3 or sam3.1')
        from sam3.model_builder import build_sam3_multiplex_video_predictor
        with Path(load_log).open('w') as log, contextlib.redirect_stdout(log):
            self.predictor = build_sam3_multiplex_video_predictor(
                checkpoint_path=config['checkpoint'], use_fa3=False,
                use_rope_real=config.get('use_rope_real', False),
                multiplex_count=config.get('multiplex_count', 16),
                compile=False, warm_up=False, async_loading_frames=False)
        # Initial builder loads a subset, then the assembled model. Verify the final
        # learned parameters, not the expected intermediate subset warnings.
        state = torch.load(config['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
        state = state.get('model', state)
        remapped = {}
        for key, value in state.items():
            key = key.replace('sam3_model.', 'detector.', 1) if key.startswith('sam3_model.') else key
            key = key.replace('sam2_predictor.', 'tracker.', 1) if key.startswith('sam2_predictor.') else key
            remapped[key] = value
        missing = [k for k, p in self.predictor.model.named_parameters()
                   if k not in remapped or remapped[k].shape != p.shape]
        if missing:
            raise RuntimeError('Checkpoint lacks learned parameters: ' + str(missing[:20]))
        del state, remapped
        self.predictor.model.postprocess_batch_size = 1
        from .compatibility import install_instance_output_fix
        install_instance_output_fix(self.predictor.model)
        self.config = config

    def guarded(self, function, *args, **kwargs):
        # SAM has mutable global buffers. Copy outputs before another session uses them.
        with self.lock, self.torch.inference_mode(), self.torch.autocast('cuda', dtype=self.torch.bfloat16):
            result = function(*args, **kwargs)
            self.torch.cuda.synchronize()
            return copy.deepcopy(result)

    def rows(self, response, indices, fps, target_id, mask_dir=None):
        local = int(response['frame_index'])
        if not 0 <= local < len(indices):
            raise ValueError('SAM returned frame index outside supplied sequence')
        outputs = response['outputs']
        ids = np.asarray(outputs['out_obj_ids']).tolist() if outputs is not None else []
        box = None
        if target_id in ids:
            mask = np.asarray(outputs['out_binary_masks'][ids.index(target_id)]).squeeze().astype(bool)
            ys, xs = np.nonzero(mask)
            if len(xs):
                box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            if mask_dir is not None:
                from PIL import Image
                mask_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype('uint8') * 255).save(mask_dir / f'{indices[local]:08d}.png')
        return dict(local_frame_index=local, frame_index=indices[local], episode_seconds=indices[local] / fps,
                    bbox_xyxy=box, object_id=int(target_id), status='visible' if box is not None else 'not_visible')

    def start_session(self, directory):
        # Upstream base predictor forwards offload_state_to_cpu, but the 3.1
        # multiplex init_state signature does not accept it. Adapt here without
        # altering the vendored model or silently dropping inference arguments.
        state = self.predictor.model.init_state(
            resource_path=directory, offload_video_to_cpu=True, async_loading_frames=False)
        session = str(uuid.uuid4())
        self.predictor._all_inference_states[session] = dict(
            state=state, session_id=session, start_time=time.time(), last_use_time=time.time())
        return session

    def track(self, directory, job, indices, fps, on_row, mask_dir=None):
        session = self.guarded(self.start_session, directory)
        generator = None
        try:
            x1, y1, x2, y2 = job['bbox_xyxy']
            w, h = job['width'], job['height']
            # SAM's bounding_boxes argument is a semantic visual prompt, not an
            # instance box. Corner labels 2/3 initialize the instance tracker.
            # The compatibility adapter keeps predictions on uncached frames.
            prompt = self.guarded(self.predictor.handle_request, dict(
                type='add_prompt', session_id=session, frame_index=0,
                points=[[x1 / w, y1 / h], [x2 / w, y2 / h]],
                point_labels=[2, 3], obj_id=0))
            ids = np.asarray(prompt['outputs']['out_obj_ids']).tolist()
            candidates = []
            for target_id in ids:
                row = self.rows(prompt, indices, fps, target_id)
                if row['bbox_xyxy'] is None:
                    continue
                a, b = job['bbox_xyxy'], row['bbox_xyxy']
                inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
                candidates.append((inter / max(union, 1), int(target_id)))
            if not candidates:
                raise ValueError('SAM seed prompt returned empty mask')
            seed_iou, target_id = max(candidates)
            if seed_iou < self.config['minimum_seed_iou']:
                raise ValueError('SAM seed mask disagrees with seed bbox')
            for other_id in ids:
                if other_id != target_id:
                    self.guarded(self.predictor.handle_request, dict(type='remove_object', session_id=session,
                                 obj_id=int(other_id), frame_index=0, is_user_action=False))
            initial = self.rows(prompt, indices, fps, target_id, mask_dir)
            initial['seed_bbox_iou'] = seed_iou
            on_row(initial)
            generator = self.predictor.handle_stream_request(dict(
                type='propagate_in_video', session_id=session, propagation_direction='forward',
                start_frame_index=0, max_frame_num_to_track=len(indices),
                evict_cached_frame_outputs=True))
            seen = {0}
            while True:
                try:
                    response = self.guarded(next, generator)
                except StopIteration:
                    break
                row = self.rows(response, indices, fps, target_id, mask_dir)
                if row['local_frame_index'] not in seen:
                    on_row(row)
                    seen.add(row['local_frame_index'])
            if seen != set(range(len(indices))):
                raise ValueError(f'Incomplete propagation: {len(seen)}/{len(indices)} frames')
        finally:
            if generator is not None:
                self.guarded(generator.close)
            self.guarded(self.predictor.handle_request, dict(type='close_session', session_id=session,
                                                            run_gc_collect=False, clear_cache_threshold=90))
