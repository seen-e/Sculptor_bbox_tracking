from .backend import SamBackend
import numpy as np

class NativeDirectionBackend(SamBackend):
    def rows(self,response,indices,fps,target_id,mask_dir=None):
        row=super().rows(response,indices,fps,target_id,mask_dir)
        outputs=response['outputs']
        row['all_output_object_ids']=np.asarray(outputs['out_obj_ids']).tolist() if outputs else []
        row['all_output_boxes_xywh']=np.asarray(outputs['out_boxes_xywh']).tolist() if outputs else []
        return row

    def track(self, directory, job, indices, fps, on_row, mask_dir=None, reverse=False):
        seed_local = indices.index(job['seed_frame'])
        assert seed_local == (len(indices)-1 if reverse else 0)
        session = self.guarded(self.start_session, directory)
        generator = None
        try:
            x1, y1, x2, y2 = job['bbox_xyxy']
            w, h = job['width'], job['height']
            # Use the verified SAM 3.1 box API (normalized xywh). It may yield more
            # than one mask; select by seed IoU once, remove others, then freeze ID.
            prompt = self.guarded(self.predictor.handle_request, dict(
                type='add_prompt', session_id=session, frame_index=seed_local,
                bounding_boxes=[[x1 / w, y1 / h, (x2-x1) / w, (y2-y1) / h]], bounding_box_labels=[1]))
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
                                 obj_id=int(other_id), frame_index=seed_local, is_user_action=False))
            initial = self.rows(prompt, indices, fps, target_id, mask_dir)
            initial['seed_bbox_iou'] = seed_iou
            on_row(initial)
            generator = self.predictor.handle_stream_request(dict(
                type='propagate_in_video', session_id=session, propagation_direction='backward' if reverse else 'forward',
                start_frame_index=seed_local, max_frame_num_to_track=len(indices),
                evict_cached_frame_outputs=True))
            seen = {seed_local}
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
