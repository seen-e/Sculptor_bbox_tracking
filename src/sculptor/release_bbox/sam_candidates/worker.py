"""JSON-lines worker; GPU/import logs go to stderr, never the protocol stream."""
import contextlib
import json
import sys
import tempfile
import traceback
from pathlib import Path
from PIL import Image
import numpy as np
from .io import read_json,write_json
from .render import make_visuals


def generate(backend, settings, request):
    text_prompt=request.get('text_prompt',settings['text_prompt'])
    dest=Path(request['dest']);source=Image.open(request['image']).convert('RGB')
    source.save(dest/'selected_original.png');session=None
    try:
        with tempfile.TemporaryDirectory(prefix='sam_box_proposals_',dir=backend.config['scratch_root']) as folder:
            source.save(Path(folder)/'00000000.jpg',quality=100,subsampling=0)
            session=backend.guarded(backend.start_session,folder)
            response=backend.guarded(backend.predictor.handle_request,dict(type='add_prompt',
                session_id=session,frame_index=0,text=text_prompt))
            output=response['outputs'];objects=[]
            for oid,score,mask in zip(output['out_obj_ids'],output['out_probs'],output['out_binary_masks']):
                mask=np.asarray(mask).squeeze().astype(bool)
                if mask.shape!=(source.height,source.width):raise ValueError('SAM mask is not in original image coordinates')
                ys,xs=np.nonzero(mask)
                if not len(xs):continue
                objects.append(dict(sam_object_id=int(oid),score=float(score),mask=mask,
                    bbox_xyxy=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1],mask_area_pixels=int(mask.sum())))
            objects.sort(key=lambda c:(c['bbox_xyxy'][1],c['bbox_xyxy'][0],-c['score']))
            (dest/'masks').mkdir(exist_ok=True);candidates=[]
            for i,item in enumerate(objects,1):
                mask=item.pop('mask');name=f'masks/candidate_{i:03d}.png'
                Image.fromarray(mask.astype('uint8')*255).save(dest/name)
                candidates.append(dict(candidate_id=i,mask_file=name,**item))
            result=dict(signature=request['signature'],model='SAM 3.1 multiplex',
                text_prompt=text_prompt,detection_threshold=settings['detection_threshold'],
                new_object_threshold=backend.predictor.model.new_det_thresh,
                max_num_objects=settings['max_num_objects'],coordinate_system='original_pixels_xyxy',
                bbox_max_coordinates='exclusive',candidate_count=len(candidates),candidates=candidates)
            make_visuals(dest,candidates)
            write_json(dest/'candidates.json',result)
            return result
    finally:
        if session:backend.guarded(backend.predictor.handle_request,dict(type='close_session',session_id=session,run_gc_collect=settings.get('close_gc_collect',True)))


def main():
    settings=json.loads(sys.argv[1]);protocol=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        if settings.get('sam_source'):sys.path.insert(0,settings['sam_source'])
        from sculptor.video_tracking.backend import SamBackend
        import torch
        torch.set_num_threads(settings.get('torch_num_threads',4))
        config=read_json(settings['backend_config'])
        Path(config['scratch_root']).mkdir(parents=True,exist_ok=True)
        backend=SamBackend(config,Path(settings['log_path']).with_suffix('.load.log'))
        backend.predictor.model.max_num_objects=settings['max_num_objects']
        backend.predictor.model.score_threshold_detection=settings['detection_threshold']
        # A one-image directory uses the video path. Its second admission gate
        # otherwise stays at 0.65 even when detection_threshold is lowered.
        backend.predictor.model.new_det_thresh=settings.get('new_object_threshold',settings['detection_threshold'])
        for line in sys.stdin:
            try:
                request=json.loads(line)
                if 'requests' in request:
                    from .gpu_batch import generate_batch
                    if not 0<len(request['requests'])<=settings.get('batch_size',1):raise ValueError('invalid batch length')
                    result=dict(ok=True,results=generate_batch(backend,settings,request['requests']))
                else:result=dict(ok=True,proposals=generate(backend,settings,request))
            except Exception as exc:
                traceback.print_exc();result=dict(ok=False,error=type(exc).__name__+': '+str(exc))
            protocol.write(json.dumps(result,allow_nan=False)+'\n');protocol.flush()


if __name__=='__main__':main()
