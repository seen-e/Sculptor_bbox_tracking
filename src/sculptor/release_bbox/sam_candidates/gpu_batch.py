"""Batched 3.1 grounding with the existing single-image output adapter.

Capture input immediately before grounding (without evaluating it), batch the
detector, then replay each prediction through unchanged tracking/postprocessing.
All detector mutation stays inside one worker process's serial batch executor.
"""
import copy
import time
import traceback
from pathlib import Path


class CapturedInput(Exception):
    pass


def generate_batch(backend, settings, requests):
    import torch
    from sam3.model.data_misc import FindStage
    from sam3.model.sam3_multiplex_detector_utils import nms_masks
    from .worker import generate
    detector = backend.predictor.model.detector
    native = detector.forward_video_grounding_multigpu
    captured = []
    valid = []
    results = [None] * len(requests)
    started = time.monotonic()

    def capture(**kw):
        bb = kw['backbone_out']
        captured.append(dict(
            frame=bb['img_batch_all_stages'].tensors[0].detach().clone().cpu(),
            text={k:v.detach().clone() for k,v in bb.items() if k.startswith('language_')},
            find=copy.deepcopy(kw['find_inputs'][0]),
            geo=copy.deepcopy(kw['geometric_prompt']),
            nms={k:kw[k] for k in ('run_nms','nms_prob_thresh','nms_iou_thresh','nms_use_iom')}))
        raise CapturedInput()

    try:
        detector.forward_video_grounding_multigpu = capture
        for i, request in enumerate(requests):
            before = len(captured)
            try:
                generate(backend, dict(settings, close_gc_collect=False), request)
                raise RuntimeError('grounding input was not captured')
            except CapturedInput:
                if len(captured) != before+1:
                    raise RuntimeError('unexpected grounding invocation count')
                valid.append(i)
            except Exception as exc:
                del captured[before:]
                results[i] = dict(ok=False,error=type(exc).__name__+': '+str(exc))
        if not valid:
            return results
        unique = {}
        images = []
        image_ids = []
        for i, cap in zip(valid,captured):
            # Image paths are unique per release; boxes and conveyor share one.
            key = str(Path(requests[i]['image']).resolve())
            if key not in unique:
                unique[key]=len(images);images.append(cap['frame'])
            elif not torch.equal(images[unique[key]], cap['frame']):
                raise ValueError('image changed during batch preparation')
            image_ids.append(unique[key])
        torch.cuda.synchronize()
        compute_start=time.monotonic()
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            frames=torch.stack(images).to(device='cuda',dtype=torch.float32)
            bb=detector.backbone.forward_image(frames)
            bb.update(language_features=torch.cat([c['text']['language_features'] for c in captured],dim=1),
                      language_mask=torch.cat([c['text']['language_mask'] for c in captured],dim=0))
            offsets=[];offset=0
            for cap in captured:
                offsets.append(int(cap['find'].text_ids.item())+offset)
                offset+=cap['text']['language_mask'].shape[0]
            find=FindStage(img_ids=torch.tensor(image_ids,device='cuda'),text_ids=torch.tensor(offsets,device='cuda'),
                input_boxes=None,input_boxes_mask=None,input_boxes_label=None,input_points=None,input_points_mask=None)
            geo=detector._batch_geometric_prompts_from_list([c['geo'] for c in captured])
            raw=detector.forward_grounding(backbone_out=bb,find_input=find,find_target=None,geometric_prompt=geo)
            for j,cap in enumerate(captured):
                n=cap['nms']
                if n['run_nms']:
                    keep=nms_masks(pred_probs=raw['pred_logits'][j].squeeze(-1).sigmoid(),pred_masks=raw['pred_masks'][j],
                        prob_threshold=n['nms_prob_thresh'],iou_threshold=n['nms_iou_thresh'],nms_use_iom=n['nms_use_iom'],
                        do_compile=getattr(detector,'compile_model',False),running_in_prod=getattr(detector,'running_in_prod',False))
                    raw['pred_logits'][j,:,0]-=1e4*(~keep).float()
            outputs=[]
            features=raw['prev_encoder_out']['backbone_out']
            for j,img in enumerate(image_ids):
                value={k:raw[k][j:j+1] for k in ('pred_logits','pred_boxes','pred_boxes_xyxy','pred_masks')}
                value['pred_object_ids']=detector._get_dummy_object_ids(value['pred_logits'])
                for source,prefix in [('interactive','interactive'),('sam2_backbone_out','sam2')]:
                    feat=features[source]
                    for k in range(3):
                        value[f'{prefix}_backbone_fpn_{k}']=feat['backbone_fpn'][k].tensors[img:img+1].to(torch.bfloat16)
                    value[prefix+'_backbone_pos_enc']=[p[img:img+1] if p.shape[0]>1 else p for p in feat['vision_pos_enc']]
                outputs.append(value)
            torch.cuda.synchronize()
            compute_seconds=time.monotonic()-compute_start
            for j,i in enumerate(valid):
                calls=[]
                def replay(**kw):
                    calls.append(1)
                    return outputs[j],kw['backbone_out']
                detector.forward_video_grounding_multigpu=replay
                try:
                    proposals=generate(backend,settings,requests[i])
                    if len(calls)!=1:raise RuntimeError('unexpected grounding replay count')
                    results[i]=dict(ok=True,proposals=proposals)
                except Exception as exc:
                    traceback.print_exc()
                    results[i]=dict(ok=False,error=type(exc).__name__+': '+str(exc))
        print('SAM_BATCH',dict(queries=len(requests),images=len(images),compute_seconds=round(compute_seconds,3),
            total_seconds=round(time.monotonic()-started,3),successful=sum(r.get('ok',False) for r in results)),flush=True)
        return results
    finally:
        detector.forward_video_grounding_multigpu=native
