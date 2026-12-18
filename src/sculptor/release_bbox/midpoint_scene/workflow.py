"""Midpoint SAM -> spatial filter -> sequence review -> bounded frame reselection."""
import copy
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image
from sculptor.release_bbox.agent.client import Client
from sculptor.release_bbox.release_scene.segmentation import segment_scene
from sculptor.release_bbox.release_scene.legacy_workflow import assemble
from sculptor.release_bbox.release_scene.review_status import apply_review_status
from sculptor.release_bbox.release_scene.visuals import render_selected
from sculptor.release_bbox.sam_candidates.io import read_json, write_json
from .frames import initial_frame
from .spatial import filter_scene
from .review import review_frame, reselect_frame

STRATEGY = 'sam_scene_midpoint_v2'


def signature(sample, root, config):
    package = Path(__file__).resolve().parents[1]
    files = sorted({p for name in ('midpoint_scene', 'release_scene', 'sam_candidates', 'agent') for p in (package/name).glob('*.py')})
    engine = hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
    images = [hashlib.sha256((root/f['image']).read_bytes()).hexdigest() for f in sample['frames']]
    return hashlib.sha256(json.dumps(dict(sample=sample, config=config, engine=engine, images=images),sort_keys=True).encode()).hexdigest()


def process(sample, samples_root, out, config, resume=True, client_class=Client, segmenter=segment_scene):
    samples_root = Path(samples_root)
    dest = Path(out)/sample['output_name']
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/'result.json'
    sig = signature(sample, samples_root, config)
    if resume and path.exists():
        old = read_json(path)
        if old.get('signature') == sig and old.get('status') not in ('running', 'error'):
            required = [dest/'selected_original.png', dest/'final_overlay.png']
            required += [dest/t['mask_file'] for t in old.get('targets',[]) if t.get('mask_file')]
            if all(p.is_file() for p in required):
                return old
    result = dict(schema_version=3, strategy=STRATEGY, signature=sig, sample=sample,
        sample_id=f"{sample['dataset_id']}_ep{sample['episode_index']:06d}_release{sample['release_index']:03d}" if 'dataset_id' in sample else sample['output_name'],
        run_id=config.get('run_id'), api_name=config.get('api_name'), selection_policy='midpoint_then_reselect_v2',
        status='running', stage='midpoint', targets=[], bbox_xyxy=None, bbox_mode='independent',
        bbox_source='sam_scene_multitarget', coordinate_system='original_pixels_xyxy', human_verified=False,
        route='midpoint_scene', attempts=[], api_calls=0)
    clients = []
    def save():
        result['api_calls'] = sum(c.calls for c in clients)
        apply_review_status(result)
        if result.get('needs_human_review') and result.get('termination_reason'):
            result['review_reasons'].append(dict(reason=result['termination_reason']))
        write_json(path, result)
    save()
    best = None
    try:
        maximum = config.get('midpoint_scene', {}).get('max_frame_attempts', 3)
        if type(maximum) is not int or maximum < 1:
            raise ValueError('max_frame_attempts must be a positive integer')
        if sample['sampling_fps'] != config['context_fps']:
            raise ValueError('context FPS mismatch')
        frames = {f['frame_index']:f for f in sample['frames']}
        if len(frames) != len(sample['frames']):
            raise ValueError('duplicate input frame indices')
        context = [(f"episode frame={f['frame_index']}, time={f['episode_seconds']:.6f}s", samples_root/f['image']) for f in sorted(frames.values(),key=lambda f:f['frame_index'])]
        index = initial_frame(sample)
        tried = []
        for attempt in range(maximum):
            folder = dest/'attempts'/f'attempt_{attempt:03d}'
            folder.mkdir(parents=True, exist_ok=True)
            client = client_class(config, folder)
            clients.append(client)
            tried.append(index)
            original = folder/'selected_original.png'
            with Image.open(samples_root/frames[index]['image']) as image:
                image.convert('RGB').save(original)
                width, height = image.size
            row = dict(attempt_index=attempt, frame_index=index, episode_seconds=frames[index]['episode_seconds'],
                       reason='midpoint' if attempt==0 else 'vlm_reselection', directory=str(folder.relative_to(dest)))
            result['attempts'].append(row)
            result['stage'] = 'segmentation'
            save()
            scene = segmenter(original, folder, config)
            result['stage'] = 'spatial_filter'
            save()
            scene = filter_scene(client, original, scene, folder)
            row['candidate_counts'] = {kind:scene[kind]['candidate_count'] for kind in ('boxes','conveyor')}
            row['excluded_candidate_ids'] = scene['excluded_candidate_ids']
            result['stage'] = 'review'
            save()
            reviewed = review_frame(client, context, original, scene, folder, index)
            selection, choice = reviewed['selection'], reviewed['choice']
            write_json(folder/'03_review.json', reviewed)
            write_json(folder/'03_choice.json', choice)
            assembled = assemble(selection, scene, choice)
            row.update(status=assembled['status'], selected_target_count=assembled['selected_target_count'],
                       review_summary=dict(selection=selection, choice=choice))
            render_selected(original, folder, assembled, scene, choice)
            candidate = dict(**assembled, selection=selection, selected_frame_index=index,
                episode_seconds=frames[index]['episode_seconds'], width=width, height=height,
                candidate_counts=row['candidate_counts'], final_attempt_index=attempt)
            rank = (assembled['status']=='model_accepted', assembled['selected_target_count'], selection['status']!='no_suitable_frame')
            if best is None or rank > best[0]:
                best = (rank, candidate, folder, scene)
            if assembled['status'] == 'model_accepted':
                result['termination_reason'] = 'all_targets_located'
                break
            if not set(frames)-set(tried):
                result['termination_reason'] = 'sampled_frames_exhausted'
                break
            if attempt+1 >= maximum:
                result['termination_reason'] = 'max_frame_attempts_reached'
                break
            result['stage'] = 'reselection'
            save()
            chosen = reselect_frame(client, context, frames, tried, result['attempts'])
            write_json(folder/'04_reselection.json', chosen)
            row['reselection'] = chosen
            if chosen['status'] == 'no_suitable_frame':
                result['termination_reason'] = 'vlm_no_suitable_remaining_frame'
                break
            index = chosen['selected_frame_index']
        _, accepted, folder, scene = best
        result.update(accepted)
        prefix = folder.relative_to(dest).as_posix()
        for target in result['targets']:
            if target.get('mask_file'):
                target['mask_file'] = prefix+'/'+target['mask_file']
        final_scene = copy.deepcopy(scene)
        for kind in ('boxes','conveyor'):
            final_scene[kind]['directory'] = prefix+'/'+scene[kind]['directory']
        write_json(dest/'02_scene.json', final_scene)
        write_json(dest/'03_choice.json', read_json(folder/'03_choice.json'))
        for filename in ('selected_original.png','final_overlay.png','final_with_conveyor.png'):
            shutil.copyfile(folder/filename, dest/filename)
        result['scene_file'] = '02_scene.json'
        result['stage'] = 'complete'
        result['attempt_count'] = len(tried)
        result['tried_frame_indices'] = tried
        save()
    except Exception as exc:
        result.update(status='error', error=type(exc).__name__+': '+str(exc))
        save()
    return result
