"""Bounded frame selection -> localization -> review -> VLM reselection loop."""
import copy
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image
from sculptor.release_bbox.agent.client import Client
from sculptor.release_bbox.release_scene.selection import select_frame
from sculptor.release_bbox.release_scene.segmentation import segment_scene
from sculptor.release_bbox.release_scene.review_status import apply_review_status
from sculptor.release_bbox.midpoint_scene.frames import initial_frame
from sculptor.release_bbox.midpoint_scene.review import reselect_frame
from sculptor.release_bbox.sam_candidates.io import read_json, write_json
from .options import STRATEGY, options
from .localization import localize


def signature(sample, root, config):
    package = Path(__file__).resolve().parents[1]
    files = sorted(p for name in ('release_flow', 'midpoint_scene', 'release_scene',
                                  'sam_candidates', 'agent', 'grid_refinement')
                   for p in (package/name).glob('*.py'))
    engine = hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
    images = [hashlib.sha256((root/f['image']).read_bytes()).hexdigest() for f in sample['frames']]
    return hashlib.sha256(json.dumps(dict(sample=sample, config=config, engine=engine,
                                         images=images), sort_keys=True).encode()).hexdigest()


def process(sample, samples_root, out, config, resume=True, client_class=Client, segmenter=segment_scene):
    from sculptor.release_bbox.agent.conveyor_references import bind_references
    config = bind_references(config, sample.get('camera'))
    config.setdefault('release_scene', {}).setdefault('conveyor_mode',
        'reference_only' if sample.get('camera')=='observation.images.cam0_focus' else 'sam_candidates')
    if sample.get('camera')=='observation.images.cam0_focus':
        config['release_scene'].setdefault('box_score_threshold',0.1)
    mode, localization, maximum = options(config)
    samples_root = Path(samples_root)
    dest = Path(out)/sample['output_name']
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/'result.json'
    sig = signature(sample, samples_root, config)
    if resume and path.exists():
        old = read_json(path)
        if old.get('signature') == sig and old.get('status') not in ('running', 'error'):
            required = [] if old.get('selected_frame_index') is None else [dest/'selected_original.png', dest/'final_overlay.png']
            required += [dest/t['mask_file'] for t in old.get('targets', []) if t.get('mask_file')]
            required += [dest/g['grid_result'] for g in old.get('target_groups', []) if g.get('grid_result')]
            if all(p.is_file() for p in required):
                return old
    result = dict(schema_version=4, strategy=STRATEGY, signature=sig, sample=sample,
        sample_id=f"{sample['dataset_id']}_ep{sample['episode_index']:06d}_release{sample['release_index']:03d}" if 'dataset_id' in sample else sample['output_name'],
        run_id=config.get('run_id'), api_name=config.get('api_name'),
        frame_selection_mode=mode, localization_mode=localization,
        selection_policy=mode+'_then_vlm_reselect', max_frame_attempts=maximum,
        conveyor_mode=config['release_scene']['conveyor_mode'],
        status='running', stage='selection', targets=[], bbox_xyxy=None,
        bbox_mode='independent' if localization=='sam_candidates' else 'group',
        coordinate_system='original_pixels_xyxy', human_verified=False,
        route=localization, attempts=[], api_calls=0, attempt_count=0, tried_frame_indices=[])
    clients = []
    grid_calls = 0

    def save():
        result['api_calls'] = sum(c.calls for c in clients)+grid_calls
        result['attempt_count'] = len(result['attempts'])
        apply_review_status(result)
        if result.get('needs_human_review') and result.get('termination_reason'):
            result['review_reasons'].append(dict(reason=result['termination_reason']))
        write_json(path, result)

    save()
    try:
        if sample['sampling_fps'] != config['context_fps']:
            raise ValueError('context FPS mismatch')
        frames = {f['frame_index']: f for f in sample['frames']}
        if not frames or len(frames) != len(sample['frames']):
            raise ValueError('empty or duplicate input frame indices')
        context = [(f"episode frame={f['frame_index']}, time={f['episode_seconds']:.6f}s", samples_root/f['image'])
                   for f in sorted(frames.values(), key=lambda f:f['frame_index'])]
        selection = None
        if mode == 'vlm':
            selection_dir = dest/'frame_selection'
            selection_dir.mkdir(exist_ok=True)
            client = client_class(config, selection_dir)
            clients.append(client)
            selection = select_frame(client, frames, context)
            write_json(dest/'01_frame_selection.json', selection)
            result['initial_selection'] = selection
            if selection['status'] == 'no_suitable_frame':
                result.update(selection=selection, status='no_suitable_frame', stage='complete',
                              termination_reason='vlm_no_suitable_frame')
                save()
                return result
            index = selection['selected_frame_index']
        else:
            index = initial_frame(sample)
        best = None
        tried = result['tried_frame_indices']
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
                       reason=mode if attempt==0 else 'vlm_reselection', directory=folder.relative_to(dest).as_posix())
            result['attempts'].append(row)
            result['stage'] = 'localization_and_review'
            save()
            assembled, scene, choice = localize(localization, client, context, original, folder, frames[index],
                                                selection, config, client_class, segmenter)
            grid_calls += assembled.get('grid_api_calls', 0)
            row.update(status=assembled['status'], selected_target_count=assembled['selected_target_count'],
                       review_summary=dict(selection=assembled['selection'], choice=choice,
                                           final_review=assembled.get('final_review')))
            for field in ('candidate_counts', 'excluded_candidate_ids'):
                if field in assembled:
                    row[field] = assembled[field]
            candidate = dict(assembled, selected_frame_index=index, episode_seconds=frames[index]['episode_seconds'],
                             width=width, height=height, final_attempt_index=attempt)
            rank = (assembled['status']=='model_accepted', assembled['selected_target_count'],
                    assembled['selection']['status']!='no_suitable_frame')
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
            result['stage'] = 'vlm_reselection'
            save()
            chosen = reselect_frame(client, context, frames, tried, result['attempts'])
            write_json(folder/'04_reselection.json', chosen)
            row['reselection'] = chosen
            if chosen['status'] == 'no_suitable_frame':
                result['termination_reason'] = 'vlm_no_suitable_remaining_frame'
                break
            index = chosen['selected_frame_index']
            # Never reuse the identities/locations of an old frame for the grid path.
            selection = None
        _, accepted, folder, scene = best
        result.update(accepted)
        prefix = folder.relative_to(dest).as_posix()
        for target in result['targets']:
            if target.get('mask_file'):
                target['mask_file'] = prefix+'/'+target['mask_file']
        for group in result.get('target_groups', []):
            if group.get('grid_result'):
                group['grid_result'] = prefix+'/'+group['grid_result']
        if localization == 'sam_candidates':
            final_scene = copy.deepcopy(scene)
            for kind in ('boxes', 'conveyor'):
                final_scene[kind]['directory'] = prefix+'/'+scene[kind]['directory']
            write_json(dest/'02_scene.json', final_scene)
            result['scene_file'] = '02_scene.json'
        write_json(dest/'03_choice.json', read_json(folder/'03_choice.json'))
        for filename in ('selected_original.png', 'final_overlay.png', 'final_with_conveyor.png'):
            shutil.copyfile(folder/filename, dest/filename)
        result['stage'] = 'complete'
        save()
    except Exception as exc:
        result.update(status='error', error=type(exc).__name__+': '+str(exc))
        save()
    return result
