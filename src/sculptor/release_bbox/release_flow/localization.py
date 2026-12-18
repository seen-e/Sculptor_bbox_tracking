"""Independent SAM and group-grid localization, with full-sequence final review."""
import json
import math
from sculptor.release_bbox.release_scene.selection import select_frame
from sculptor.release_bbox.release_scene.contracts import validate_selection, text
from sculptor.release_bbox.release_scene.legacy_workflow import assemble
from sculptor.release_bbox.release_scene.visuals import render_selected
from sculptor.release_bbox.midpoint_scene.spatial import filter_scene
from sculptor.release_bbox.midpoint_scene.review import review_frame
from sculptor.release_bbox.grid_refinement.group import localize_group
from sculptor.release_bbox.sam_candidates.io import write_json


def current_identity(client, context, original, frame):
    class FixedFrameClient:
        def ask(self, name, prompt, images, validate):
            instruction = ('本轮固定当前帧，不允许换帧。时序仅用于识别本次操作的全部箱子；'
                           '描述目标在当前帧的可见性。当前帧不可用则no_suitable_frame，'
                           '不能以其他帧可见代替当前帧可见。当前帧号：'+str(frame['frame_index'])+'\n')
            return client.ask('02_current_identity', instruction+prompt,
                              list(images)+[('固定当前帧', original)], validate)
    return select_frame(FixedFrameClient(), {frame['frame_index']: frame}, context)


def validate_group_review(value, index, proposal):
    validate_selection(value['selection'], {index})
    if value.get('decision') not in ('accept', 'bbox_incorrect', 'target_not_visible', 'uncertain'):
        raise ValueError('invalid group final-review decision')
    text(value.get('reason'), 'final review reason')
    if value['decision'] == 'accept':
        s = value['selection']
        box = proposal.get('bbox_xyxy')
        if not (isinstance(box, list) and len(box) == 4 and
                all(type(v) in (float, int) and math.isfinite(v) for v in box) and
                0 <= box[0] < box[2] <= proposal['width'] and
                0 <= box[1] < box[3] <= proposal['height']):
            raise ValueError('cannot accept an invalid group bbox')
        if (proposal['status'] != 'model_accepted' or s['status'] != 'located' or
                not s['count_certain'] or not s['targets'] or
                any(t['visibility'] == 'not_visible' for t in s['targets']) or
                [t['target_id'] for t in s['targets']] !=
                [t['target_id'] for t in proposal['selection']['targets']]):
            raise ValueError('cannot accept an incomplete or different target group')


def localize(mode, client, context, original, folder, frame, selection, config, client_class, segmenter):
    index = frame['frame_index']
    if mode == 'sam_candidates':
        scene = segmenter(original, folder, config)
        if config['release_scene'].get('conveyor_mode') == 'reference_only':
            from .reference_review import review_with_references
            scene['excluded_candidate_ids'] = []
            scene['spatial_review_mode'] = 'joint_visual_review'
            reviewed = review_with_references(client, context, original, scene, folder, index)
        else:
            scene = filter_scene(client, original, scene, folder)
            reviewed = review_frame(client, context, original, scene, folder, index)
        selection, choice = reviewed['selection'], reviewed['choice']
        assembled = assemble(selection, scene, choice)
        assembled.update(bbox_mode='independent', bbox_xyxy=None, bbox_source='sam_scene_multitarget',
                         candidate_counts={k: scene[k]['candidate_count'] for k in ('boxes', 'conveyor')},
                         excluded_candidate_ids=scene['excluded_candidate_ids'])
        write_json(folder/'03_review.json', reviewed)
    else:
        # Midpoint/reselected frames need identities before the grid engine can locate a group.
        selection = selection or current_identity(client, context, original, frame)
        from PIL import Image
        with Image.open(original) as image:
            width, height = image.size
        assembled = dict(status='unresolved', targets=[], selected_target_count=0,
                         bbox_mode='group', bbox_xyxy=None, bbox_source='group_grid_refinement',
                         selection=selection, width=width, height=height)
        if selection['status'] != 'no_suitable_frame' and selection['targets']:
            localize_group(assembled, selection, original, context, folder, config, client_class)
        if assembled['status'] == 'error':
            raise RuntimeError('grid localization failed: '+assembled.get('error', 'unknown error'))
        scene = dict(conveyor=dict(candidates=[]))
        choice = dict(conveyor=dict(candidate_ids=[]))
        render_selected(original, folder, assembled, scene, choice)
        schema = dict(decision='accept|bbox_incorrect|target_not_visible|uncertain',
                      selection=selection, reason='基于整个释放序列和当前帧的审核依据')
        prompt = ('最终审核本次释放的全部目标箱子的联合框。结合整个释放时间序列、当前原图和框图，'
                  '独立确认当前帧中的目标身份和完整性。仍被吸盘吸住但悬在传送带上方也有效。'
                  '不能选背景或旧箱子。一个框应覆盖全部本次目标的可见部分，不含吸盘或非目标邻箱；'
                  '允许同次目标之间的间隙。框不对用bbox_incorrect，不要混同为target_not_visible；'
                  '当前帧目标不可见用target_not_visible。不可用当前帧在selection中返回no_suitable_frame，'
                  '其余selection字段遵循原选帧结构，目标ID保持不变。accept只允许所有目标可辨认且框正确。'
                  '本轮不换帧不修改坐标，只返回JSON：'+json.dumps(schema, ensure_ascii=False)+
                  '\n当前帧号：'+str(index)+'\n定位结果：'+json.dumps(assembled, ensure_ascii=False))
        verdict = client.ask('04_group_final_review', prompt,
                             list(context)+[('当前原图', original), ('当前联合框', folder/'final_overlay.png')],
                             lambda v: validate_group_review(v, index, assembled))
        write_json(folder/'04_group_final_review.json', verdict)
        selection = verdict['selection']
        if verdict['decision'] != 'accept':
            assembled.update(status='unresolved', selected_target_count=0, all_identified_targets_selected=False,
                             candidate_bbox_xyxy=assembled.get('bbox_xyxy') or assembled.get('candidate_bbox_xyxy'),
                             bbox_xyxy=None, group_bbox_xyxy=None)
            for group in assembled.get('target_groups', []):
                group.update(status='unresolved', bbox_xyxy=None)
        assembled['final_review'] = verdict
    write_json(folder/'03_choice.json', choice)
    render_selected(original, folder, assembled, scene, choice)
    assembled['selection'] = selection
    return assembled, scene, choice
