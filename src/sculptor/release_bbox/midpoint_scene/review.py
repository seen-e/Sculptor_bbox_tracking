"""Joint target identification and candidate review using the complete release sequence."""
import json
from sculptor.release_bbox.release_scene.contracts import QUALITY, validate_selection, validate_choice, text
from .spatial import scene_images


def validate_review(value, frame_index, scene):
    selection = value['selection']
    validate_selection(selection, {frame_index})
    validate_choice(value['choice'], selection,
                    {c['candidate_id'] for c in scene['boxes']['candidates']},
                    {c['candidate_id'] for c in scene['conveyor']['candidates']})
    if selection['status'] == 'no_suitable_frame' and selection['targets']:
        raise ValueError('unusable current frame must not have accepted targets')
    for row in value['choice']['targets']:
        if row['status'] == 'selected' and row['conveyor_relation'] not in ('on_surface', 'above_surface'):
            raise ValueError('selected target must be on or above the conveyor')


def review_frame(client, context, original, scene, dest, frame_index):
    schema = dict(selection=dict(status='located|uncertain|no_suitable_frame', selected_frame_index=frame_index,
        target_count=1, count_certain=True, targets=[dict(target_id='box_1', appearance='外观', approximate_position='当前帧位置',
        release_identity_evidence='整段释放序列的目标身份依据', visibility='clear|partly_occluded|not_visible')],
        selection_reason='当前帧是否能定位全部目标', uncertainties=[]),
        choice=dict(conveyor=dict(status='located|not_detected|uncertain', candidate_ids=[], reason='传送带依据'),
        targets=[dict(target_id='box_1', status='selected|missing_candidate|ambiguous|poor_quality|not_visible', candidate_id=None,
        conveyor_relation='on_surface|above_surface|outside|uncertain', bbox_quality={k:False for k in QUALITY},
        reason='候选框判断依据', release_identity_evidence='本次操作身份依据')],
        additional_target_suspected=False, additional_target_description=''))
    prompt = '''结合完整释放片段的5 FPS时间序列、当前待定位帧原图及该帧SAM候选框，判断有没有正确的本次操作货箱Bbox。
当前帧由VLM选帧、程序取中间时刻或重选得到，不要假设先前已有正确的箱子身份。先从序列独立识别本次被操作的全部货箱，再逐一在当前帧中匹配候选。
目标允许位于传送带承载面或其上方空间。即使仍被吸盘吸附、尚未脱离，只要悬在传送带上方，就属于有效目标位置，conveyor_relation=above_surface。未看到脱离不是拒绝理由。不要虚构脱离或落地。
已经放在传送带上的旧箱子和背景堆箱不能仅凭位置被选中；须结合整段吸盘与箱子的运动确认操作身份。一次可以操作多个独立箱子，同一箱子的多个面不能当多个箱子。
只选择提供的C候选ID，不自行输出或修改坐标。所有candidate_id和conveyor.candidate_ids必须返回JSON整数，不带C/B前缀，例如C12返回12、B4返回4。选择框须完整覆盖箱体可见部分、边缘贴合、排除邻箱；单个框包含两个箱子不能作为两个独立框。每个目标对应独立候选。SAM分数不是门槛。
空间过滤只排除了明确outside的候选，其余uncertain候选仍需你用时序确认位置。最终selected必须明确为on_surface或above_surface；不能确认就ambiguous，不强行通过。
当前帧看得到目标但缺框用missing_candidate，框偏/切边/混入邻箱用poor_quality，身份不确定用ambiguous，可识别本次目标但它在当前帧不可见用not_visible。
此轮selection描述的只能是当前帧，不要在这里换帧。确实无法辨认本次目标时可用no_suitable_frame、selected_frame_index=null、target_count=null、count_certain=false、targets=[]；这仅表示当前帧不可用，不代表整个序列无帧可选。
当能列出目标时按实际证据输出located或uncertain；selection.targets和choice.targets须逐项对应。不要因为输入候选少就减少目标数。疑似漏目标时如实标记additional_target_suspected。
只返回JSON，中文说明依据，枚举取实际值：
''' + json.dumps(schema, ensure_ascii=False)
    prompt += '\n当前帧号：' + str(frame_index) + '\n空间过滤记录：' + json.dumps(scene['spatial_filter'], ensure_ascii=False)
    for kind in ('boxes', 'conveyor'):
        prompt += '\n' + kind + '候选：' + json.dumps([{k:c[k] for k in ('candidate_id','bbox_xyxy','score')} for c in scene[kind]['candidates']], ensure_ascii=False)
    return client.ask('03_target_review', prompt, list(context) + [('当前待定位帧原图', original)] + scene_images(scene, dest),
                      lambda v: validate_review(v, frame_index, scene))


def reselect_frame(client, context, frame_ids, tried, history):
    available = set(frame_ids) - set(tried)
    def validate(value):
        if value.get('status') not in ('selected', 'no_suitable_frame'):
            raise ValueError('invalid reselection status')
        index = value.get('selected_frame_index')
        if value['status'] == 'selected' and (type(index) is not int or index not in available):
            raise ValueError('reselection must use an untried supplied frame')
        if value['status'] == 'no_suitable_frame' and index is not None:
            raise ValueError('no suitable frame requires null index')
        text(value.get('reason'), 'reselection reason')
    prompt = '''之前当前帧的Bbox定位和最终审核未能完整确认全部本次操作货箱。请查看整个提供的释放时间序列，选择一个尚未尝试、最适合定位所有目标的新帧。
优先货箱在传送带承载面或上方空间、目标边界完整清晰、遮挡较少的帧。仍被吸盘吸住但已经悬在传送带上方同样合适，不要求已脱离，也不要求已落地。
结合序列区分本次箱子与背景/旧箱子。允许多箱；优先能同时看到所有目标的公共帧。不重复选择失败帧，不虚构帧号。
只有提供的序列里剩余帧都无法用于该目标定位，才返回no_suitable_frame；理由说明可见证据。这会交人工审核，不能伪造成功。
返回JSON：{"status":"selected或no_suitable_frame","selected_frame_index":整数或null,"reason":"选择依据或为何没有合适帧"}
''' + '\n允许的未尝试帧：' + str(sorted(available)) + '\n之前尝试摘要：' + json.dumps(history, ensure_ascii=False)
    return client.ask('04_reselect_frame', prompt, context, validate)
