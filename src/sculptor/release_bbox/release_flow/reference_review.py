"""Joint box identity and conveyor-space review, with no conveyor SAM candidates."""
import json
from pathlib import Path
from sculptor.release_bbox.release_scene.contracts import QUALITY,validate_selection,validate_choice


def validate_reference_review(value, frame_index, scene):
    selection=value['selection'];choice=value['choice']
    validate_selection(selection,{frame_index})
    validate_choice(choice,selection,{c['candidate_id'] for c in scene['boxes']['candidates']},set(),conveyor_visual_only=True)
    if selection['status']=='no_suitable_frame' and selection['targets']:
        raise ValueError('unusable frame cannot have targets')
    for row in choice['targets']:
        if row['status']=='selected' and (row['conveyor_relation'] not in ('on_surface','above_surface') or choice['conveyor']['status']!='located'):
            raise ValueError('selected target requires visible conveyor spatial evidence and on/above relation')


def review_with_references(client,context,original,scene,dest,frame_index):
    schema=dict(selection=dict(status='located|uncertain|no_suitable_frame',selected_frame_index=frame_index,
        target_count=1,count_certain=True,targets=[dict(target_id='box_1',appearance='外观',approximate_position='当前帧位置',release_identity_evidence='整段释放序列中的身份依据',visibility='clear|partly_occluded|not_visible')],selection_reason='当前帧能否定位目标',uncertainties=[]),
        choice=dict(conveyor=dict(status='located|not_detected|uncertain',candidate_ids=[],source='current_frame_visual',reason='当前画面中传送带的位置及视觉证据'),
        targets=[dict(target_id='box_1',status='selected|missing_candidate|ambiguous|poor_quality|not_visible',candidate_id=None,conveyor_relation='on_surface|above_surface|outside|uncertain',bbox_quality={k:False for k in QUALITY},reason='框与空间关系判断依据',release_identity_evidence='本次目标身份依据')],additional_target_suspected=False,additional_target_description=''))
    prompt='''结合当前释放片段按时间排列的原图序列、当前选中帧原图和该帧箱子候选图，选择本次操作的全部货箱。
本轮没有当前帧的传送带SAM候选，不会提供B编号。先利用传送带参考示例认识滚筒承载面，再从当前原图判断当前传送带的位置、透视和可见区域。参考图不是当前帧，不能照搬它的位置、箱子或编号。
conveyor.status=located表示有足够当前画面证据定位传送带；不可见用not_detected，无法可靠确定用uncertain。candidate_ids必须始终为[]，source固定为current_frame_visual；不要虚构传送带候选ID。
结合完整序列确认本次搬运身份，排除背景堆箱、传送带上的旧箱子；允许一次搬运多个独立箱子，每个目标分别选框。同一箱子的不同面不能重复计数。
目标允许位于传送带承载面或上方空间，仍被吸盘吸附但悬在传送带上方同样有效。不要求已脱离、已落稳，不虚构脱离。上方指真实空间关系，不能仅按图像y坐标、矩形相交或框中心判断。
只选择当前图中C编号候选，candidate_id返回JSON整数。框要完整覆盖目标可见部分、边缘贴合、排除邻箱；SAM分数不是通过门槛。不能自行生成或改动坐标。
最终selected要求conveyor.status=located，conveyor_relation明确为on_surface或above_surface，且所有bbox_quality检查通过。不能确认位置或身份时用ambiguous，不强行选。
当前帧目标可见但缺少候选用missing_candidate；框不准用poor_quality；目标在当前帧不可见用not_visible。均可触发后续重新选帧。本轮不换帧。
确实无法辨认本次目标时，selection.status=no_suitable_frame、selected_frame_index=null、target_count=null、count_certain=false、targets=[]，choice.targets=[]。不能因候选少就缩减目标数；疑似漏目标则additional_target_suspected=true。
只输出JSON，中文简述可见证据，不输出推理过程。枚举只选实际值：
'''+json.dumps(schema,ensure_ascii=False)
    prompt+='\n当前帧号：'+str(frame_index)+'\n箱子候选：'+json.dumps([{k:c[k] for k in ('candidate_id','bbox_xyxy','score')} for c in scene['boxes']['candidates']],ensure_ascii=False)
    folder=Path(dest)/scene['boxes']['directory'];views=scene['boxes']['visualizations']
    images=list(context)+[('当前待定位帧原图',original),('boxes 编号框',folder/views['boxes']),('boxes 编号掩膜',folder/views['masks'])]
    images += [('boxes 局部图第'+str(i+1)+'页',folder/name) for i,name in enumerate(views['crops'])]
    return client.ask('03_target_review',prompt,images,lambda value:validate_reference_review(value,frame_index,scene))
