import json
from .contracts import validate_selection


def select_frame(client,frames,context):
    schema=dict(status='located|uncertain|no_suitable_frame',selected_frame_index=None,
        target_count=None,count_certain=False,targets=[dict(target_id='box_1',appearance='外观',
        approximate_position='选中帧中的位置',release_identity_evidence='释放前后证明身份的证据',visibility='clear|partly_occluded|not_visible')],
        selection_reason='选择这张公共帧的原因',uncertainties=[])
    prompt='''观察按时间排列的释放过程，识别这次被吸盘放下的全部货箱，然后选择一张最适合同时定位这些货箱的公共帧。
不要默认每次只释放一个箱子：一次可能同时抓起/释放多个独立纸箱。每个独立箱体分别建立box_1、box_2等身份；同一箱子的不同表面不能算多个箱子，印刷色块不能算独立箱子。
结合整个序列区分本次释放的箱子、已在传送带上的旧箱子和背景堆箱。不要只挑最显眼的一个。
选帧首选时机：目标货箱刚刚与吸盘脱离、即将落到传送带上且仍处于传送带承载面上方的瞬间。优先选能看到吸盘与货箱已经分开、所有本次目标箱体均清晰且遮挡少的公共帧。不能因为更晚的帧里货物已经落稳，就默认选择最后一帧。
按以下优先级在实际提供的帧中选择：
1. 刚脱离吸盘、仍在传送带上方、即将接触承载面的清晰帧。
2. 如果5 FPS采样没有捕获该瞬间，选择最接近它且所有目标可辨认的清晰帧，可以是即将脱离但仍被吸附的帧，也可以是刚接触传送带的帧。不要为了首选时机牺牲目标可见性。
3. 如果整个序列只看到目标仍被吸住，只要能辨认本次操作的目标，仍应选出其中目标最清晰的帧，并说明尚未观察到脱离。没有看见脱离或落地，不等于没有合适帧。
不得虚构采样帧中不存在的脱离、间隙或落地动作；在selection_reason里说明实际看到的吸盘与货箱关系，以及采用首选时机或退而求其次的原因。确有遮挡应如实标注，不可杜撰。
输出每个目标的外观、在所选帧的位置、释放过程证据及可见程度；此轮不输出坐标。
能确认全部目标和数量：status=located、count_certain=true、target_count与targets长度一致。数量/身份不能完全确定但仍能选帧：status=uncertain、count_certain=false，在uncertainties说明。只有没有可辨认的本次目标，或所有帧都无法用于定位时，才返回status=no_suitable_frame、selected_frame_index=null；不能仅以仍被吸附、未看到脱离或未落到传送带为理由拒绝选帧。
请使用中文描述，只返回JSON，示例枚举应选一个值：
'''+json.dumps(schema,ensure_ascii=False)+'\n允许的episode原始帧编号：'+str(list(frames))
    return client.ask('01_frame_selection',prompt,context,lambda v:validate_selection(v,set(frames)))
