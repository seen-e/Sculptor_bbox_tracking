import json
from pathlib import Path
from .contracts import QUALITY,validate_choice


def choose_targets(client,selection,scene,context,original,dest):
    schema=dict(conveyor=dict(status='located|not_detected|uncertain',candidate_ids=[],reason='传送带承载区域的依据'),
        targets=[dict(target_id=t['target_id'],status='selected|missing_candidate|ambiguous|poor_quality|not_visible',
            candidate_id=None,conveyor_relation='above_surface|on_surface|outside|uncertain',
            bbox_quality={k:False for k in QUALITY},reason='匹配或未解决的原因',release_identity_evidence='释放过程证据') for t in selection['targets']],
        additional_target_suspected=False,additional_target_description='')
    prompt='''这是第三轮：从SAM提供的候选中选出本次释放的全部货箱Bbox，不自行生成/修改坐标。
输入包括：5 FPS释放过程、第一轮选中帧原图、箱子候选C编号框/掩膜/局部图，以及传送带候选B编号框/掩膜/局部图。同一类别的编号在所有图中一致，C与B是两个独立编号空间。
先从B候选辨认伸缩滚筒传送带/承载面。允许多个B候选共同描述传送带，不能把箱子、地面或墙壁选成传送带；没有可信候选就明确说明。
再对第一轮每个target_id分别选择C候选。传送带是空间参照：优先查看承载区域上方或与其接触的箱子，但不能简单用图像y坐标判断上下，也不能仅凭位于传送带上就认为是本次释放的目标。必须结合吸盘释放前后序列，排除背景和此前已放下的箱子。
每个独立箱子要对应独立候选，不能把两个相邻箱子合成一个框，不能把同一候选重复分给两个目标。一次多箱释放时，逐个匹配，不能遗漏不显眼的箱子。
selected须身份正确，框完整包含箱体可见部分、排除邻箱且边缘贴合。只框住箱子一个面、明显切边或混入邻箱应poor_quality。缺少对应候选用missing_candidate。候选之间无法区分用ambiguous。选中帧看不见目标用not_visible。允许部分目标成功、部分未解决，不得强制凑齐。
SAM分数不作为硬门槛，低分候选也可以选。第一轮身份也可能有误：如发现额外被释放箱子但第一轮未列出，设置additional_target_suspected=true并描述，不能默默忽略或冒用现有target_id。
所有第一轮target_id必须在targets里各出现一次。candidate_id只返回数字（例如C12对应12，B2对应2）。missing_candidate/not_visible用null。只输出以下JSON结构并用中文描述原因：
'''+json.dumps(schema,ensure_ascii=False)
    prompt+='\n第一轮完整结果：'+json.dumps(selection,ensure_ascii=False)
    for kind in ('boxes','conveyor'):
        prompt+='\n'+kind+' 候选：'+json.dumps([{k:c[k] for k in ('candidate_id','bbox_xyxy','score')} for c in scene[kind]['candidates']],ensure_ascii=False)
    images=list(context)+[('第一轮选中帧，干净原图',Path(original))]
    for kind in ('boxes','conveyor'):
        folder=Path(dest)/scene[kind]['directory']
        views=scene[kind]['visualizations']
        images.extend([(kind+' 全部编号框',folder/views['boxes']),(kind+' 编号掩膜',folder/views['masks'])])
        images.extend((kind+f' 候选局部第{i+1}页',folder/name) for i,name in enumerate(views['crops']))
    return client.ask('03_target_choice',prompt,images,lambda v:validate_choice(v,selection,
        {c['candidate_id'] for c in scene['boxes']['candidates']},{c['candidate_id'] for c in scene['conveyor']['candidates']}))
