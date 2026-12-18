import json
from pathlib import Path
from sculptor.release_bbox.agent.geometry import legal_box
from .io import write_json

CHECKS = ('correct_target', 'complete_visible_box', 'excludes_other_objects', 'tight_enough')
REASONS = ('none', 'target_missing', 'partial_box', 'merged_objects', 'poor_fit',
           'ambiguous', 'multiple_targets')


def validate_decision(value, ids):
    if value.get('decision') not in ('accept', 'fallback'):
        raise ValueError('decision must be accept or fallback')
    candidate_id=value.get('candidate_id')
    if candidate_id is not None and (type(candidate_id) is not int or candidate_id not in ids):
        raise ValueError('candidate_id must be a supplied integer ID or null')
    count=value.get('released_target_count')
    if count is not None and (type(count) is not int or count<1):
        raise ValueError('released_target_count must be positive integer or null')
    checks=value.get('quality_checks', {})
    if any(type(checks.get(k)) is not bool for k in CHECKS):
        raise ValueError('all four quality checks must be booleans')
    for k in ('reason', 'release_identity_evidence'):
        if not isinstance(value.get(k), str) or not value[k].strip():
            raise ValueError(k+' requires nonempty evidence')
    if value.get('rejection_reason') not in REASONS:
        raise ValueError('invalid rejection_reason')
    if value['decision']=='accept':
        if candidate_id is None or count!=1 or not all(checks.values()) or value['rejection_reason']!='none':
            raise ValueError('accept requires one target, a candidate ID, all quality checks true and no rejection')
    elif value['rejection_reason']=='none':
        raise ValueError('fallback requires rejection_reason')


def evaluate(client, original, context, selection, dest, config, provider=None):
    """An optional acceleration branch: any failure explicitly falls back."""
    dest=Path(dest)
    try:
        if provider is None:
            from .provider import propose
            provider=propose
        proposals=provider(original, dest/'sam_candidates', config['sam_candidates'])
        from PIL import Image
        with Image.open(original) as source:w,h=source.size
        candidates=proposals['candidates']; ids=set()
        for candidate in candidates:
            i=candidate['candidate_id']
            if type(i) is not int or i<1 or i in ids:raise ValueError('invalid/duplicate SAM candidate ID')
            ids.add(i);legal_box(candidate['bbox_xyxy'],w,h)
        if not candidates:
            decision=dict(decision='fallback', candidate_id=None, rejection_reason='no_candidates',
                          reason='SAM did not return any nonempty box masks')
        else:
            template=dict(decision='accept|fallback',candidate_id=None,released_target_count=None,
                          quality_checks={k:False for k in CHECKS},rejection_reason='none',
                          reason='用中文说明候选框质量与选择/回退依据',release_identity_evidence='释放序列中的身份依据')
            prompt='''请检查SAM候选框，判断能否直接作为本次释放货箱的最终Bbox。你只选候选编号，不预测或修改坐标。
输入依次为5 FPS释放上下文、第一轮选中帧原图、同帧候选编号框、编号掩膜、候选放大图。各图候选编号一致。
目标是此次被吸盘放下的货箱，允许选中帧时吸盘已经脱离。先检查释放序列，再核实第一轮描述，描述不一定正确。
逐项判断：correct_target=是本次操作的箱子；complete_visible_box=框完整包含箱体所有可见部分，不只一个表面、不切边；excludes_other_objects=没有把邻箱、吸盘或大块背景当作目标；tight_enough=四边贴合箱体可见部分，不能因为选对了箱子就忽略框的质量。
只有确定本次释放一个箱子、候选身份正确且四项质量都满意时 decision=accept。只返回该候选编号。
漏检、只框住部分、合并邻箱、边界不贴合、无法区分、不能确认质量，均 decision=fallback，交给后续网格定位，禁止勉强选最接近的候选。
如果同次释放多个箱子，本轮单候选接口不能完整表达，必须fallback并写multiple_targets，即使某个候选是其中一个正确箱子也不能accept。
released_target_count填写判断的本次释放箱子数量，无法判断为null。fallback允许candidate_id为被检查但不满意的编号，或null。
rejection_reason只能是none/target_missing/partial_box/merged_objects/poor_fit/ambiguous/multiple_targets；仅accept用none。
SAM分数只代表检测分数，不代表目标身份或框合格。用中文填写原因和证据，只返回完整JSON：
'''+json.dumps(template,ensure_ascii=False)
            prompt+='\n第一轮信息：'+json.dumps(selection,ensure_ascii=False)
            prompt+='\n候选列表：'+json.dumps([{k:c[k] for k in ('candidate_id','bbox_xyxy','score')} for c in candidates],ensure_ascii=False)
            images=list(context)+[('selected_original',Path(original))]
            images += [(label,dest/'sam_candidates'/file) for label,file in (
                ('numbered_candidate_boxes','candidates_boxes.png'),('numbered_candidate_masks','candidates_masks.png'),
                ('individual_candidate_crops','candidate_crops.png'))]
            decision=client.ask('01b_sam_choice',prompt,images,lambda v:validate_decision(v,ids))
        outcome=dict(decision=decision['decision'],candidate_count=len(candidates),assessment=decision,
                     proposals_file='sam_candidates/candidates.json',bbox_xyxy=None)
        if decision['decision']=='accept':
            candidate=next(c for c in candidates if c['candidate_id']==decision['candidate_id'])
            outcome.update(bbox_xyxy=candidate['bbox_xyxy'],candidate_id=candidate['candidate_id'],
                           mask_file='sam_candidates/'+candidate['mask_file'],sam_score=candidate['score'])
    except Exception as exc:
        outcome=dict(decision='fallback',bbox_xyxy=None,assessment=dict(decision='fallback',
            rejection_reason='branch_error',reason=type(exc).__name__+': '+str(exc)))
    write_json(dest/'sam_candidate_decision.json',outcome)
    return outcome
