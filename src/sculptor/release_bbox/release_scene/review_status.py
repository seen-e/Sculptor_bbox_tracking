"""Human-review routing is separate from execution and model acceptance status."""


def apply_review_status(result):
    status=result.get('status')
    terminal=status!='running'
    needed=terminal and status!='model_accepted'
    reasons=[]
    if needed:
        selection=result.get('selection',{})
        if status=='error':reasons.append(dict(reason='execution_error',stage=result.get('stage')))
        if status=='no_suitable_frame':reasons.append(dict(reason='no_suitable_frame'))
        if selection.get('status')=='uncertain' or selection.get('count_certain') is False:
            reasons.append(dict(reason='target_identity_or_count_uncertain'))
        if result.get('additional_target_suspected'):reasons.append(dict(reason='additional_target_suspected'))
        rows={t['target_id']:t for t in result.get('targets',[])}
        if result.get('bbox_mode')!='group':
            for target in selection.get('targets',[]):
                row=rows.get(target['target_id'],{})
                if row.get('status')!='selected':
                    reasons.append(dict(target_id=target['target_id'],reason=row.get('status','annotation_incomplete')))
        if not reasons:reasons.append(dict(reason=result.get('group_status',status or 'annotation_incomplete')))
    result.update(needs_human_review=needed,review_status='pending_processing' if not terminal else 'pending_human_review' if needed else 'not_required',review_reasons=reasons)
    if result.get('bbox_mode')!='group':
        for row in result.get('targets',[]):
            row['needs_human_review']=terminal and row.get('status')!='selected'
    return result
