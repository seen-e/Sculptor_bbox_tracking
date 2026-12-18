"""Validate target identity, cardinality and candidate references without guessing."""
QUALITY=('complete_visible_box','excludes_neighbor_boxes','tight_enough')


def text(value,name):
    if not isinstance(value,str) or not value.strip():raise ValueError(name+' must be nonempty text')


def validate_selection(value,frame_ids):
    if value.get('status') not in ('located','uncertain','no_suitable_frame'):raise ValueError('invalid selection status')
    if type(value.get('count_certain')) is not bool:raise ValueError('count_certain must be boolean')
    targets=value.get('targets')
    if not isinstance(targets,list):raise ValueError('targets must be a list')
    frame=value.get('selected_frame_index');count=value.get('target_count')
    if value['status']=='no_suitable_frame':
        if frame is not None:raise ValueError('no_suitable_frame requires null frame')
    elif type(frame) is not int or frame not in frame_ids:raise ValueError('selected frame not supplied')
    if count is not None and (type(count) is not int or count<1):raise ValueError('invalid target_count')
    if value['count_certain'] and (count is None or count!=len(targets)):raise ValueError('certain target count must match target list')
    if value['status']=='located' and (not targets or not value['count_certain']):raise ValueError('located requires certain target identities/count')
    if value['status']!='no_suitable_frame' and not targets:raise ValueError('selected frame requires at least one target')
    ids=set()
    for target in targets:
        tid=target.get('target_id');text(tid,'target_id')
        if tid in ids:raise ValueError('duplicate target ID')
        ids.add(tid)
        for key in ('appearance','approximate_position','release_identity_evidence'):text(target.get(key),key)
        if target.get('visibility') not in ('clear','partly_occluded','not_visible'):raise ValueError('invalid visibility')
    text(value.get('selection_reason'),'selection_reason')
    if not isinstance(value.get('uncertainties'),list) or any(not isinstance(s,str) for s in value['uncertainties']):raise ValueError('uncertainties must be string list')


def validate_choice(value,selection,box_ids,belt_ids,*,conveyor_visual_only=False):
    conveyor=value.get('conveyor',{})
    if conveyor.get('status') not in ('located','not_detected','uncertain'):raise ValueError('invalid conveyor status')
    chosen=conveyor.get('candidate_ids')
    if not isinstance(chosen,list) or any(type(i) is not int or i not in belt_ids for i in chosen):raise ValueError('invalid conveyor IDs')
    if len(chosen)!=len(set(chosen)):raise ValueError('duplicate conveyor ID')
    if conveyor_visual_only:
        if chosen or conveyor.get('source')!='current_frame_visual':raise ValueError('visual conveyor review requires empty candidate_ids and current_frame_visual source')
    elif (conveyor['status']=='located')!=bool(chosen):raise ValueError('only located conveyor has nonempty IDs')
    text(conveyor.get('reason'),'conveyor reason')
    if type(value.get('additional_target_suspected')) is not bool:raise ValueError('additional_target_suspected must be boolean')
    if not isinstance(value.get('additional_target_description'),str):raise ValueError('missing additional target description')
    expected={t['target_id'] for t in selection['targets']};rows=value.get('targets')
    if not isinstance(rows,list) or len(rows)!=len(expected) or {r.get('target_id') for r in rows}!=expected:
        raise ValueError('third round must cover every first-round target exactly once')
    used=set()
    for row in rows:
        status=row.get('status');cid=row.get('candidate_id')
        if status not in ('selected','missing_candidate','ambiguous','poor_quality','not_visible'):raise ValueError('invalid target status')
        if cid is not None and (type(cid) is not int or cid not in box_ids):raise ValueError('invalid box candidate ID')
        quality=row.get('bbox_quality',{})
        if any(type(quality.get(k)) is not bool for k in QUALITY):raise ValueError('bbox quality checks must be booleans')
        if status=='selected':
            if cid is None or cid in used:raise ValueError('each selected target needs a distinct candidate')
            if not all(quality[k] for k in QUALITY):raise ValueError('selected requires all quality checks true')
            used.add(cid)
        if status in ('missing_candidate','not_visible') and cid is not None:raise ValueError('missing/not visible target requires null candidate')
        if row.get('conveyor_relation') not in ('above_surface','on_surface','outside','uncertain'):raise ValueError('invalid conveyor relation')
        if status=='selected' and row['conveyor_relation']=='outside':raise ValueError('candidate outside operation surface requires review, not selection')
        for k in ('reason','release_identity_evidence'):text(row.get(k),k)
