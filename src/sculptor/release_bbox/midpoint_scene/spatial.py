"""Conservative visual spatial filtering; never infer 3D position from image y alone."""
import copy
import json
from pathlib import Path
from sculptor.release_bbox.release_scene.contracts import text
from sculptor.release_bbox.release_scene.visuals import render_candidates
from sculptor.release_bbox.sam_candidates.io import write_json

RELATIONS = ('on_surface', 'above_surface', 'outside', 'uncertain')


def scene_images(scene, dest):
    images = []
    for kind in ('boxes', 'conveyor'):
        folder = Path(dest) / scene[kind]['directory']
        views = scene[kind]['visualizations']
        images += [(kind + ' 编号框', folder / views['boxes']), (kind + ' 编号掩膜', folder / views['masks'])]
        images += [(kind + f' 局部图第{i+1}页', folder / name) for i, name in enumerate(views['crops'])]
    return images


def validate_spatial(value, scene):
    belt = value.get('conveyor', {})
    ids = {c['candidate_id'] for c in scene['conveyor']['candidates']}
    chosen = belt.get('candidate_ids')
    if belt.get('status') not in ('located', 'not_detected', 'uncertain'):
        raise ValueError('invalid conveyor status')
    if not isinstance(chosen, list) or any(type(i) is not int or i not in ids for i in chosen) or len(chosen) != len(set(chosen)):
        raise ValueError('conveyor.candidate_ids must contain distinct INTEGER IDs, not B-prefixed strings; e.g. B4 -> 4. Allowed: '+str(sorted(ids)))
    if (belt['status'] == 'located') != bool(chosen):
        raise ValueError('located conveyor requires candidates')
    text(belt.get('reason'), 'conveyor reason')
    expected = {c['candidate_id'] for c in scene['boxes']['candidates']}
    rows = value.get('boxes')
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError('spatial filter must classify every box candidate')
    if any(type(r.get('candidate_id')) is not int for r in rows) or {r['candidate_id'] for r in rows} != expected:
        raise ValueError('spatial filter candidate coverage mismatch')
    for row in rows:
        if row.get('relation') not in RELATIONS:
            raise ValueError('invalid spatial relation')
        text(row.get('reason'), 'spatial reason')
        if row['relation'] == 'outside' and belt['status'] != 'located':
            raise ValueError('cannot exclude boxes with no reliable conveyor reference')


def filter_scene(client, original, scene, dest):
    schema = dict(conveyor=dict(status='located|not_detected|uncertain', candidate_ids=[], reason='承载面依据'),
                  boxes=[dict(candidate_id=c['candidate_id'], relation='on_surface|above_surface|outside|uncertain', reason='空间依据') for c in scene['boxes']['candidates']])
    prompt = '''先定位当前帧中的伸缩滚筒传送带承载面，再逐一判断每个C货箱候选与传送带的空间关系。这一步只过滤空间位置，不判断本次操作身份。
on_surface：箱子接触或位于传送带承载面；above_surface：箱子悬在传送带承载面上方空间。
仍被吸盘吸住、没有脱离，但已经悬在传送带上方的箱子同样属于above_surface，必须保留。不得要求已经落地或吸盘分离。
outside：有明确视觉证据表明候选处于传送带承载区域和其上方空间之外，例如侧面/后方堆箱、地面。
不能简单按二维y坐标、矩形相交或框中心进行过滤，要考虑透视、承载面延伸方向、遮挡和空间关系；只是与传送带框不相交并不能排除悬空箱子。
无法可靠确定位置就用uncertain，留给下一轮结合释放序列判断。传送带未可靠检测到时，不得标outside。
逐一覆盖所有C候选，不合并或重编号；SAM分数不作为筛除门槛。
编号字段必须是JSON整数，不能带字母或引号：C12写成12，B4写成4。conveyor.candidate_ids示例为[4,10]而不是["B4","B10"]。boxes中candidate_id同样只填整数。用中文解释，仅输出合法JSON。
只返回JSON：
''' + json.dumps(schema, ensure_ascii=False)
    prompt += '\n允许的传送带整数ID：'+str([c['candidate_id'] for c in scene['conveyor']['candidates']])
    prompt += '\n允许的货箱整数ID：'+str([c['candidate_id'] for c in scene['boxes']['candidates']])
    value = client.ask('02_spatial_filter', prompt, [('当前选中帧原图', original)] + scene_images(scene, dest), lambda v: validate_spatial(v, scene))
    write_json(Path(dest) / '02_spatial_filter.json', value)
    excluded = {r['candidate_id'] for r in value['boxes'] if r['relation'] == 'outside'}
    filtered = copy.deepcopy(scene)
    filtered['boxes']['candidates'] = [c for c in scene['boxes']['candidates'] if c['candidate_id'] not in excluded]
    filtered['boxes']['candidate_count'] = len(filtered['boxes']['candidates'])
    # Separate visualizations preserve both original SAM candidates and filtering evidence.
    folder = Path(dest) / scene['boxes']['directory']
    views = folder / 'spatial_filtered'
    views.mkdir(parents=True, exist_ok=True)
    rows = [dict(c, mask_file='../' + c['mask_file']) for c in filtered['boxes']['candidates']]
    visualizations = render_candidates(original, views, rows, 'C')
    filtered['boxes']['visualizations'] = {k: ['spatial_filtered/' + n for n in v] if isinstance(v, list) else 'spatial_filtered/' + v for k, v in visualizations.items()}
    filtered['spatial_filter'] = value
    filtered['excluded_candidate_ids'] = sorted(excluded)
    write_json(Path(dest) / '02_scene_filtered.json', filtered)
    return filtered
