"""Camera-scoped visual conveyor examples, independent of current candidate IDs."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = {'01_frame_selection', '02_spatial_filter', '03_target_review', '04_reselect_frame'}


def bind_references(config, camera):
    result = copy.deepcopy(config)
    result.pop('_conveyor_reference_images', None)
    settings = result.get('conveyor_references', {})
    if not settings.get('enabled', True) or camera != 'observation.images.cam0_focus':
        return result
    manifest = Path(settings.get('manifest', 'assets/conveyor_references/focus_v1/manifest.json'))
    if not manifest.is_absolute():
        manifest = ROOT / manifest
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if data['camera'] != camera:
        raise ValueError('Conveyor reference camera mismatch')
    limit = settings.get('max_images', 4)
    if type(limit) is not int or not 1 <= limit <= 4:
        raise ValueError('conveyor_references.max_images must be 1..4')
    rows = []
    for ref in data['references'][:limit]:
        path = (manifest.parent / ref['image']).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != ref['sha256']:
            raise ValueError('Conveyor reference image checksum mismatch: '+ref['id'])
        rows.append(dict(file=str(path), sha256=digest,
            label='传送带参考示例 '+ref['id']+'（不是当前片段）：左边原图，右边青色区域是滚筒传送带可见承载面。'+ref['description']))
    if not rows:
        raise ValueError('Empty conveyor reference bank')
    result['_conveyor_reference_images'] = rows
    return result


def add_references(config, name, prompt, images):
    refs = config.get('_conveyor_reference_images', [])
    if name not in STAGES or not refs:
        return prompt, images
    instruction = ('当前待分析图像来自 focus 相机（observation.images.cam0_focus）。'
        '最前面的'+str(len(refs))+'张图仅为其他片段的传送带外观参考：每张左侧是原图，右侧青色掩膜标示滚筒传送带可见承载面。'
        '这些参考用于认识传送带，不属于当前时间序列，不提供当前目标身份、帧号或候选编号；不能照搬其位置、形状、箱子或遮挡。'
        '后续图像才是当前片段。请根据当前画面的透视与实际空间关系判断；传送带上方不等于图像坐标的上方。'
        '参考掩膜仅是示例可见区域，不保证覆盖整个传送带；当前传送带被遮挡或无法确认时应如实返回不确定。\n\n')
    return instruction + prompt, [(r['label'], Path(r['file'])) for r in refs] + list(images)
