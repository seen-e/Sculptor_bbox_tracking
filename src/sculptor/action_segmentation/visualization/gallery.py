import json, html, sys
from pathlib import Path

def main():
    r = Path(sys.argv[1])
    selection = json.loads((r / 'selection.json').read_text(encoding='utf-8'))
    summaries = []
    sections = []
    for d in selection['datasets']:
        cards = []
        for ep in d['episodes']:
            stem = f"{d['dataset_id']}/episode_{ep:06d}"
            p = r / (stem + '.json')
            image = r / (stem + '.png')
            if not p.exists() or not image.exists():
                raise RuntimeError('Missing ' + stem)
            a = json.loads(p.read_text(encoding='utf-8'))
            segments = a['segments']
            total = segments[-1]['end_frame']
            unknown = sum((s['end_frame'] - s['start_frame'] for s in segments if s['phase'] == 'unknown'))
            summary = {'dataset_id': d['dataset_id'], 'name': d['name'], 'episode': ep, 'frames': total, 'unknown_frames': unknown, 'flags': a['flags'], 'reference_only': a['reference_only']}
            summaries.append(summary)
            flags = html.escape(json.dumps(a['flags'], ensure_ascii=False))
            cards.append(f'''<article><h3>Episode {ep} <small>（编号从 0 开始）</small></h3><p>{total:,} 帧 · 待确认 {unknown / total:.1%} · reference_only={a['reference_only']} · <a href="{stem}.json">标注明细 JSON</a> · <a href="{stem}.png" target="_blank">打开原图</a></p><img loading="lazy" src="{stem}.png" alt="数据集 {d['dataset_id']} episode {ep} 阶段图"><details><summary>异常标记（{len(a['flags'])}）</summary><pre>{flags}</pre></details></article>''')
        sections.append(f'''<section data-search="{html.escape(d['name'])} {d['dataset_id']}"><h2>{d['dataset_id']} · {html.escape(d['name'])}</h2>''' + ''.join(cards) + '</section>')
    total = sum((x['frames'] for x in summaries))
    unknown = sum((x['unknown_frames'] for x in summaries))
    head = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>吸盘压力四阶段随机抽样审核</title><style>body{{margin:0;background:#f3f5f8;color:#223047;font:15px/1.6 system-ui,sans-serif}}header,main{{max-width:1500px;margin:auto;padding:24px}}header{{position:relative}}h1{{font-size:28px}}h2{{font-size:19px;overflow-wrap:anywhere}}small{{font-size:13px;color:#69788c}}section{{background:white;border-radius:12px;margin:20px 0;padding:22px}}article{{border-top:1px solid #e0e5ec;padding:12px 0}}img{{width:100%;height:auto}}input{{padding:12px;width:min(500px,90%);border:1px solid #b9c3d0;border-radius:6px}}a{{color:#1b638f}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}.legend span{{display:inline-block;padding:4px 10px;margin:4px;border-radius:5px}}.note{{color:#59687a}}</style><header><h1>吸盘压力 · 四阶段审核</h1><p>19 个数据集 × 随机 2 个 episode = {len(summaries)} 个样本 · 共 {total:,} 帧 · 待确认 {unknown / total:.1%}</p><p class="note">固定随机种子 {selection['seed']}，每个数据集内不重复抽样。release 表示 suction_on=0；其余阶段按压力平台与过渡识别。当前为默认参数初步结果，灰色表示证据不足，不强行归类。reference_only 样本可能与其他数据来源重叠。</p><div class="legend"><span style="background:#f4ce65">接近 approach</span><span style="background:#ed985e">吸附 adsorption</span><span style="background:#72b6a1">搬运 transport</span><span style="background:#79aee3">释放 release</span><span style="background:#ccc">待确认 unknown</span></div><p><a href="selection.json">抽样清单</a> · <a href="summary.json">结果汇总</a> · <a href="run_config.json">计算参数</a></p><input id="filter" placeholder="按数据集 ID 或名称筛选" aria-label="筛选数据集"></header><main>"""
    (r / 'index.html').write_text(head + ''.join(sections) + "</main><script>document.getElementById('filter').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('section').forEach(s=>s.hidden=!s.dataset.search.toLowerCase().includes(q));});</script></html>", encoding='utf-8')
    (r / 'summary.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'episodes': len(summaries), 'frames': total, 'unknown_frames': unknown}))
if __name__ == '__main__':
    main()
