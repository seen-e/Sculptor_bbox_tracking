import html,json
from pathlib import Path

def render(out):
    out=Path(out);results=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('*/result.json'))]
    labels={'model_verified':'模型验证通过（未人工验收）','max_refinement_reached':'达到迭代上限，未确认','needs_review':'需要复查','no_suitable_frame':'没有合适帧','coarse_uncertain':'粗定位不确定','target_unresolved':'目标未确认','error':'执行错误','running':'进行中'}
    cards=[]
    for r in results:
        folder=r['sample_id'];parts=[]
        for filename,title in [('selected_original.png','选中原图'),('coarse_grid.png','粗网格'),('coarse_overlay.png','粗框'),('final_overlay.png','最终候选框')]:
            if (out/folder/filename).exists():parts.append(f'<figure><img src="{folder}/{filename}"><figcaption>{title}</figcaption></figure>')
        history=[]
        for item in r.get('history',[]):
            i=item['iteration'];grid=f'{folder}/refine_{i:02d}_grid.png'
            history.append(f'<details><summary>迭代 {i}：{html.escape(item["response"]["action"])}</summary><img style="max-width:640px;width:100%" src="{grid}"><pre>{html.escape(json.dumps(item,ensure_ascii=False,indent=2))}</pre></details>')
        details={k:r.get(k) for k in ['selected_frame_index','episode_seconds','bbox_xyxy','selection','verification','api_calls','error']}
        cards.append(f'<section><h2>{html.escape(folder)}</h2><b>{labels.get(r["status"],r["status"])}</b><div class="images">'+''.join(parts)+'</div><pre>'+html.escape(json.dumps(details,ensure_ascii=False,indent=2))+'</pre>'+''.join(history)+'</section>')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>VLM 网格定位试验</title><style>body{font:16px system-ui;margin:24px;background:#eef2f6}section{background:white;margin:20px 0;padding:18px}.images{display:flex;flex-wrap:wrap}figure{margin:8px;width:280px}figure img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}b{color:#8b4400}</style><h1>释放片段 · VLM 多轮网格定位</h1><p>模型验证不等于人工验收。达到上限和未确认结果保留为候选框，不作为最终有效标签。</p>'+''.join(cards),encoding='utf-8')
