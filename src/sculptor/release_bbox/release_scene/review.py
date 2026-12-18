"""Portable, offline review of all three rounds and independent targets."""
import html
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw
from sculptor.release_bbox.sam_candidates.io import read_json,write_json
from sculptor.release_bbox.sam_candidates.render import font
from .review_status import apply_review_status


def render(out):
    out=Path(out);manifest=read_json(out/'input_manifest.json');cards=[];results=[]
    sheet=Image.new('RGB',(1280,320*((len(manifest['samples'])+3)//4)),'#17212e')
    def esc(s):return html.escape(str(s))
    for i,row in enumerate(manifest['samples']):
        directory=out/row['release_directory'];r=apply_review_status(read_json(directory/'result.json'));results.append(dict(r,sample_id=row['sample_id'],result=row['release_directory']+'/result.json'))
        rel=row['release_directory']
        def picture(file,label):
            if not (directory/file).is_file():return ''
            return f'<figure><a href="{esc(rel+"/"+file)}" target="_blank"><img loading="lazy" src="{esc(rel+"/"+file)}"></a><figcaption>{esc(label)}</figcaption></figure>'
        selection=r.get('selection',{});scene=read_json(directory/'02_scene.json') if (directory/'02_scene.json').exists() else {}
        context=''.join(picture('context/'+Path(f['image']).name,f"{f['episode_seconds']:.2f}s · frame {f['frame_index']}") for f in row['sample']['frames'])
        panels=picture('selected_original.png',f"第一轮选帧 {r.get('selected_frame_index')} / {r.get('episode_seconds')}s")
        panels+=picture('final_overlay.png','最终结果：独立货箱 Bbox')+picture('final_with_conveyor.png','最终结果：传送带参考与货箱')
        if r.get('bbox_mode')=='group':
            panels=picture('selected_original.png','共用第一轮所选帧')+picture('group/initial_bbox.png','联合大框：网格粗定位')+picture('final_overlay.png','联合大框：最终结果')
            if not r.get('bbox_xyxy'):panels+=picture('group/final_overlay.png','联合大框：最新候选，尚未通过')
        for target in r.get('targets',[]):
            if target.get('grid_result'):
                grid_dir=Path(target['grid_result']).parent.as_posix()
                panels+=picture(grid_dir+'/initial_bbox.png',target['target_id']+' 网格粗框')
                panels+=picture(grid_dir+'/final_overlay.png',target['target_id']+' 网格最终框')
        sam=''
        for kind,label in [('boxes','货箱'),('conveyor','传送带')]:
            data=scene.get(kind,{})
            for key in ('boxes','masks'):
                name=data.get('visualizations',{}).get(key)
                if name:sam+=picture(data['directory']+'/'+name,f"第二轮 {label} · {data['candidate_count']} 个候选 · {key}")
            for name in data.get('visualizations',{}).get('crops',[]):sam+=picture(data['directory']+'/'+name,label+'候选局部图')
        rows=r.get('targets',[])
        if r.get('bbox_mode')=='group':rows=[dict(g,target_id=' + '.join(g['target_ids'])) for g in r.get('target_groups',[])]
        targets=''.join('<tr>'+''.join('<td>'+esc(t.get(k,''))+'</td>' for k in ('target_id','status','candidate_id','bbox_xyxy','conveyor_relation','reason'))+'</tr>' for t in rows)
        detail='03_choice.json' if r.get('bbox_mode')!='group' else 'group/result.json'
        detail_link=f'<a href="{esc(rel)}/{detail}">定位过程 JSON</a>' if (directory/detail).exists() else ''
        review_label='待人工审核' if r['needs_human_review'] else '模型已完成（非人工确认）'
        cards.append(f'''<article id="{i+1}"><h2>{i+1}. {esc(row['sample_id'])}</h2><p>状态：{esc(r['status'])} · {review_label} · 第一轮识别 {len(selection.get('targets',[]))} 箱 · 最终选中 {r.get('selected_target_count',0)} 箱</p><p class="error">{esc(r.get('error',''))}</p><div class="views">{panels}</div><table><tr><th>目标</th><th>状态</th><th>候选</th><th>原图 xyxy</th><th>传送带关系</th><th>理由</th></tr>{targets}</table><details><summary>第一轮返回：数量、身份与选帧依据</summary><pre>{esc(__import__('json').dumps(selection,ensure_ascii=False,indent=2))}</pre></details><details><summary>第二轮：货箱和传送带全部候选</summary><div class="views">{sam}</div></details><details><summary>释放序列（5 FPS）</summary><div class="context">{context}</div></details><p><a href="{esc(rel)}/result.json">完整结果 JSON</a> · {detail_link}</p></article>''')
        preview=directory/'final_overlay.png'
        if not preview.exists():preview=directory/'selected_original.png'
        x=i%4*320;y=i//4*320
        if preview.exists():
            with Image.open(preview) as im:im=im.convert('RGB');im.thumbnail((310,265));sheet.paste(im,(x+(320-im.width)//2,y+45))
        d=ImageDraw.Draw(sheet);d.text((x+5,y+3),f"{i+1}. {row['sample_id'].split('_ep')[0]}",font=font(14),fill='white');d.text((x+5,y+22),f"{r['status']} / {r.get('selected_target_count',0)} boxes",font=font(14),fill='white')
    summary=dict(samples=len(results),statuses=dict(Counter(r['status'] for r in results)),identified_targets=sum(len(r.get('selection',{}).get('targets',[])) for r in results),selected_targets=sum(r.get('selected_target_count',0) for r in results),multi_target_samples=sum(len(r.get('selection',{}).get('targets',[]))>1 for r in results),conveyor_located=sum(r.get('conveyor',{}).get('status')=='located' for r in results),human_verified=False)
    pending=[dict(sample_id=r['sample_id'],result=r['result'],review_status=r['review_status'],review_reasons=r['review_reasons']) for r in results if r['needs_human_review']]
    summary['pending_human_review_count']=len(pending)
    write_json(out/'pending_human_review.json',pending)
    write_json(out/'results.json',results);write_json(out/'review_summary.json',summary);sheet.save(out/'contact_sheet.jpg')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>释放片段 · 多箱定位实验</title><style>body{margin:24px;background:#101824;color:#e3eaf3;font:16px/1.5 system-ui}a{color:#82cfff}article{background:#1b293b;border-radius:12px;padding:20px;margin:24px 0}h1,h2{line-height:1.3}.views{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;width:calc(33% - 12px);min-width:230px}img{width:100%;height:auto}figcaption{font-size:14px}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{padding:8px;border:1px solid #4a5b70;text-align:left;overflow-wrap:anywhere}pre{white-space:pre-wrap}details{margin:16px 0}.context{display:flex;overflow-x:auto;gap:12px}.context figure{min-width:240px}.error{color:#ff9f9f}</style><h1>释放目标定位：选帧 → SAM 箱子和传送带 → VLM 选框</h1><p>两种方案共用第一轮；SAM 方案分箱输出，旧网格方案以一个大框包住全部目标。具体策略见各项 JSON 的 strategy：三轮 SAM 分箱定位、旧网格联合大框定位。model_accepted 是模型自检通过，不代表人工准确率；未通过细化的候选框保留在候选字段。</p>'''
    page+='<pre>'+esc(__import__('json').dumps(summary,ensure_ascii=False,indent=2))+'</pre><nav>'+' · '.join(f'<a href="#{j+1}">{j+1}</a>' for j in range(len(results)))+'</nav>'+''.join(cards)+'</html>'
    (out/'index.html').write_text(page,encoding='utf-8');print(summary,flush=True)



