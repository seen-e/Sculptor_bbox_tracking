"""Random completed-release video review using exact tracked source frames."""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import cv2
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def render(case, output):
    episode, result = case.pop('_episode'), case.pop('_result')
    rows = sorted(result['frames'], key=lambda row: row['frame_index'])
    assert rows and len({row['frame_index'] for row in rows}) == len(rows)
    seed = result['seed']
    fps = float(episode['fps'])
    first, last = rows[0]['frame_index'], rows[-1]['frame_index']
    assert seed['seed_frame'] in {row['frame_index'] for row in rows}
    camera = cv2.VideoCapture(episode['resolved_video_path'])
    if not camera.isOpened():
        raise RuntimeError('video cannot be opened: '+episode['resolved_video_path'])
    source_start = round(float(episode.get('video_start_seconds', 0))*fps)
    camera.set(cv2.CAP_PROP_POS_FRAMES, source_start+first)
    media = output/'media'
    media.mkdir(exist_ok=True)
    dest = media/(case['sample_id']+'.mp4')
    command = ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
               '-s','640x576','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-threads','2',
               '-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    palette = [(70,230,90),(255,190,60),(210,90,255),(80,200,255)]
    identities = {t['target_id']: i for i,t in enumerate(seed['targets'])}
    tracked = {row['frame_index']: row for row in rows}
    positions = [row['frame_index'] for row in rows]
    next_index = {frame: positions[i+1] if i+1 < len(positions) else last+1 for i,frame in enumerate(positions)}
    missing = 0
    try:
        for frame in range(first,last+1):
            ok, image = camera.read()
            if not ok:
                raise RuntimeError(f'cannot decode source frame {frame}')
            if frame not in tracked:
                continue
            row = tracked[frame]
            h,w = image.shape[:2]
            assert (w,h)==(seed['width'],seed['height']), 'image / bbox dimensions disagree'
            panel = np.full((576,640,3),20,np.uint8)
            panel[:512,64:576] = cv2.resize(image,(512,512),interpolation=cv2.INTER_LINEAR)
            visible = 0
            for target in row['targets']:
                box = target.get('bbox_xyxy')
                if box is None:
                    continue
                assert all(math.isfinite(x) for x in box) and 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h
                color = palette[identities[target['target_id']]%len(palette)]
                x1,y1,x2,y2 = [round(box[0]*512/w)+64,round(box[1]*512/h),round(box[2]*512/w)+64,round(box[3]*512/h)]
                cv2.rectangle(panel,(x1,y1),(x2,y2),color,2)
                cv2.putText(panel,target['target_id'],(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                visible += 1
            if visible < len(identities):
                missing += 1
            label = 'SEED' if frame==seed['seed_frame'] else 'REVERSE TRACK' if frame<seed['seed_frame'] else 'FORWARD TRACK'
            cv2.putText(panel,f'{frame/fps:.3f}s | frame {frame} | {label}',(12,537),cv2.FONT_HERSHEY_SIMPLEX,.53,(240,240,240),1,cv2.LINE_AA)
            cv2.putText(panel,f'Bboxes: {visible}/{len(identities)}' + ('  NO BOX OUTPUT' if visible<len(identities) else ''),(12,562),cv2.FONT_HERSHEY_SIMPLEX,.50,(90,140,255) if visible<len(identities) else (180,230,180),1,cv2.LINE_AA)
            if frame==seed['seed_frame']:
                cv2.rectangle(panel,(64,0),(575,511),(30,220,255),3)
                cv2.imwrite(str(media/(case['sample_id']+'.jpg')),panel)
            # Hold the exact annotated source image until the next sampled instant.
            # Never put a sampled bbox on a different moving source frame.
            raw = panel.tobytes()
            for _ in range(next_index[frame]-frame):
                process.stdin.write(raw)
        process.stdin.close()
        error = process.stderr.read().decode(errors='replace')
        code = process.wait()
        if code:
            raise RuntimeError('ffmpeg: '+error)
    finally:
        camera.release()
        if process.poll() is None:
            process.kill()
            process.wait()
    case.update(video='media/'+dest.name,poster='media/'+case['sample_id']+'.jpg',
                start_seconds=first/fps,end_seconds=(last+1)/fps,seed_seconds=seed['seed_frame']/fps,
                seed_offset=(seed['seed_frame']-first)/fps,sampled_frames=len(rows),
                frames_with_missing_boxes=missing,target_count=len(identities),
                duration_seconds=(last-first+1)/fps)
    return case


PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SAM 追踪 · 随机20条</title>
<style>body{margin:0;background:#101722;color:#e6edf5;font:15px system-ui}header{padding:16px 24px;border-bottom:1px solid #344252}h1{font-size:21px;margin:0 0 8px}header p{margin:0;color:#a9b8cb;font-size:13px}main{display:grid;grid-template-columns:300px 1fr;height:calc(100vh - 98px)}aside{overflow:auto;border-right:1px solid #344252;padding:8px}button{background:#243349;color:inherit;border:1px solid #435770;border-radius:6px;padding:9px;cursor:pointer}aside button{display:block;text-align:left;width:100%;margin-bottom:6px;line-height:1.6}aside button.active{background:#28547b;border-color:#69b9ff}section{overflow:auto;padding:18px;text-align:center}h2{font-size:18px;margin:0 0 12px}video{display:block;width:min(640px,100%);max-height:68vh;background:#000;margin:auto}nav{display:flex;gap:9px;justify-content:center;margin:14px}#info{color:#aebed0;font-size:13px}#bar{width:min(640px,100%);height:18px;position:relative;background:#245a7c;margin:10px auto;cursor:pointer}#after{position:absolute;right:0;top:0;height:100%;background:#376d43}#seed{position:absolute;top:-3px;height:24px;width:3px;background:#ffe06b}#playhead{position:absolute;top:0;height:100%;width:2px;background:white}@media(max-width:760px){main{grid-template-columns:180px 1fr}section{padding:8px}aside{font-size:12px}}</style>
<header><h1>SAM 追踪 · 随机 20 条</h1><p>从本次已执行完成的释放片段中随机抽取。按原时间顺序播放；蓝色为种子帧之前的倒放追踪结果，绿色为之后的追踪结果，黄色标记种子帧。无框表示模型未输出框，不等于货物实际消失。</p></header>
<main><aside id="list"></aside><section><h2 id="title"></h2><video id="video" controls playsinline preload="metadata"></video><div id="bar"><div id="after"></div><div id="seed"></div><div id="playhead"></div></div><nav><button id="prev">上一条</button><button id="jump">跳到种子帧</button><button id="next">下一条</button><select id="speed"><option value="0.5">0.5倍</option><option value="1" selected>1倍</option><option value="2">2倍</option></select></nav><p id="info"></p></section></main>
<script>const DATA=__DATA__;const cases=DATA.cases;let index=0;const v=document.getElementById('video');const list=document.getElementById('list');
cases.forEach((c,i)=>{const b=document.createElement('button');b.textContent=`${i+1}. ${c.dataset_id} / ep${String(c.episode_index).padStart(6,'0')} / release${String(c.release_index).padStart(3,'0')}`;b.onclick=()=>show(i);list.appendChild(b)});
function show(i){index=Math.max(0,Math.min(cases.length-1,i));const c=cases[index];v.pause();v.src=c.video;v.poster=c.poster;v.playbackRate=Number(document.getElementById('speed').value);document.getElementById('title').textContent=`${index+1} / ${cases.length} · ${c.dataset_id} / episode_${String(c.episode_index).padStart(6,'0')} / release_${String(c.release_index).padStart(3,'0')}`;document.getElementById('info').textContent=`原视频 ${c.start_seconds.toFixed(2)}–${c.end_seconds.toFixed(2)} 秒 · 种子 ${c.seed_seconds.toFixed(2)} 秒 · ${c.target_count} 个目标 · ${c.sampled_frames} 个采样帧，${c.frames_with_missing_boxes} 帧未输出全部目标框`;const pos=c.seed_offset/c.duration_seconds*100;document.getElementById('seed').style.left=pos+'%';document.getElementById('after').style.width=(100-pos)+'%';[...list.children].forEach((b,j)=>b.classList.toggle('active',j===index));document.getElementById('prev').disabled=index===0;document.getElementById('next').disabled=index===cases.length-1;history.replaceState(null,'','#'+c.sample_id)}
document.getElementById('prev').onclick=()=>show(index-1);document.getElementById('next').onclick=()=>show(index+1);document.getElementById('jump').onclick=()=>{v.currentTime=cases[index].seed_offset;v.pause()};document.getElementById('bar').onclick=e=>{const r=e.currentTarget.getBoundingClientRect();v.currentTime=Math.max(0,Math.min(.999,(e.clientX-r.left)/r.width))*cases[index].duration_seconds};document.getElementById('speed').onchange=e=>v.playbackRate=Number(e.target.value);v.ontimeupdate=()=>document.getElementById('playhead').style.left=(v.currentTime/cases[index].duration_seconds*100)+'%';const initial=cases.findIndex(c=>'#'+c.sample_id===location.hash);show(initial<0?0:initial);
</script></html>'''


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--count',type=int,default=20)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    plan=read(args.state/'plan.json')
    result_root=Path(read(args.state/'config.json')['output_root'])
    complete={}
    for log in args.state.glob('model_*_events.jsonl'):
        for line in log.read_text(encoding='utf-8').splitlines():
            try:event=json.loads(line)
            except ValueError:continue
            complete[event['sample_id']]=event['status']=='complete'
    population=[]
    for ep in plan['episodes']:
        for job in ep['jobs']:
            if complete.get(job['sample_id']):
                population.append((ep,job))
    seed=args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    selected=random.Random(seed).sample(population,args.count)
    cases=[]
    for ep,job in selected:
        path=result_root/ep['dataset_id']/ep['episode_name']/f"release_{job['release_index']:03d}"/'result.json'
        result=read(path)
        assert result['status']=='complete'
        cases.append(dict(sample_id=job['sample_id'],dataset_id=ep['dataset_id'],episode_index=ep['episode_index'],
                          release_index=job['release_index'],source_result=str(path),
                          source_result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),_episode=ep,_result=result))
    manifest=dict(random_seed=seed,population_count=len(population),selection_unit='completed_release',
                  generated_at=datetime.datetime.now().isoformat(),source_state=str(args.state),
                  playback='chronological exact sampled frames held to next sample, no bbox interpolation',cases=[])
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        manifest['cases']=list(pool.map(lambda c:render(c,args.output),cases))
    (args.output/'selection.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2), encoding='utf-8')
    data=json.dumps(manifest,ensure_ascii=False).replace('</','<\\/')
    (args.output/'index.html').write_text(PAGE.replace('__DATA__',data),encoding='utf-8')
    print(json.dumps(dict(count=len(cases),population=len(population),seed=seed,output=str(args.output)),ensure_ascii=False))


if __name__=='__main__':
    main()
