"""Export exact cam1 episode clips and a synchronized offline review player."""
import argparse,json,subprocess,html
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import pyarrow.parquet as pq
from sculptor.action_segmentation.segmentation.actions import merge_actions
CAM='observation.images.cam1'

def resolve(task,metadata):
 root=Path(task['dataset_path']); info=metadata['info']; ep=task['episode_index']
 if CAM not in info['features']: raise ValueError('missing observation.images.cam1; no camera substitution')
 if info['codebase_version'].startswith('v3'):
  row=metadata['episodes'][ep]; prefix='videos/'+CAM+'/'
  path=root/info['video_path'].format(video_key=CAM,chunk_index=row[prefix+'chunk_index'],file_index=row[prefix+'file_index'])
  start=row[prefix+'from_timestamp']; duration=row[prefix+'to_timestamp']-start
 else:
  path=root/info['video_path'].format(video_key=CAM,episode_chunk=ep//info.get('chunks_size',1000),episode_index=ep)
  start=0; duration=task['expected_frames']/task['fps']
 if not path.exists(): raise FileNotFoundError(str(path))
 return path,start,duration

def export(task,metadata,annotations,out):
 entry={'dataset_id':task['dataset_id'],'dataset_name':task['dataset_name'],'episode_index':task['episode_index'],'fps':task['fps']}
 try:
  source,start,duration=resolve(task,metadata)
  annpath=annotations/str(task['dataset_id'])/f"episode_{task['episode_index']:06d}.json"
  ann=json.loads(annpath.read_text(encoding='utf-8')); segments=ann['segments']
  n=task['expected_frames'];fps=task['fps']
  if abs(duration-n/fps)>2/fps: raise ValueError('episode video duration disagrees with annotation frame count')
  if segments[0]['source_start_frame']!=0 or segments[-1]['source_last_frame']!=n-1: raise ValueError('non-contiguous source frames require explicit mapping')
  rel=f"videos/{task['dataset_id']}/episode_{task['episode_index']:06d}.mp4"; dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  tmp=dest.with_suffix('.tmp.mp4')
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(start),'-i',str(source),'-an','-frames:v',str(n),'-vf',f'setpts=PTS-STARTPTS,fps={fps}','-c:v','libx264','-preset','fast','-crf','20','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,capture_output=True)
  probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,duration','-of','json',str(tmp)]))['streams'][0]
  if int(probe['nb_frames'])!=n: raise ValueError(f"export frame mismatch {probe['nb_frames']} vs {n}")
  tmp.replace(dest)
  entry.update(status='ready',video=rel,duration=n/fps,frames=n,segments=segments,flags=ann['flags'],reference_only=ann.get('reference_only',False),source_video=str(source),source_start_seconds=start)
 except Exception as e: entry.update(status='unavailable',error=str(e))
 return entry

def page(entries,out):
 for entry in entries:
  if entry.get('segments'):
   entry['segments']=merge_actions(entry['segments'])
 data=json.dumps(entries,ensure_ascii=False).replace('</','<\/')
 document=r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>cam1 实际视频阶段审核</title><style>
body{margin:0;background:#101923;color:#e9edf4;font:15px/1.6 system-ui}main{max-width:1100px;margin:auto;padding:24px}h1{font-size:25px}select,input,button{padding:9px;margin:4px;background:#213244;color:#fff;border:1px solid #536377;border-radius:5px}select{max-width:100%}video{display:block;background:#000;width:100%;height:55vh;object-fit:contain}#stagebar{position:relative;display:flex;height:35px;margin:18px 0 3px;cursor:pointer;border:1px solid #718297}#stagebar .seg{height:100%;box-sizing:border-box;border-right:1px solid #1113}#cursor{position:absolute;top:-6px;bottom:-6px;width:3px;background:white;pointer-events:none;box-shadow:0 0 4px #000}#scrub{width:100%;padding:0;margin:12px 0}#legend span{display:inline-block;padding:3px 10px;color:#162331;border-radius:4px;margin:5px}#title{overflow-wrap:anywhere}#error{color:#ffb7a4}#status{font-size:19px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.muted{color:#aebed0}</style><main><h1>cam1 实际视频 · 阶段同步审核</h1><p class="muted">只使用 observation.images.cam1。视频按 episode 元数据截取；下方色条为已有切分结果。点击任意阶段色块，从该段开头播放并在结束时暂停；拖动下方进度条可自由跳转，左右方向键逐帧检查。</p><input id="filter" placeholder="筛选数据集名称或 ID"><select id="episode"></select><button id="prev">上一段</button><button id="next">下一段</button><h2 id="title"></h2><div id="error"></div><video id="video" controls preload="metadata"></video><div id="stagebar"><div id="cursor"></div></div><input id="scrub" type="range" min="0" max="1" value="0" step="0.001" aria-label="视频进度"><div id="status"></div><div id="legend"></div><label>播放速度 <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select></label><details><summary>来源与异常标记</summary><pre id="details"></pre></details></main><script>
const entries=DATA;const labels={approach:'接近货物',grasp_transport:'吸附与搬运',release:'释放货物',unknown:'待确认'};const colors={approach:'#f4ce65',grasp_transport:'#72b6a1',release:'#79aee3',unknown:'#b9bdc5'};
const $=id=>document.getElementById(id),v=$('video'),sel=$('episode');let current=null;let activeSegment=null;
for(const k in labels){let s=document.createElement('span');s.style.background=colors[k];s.textContent=labels[k];$('legend').append(s)}
function options(){sel.innerHTML='';const q=$('filter').value.toLowerCase();entries.forEach((e,i)=>{if((e.dataset_id+' '+e.dataset_name).toLowerCase().includes(q)){let o=document.createElement('option');o.value=i;o.textContent=e.dataset_id+' / episode '+e.episode_index+(e.status==='ready'?'':' · 视频不可用');sel.append(o)}});const firstReady=Array.from(sel.options).findIndex(o=>entries[Number(o.value)].status==='ready');if(firstReady>=0)sel.selectedIndex=firstReady;load()}
function load(){activeSegment=null;v.pause();v.removeAttribute('src');v.load();$('stagebar').querySelectorAll('.seg').forEach(x=>x.remove());current=entries[Number(sel.value)];if(!sel.options.length){current=null;return}const e=current;$('title').textContent=e.dataset_name+' / episode '+e.episode_index;$('error').textContent=e.status==='ready'?'':'此 episode 没有可用的 observation.images.cam1 视频，请在上方选择其他数据集。';$('details').textContent=JSON.stringify({source_video:e.source_video,source_start_seconds:e.source_start_seconds,frames:e.frames,reference_only:e.reference_only,flags:e.flags,error:e.error},null,2);$('status').textContent='';$('scrub').value=0;if(e.status!=='ready')return;v.src=e.video;v.playbackRate=Number($('speed').value);$('scrub').max=e.duration;for(const s of e.segments){let div=document.createElement('div');div.className='seg';div.dataset.start=s.start_frame/e.fps;div.dataset.end=s.end_frame/e.fps;div.dataset.phase=s.phase;div.tabIndex=0;div.setAttribute('role','button');div.setAttribute('aria-label',labels[s.phase]+'，点击播放此段');div.onkeydown=ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();div.click()}};div.style.width=100*(s.end_frame-s.start_frame)/e.frames+'%';div.style.background=colors[s.phase];div.title=labels[s.phase]+' · '+(s.start_frame/e.fps).toFixed(2)+'–'+(s.end_frame/e.fps).toFixed(2)+' 秒';$('stagebar').insertBefore(div,$('cursor'))}update()}
function update(){if(!current||current.status!=='ready')return;if(activeSegment&&v.currentTime>=activeSegment.end-0.002){v.pause();v.currentTime=Math.max(activeSegment.start,activeSegment.end-1/current.fps);activeSegment=null;}const e=current,t=v.currentTime,f=Math.min(e.frames-1,Math.floor((t+1e-6)*e.fps));const s=e.segments.find(s=>s.start_frame<=f&&f<s.end_frame);$('cursor').style.left=Math.min(100,100*t/e.duration)+'%';$('scrub').value=t;$('status').textContent=(s?labels[s.phase]:'待确认')+' · '+t.toFixed(2)+' / '+e.duration.toFixed(2)+' 秒 · 帧 '+f}
function playSegment(seg){activeSegment={start:Number(seg.dataset.start),end:Number(seg.dataset.end),phase:seg.dataset.phase};$('stagebar').querySelectorAll('.seg').forEach(x=>x.style.outline=x===seg?'3px solid white':'');v.currentTime=activeSegment.start;update();v.play().catch(err=>{$('error').textContent='无法开始播放：'+err.message})}
$('stagebar').onclick=e=>{const seg=e.target.closest('.seg');if(current?.status==='ready'&&seg)playSegment(seg)};$('scrub').oninput=e=>{activeSegment=null;$('stagebar').querySelectorAll('.seg').forEach(x=>x.style.outline='');v.currentTime=Number(e.target.value);update()};sel.onchange=load;$('filter').oninput=options;$('speed').onchange=()=>v.playbackRate=Number($('speed').value);$('prev').onclick=()=>{if(sel.selectedIndex>0){sel.selectedIndex--;load()}};$('next').onclick=()=>{if(sel.selectedIndex<sel.options.length-1){sel.selectedIndex++;load()}};v.addEventListener('seeking',()=>{if(activeSegment&&(v.currentTime<activeSegment.start-0.01||v.currentTime>activeSegment.end+0.01))activeSegment=null});v.ontimeupdate=update;v.onseeked=update;document.addEventListener('keydown',e=>{if(['INPUT','SELECT'].includes(e.target.tagName)||!current||current.status!=='ready')return;if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();activeSegment=null;v.pause();v.currentTime=Math.max(0,Math.min(current.duration,v.currentTime+(e.key==='ArrowRight'?1:-1)/current.fps));update()}});function tick(){update();requestAnimationFrame(tick)}options();tick();
</script></html>"""
 (out/'index.html').write_text(document.replace('DATA',data),encoding='utf-8')
 (out/'video_manifest.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2), encoding='utf-8')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--tasks',type=Path,required=True);ap.add_argument('--annotations',type=Path,required=True);ap.add_argument('--selection',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=6);args=ap.parse_args()
 tasks=json.loads(args.tasks.read_text(encoding='utf-8'))['tasks']
 if args.selection:
  selection=json.loads(args.selection.read_text(encoding='utf-8'));wanted={(d['dataset_id'],ep) for d in selection['datasets'] for ep in d['episodes']};tasks=[t for t in tasks if (t['dataset_id'],t['episode_index']) in wanted]
 metadata={}
 for t in tasks:
  did=t['dataset_id']
  if did in metadata:continue
  root=Path(t['dataset_path']);info=json.loads((root/'meta/info.json').read_text(encoding='utf-8'));rows={}
  if info['codebase_version'].startswith('v3') and CAM in info['features']:
   prefix='videos/'+CAM+'/';cols=['episode_index']+[prefix+s for s in ['chunk_index','file_index','from_timestamp','to_timestamp']]
   for f in (root/'meta/episodes').rglob('*.parquet'):
    for row in pq.read_table(f,columns=cols).to_pylist():rows[row['episode_index']]=row
  metadata[did]={'info':info,'episodes':rows}
 args.output.mkdir(parents=True,exist_ok=True);entries=[]
 with ThreadPoolExecutor(max_workers=args.workers) as pool:
  futures=[pool.submit(export,t,metadata[t['dataset_id']],args.annotations,args.output) for t in tasks]
  for future in as_completed(futures):
   entry=future.result();entries.append(entry);print(len(entries),entry['dataset_id'],entry['episode_index'],entry['status'],entry.get('error',''),flush=True)
 entries.sort(key=lambda e:(e['dataset_id'],e['episode_index']));page(entries,args.output)
 print('ready',sum(e['status']=='ready' for e in entries),'unavailable',sum(e['status']!='ready' for e in entries))
if __name__=='__main__':main()
