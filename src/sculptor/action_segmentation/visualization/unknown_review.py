"""Enrich exported cam1 clips with sampled unknown cases and synchronized signals."""
import json,argparse
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sculptor.action_segmentation.visualization.video import page
from sculptor.action_segmentation.visualization.plots import plot_episode

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--tasks',type=Path,required=True);args=ap.parse_args()
 out=args.output;tasks={(t['dataset_id'],t['episode_index']):t for t in json.loads(args.tasks.read_text(encoding='utf-8'))['tasks']}
 entries=json.loads((out/'video_manifest.json').read_text(encoding='utf-8'));cases=json.loads((out/'sample_cases.json').read_text(encoding='utf-8'))
 for entry in entries:
  task=tasks[entry['dataset_id'],entry['episode_index']]
  data=pa.concat_tables([pq.read_table(f['path']) for f in task['files']]).to_pydict();order=np.argsort(data['frame_index'])
  def clean(values):return [float(values[i]) if values[i] is not None and np.isfinite(values[i]) else None for i in order]
  entry['pressure']=clean(data['fluid_pressure']);entry['command']=clean(data['suction_on']);entry['times']=clean(data['timestamp'])
  entry['sample_cases']=[c for c in cases['cases'] if c['dataset_id']==entry['dataset_id'] and c['episode_index']==entry['episode_index']]
  # Preserve three-stage colors in exported static signal plots as well.
  if entry['status']=='ready':
   static={'segments':[dict(s,phase='transport' if s['phase']=='grasp_transport' else s['phase']) for s in entry['segments']]}
   dest=out/'signals'/str(entry['dataset_id'])/f"episode_{entry['episode_index']:06d}.png";dest.parent.mkdir(parents=True,exist_ok=True)
   p=np.array(entry['pressure'],float);plot_episode(dest,np.array(entry['times']),p,p,np.array(entry['command']),static)
   entry['signal_plot']=str(dest.relative_to(out))
 page(entries,out)
 path=out/'index.html';s=path.read_text(encoding='utf-8')
 s=s.replace('<title>cam1 实际视频阶段审核</title>','<title>待确认分类抽样 · 视频与压力审核</title>')
 s=s.replace('<h1>cam1 实际视频 · 阶段同步审核</h1>','<h1>待确认分类抽样 · 视频与压力审核</h1><p>11 类情况，每类 3 个 episode，共 33 条。曲线为原始 fluid_pressure，红框为抽查区间；点击曲线可定位视频。</p><label>按问题类型选择样本 <select id="caseSelect"></select></label>')
 s=s.replace('<div id="legend"></div>','<div id="legend"></div><div id="caseInfo"></div><svg id="signals" viewBox="0 0 1060 340" style="width:100%;background:#fff;color:#172b3a;cursor:pointer" aria-label="压力和吸盘命令曲线"></svg><p id="signalValue"></p><a id="staticPlot" target="_blank" style="color:#a8d8ff">打开完整压力图</a>')
 s=s.replace("$('stagebar').insertBefore(div,$('cursor'))}update()}","$('stagebar').insertBefore(div,$('cursor'))}renderSignals();update()}")
 extra=r"""
const categoryNames={start:'episode 开头',end:'episode 结尾',whole_episode:'整个 episode 待确认'};
function categoryName(k){if(categoryNames[k])return categoryNames[k];return k.replace('middle:','').split('->').map(x=>labels[x]||x).join(' → 待确认 → ')}
function svgEl(tag,attrs,text){let el=document.createElementNS('http://www.w3.org/2000/svg',tag);for(let k in attrs)el.setAttribute(k,attrs[k]);if(text!==undefined)el.textContent=text;$('signals').append(el);return el}
function renderSignals(){const e=current,svg=$('signals');svg.innerHTML='';$('caseInfo').innerHTML='';if(!e||!e.pressure)return;
 const finite=e.pressure.filter(Number.isFinite);let low=finite.length?Math.min(...finite):-1,high=finite.length?Math.max(...finite):1;const pad=Math.max(1,(high-low)*.08);low-=pad;high+=pad;
 const x=t=>60+970*t/e.duration,y=p=>220-190*(p-low)/(high-low);
 for(const seg of e.segments)svgEl('rect',{x:x(seg.start_frame/e.fps),y:20,width:970*(seg.end_frame-seg.start_frame)/e.frames,height:200,fill:colors[seg.phase],opacity:.22});
 for(let i=0;i<5;i++){const val=low+(high-low)*i/4,yy=y(val);svgEl('line',{x1:60,x2:1030,y1:yy,y2:yy,stroke:'#d6dce3'});svgEl('text',{x:53,y:yy+4,'text-anchor':'end','font-size':11,fill:'#344'},val.toFixed(1))}
 for(let i=0;i<=5;i++){const tt=e.duration*i/5,xx=x(tt);svgEl('text',{x:xx,y:325,'text-anchor':'middle','font-size':12,fill:'#344'},tt.toFixed(1)+'s')}
 let d='',cmd='',broken=true;for(let i=0;i<e.pressure.length;i++){const t=e.times[i];if(!Number.isFinite(t)||!Number.isFinite(e.pressure[i])){broken=true;continue}d+=(broken?'M':'L')+x(t).toFixed(2)+','+y(e.pressure[i]).toFixed(2);broken=false}
 for(let i=0;i<e.command.length;i++){const t=e.times[i],u=e.command[i];if(!Number.isFinite(t)||!Number.isFinite(u))continue;const xx=x(t).toFixed(2),yy=(300-45*u).toFixed(2);cmd+=cmd?'H'+xx+'V'+yy:'M'+xx+','+yy}
 svgEl('path',{d,fill:'none',stroke:'#243b53','stroke-width':1.4});svgEl('path',{d:cmd,fill:'none',stroke:'#197bb5','stroke-width':1.5});svgEl('text',{x:65,y:15,'font-size':13,fill:'#243b53'},'fluid_pressure（驱动原值）');svgEl('text',{x:65,y:245,'font-size':12,fill:'#197bb5'},'suction_on');svgEl('text',{x:45,y:260,'font-size':12,fill:'#344'},'1');svgEl('text',{x:45,y:303,'font-size':12,fill:'#344'},'0');
 for(const c of e.sample_cases||[]){svgEl('rect',{x:x(c.start_seconds),y:20,width:Math.max(2,970*c.duration_seconds/e.duration),height:285,fill:'none',stroke:'#d92736','stroke-width':2});let b=document.createElement('button');b.textContent=categoryName(c.category)+'：'+c.start_seconds.toFixed(2)+'–'+c.end_seconds.toFixed(2)+' 秒（播放含前后2秒）';b.onclick=()=>{activeSegment={start:Math.max(0,c.start_seconds-2),end:Math.min(e.duration,c.end_seconds+2)};v.currentTime=activeSegment.start;v.play().catch(err=>$('error').textContent=err.message)};$('caseInfo').append(b)}
 svgEl('line',{id:'signalCursor',x1:60,x2:60,y1:20,y2:305,stroke:'#bd1550','stroke-width':2});$('staticPlot').href=e.signal_plot||'';
}
$('signals').onclick=ev=>{if(!current)return;const bounds=ev.currentTarget.getBoundingClientRect(),px=(ev.clientX-bounds.left)/bounds.width*1060;activeSegment=null;v.currentTime=Math.max(0,Math.min(current.duration,(px-60)/970*current.duration));update()};
function updateSignals(){if(!current?.pressure)return;const f=Math.max(0,Math.min(current.pressure.length-1,Math.floor(v.currentTime*current.fps)));$('signalValue').textContent='当前压力：'+(current.pressure[f]===null?'缺失':current.pressure[f].toFixed(3))+' · suction_on：'+current.command[f];const cursor=$('signalCursor');if(cursor){const x=60+970*v.currentTime/current.duration;cursor.setAttribute('x1',x);cursor.setAttribute('x2',x)}}
const allCases=[];for(let i=0;i<entries.length;i++)for(const c of entries[i].sample_cases||[])allCases.push({...c,entryIndex:i});allCases.sort((a,b)=>a.category.localeCompare(b.category)||a.dataset_id-b.dataset_id||a.episode_index-b.episode_index);
let group=null,groupName='';allCases.forEach((c,i)=>{if(c.category!==groupName){group=document.createElement('optgroup');group.label=categoryName(c.category);$('caseSelect').append(group);groupName=c.category}let o=document.createElement('option');o.value=i;o.textContent=c.dataset_id+' / episode '+c.episode_index+' · '+c.start_seconds.toFixed(2)+'–'+c.end_seconds.toFixed(2)+'s';group.append(o)});
function selectCase(){const c=allCases[Number($('caseSelect').value)];if(!c)return;$('filter').value='';options();sel.value=c.entryIndex;load();v.addEventListener('loadedmetadata',()=>{v.currentTime=Math.max(0,c.start_seconds-2);update()},{once:true})}
$('caseSelect').onchange=selectCase;
"""
 s=s.replace('function tick(){update();requestAnimationFrame(tick)}options();tick();',extra+'function tick(){update();updateSignals();requestAnimationFrame(tick)}options();selectCase();tick();')
 path.write_text(s,encoding='utf-8');print('signals and cases enriched',len(entries))
if __name__=='__main__':main()
