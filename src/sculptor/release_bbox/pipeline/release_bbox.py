"""Episode-level scheduling; release stages within an episode run sequentially."""
import argparse,os,math,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import cv2
from sculptor.release_bbox.data.manifest import read_json,write_json
from sculptor.release_bbox.data.video import read_frame
def process(sample,samples_root,out,config,resume=True):
 strategy=config.get('strategy','release_bbox_v3')
 if strategy=='release_bbox_v3':
  from sculptor.release_bbox.release_flow.workflow import process as run
 elif strategy in ('sam_scene_midpoint_v2','sam_scene_three_round_v1','sam_scene_legacy_v1'):
  from sculptor.release_bbox.release_scene.workflow import process as run
 elif strategy in ('group_grid_v1','sam_candidates_then_grid_v1','crop_directional_v5'):
  from sculptor.release_bbox.agent.workflow_crop import process as run
 else:raise ValueError('Unknown bbox strategy: '+str(strategy))
 return run(sample,samples_root,out,config,resume)
DEFAULT_ROOT='/mnt/data/chachaxu/dataset/sculptor_train_annotation'
def plan(manifest,annotation_root):
 tasks=[];missing=[];excluded=[]
 for t in manifest['tasks']:
  annpath=Path(annotation_root)/str(t['dataset_id'])/f"episode_{t['episode_index']:06d}.json"
  ann=read_json(annpath);releases=[s for s in ann['segments'] if s['phase']=='release']
  if not releases:excluded.append(t['task_id']);continue
  if not Path(t['video_path']).is_file():missing.append(t['task_id']);continue
  item=dict(t);item.update(releases=releases,episode_name=annpath.stem,annotation_sha256=hashlib.sha256(annpath.read_bytes()).hexdigest());tasks.append(item)
 return tasks,missing,excluded

def preserved_result(folder,preserved):
 path=folder/'result.json';expected=(preserved or {}).get(str(path))
 if expected is None:return None
 if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
  raise ValueError('preserved completed result changed: '+str(path))
 value=read_json(path)
 if value.get('status') in ('running','error',None):raise ValueError('checkpoint is not a completed result')
 return value

def run_episode(task,output,config,resume=True,on_release=None,preserved=None):
 dest=Path(output)/str(task['dataset_id'])/task['episode_name'];dest.mkdir(parents=True,exist_ok=True)
 selected=task.get('selected_release_indices')
 if selected is not None:
  if not isinstance(selected,list) or len(selected)!=len(set(selected)) or any(type(i) is not int or not 0<=i<len(task['releases']) for i in selected):raise ValueError('invalid selected release indices')
  selected=set(selected)
 records=[]
 for ri,seg in enumerate(task['releases']):
  if selected is not None and ri not in selected:continue
  name=f'release_{ri:03d}';folder=dest/name;folder.mkdir(exist_ok=True)
  saved=preserved_result(folder,preserved)
  try:
   if saved is not None:result=saved
   else:
    a,b=seg['start_frame'],seg['end_frame'];fps=task['fps'];rate=config['context_fps']
    post_seconds=float(config.get('release_post_context_seconds',0.0))
    if not math.isfinite(post_seconds) or post_seconds<0:raise ValueError('release_post_context_seconds must be finite and nonnegative')
    context_end=min(task['frames'],b+round(post_seconds*fps))
    indices=sorted(set(min(context_end-1,a+round(k*fps/rate)) for k in range(math.ceil((context_end-a)*rate/fps))))
    midpoint=None
    if (config.get('strategy','release_bbox_v3') in ('sam_scene_midpoint_v2','sam_scene_three_round_v1') or
        (config.get('strategy','release_bbox_v3')=='release_bbox_v3' and config.get('frame_selection_mode','vlm')=='midpoint')):
     from sculptor.release_bbox.midpoint_scene.frames import midpoint_index
     midpoint=midpoint_index(a,b)
     indices=sorted(set(indices+[midpoint]))
    frames=[]
    for index in indices:
     file=folder/f'frame_{index:06d}.png'
     if not cv2.imwrite(str(file),read_frame(task,index)):raise IOError('cannot save '+str(file))
     frames.append(dict(frame_index=index,episode_seconds=index/fps,image=f'{name}/{file.name}'))
    sample=dict(dataset_id=task['dataset_id'],episode_index=task['episode_index'],release_index=ri,total_releases=len(task['releases']),output_name=name,start_frame=a,end_frame=b,start_seconds=a/fps,end_seconds=b/fps,duration_seconds=(b-a)/fps,sampling_fps=rate,camera=task['camera'],frames=frames,annotation_sha256=task['annotation_sha256'])
    if post_seconds>0:
     sample.update(context_start_frame=a,context_end_frame=context_end,context_start_seconds=a/fps,context_end_seconds=context_end/fps,release_post_context_seconds=post_seconds,actual_post_context_seconds=(context_end-b)/fps)
    if midpoint is not None:sample['midpoint_frame_index']=midpoint
    write_json(folder/'sample.json',sample)
    result=process(sample,dest,dest,config,resume)
   record={k:result.get(k) for k in ['status','review_status','needs_human_review','review_reasons','selected_frame_index','episode_seconds','bbox_xyxy','targets','identified_target_count','selected_target_count','error','route','bbox_source','fallback_reason']}
  except Exception as exc:
   record=dict(status='error',error=type(exc).__name__+': '+str(exc),needs_human_review=True,review_status='pending_human_review',review_reasons=[dict(reason='execution_error')]);write_json(folder/'result.json',record)
  record.update(release_index=ri,result=f'{name}/result.json');records.append(record)
  write_json(dest/'summary.json',dict(dataset_id=task['dataset_id'],episode_index=task['episode_index'],releases=records,status_counts=dict(Counter(r['status'] for r in records)),needs_human_review=any(r.get('needs_human_review') for r in records)))
  write_json(dest/'pending_human_review.json',[r for r in records if r.get('needs_human_review')])
  if on_release:on_release(task,record)
 return dict(dataset_id=task['dataset_id'],episode=task['episode_name'],releases=len(records),status_counts=dict(Counter(r['status'] for r in records)),pending_human_review_count=sum(bool(r.get('needs_human_review')) for r in records))

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',default='input/episode_tasks.json');p.add_argument('--annotation-root',default=DEFAULT_ROOT+'/cycle_v7_forced_platform');p.add_argument('--output',default=DEFAULT_ROOT+'/release_bbox');p.add_argument('--config',default='configs/release_bbox.json');p.add_argument('--workers',type=int,default=24);p.add_argument('--limit',type=int);p.add_argument('--dry-run',action='store_true');p.add_argument('--no-resume',action='store_true');args=p.parse_args()
 config=read_json(args.config);config['workers']=args.workers
 if args.workers<1:raise ValueError('workers must be positive')
 if config.get('strategy')=='release_bbox_v3':
  from sculptor.release_bbox.release_flow.options import options
  options(config)
 elif config.get('strategy') not in ('sam_scene_midpoint_v2','sam_scene_three_round_v1','sam_scene_legacy_v1') and (config['refine_grid']!=16 or config['crop_scale']!=1.5):raise ValueError('legacy prompt requires grid16 and crop_scale1.5')
 manifest=read_json(args.manifest);tasks,missing,excluded=plan(manifest,args.annotation_root)
 if args.limit is not None:tasks=tasks[:args.limit]
 report=dict(episodes=len(tasks),releases=sum(len(t['releases']) for t in tasks),datasets=dict(Counter(str(t['dataset_id']) for t in tasks)),workers=args.workers,concurrency_unit='episode',missing_videos=missing,excluded_no_release=excluded,manifest_unavailable=manifest.get('unavailable',[]),manifest_excluded=manifest.get('excluded',[]))
 if args.dry_run:
  print({**report,'manifest_unavailable':len(report['manifest_unavailable']),'manifest_excluded':len(report['manifest_excluded'])});return
 if not os.environ.get(config['api_key_env']):raise ValueError('missing '+config['api_key_env'])
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True);lock=out/'.run.lock'
 with lock.open('x') as f:f.write(str(os.getpid()))
 results=[]
 try:
  write_json(out/'plan.json',report);write_json(out/'run_config.json',config)
  with ThreadPoolExecutor(max_workers=args.workers) as pool:
   futures={pool.submit(run_episode,t,out,config,not args.no_resume):t for t in tasks}
   for future in as_completed(futures):
    task=futures[future]
    try:r=future.result()
    except Exception as exc:r=dict(dataset_id=task['dataset_id'],episode=task['episode_name'],error=str(exc))
    results.append(r);write_json(out/'summary.json',dict(completed_episodes=len(results),planned_episodes=len(tasks),episodes=results));print(r,flush=True)
 finally:
  from sculptor.release_bbox.sam_candidates.provider import close_workers
  close_workers()
  lock.unlink()
if __name__=='__main__':main()
