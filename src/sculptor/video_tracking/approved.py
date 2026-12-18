"""Frozen human-approved multi-target seeds, using the existing SAM instance backend."""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from .planning import read, write, sample_direction, distribute
from .runner import signature
from .media import prepare_frames
from .approach_retry import attach_actions, apply_retry


def build_plan(manifest, config):
    source=read(manifest);cases=source['cases'];tasks={};groups={};seen=set();annotations={}
    bbox_plan=read(Path(config['bbox_root'])/'plan.json')
    for shard in bbox_plan['shards']:
        for task in read(Path(shard['state_directory'])/'tasks.json'):tasks[task['task_id']]=task
    for case in cases:
        sid=case['id']
        if sid in seen:raise ValueError('duplicate approved sample '+sid)
        seen.add(sid)
        review=case['human_review']
        if review['decision']!='no_issue' or review['result_sha256']!=case['result_sha256']:raise ValueError('not human approved '+sid)
        raw=Path(case['source_result']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=case['result_sha256']:raise ValueError('source changed '+sid)
        result=json.loads(raw);tid=sid.rsplit('_release',1)[0];task=tasks[tid]
        if tid not in annotations:annotations[tid]=Path(task['annotation_path']).read_bytes()
        annotation=annotations[tid]
        if result['sample']['annotation_sha256']!=hashlib.sha256(annotation).hexdigest():raise ValueError('annotation changed '+sid)
        releases=[s for s in json.loads(annotation)['segments'] if s['phase']=='release'];ri=case['release_index'];release=releases[ri]
        seed=result['selected_frame_index'];w,h=result['width'],result['height'];fps=task['fps']
        if type(seed) is not int or not release['start_frame']<=seed<release['end_frame']:raise ValueError('seed outside release '+sid)
        targets=[t for t in result['targets'] if t['status']=='selected']
        if len(targets)!=result['selected_target_count'] or not targets:raise ValueError('missing selected target '+sid)
        if len(set(t['target_id'] for t in targets))!=len(targets):raise ValueError('duplicate target '+sid)
        for t in targets:
            b=t['bbox_xyxy']
            if not (len(b)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in b) and 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h):raise ValueError('invalid bbox '+sid)
        begin=0 if ri==0 else releases[ri-1]['end_frame']/fps+config['previous_release_offset_seconds']
        end=min(seed/fps+config['after_seed_seconds'],(task['frames']-1)/fps)
        directions={'later_forward':sample_direction(seed,end,fps,task['frames'],config['sample_fps'],False)}
        unavailable={}
        if begin>seed/fps+1e-8:
            unavailable['earlier_reverse']=dict(reason='previous_release_end_plus_offset_after_seed',requested_start_seconds=begin,seed_seconds=seed/fps)
        else:directions={'earlier_reverse':sample_direction(seed,begin,fps,task['frames'],config['sample_fps'],True),**directions}
        if tid not in groups:
            item={**task,'episode_name':f"episode_{task['episode_index']:06d}",'resolved_video_path':task['video_path'],'jobs':[]}
            if not Path(task['video_path']).is_file():raise ValueError('video missing '+tid)
            groups[tid]=item
        groups[tid]['jobs'].append(dict(sample_id=sid,release_index=ri,seed_frame=seed,width=w,height=h,start_seconds=begin,end_seconds=end,
            targets=[dict(target_id=t['target_id'],candidate_id=t.get('candidate_id'),bbox_xyxy=t['bbox_xyxy']) for t in targets],
            seed_path=case['source_result'],seed_sha256=case['result_sha256'],human_verified=True,human_review=review,directions=directions,unavailable_directions=unavailable))
    episodes=sorted(groups.values(),key=lambda x:x['task_id'])
    for t in episodes:t['jobs'].sort(key=lambda j:j['release_index'])
    return dict(episodes=episodes,release_count=len(cases),episode_count=len(episodes),target_count=sum(len(j['targets']) for t in episodes for j in t['jobs']),
        boundary_exceptions=[dict(sample_id=j['sample_id'],unavailable_directions=j['unavailable_directions']) for t in episodes for j in t['jobs'] if j['unavailable_directions']],
        input_manifest=str(manifest),input_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),review_updated_at=source['review_updated_at'])


def merge_targets(results):
    merged={}
    for target,r in results:
        for row in r.get('frames',[]):
            frame=merged.setdefault(row['frame_index'],dict(frame_index=row['frame_index'],episode_seconds=row['episode_seconds'],targets=[]))
            frame['targets'].append(dict(target_id=target['target_id'],bbox_xyxy=row['bbox_xyxy'],status=row['status'],
                **{k:row[k] for k in ('raw_bbox_xyxy','bbox_source','bbox_origin','prediction_source','approach_retry_seed_frame') if k in row}))
    return [merged[k] for k in sorted(merged)]


def track_target(task,job,target,config,backend,dest):
    job=attach_actions(task,job)
    target_job={**job,'bbox_xyxy':target['bbox_xyxy'],'target_id':target['target_id']}
    digest=signature(task,target_job,config);path=dest/'result.json'
    if path.exists():
        old=read(path)
        if old.get('signature')==digest and old.get('status') in ('complete','partial_boundary'):return old
    result=dict(status='running',signature=digest,target_id=target['target_id'],seed=target_job,directions={},coordinate_system='original_pixels_xyxy')
    write(path,result)
    try:
        for direction,reason in job.get('unavailable_directions',{}).items():
            part=dict(status='invalid_time_range',**reason,frames=[]);write(dest/(direction+'.json'),part);result['directions'][direction]=part
        for direction,indices in job['directions'].items():
            part_path=dest/(direction+'.json')
            if part_path.exists():
                cached=read(part_path)
                if cached.get('status')=='complete' and cached.get('signature')==digest:
                    result['directions'][direction]=cached;continue
            rows=[];part=dict(status='running',signature=digest,direction=direction,original_frame_indices=indices,frames=rows)
            write(part_path,part)
            with tempfile.TemporaryDirectory(prefix='approved_',dir=config['scratch_root']) as scratch:
                directory=prepare_frames({**task,'seed_width':job['width'],'seed_height':job['height']},indices,scratch)
                def save_row(row):
                    rows.append(row)
                    if len(rows)%20==0:write(part_path,part)
                backend.track(directory,target_job,indices,task['fps'],save_row,dest/direction/'masks' if config['save_masks'] else None)
            if {r['frame_index'] for r in rows}!=set(indices):raise ValueError('tracking frame coverage mismatch')
            part['status']='complete';write(part_path,part);result['directions'][direction]=part
        merged={r['frame_index']:r for direction in ['later_forward','earlier_reverse'] for r in result['directions'][direction]['frames']}
        result.update(status='partial_boundary' if job.get('unavailable_directions') else 'complete',frames=[merged[k] for k in sorted(merged)])
        apply_retry(task,target_job,result,config,backend,dest,prepare_frames)
        if result['approach_retry']['status']=='error':
            result.update(status='error',error='approach retry failed: '+result['approach_retry']['error'])
    except Exception as exc:
        result.update(status='error',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
    write(path,result);return result


def track_release(task,job,config,backend):
    dest=Path(config['output_root'])/task['dataset_id']/task['episode_name']/f"release_{job['release_index']:03d}"
    output=dict(status='running',sample_id=job['sample_id'],dataset_id=task['dataset_id'],episode_index=task['episode_index'],seed=job,
        human_verified_seed=True,coordinate_system='original_pixels_xyxy',targets=[])
    write(dest/'result.json',output);results=[]
    for i,target in enumerate(job['targets']):
        folder=f'targets/target_{i:03d}'
        r=track_target(task,job,target,config,backend,dest/folder);results.append((target,r))
        output['targets'].append(dict(target_id=target['target_id'],result_file=folder+'/result.json',status=r['status'],error=r.get('error'),approach_retry=r.get('approach_retry')))
    status='error' if any(r['status']=='error' for _,r in results) else 'partial_boundary' if job.get('unavailable_directions') else 'complete'
    output.update(status=status,frames=merge_targets(results))
    write(dest/'result.json',output)
    return dict(sample_id=job['sample_id'],release_index=job['release_index'],status=output['status'],targets=output['targets'],frame_count=len(output['frames']))


def worker(index,episodes,config,state):
    os.environ['CUDA_VISIBLE_DEVICES']=str(config['gpu_ids'][index%len(config['gpu_ids'])]);os.environ['OMP_NUM_THREADS']='2'
    state=Path(state);report=dict(model_index=index,pid=os.getpid(),status='loading',assigned_episodes=len(episodes),assigned_releases=sum(len(t['jobs']) for t in episodes),
        completed_episodes=0,processed_releases=0,successful_releases=0,partial_releases=0,error_releases=0)
    def update():report['updated_at']=time.time();write(state/f'model_{index:02d}.json',report)
    update()
    try:
        import torch
        torch.set_num_threads(2)
        from .backend import SamBackend
        backend=SamBackend(config,state/f'model_{index:02d}_load.log');report['status']='running';update()
        for task in episodes:
            done=[];report['current_episode']=task['task_id'];update()
            with ThreadPoolExecutor(max_workers=config['segments_per_model']) as pool:
                futures={pool.submit(track_release,task,job,config,backend):job for job in task['jobs']}
                for future in as_completed(futures):
                    job=futures[future]
                    try:r=future.result()
                    except Exception as exc:r=dict(sample_id=job['sample_id'],release_index=job['release_index'],status='error',error=repr(exc))
                    done.append(r);report['processed_releases']+=1;report[{'complete':'successful_releases','partial_boundary':'partial_releases'}.get(r['status'],'error_releases')]+=1
                    with (state/f'model_{index:02d}_events.jsonl').open('a') as f:f.write(json.dumps({**r,'time':time.time()})+'\n')
                    write(Path(config['output_root'])/task['dataset_id']/task['episode_name']/'summary.json',dict(planned_releases=len(task['jobs']),processed_releases=len(done),results=done))
                    update()
            report['completed_episodes']+=1;update()
        report['status']='finished_with_errors' if report['error_releases'] else 'complete';update()
    except Exception:
        report.update(status='error',traceback=traceback.format_exc());update();raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--manifest');p.add_argument('--state',required=True);p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');args=p.parse_args()
    config=read(args.config);state=Path(args.state);state.mkdir(parents=True,exist_ok=True)
    if args.prepare:
        plan=build_plan(args.manifest,config);write(state/'plan.json',plan);write(state/'config.json',config)
        print(json.dumps({k:v for k,v in plan.items() if k!='episodes'}),flush=True)
    if not args.run:return
    plan=read(state/'plan.json')
    if config!=read(state/'config.json'):raise ValueError('config differs from frozen plan')
    root=Path(config['output_root']);root.mkdir(parents=True,exist_ok=True);Path(config['scratch_root']).mkdir(parents=True,exist_ok=True)
    lock=state/'run.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    processes=[];groups=distribute(plan['episodes'],config['models'])
    write(state/'assignments.json',[[t['task_id'] for t in g] for g in groups]);write(root/'run_info.json',dict(state_directory=str(state),config=config,episode_count=plan['episode_count'],release_count=plan['release_count'],target_count=plan['target_count']))
    try:
        ctx=mp.get_context('spawn')
        for i,group in enumerate(groups):
            if group:
                process=ctx.Process(target=worker,args=(i,group,config,str(state)));process.start();processes.append((i,process))
        while True:
            reports=[]
            for i,process in processes:
                path=state/f'model_{i:02d}.json';report=read(path) if path.exists() else {'status':'starting'}
                reports.append({**report,'exit_code':process.exitcode,'pid':process.pid})
            active=any(p.is_alive() for _,p in processes)
            summary=dict(status='running' if active else 'finished',planned_releases=plan['release_count'],planned_episodes=plan['episode_count'],planned_targets=plan['target_count'],updated_at=time.time(),models=reports)
            for k in ['processed_releases','successful_releases','partial_releases','error_releases','completed_episodes']:summary[k]=sum(r.get(k,0) for r in reports)
            if not active and (summary['processed_releases']!=plan['release_count'] or any(p.exitcode for _,p in processes)):summary['status']='failed'
            elif not active and summary['error_releases']:summary['status']='finished_with_errors'
            write(state/'summary.json',summary);write(root/'summary.json',summary)
            if not active:break
            time.sleep(10)
        for _,process in processes:process.join()
        if summary['status']=='failed':raise RuntimeError('tracking worker failed or incomplete coverage')
    finally:
        for _,process in processes:
            if process.is_alive():process.terminate();process.join()
        lock.unlink(missing_ok=True)

if __name__=='__main__':main()
