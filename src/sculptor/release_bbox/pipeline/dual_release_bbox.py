"""Two disjoint episode shards, independent API and SAM workers, one output root."""
import argparse
import collections
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from sculptor.release_bbox.sam_candidates.io import read_json,write_json
from .release_bbox import plan,run_episode,DEFAULT_ROOT


def partition(tasks,count=2):
    shards=[[] for _ in range(count)];loads=[0]*count
    for task in sorted(tasks,key=lambda t:(-len(t['releases']),t['task_id'])):
        index=min(range(count),key=lambda i:(loads[i],len(shards[i]),i))
        shards[index].append(task);loads[index]+=len(task['releases'])
    ids=[t['task_id'] for s in shards for t in s]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate episode task IDs')
    return shards


def worker(state):
    config=read_json(state/'config.json');tasks=read_json(state/'tasks.json')
    output=Path(config['output_root']);results=[];lock=threading.Lock()
    checkpoint=read_json(config['preserved_results_file']) if config.get('preserved_results_file') else []
    preserved={row['path']:row['sha256'] for row in checkpoint};seen=set()
    progress=dict(api_name=config['api_name'],pid=os.getpid(),planned_episodes=len(tasks),
        planned_releases=sum(len(t['releases']) for t in tasks),completed_episodes=0,completed_releases=0,status_counts={},
        pending_human_review_releases=0,episode_errors=0,status='running',episodes=[])
    def save():
        progress['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(state/'progress.json',progress)
    def release_done(task,record):
        with lock:
            key=(task['task_id'],record['release_index'])
            if key in seen:return
            seen.add(key)
            status=record['status'];progress['completed_releases']+=1
            progress['status_counts'][status]=progress['status_counts'].get(status,0)+1
            progress['pending_human_review_releases']+=int(bool(record.get('needs_human_review')))
            event=dict(task_id=task['task_id'],release_index=record['release_index'],status=status,
                selected_target_count=record.get('selected_target_count'),error=record.get('error'))
            with (state/'events.jsonl').open('a') as stream:stream.write(json.dumps(event,ensure_ascii=False)+'\n')
            save();print(event,flush=True)
    for row in checkpoint:release_done(dict(task_id=row['task_id']),row['record'])
    progress['retained_completed_releases']=len(checkpoint)
    save()
    try:
        with ThreadPoolExecutor(max_workers=config['workers']) as pool:
            futures={pool.submit(run_episode,t,output,config,True,release_done,preserved):t for t in tasks}
            for future in as_completed(futures):
                task=futures[future]
                try:result=future.result()
                except Exception as exc:result=dict(task_id=task['task_id'],error=type(exc).__name__+': '+str(exc))
                with lock:
                    progress['episodes'].append(result);progress['completed_episodes']+=1
                    progress['episode_errors']+=int('error' in result);save()
        with lock:progress['status']='finished';save()
    finally:
        from sculptor.release_bbox.sam_candidates.provider import close_workers
        close_workers()


def monitor(output,plan_report,processes):
    while True:
        stats=[]
        for name,state,process in processes:
            path=state/'progress.json'
            value=read_json(path) if path.exists() else dict(api_name=name,status='starting')
            value=dict(value);value['exit_code']=process.poll();stats.append(value)
        running=any(p.poll() is None for _,_,p in processes)
        summary=dict(run_id=plan_report['run_id'],status='running' if running else 'finished' if all(p.returncode==0 for _,_,p in processes) else 'failed',
            planned_episodes=plan_report['planned_episodes'],completed_episodes=sum(v.get('completed_episodes',0) for v in stats),
            planned_releases=plan_report['planned_releases'],completed_releases=sum(v.get('completed_releases',0) for v in stats),
            pending_human_review_releases=sum(v.get('pending_human_review_releases',0) for v in stats),
            status_counts=dict(sum((collections.Counter(v.get('status_counts',{})) for v in stats),collections.Counter())),
            jobs=[{k:v for k,v in s.items() if k!='episodes'} for s in stats],
            episodes=[e for s in stats for e in s.get('episodes',[])],updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write_json(output/'summary.json',summary)
        if not running:break
        time.sleep(10)
    print('FINISHED',summary['status'],summary['completed_releases'],flush=True)
    if summary['status']=='failed':raise RuntimeError('one or more worker processes failed')


def resume_run(run,credentials):
    root=Path(__file__).resolve().parents[2];run=run.resolve()
    if run.parent!=root/'outputs/production_runs':raise ValueError('unexpected run directory')
    report=read_json(run/'plan.json');output=Path(DEFAULT_ROOT)/'release_bbox'
    if read_json(output/'plan.json')['run_id']!=report['run_id']:raise ValueError('run ID mismatch')
    apis={a['api_name']:a for a in read_json(credentials)}
    for row in report['shards']:
        if row['api_name'] not in apis:raise ValueError('API credentials missing')
        try:os.kill(row['pid'],0)
        except ProcessLookupError:pass
        else:
            stat=Path('/proc')/str(row['pid'])/'stat'
            if stat.read_text(encoding='utf-8').split(') ',1)[1].split()[0]!='Z':raise RuntimeError('old worker still alive')
    lock=output.parent/'.release_bbox_launcher.lock'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    processes=[];logs=[]
    try:
        for row in report['shards']:
            name=row['api_name'];state=Path(row['state_directory']);cfg=read_json(state/'config.json')
            if not cfg.get('preserved_results_file'):raise ValueError('checkpoint required for policy-change resume')
            api=apis[name]
            if cfg['base_url']!=api['base_url']:raise ValueError('API endpoint mismatch')
            env={k:v for k,v in os.environ.items() if not k.startswith('SCULPTOR_VLM_API_KEY')}
            env.update(SCULPTOR_VLM_API_KEY=api['api_key'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
            log=(state/'run.log').open('a');logs.append(log)
            process=subprocess.Popen([sys.executable,'-u','-m','sculptor.release_bbox.pipeline.dual_release_bbox','--worker',str(state)],
                cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            row['pid']=process.pid;processes.append((name,state,process))
            print('RESUMED',name,process.pid,flush=True)
        write_json(run/'plan.json',report);write_json(output/'plan.json',report)
        write_json(output/'run_config.json',dict(strategy=report['strategy'],run_id=report['run_id'],
            jobs=[read_json(state/'config.json') for _,state,_ in processes]))
        monitor(output,report,processes)
    finally:
        for log in logs:log.close()
        if not any(p.poll() is None for _,_,p in processes):lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--credentials',default='/root/.config/sculptor_release_bbox/apis.json')
    parser.add_argument('--manifest',default='input/episode_tasks.json')
    parser.add_argument('--output',default=DEFAULT_ROOT+'/release_bbox')
    parser.add_argument('--config',default='configs/release_bbox.json')
    parser.add_argument('--run-id')
    parser.add_argument('--resume-run',type=Path)
    args=parser.parse_args()
    if args.worker:worker(args.worker);return
    if args.resume_run:resume_run(args.resume_run,args.credentials);return
    root=Path(__file__).resolve().parents[2]
    output=Path(args.output).resolve()
    expected=Path(DEFAULT_ROOT).resolve()
    if output.parent!=expected or output.name!='release_bbox':raise ValueError('unexpected production output root')
    run_id=args.run_id or datetime.datetime.now().strftime('sam_dual_batch24_%Y%m%d_%H%M%S')
    run=root/'outputs/production_runs'/run_id;run.mkdir(parents=True,exist_ok=False)
    launcher_lock=expected/'.release_bbox_launcher.lock'
    with launcher_lock.open('x') as stream:stream.write(str(os.getpid()))
    processes=[];logs=[]
    try:
        apis=read_json(args.credentials)
        if len(apis)!=2 or len({a['api_name'] for a in apis})!=2:raise ValueError('two distinct API names required')
        manifest=read_json(args.manifest)
        tasks,missing,excluded=plan(manifest,expected/'cycle_v7_forced_platform')
        if missing:raise ValueError('previously available video files are now missing: '+str(len(missing)))
        if len({t['dataset_id'] for t in tasks})!=8:raise ValueError('expected exactly eight datasets')
        shards=partition(tasks)
        config=read_json(args.config)
        if config['strategy']=='release_bbox_v3':
            from sculptor.release_bbox.release_flow.options import options
            options(config)
        elif config['strategy'] not in ('sam_scene_midpoint_v2','sam_scene_three_round_v1'):raise ValueError('unsupported release strategy')
        backup=expected/('release_bbox_backup_'+run_id)
        if output.exists():
            if (output/'.run.lock').exists():raise RuntimeError('existing output has a run lock')
            print('BACKUP_START',str(backup),flush=True)
            output.rename(backup)
            print('BACKUP_COMPLETE',flush=True)
        output.mkdir()
        plan_report=dict(run_id=run_id,planned_episodes=len(tasks),planned_releases=sum(len(t['releases']) for t in tasks),
            datasets=dict(collections.Counter(t['dataset_id'] for t in tasks)),workers_per_api=24,total_episode_workers=48,
            sam_query_batch_size_per_worker=24,sam_models=2,excluded_no_release=manifest.get('excluded',[]),
            unavailable=manifest.get('unavailable',[]),previous_results_backup=str(backup),run_directory=str(run),
            strategy=config['strategy'],shards=[])
        write_json(output/'plan.json',plan_report)
        for api,shard in zip(apis,shards):
            name=api['api_name'];state=run/name;state.mkdir()
            cfg=dict(config,api_name=name,instance_port=api['instance_port'],base_url=api['base_url'],model=api['model'],
                api_key_env='SCULPTOR_VLM_API_KEY',workers=24,run_id=run_id,output_root=str(output),
                selection_cache_dir=str(run/'shared_frame_selection'))
            cfg['sam_candidates']=dict(config['sam_candidates'],batch_size=24,batch_wait_seconds=1.0,
                request_timeout_seconds=900,torch_num_threads=4,log_path=str(state/'sam_worker.log'))
            write_json(state/'config.json',cfg);write_json(state/'tasks.json',shard)
            env={k:v for k,v in os.environ.items() if not k.startswith('SCULPTOR_VLM_API_KEY')}
            env['SCULPTOR_VLM_API_KEY']=api['api_key'];env['OMP_NUM_THREADS']='4';env['OPENBLAS_NUM_THREADS']='4'
            log=(state/'run.log').open('a');logs.append(log)
            process=subprocess.Popen([sys.executable,'-u','-m','sculptor.release_bbox.pipeline.dual_release_bbox','--worker',str(state)],
                cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append((name,state,process))
            info=dict(api_name=name,pid=process.pid,episodes=len(shard),releases=sum(len(t['releases']) for t in shard),
                state_directory=str(state));plan_report['shards'].append(info);print('STARTED',info,flush=True)
        write_json(output/'plan.json',plan_report);write_json(run/'plan.json',plan_report)
        write_json(output/'run_config.json',dict(strategy=config['strategy'],run_id=run_id,
            jobs=[read_json(state/'config.json') for _,state,_ in processes]))
        monitor(output,plan_report,processes)
    finally:
        for log in logs:log.close()
        if not any(p.poll() is None for _,_,p in processes):launcher_lock.unlink(missing_ok=True)


if __name__=='__main__':main()
