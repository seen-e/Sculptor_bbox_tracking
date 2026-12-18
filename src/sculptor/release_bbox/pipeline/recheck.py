"""Rerun exactly human-rejected releases, preserving all original predictions."""
import argparse
import collections
import datetime
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from sculptor.release_bbox.sam_candidates.io import read_json, write_json
from .release_bbox import run_episode, DEFAULT_ROOT
from .dual_release_bbox import monitor

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(DEFAULT_ROOT)/'release_bbox'


def prepare(manifest):
    source_plan=read_json(SOURCE/'plan.json')
    if manifest['source_run_id']!=source_plan['run_id']:
        raise ValueError('human review source run mismatch')
    available={}
    for shard in source_plan['shards']:
        for task in read_json(Path(shard['state_directory'])/'tasks.json'):
            available[task['dataset_id'],task['episode_index']]=task
    groups=collections.defaultdict(list);seen=set()
    for row in manifest['samples']:
        key=row['dataset_id'],row['episode_index'],row['release_index']
        if key in seen:raise ValueError('duplicate recheck release')
        seen.add(key)
        expected=SOURCE/key[0]/f'episode_{key[1]:06d}'/f'release_{key[2]:03d}'/'result.json'
        if Path(row['source_result'])!=expected:raise ValueError('unexpected source result path')
        if hashlib.sha256(expected.read_bytes()).hexdigest()!=row['source_sha256']:
            raise ValueError('reviewed source prediction changed: '+str(expected))
        decision=row['human_decision']
        if decision['decision']!='needs_recheck' or decision['result_sha256']!=row['source_sha256']:
            raise ValueError('release is not authorized by matching human recheck judgment')
        if decision['sample_id']!=row['sample_id']:raise ValueError('human review identity mismatch')
        task=available[key[:2]]
        if not 0<=key[2]<len(task['releases']):raise ValueError('release outside task')
        if not Path(task['video_path']).is_file():raise ValueError('video missing: '+task['task_id'])
        groups[key[:2]].append(row)
    if len(seen)!=manifest['release_count']:raise ValueError('manifest count mismatch')
    tasks=[]
    for key,rows in sorted(groups.items()):
        task=dict(available[key]);task['selected_release_indices']=sorted(r['release_index'] for r in rows)
        task['recheck_sources']={str(r['release_index']):r for r in rows}
        tasks.append(task)
    return tasks


def partition(tasks):
    shards=[[],[]];loads=[0,0]
    for task in sorted(tasks,key=lambda t:(-len(t['selected_release_indices']),t['task_id'])):
        index=min(range(2),key=lambda i:(loads[i],len(shards[i]),i))
        shards[index].append(task);loads[index]+=len(task['selected_release_indices'])
    return shards


def worker(state):
    config=read_json(state/'config.json');tasks=read_json(state/'tasks.json')
    output=Path(config['output_root']);lock=threading.Lock()
    progress=dict(api_name=config['api_name'],pid=os.getpid(),planned_episodes=len(tasks),
        planned_releases=sum(len(t['selected_release_indices']) for t in tasks),completed_episodes=0,
        completed_releases=0,status_counts={},pending_human_review_releases=0,episode_errors=0,status='running',episodes=[])
    def save():
        progress['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(state/'progress.json',progress)
    def on_release(task,record):
        ri=record['release_index'];path=output/task['dataset_id']/task['episode_name']/record['result']
        result=read_json(path);result['human_recheck_origin']=task['recheck_sources'][str(ri)]
        write_json(path,result)
        with lock:
            status=record['status'];progress['completed_releases']+=1
            progress['status_counts'][status]=progress['status_counts'].get(status,0)+1
            progress['pending_human_review_releases']+=int(bool(record.get('needs_human_review')))
            event=dict(task_id=task['task_id'],release_index=ri,status=status,
                selected_target_count=record.get('selected_target_count'),error=record.get('error'))
            with (state/'events.jsonl').open('a') as stream:stream.write(__import__('json').dumps(event)+'\n')
            save();print(event,flush=True)
    save()
    try:
        with ThreadPoolExecutor(max_workers=config['workers']) as pool:
            jobs={pool.submit(run_episode,t,output,config,True,on_release):t for t in tasks}
            for future in as_completed(jobs):
                task=jobs[future]
                try:value=future.result()
                except Exception as exc:value=dict(task_id=task['task_id'],error=type(exc).__name__+': '+str(exc))
                with lock:
                    progress['episodes'].append(value);progress['completed_episodes']+=1
                    progress['episode_errors']+=int('error' in value);save()
        progress['status']='finished';save()
        if progress['episode_errors'] or progress['completed_releases']!=progress['planned_releases']:
            raise RuntimeError('recheck release coverage incomplete')
    finally:
        from sculptor.release_bbox.sam_candidates.provider import close_workers
        close_workers()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--run-id');parser.add_argument('--worker',type=Path);parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--credentials',type=Path,default=Path('/root/.config/sculptor_release_bbox/apis.json'))
    args=parser.parse_args()
    if args.worker:worker(args.worker);return
    manifest=read_json(args.input);tasks=prepare(manifest);shards=partition(tasks)
    counts=dict(episodes=len(tasks),releases=sum(len(t['selected_release_indices']) for t in tasks),
        shard_episodes=[len(s) for s in shards],shard_releases=[sum(len(t['selected_release_indices']) for t in s) for s in shards])
    if args.dry_run:print(counts);return
    output=args.output.resolve()
    if output.parent!=Path(DEFAULT_ROOT) or not output.name.startswith('release_bbox_recheck_'):
        raise ValueError('recheck output must be a separate release_bbox_recheck_* sibling directory')
    apis=read_json(args.credentials)
    if len(apis)!=2 or len({a['api_name'] for a in apis})!=2:raise ValueError('two independent APIs required')
    config=read_json(ROOT/'configs/release_bbox.json')
    if config['strategy']=='release_bbox_v3':
        from sculptor.release_bbox.release_flow.options import options
        options(config)
    elif config['strategy']!='sam_scene_midpoint_v2':raise ValueError('unsupported recheck strategy')
    run_id=args.run_id or datetime.datetime.now().strftime('midpoint_recheck_%Y%m%d_%H%M%S')
    if Path(run_id).name!=run_id:raise ValueError('invalid run ID')
    run=ROOT/'outputs/production_runs'/run_id
    run.mkdir(parents=True,exist_ok=False);output.mkdir(parents=True,exist_ok=False)
    report=dict(run_id=run_id,strategy=config['strategy'],source_run_id=manifest['source_run_id'],
        output=str(output),planned_episodes=counts['episodes'],planned_releases=counts['releases'],shards=[],
        workers_per_api=24,sam_query_batch_size_per_worker=24,sam_models=2)
    write_json(output/'human_recheck_input.json',manifest);write_json(run/'human_recheck_input.json',manifest)
    write_json(output/'plan.json',report)
    processes=[];logs=[]
    try:
        for api,shard in zip(apis,shards):
            state=run/api['api_name'];state.mkdir()
            cfg=dict(config,api_name=api['api_name'],base_url=api['base_url'],model=api['model'],workers=24,
                     api_key_env='SCULPTOR_VLM_API_KEY',run_id=run_id,output_root=str(output))
            cfg['sam_candidates']=dict(config['sam_candidates'],batch_size=24,batch_wait_seconds=1,
                request_timeout_seconds=900,torch_num_threads=4,log_path=str(state/'sam_worker.log'))
            write_json(state/'config.json',cfg);write_json(state/'tasks.json',shard)
            env={k:v for k,v in os.environ.items() if not k.startswith('SCULPTOR_VLM_API_KEY')}
            env.update(SCULPTOR_VLM_API_KEY=api['api_key'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
            log=(state/'run.log').open('a');logs.append(log)
            proc=subprocess.Popen([sys.executable,'-u','-m','sculptor.release_bbox.pipeline.recheck','--worker',str(state)],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append((api['api_name'],state,proc))
            report['shards'].append(dict(api_name=api['api_name'],pid=proc.pid,state_directory=str(state),
                episodes=len(shard),releases=sum(len(t['selected_release_indices']) for t in shard)))
            print('STARTED',report['shards'][-1],flush=True)
        write_json(run/'plan.json',report);write_json(output/'plan.json',report)
        write_json(ROOT/'outputs/current_recheck_run.json',dict(run_id=run_id,run_directory=str(run),output=str(output),launcher_pid=os.getpid()))
        monitor(output,report,processes)
    finally:
        for log in logs:log.close()


if __name__=='__main__':main()
