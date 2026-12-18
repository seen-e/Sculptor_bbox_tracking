import json, hashlib
from pathlib import Path
import pyarrow.parquet as pq
CAM='observation.images.cam1'

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def group_segments(segments,task_id):
    result=[];cycle=0
    for i,s in enumerate(segments):
        item={k:v for k,v in s.items() if k!='components'}
        item['segment_id']=i
        item['target_id']=None if s['phase']=='robot_return' else f'{task_id}:box:{cycle}'
        result.append(item)
        if s['phase']=='release':cycle+=1
    return result

def build(tasks_path,annotation_root,output):
    tasks=read_json(tasks_path)['tasks'];annotation_root=Path(annotation_root)
    metadata={};ready=[];excluded=[];unavailable=[]
    for task in tasks:
        did=task['dataset_id'];ep=task['episode_index'];root=Path(task['dataset_path'])
        annpath=annotation_root/str(did)/f'episode_{ep:06d}.json';ann=read_json(annpath)
        if not any(s['phase']=='release' for s in ann['segments']):
            excluded.append(dict(task_id=task['task_id'],reason='abnormal_no_release'));continue
        try:
            if did not in metadata:
                info=read_json(root/'meta/info.json');rows={}
                if CAM not in info['features']:raise ValueError('missing cam1')
                if info['codebase_version'].startswith('v3'):
                    cols=['episode_index']+['videos/'+CAM+'/'+k for k in ['chunk_index','file_index','from_timestamp','to_timestamp']]
                    for path in (root/'meta/episodes').rglob('*.parquet'):
                        for row in pq.read_table(path,columns=cols).to_pylist():rows[row['episode_index']]=row
                metadata[did]=(info,rows)
            info,rows=metadata[did]
            if info['codebase_version'].startswith('v3'):
                row=rows[ep];prefix='videos/'+CAM+'/'
                video=root/info['video_path'].format(video_key=CAM,chunk_index=row[prefix+'chunk_index'],file_index=row[prefix+'file_index'])
                start=float(row[prefix+'from_timestamp']);duration=float(row[prefix+'to_timestamp'])-start
            else:
                video=root/info['video_path'].format(video_key=CAM,episode_chunk=ep//info.get('chunks_size',1000),episode_index=ep)
                start=0.;duration=task['expected_frames']/task['fps']
            if not video.is_file():raise FileNotFoundError(str(video))
            if abs(duration-task['expected_frames']/task['fps'])>2/task['fps']:raise ValueError('video duration mismatch')
            segments=group_segments(ann['segments'],task['task_id'])
            if segments[0]['start_frame']!=0 or segments[-1]['end_frame']!=task['expected_frames']:raise ValueError('frame coverage mismatch')
            if any(a['end_frame']!=b['start_frame'] for a,b in zip(segments,segments[1:])):raise ValueError('noncontiguous annotation')
            ready.append(dict(task_id=task['task_id'],dataset_id=did,episode_index=ep,frames=task['expected_frames'],fps=task['fps'],camera=CAM,video_path=str(video),video_start_seconds=start,annotation_path=str(annpath),annotation_sha256=hashlib.sha256(annpath.read_bytes()).hexdigest(),segments=segments))
        except Exception as e:unavailable.append(dict(task_id=task['task_id'],reason=str(e)))
    report=dict(schema_version=1,annotation_root=str(annotation_root),tasks=ready,excluded=excluded,unavailable=unavailable)
    write_json(output,report)
    return {k:len(report[k]) for k in ['tasks','excluded','unavailable']}
