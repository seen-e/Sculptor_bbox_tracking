import hashlib,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from sculptor.release_bbox.data.manifest import write_json
from sculptor.release_bbox.data.video import read_frame,anchors
from sculptor.release_bbox.detection.http_backend import HTTPBackend,encode
from sculptor.release_bbox.detection.contracts import validate

def execute(task,out,stride,batch_size,backend_factory=HTTPBackend):
    backend=None;cache={};records=[]
    for segment in task['segments']:
        a,b=segment['start_frame'],segment['end_frame']
        indices=sorted(set(range(a,b,stride))|{b-1})
        if segment['phase']=='robot_return':
            records.extend(dict(frame_index=i,segment_id=segment['segment_id'],phase=segment['phase'],target_id=None,status='no_target',bbox_xyxy=None,confidence=1.,reason='robot_return phase convention') for i in indices)
            continue
        if backend is None:backend=backend_factory()
        target=segment['target_id']
        if target not in cache:cache[target]=[encode(i,read_frame(task,i)) for i in anchors(task,target)]
        for offset in range(0,len(indices),batch_size):
            requested=[encode(i,read_frame(task,i)) for i in indices[offset:offset+batch_size]]
            predicted=backend.predict(task,segment,cache[target],requested)
            dimensions={x['frame_index']:(x['width'],x['height']) for x in requested}
            for item in predicted:
                i=item['frame_index'];w,h=dimensions[i];value=validate(item,w,h)
                records.append(dict(frame_index=i,segment_id=segment['segment_id'],phase=segment['phase'],target_id=target,width=w,height=h,**value))
    records.sort(key=lambda x:x['frame_index'])
    result=dict(schema_version=1,task_id=task['task_id'],source=task,coordinate_system='original_pixels_xyxy',sampling_stride=stride,dense=stride==1,backend='http_model_service',identity_status='model_associated_not_independently_verified',predictions=records)
    path=Path(out)/str(task['dataset_id'])/f"episode_{task['episode_index']:06d}.json"
    write_json(path,result);return dict(task_id=task['task_id'],status='completed',path=str(path),frames=len(records))

def run(tasks,out,stride=1,workers=1,batch_size=8):
    if min(stride,workers,batch_size)<1:raise ValueError('positive stride/workers/batch required')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    lock=out/'.run.lock'
    with lock.open('x') as f:f.write('active')
    report=[]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(execute,t,out,stride,batch_size):t for t in tasks}
            for future in as_completed(futures):
                try:record=future.result()
                except Exception as e:record=dict(task_id=futures[future]['task_id'],status='failed',error=type(e).__name__+': '+str(e))
                report.append(record);print(record,flush=True)
        write_json(out/'summary.json',report)
    finally:lock.unlink()
    return report
