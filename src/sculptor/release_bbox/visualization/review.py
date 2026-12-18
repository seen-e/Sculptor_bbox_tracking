from pathlib import Path
import cv2,html
from sculptor.release_bbox.data.manifest import write_json
from sculptor.release_bbox.data.video import read_frame

def contact_sheet(task,out):
    out=Path(out)/str(task['dataset_id'])/f"episode_{task['episode_index']:06d}";out.mkdir(parents=True,exist_ok=True)
    rows=[];entries=[]
    for s in task['segments']:
        if s['phase']=='robot_return':continue
        a,b=s['start_frame'],s['end_frame'];indices=sorted({a,(a+b-1)//2,b-1})
        images=[]
        for i in indices:
            frame=read_frame(task,i);filename=f'segment_{s["segment_id"]:03d}_frame_{i:06d}.jpg'
            cv2.imwrite(str(out/filename),frame)
            images.append(f'<figure><img src="{filename}"><figcaption>frame {i} / {i/task["fps"]:.3f}s</figcaption></figure>')
            entries.append(dict(segment_id=s['segment_id'],phase=s['phase'],target_id=s['target_id'],frame_index=i,image=filename,width=frame.shape[1],height=frame.shape[0],status='awaiting_model',bbox_xyxy=None))
        rows.append('<h2>'+html.escape(s['phase']+' / '+str(s['target_id']))+'</h2><div>'+''.join(images)+'</div>')
    (out/'index.html').write_text('<meta charset="utf-8"><title>Target box input review</title><style>body{font:16px system-ui;margin:24px;background:#eef2f6}div{display:flex}figure{margin:8px;width:32%}img{width:100%}</style><h1>'+html.escape(task['task_id'])+'</h1><p>Input frames only. No model detections have been produced.</p>'+''.join(rows),encoding='utf-8')
    write_json(out/'keyframes.json',entries)
    return str(out/'index.html')


def detection_review(result,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for record in result['predictions']:
        frame=read_frame(result['source'],record['frame_index'])
        box=record['bbox_xyxy']
        if box is not None:
            x1,y1,x2,y2=map(round,box);cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,0),2)
        label=record['phase']+' / '+record['status']
        cv2.putText(frame,label,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,200,255),2)
        name=f"frame_{record['frame_index']:06d}.jpg";cv2.imwrite(str(out/name),frame)
        rows.append('<figure><img loading="lazy" src="'+name+'"><figcaption>'+html.escape(label)+' / frame '+str(record['frame_index'])+'</figcaption></figure>')
    (out/'index.html').write_text('<meta charset="utf-8"><style>body{font:16px system-ui}figure{display:inline-block;width:45%}img{width:100%}</style><h1>'+html.escape(result['task_id'])+'</h1>'+''.join(rows),encoding='utf-8')
