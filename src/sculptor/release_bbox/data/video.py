import subprocess
import cv2
import numpy as np

def read_frame(task,index):
    if not 0<=index<task['frames']:raise ValueError('frame outside episode')
    seconds=task['video_start_seconds']+index/task['fps']
    data=subprocess.check_output(['ffmpeg','-v','error','-ss',str(seconds),'-i',task['video_path'],'-frames:v','1','-f','image2pipe','-vcodec','png','-threads','1','-'])
    frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if frame is None:raise ValueError('cannot decode source frame')
    return frame

def anchors(task,target_id):
    result=[]
    for s in task['segments']:
        if s['target_id']==target_id:
            a,b=s['start_frame'],s['end_frame']
            result.extend([a,(a+b-1)//2,b-1])
    return sorted(set(result))
