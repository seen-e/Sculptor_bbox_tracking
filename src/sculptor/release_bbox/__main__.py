import argparse
from pathlib import Path
from sculptor.release_bbox.data.manifest import build,read_json
from sculptor.release_bbox.pipeline.runner import run
from sculptor.release_bbox.visualization.review import contact_sheet,detection_review

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--tasks',required=True);p.add_argument('--annotations',required=True);p.add_argument('--output',default='input/episode_tasks.json')
    p=sub.add_parser('render');p.add_argument('--result',required=True);p.add_argument('--output',required=True)
    for name in ['review','run']:
        p=sub.add_parser(name);p.add_argument('--manifest',default='input/episode_tasks.json');p.add_argument('--task-id');p.add_argument('--limit',type=int);p.add_argument('--output',required=True)
        if name=='run':p.add_argument('--stride',type=int,default=1);p.add_argument('--workers',type=int,default=1);p.add_argument('--batch-size',type=int,default=8)
    args=parser.parse_args()
    if args.command=='render':detection_review(read_json(args.result),args.output);return
    if args.command=='prepare':print(build(args.tasks,args.annotations,args.output));return
    tasks=read_json(args.manifest)['tasks']
    if args.task_id:tasks=[t for t in tasks if t['task_id']==args.task_id]
    if args.limit is not None:tasks=tasks[:args.limit]
    if not tasks:parser.error('no matching tasks')
    if args.command=='review':
        for t in tasks:print(contact_sheet(t,args.output))
    else:
        report=run(tasks,args.output,args.stride,args.workers,args.batch_size)
        if any(x['status']=='failed' for x in report):raise SystemExit(1)
if __name__=='__main__':main()
