import argparse,os,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
from sculptor.release_bbox.data.manifest import read_json,write_json
from .workflow import process
from .review import render

def main():
    p=argparse.ArgumentParser();p.add_argument('--samples',default='outputs/release_review_20/samples.json');p.add_argument('--config',default='configs/vlm_grid.json');p.add_argument('--output',required=True);p.add_argument('--limit',type=int);p.add_argument('--workers',type=int);p.add_argument('--no-resume',action='store_true');args=p.parse_args()
    config=read_json(args.config)
    if config.get('strategy') in ('sam_scene_three_round_v1','group_grid_v1','sam_candidates_then_grid_v1','crop_directional_v5'):
        raise ValueError('Use python3 -m box_bbox.release_scene.runner for fixed samples, or box_bbox.pipeline.release_bbox for episodes')
    global process
    if config.get('strategy')=='structured_cells_v3':
        from .workflow_v3 import process
    if config.get('strategy') in ['crop_directional_v5','sam_candidates_then_grid_v1']:
        from .workflow_crop import process
    if args.workers is not None:config['workers']=args.workers
    for k in ['workers','coarse_grid','refine_grid','max_refinement_rounds']:
        if not isinstance(config[k],int) or config[k]<1:raise ValueError(k+' must be positive integer')
    if not os.environ.get(config['api_key_env']):raise ValueError('Set '+config['api_key_env']+' before running')
    samples=read_json(args.samples)
    if args.limit is not None:samples=samples[:args.limit]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    lock=out/'.run.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    results=[]
    try:
        write_json(out/'run_config.json',config)
        with ThreadPoolExecutor(max_workers=config['workers']) as pool:
            futures=[pool.submit(process,s,Path(args.samples).parent,out,config,not args.no_resume) for s in samples]
            for future in as_completed(futures):
                r=future.result();results.append(r);print(r['sample_id'],r['status'],r.get('bbox_xyxy'),flush=True);render(out)
        summary=dict(samples=len(results),status_counts=dict(Counter(r['status'] for r in results)),api_calls_recorded=sum(r.get('api_calls',0) for r in results))
        write_json(out/'summary.json',summary)
        write_json(out/'model_verified_bboxes.json',[dict(sample_id=r['sample_id'],frame_index=r['selected_frame_index'],episode_seconds=r['episode_seconds'],bbox_xyxy=r['bbox_xyxy'],human_verified=False) for r in results if r['status']=='model_verified'])
        print(json.dumps(summary),flush=True)
    finally:
        from sculptor.release_bbox.sam_candidates.provider import close_workers
        close_workers()
        lock.unlink()
if __name__=='__main__':main()
