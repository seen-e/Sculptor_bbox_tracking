"""Run the fixed 20 release samples, grouped into episode-level jobs."""
import argparse
import hashlib
import shutil
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from sculptor.release_bbox.sam_candidates.io import read_json,write_json
from sculptor.release_bbox.sam_candidates.provider import close_workers
from .workflow import process

def prepare(source,out):
    path=out/'input_manifest.json'
    if path.exists():return read_json(path)
    records=[]
    for entry in read_json(source/'selection.json')['samples']:
        old=read_json(source/entry['sample_id']/'sample.json')
        sample=read_json(Path(old['source_directory'])/'sample.json')
        episode=Path(entry['dataset_id'])/f"episode_{entry['episode_index']:06d}"
        release=f"release_{entry['release_index']:03d}";dest=out/episode/release;dest.mkdir(parents=True,exist_ok=True)
        frames=[]
        for frame in old['context_frames']:
            filename=Path(frame['image']);(dest/filename).parent.mkdir(parents=True,exist_ok=True)
            src=source/entry['sample_id']/filename;shutil.copyfile(src,dest/filename)
            frames.append(dict(frame,image=str(Path(release)/filename)))
        sample.update(output_name=release,frames=frames)
        write_json(dest/'sample.json',sample)
        records.append(dict(sample_id=entry['sample_id'],episode_directory=str(episode),release_directory=str(episode/release),sample=sample))
    manifest=dict(samples=records,sample_count=len(records),source_selection=str(source/'selection.json'),
        source_selection_sha256=hashlib.sha256((source/'selection.json').read_bytes()).hexdigest(),
        note='Same 20 release intervals, rerun round 1; chosen frame may change. No old target description or bbox fed to new VLM calls.')
    write_json(path,manifest);return manifest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--tasks',type=Path,help='Episode task manifest, required for midpoint selection')
    parser.add_argument('--workers',type=int,default=24);parser.add_argument('--review-only',action='store_true');args=parser.parse_args()
    config=read_json(args.config);config['workers']=args.workers
    if args.review_only:
        from .review import render
        render(args.output);return
    if args.workers<1:raise ValueError('workers must be positive')
    args.output.mkdir(parents=True,exist_ok=True);manifest=prepare(args.source,args.output);groups=defaultdict(list)
    if (config['strategy'] in ('sam_scene_midpoint_v2','sam_scene_three_round_v1') or
        (config['strategy']=='release_bbox_v3' and config.get('frame_selection_mode','vlm')=='midpoint')):
        from sculptor.release_bbox.midpoint_scene.prepare import ensure_midpoint
        if args.tasks is None:raise ValueError('--tasks is required for midpoint selection')
        tasks={(t['dataset_id'],t['episode_index']):t for t in read_json(args.tasks)['tasks']}
        for row in manifest['samples']:
            sample=row['sample'];task=tasks[sample['dataset_id'],sample['episode_index']]
            ensure_midpoint(sample,args.output/row['episode_directory'],task)
            write_json(args.output/row['release_directory']/'sample.json',sample)
        write_json(args.output/'input_manifest.json',manifest)
    for row in manifest['samples']:groups[row['episode_directory']].append(row)
    if config['strategy'] not in ('release_bbox_v3','sam_scene_midpoint_v2','sam_scene_three_round_v1','group_grid_v1','sam_candidates_then_grid_v1','crop_directional_v5'):raise ValueError('unsupported strategy')
    write_json(args.output/'run_config.json',config)
    results=[]
    def episode(rows):
        records=[]
        for row in rows:
            folder=args.output/row['episode_directory']
            result=process(row['sample'],folder,folder,config)
            record=dict(sample_id=row['sample_id'],result=row['release_directory']+'/result.json',
                status=result['status'],selected_frame_index=result.get('selected_frame_index'),
                needs_human_review=result.get('needs_human_review'),review_status=result.get('review_status'),review_reasons=result.get('review_reasons',[]),
                identified_target_count=result.get('identified_target_count',len(result.get('selection',{}).get('targets',[]))),
                selected_target_count=result.get('selected_target_count',0),candidate_counts=result.get('candidate_counts'),error=result.get('error'))
            records.append(record);print(record,flush=True)
        return records
    lock=args.output/'.run.lock'
    with lock.open('x') as stream:stream.write(str(__import__('os').getpid()))
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(episode,rows) for rows in groups.values()]
            for future in as_completed(jobs):
                results+=future.result()
                write_json(args.output/'pending_human_review.json',[r for r in results if r.get('needs_human_review')])
                write_json(args.output/'summary.json',dict(completed=len(results),total=len(manifest['samples']),
                    episode_workers=args.workers,episodes=len(groups),statuses=dict(Counter(r['status'] for r in results)),samples=results))
    finally:close_workers();lock.unlink()
    from .review import render
    render(args.output)


if __name__=='__main__':main()
