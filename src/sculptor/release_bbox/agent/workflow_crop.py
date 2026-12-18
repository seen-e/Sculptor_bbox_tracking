"""Compatibility entry: shared first round, one box enclosing every target."""
from .client import Client


def process(sample,samples_root,out,config,resume=True,client_class=Client,sam_provider=None):
    from sculptor.release_bbox.release_scene.workflow import process as run
    config=dict(config,strategy='group_grid_v1')
    return run(sample,samples_root,out,config,resume,client_class)
