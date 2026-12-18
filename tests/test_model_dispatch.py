"""Check model selection without loading CUDA or model weights."""
import sys
import types
from unittest.mock import Mock

from sculptor.video_tracking.backend import SamBackend


def test_sam3_uses_standard_predictor_and_strict_weights(monkeypatch, tmp_path):
    constructor = Mock()
    module = types.ModuleType('sam3.model.sam3_video_predictor')
    module.Sam3VideoPredictor = constructor
    monkeypatch.setitem(sys.modules, 'torch', types.ModuleType('torch'))
    monkeypatch.setitem(sys.modules, 'sam3.model.sam3_video_predictor', module)
    config = {'model_type': 'sam3', 'checkpoint': '/models/sam3.pt'}
    backend = SamBackend(config, tmp_path / 'load.log')
    constructor.assert_called_once_with(checkpoint_path='/models/sam3.pt',
        strict_state_dict_loading=True, compile=False, async_loading_frames=False)
    assert backend.predictor is constructor.return_value
    assert backend.config is config
