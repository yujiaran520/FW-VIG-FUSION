from pathlib import Path
import pytest
import yaml

from fw_vps.onnx_matching import OnnxOptions, onnx_parameters
from fw_vps.parameters import matcher_parameters
from fw_vig_fusion.configuration import load_config


ROOT = Path(__file__).resolve().parents[3]


def test_master_onnx_paths_are_local_and_vio_is_not_throttled(tmp_path):
    profile = ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml'
    cfg = load_config(profile)
    assert cfg['vps']['backend'] == 'onnx' and cfg['vins']['ukf_input_frequency_hz'] == 0.
    declared = yaml.safe_load(profile.read_text())['vps']['onnx']
    for key in ('onnx_superpoint_path', 'onnx_lightglue_path'):
        path = Path(declared[key])
        assert path.parent == Path('ThirdParty/supervins_onnx/models')
        assert Path(cfg['vps']['onnx'][key]) == (ROOT/path).resolve()
    # Interface validation only: do not require or execute unpublished model weights.
    options=dict(cfg['vps']['onnx'])
    for key in ('onnx_superpoint_path','onnx_lightglue_path'):
        fixture=tmp_path/(key+'.onnx');fixture.write_bytes(b'synthetic interface contract; never inferred')
        options[key]=str(fixture)
    OnnxOptions(**options).validate()


def test_switching_matcher_preserves_scheduling_search_quality_and_vins_config():
    cfg = load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    original = matcher_parameters(cfg['vps'])
    vins = Path(cfg['vins']['config_file']); before = vins.read_bytes()
    onnx = dict(original, **onnx_parameters(cfg['vps']))
    for key in ('match_interval_ms', 'confirmation_frames', 'min_inliers', 'min_inlier_ratio',
                'min_inlier_coverage', 'max_jacobian_condition', 'max_center_extrapolation_ratio',
                'alignment_budget_ms', 'alignment_max_attempts', 'query_scale'):
        assert onnx[key] == original[key]
    assert original == matcher_parameters(cfg['vps']) and before == vins.read_bytes()
    assert onnx['matching_backend'] == 'onnx'


def test_onnx_launch_selects_shared_node_not_the_legacy_deep_node(monkeypatch):
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location('onnx_launch_test', ROOT/'src/fw_vig_fusion/launch/fw_vig_fusion.launch.py')
    launch = importlib.util.module_from_spec(spec); spec.loader.exec_module(launch)
    nodes = []
    class FakeNode:
        def __init__(self, **kwargs):
            self.values = kwargs; nodes.append(kwargs)
    values = dict(config=str(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml'), backend='onnx',
        start_vins='', vps_enabled='', record_directory='')
    monkeypatch.setattr(launch, 'LaunchConfiguration', lambda name: SimpleNamespace(perform=lambda ctx: values[name]))
    monkeypatch.setattr(launch, 'validate_runtime', lambda cfg: None) # No expired map access/download.
    monkeypatch.setattr(launch, 'Node', FakeNode)
    monkeypatch.setattr(launch, 'OnProcessExit', lambda **kw: None)
    monkeypatch.setattr(launch, 'RegisterEventHandler', lambda *args, **kw: None)
    launch._launch(None)
    shared = [n for n in nodes if n['executable'] == 'fw_vps_node.py']
    assert len(shared) == 1
    assert all(n['package'] in ('fw_vig_fusion','fw_ukf','fw_vps') for n in nodes)
    p = shared[0]['parameters'][0]
    assert p['matching_backend'] == 'onnx' and p['match_interval_ms'] == 1000.
    assert p['confirmation_frames'] == 2 and p['min_inliers'] == 20 and p['min_inlier_ratio'] == .3
    assert p['alignment_budget_ms']==900. and p['alignment_max_attempts']==3
    assert not any(k.startswith('recovery_') or k=='search_strategy' for k in p)


def test_config_cannot_reintroduce_retired_search_methods(tmp_path):
    payload=yaml.safe_load((ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml').read_text())
    payload['vps']['map']={'source':'offline'}  # Never copy local credentials into test artifacts.
    payload['vps']['classical']['search_strategy']='features'
    path=tmp_path/'legacy.yaml';path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError,match='remove retired parameters'):load_config(path)
