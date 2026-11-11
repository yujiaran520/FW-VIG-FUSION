import pytest

from fw_vig_fusion.runtime_config import merge_config_text
from fw_vig_fusion.fw_vins_launcher import stage_config


def test_overlay_preserves_calibration_text():
    calibration='%YAML:1.0\nbody_T_cam0: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: d\n   data: [1.,0.,0.,0.]\n'
    original=calibration+'loop_closure_enabled: 0\n'
    assert merge_config_text(original,'loop_closure_enabled: 1\n')==calibration+'loop_closure_enabled: 1\n'


@pytest.mark.parametrize('overlay',[
    'loop_closure_enabled: true', 'flapping_frequency_hz: .nan',
    'imu_clipping_limits: [0,0,0]', 'unknown_option: 1',
    'loop_closure_enabled: 0\nloop_closure_enabled: 1',
])
def test_invalid_overlays_fail(overlay):
    with pytest.raises(ValueError):merge_config_text('imu: 1\n',overlay)


def test_duplicate_base_fails():
    with pytest.raises(ValueError):merge_config_text('imu: 1\nimu: 0\n','loop_closure_enabled: 0')


def test_loop_strings_are_preserved():
    result=merge_config_text('imu: 1\n','loop_vins_topic_prefix: ""\nloop_vocabulary_file: "/path with spaces/brief.bin"')
    assert 'loop_vins_topic_prefix: ""' in result
    assert 'loop_vocabulary_file: "/path with spaces/brief.bin"' in result


def test_staged_launch_preserves_input_and_rejects_reuse(tmp_path):
    camera=tmp_path/'camera.yaml';camera.write_text('camera calibration')
    original='%YAML:1.0\nimu: 1\ncam0_calib: camera.yaml\noutput_path: results/flight\npose_graph_save_path: results/graph\n'
    config=tmp_path/'vins.yaml';config.write_text(original)
    output=tmp_path/'run'
    staged,loop_enabled=stage_config(config,output)
    assert not loop_enabled and config.read_text()==original
    assert str(camera) in staged.read_text() and str(output) in staged.read_text()
    with pytest.raises(ValueError):stage_config(config,output)
