from pathlib import Path

import cv2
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

def test_loss_overlay_can_update_a_legacy_huber_config():
    base = 'combined_huber_enable: 0\nVisual_huber_value: 1.0\n'
    overlay = 'backend_loss_enabled: 1\nvisual_loss_scale: 2.0\nimu_loss_type: none\nvisual_loss_type: cauchy\n'
    assert merge_config_text(base, overlay) == (
        'backend_loss_enabled: 1\nvisual_loss_scale: 2.0\nimu_loss_type: "none"\nvisual_loss_type: "cauchy"\n')
    with pytest.raises(ValueError):
        merge_config_text(base, 'backend_loss_enabled: 1\ncombined_huber_enable: 0')
    with pytest.raises(ValueError):
        merge_config_text(base, 'visual_loss_type: caushy')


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


def test_staging_fgi_does_not_require_unused_loop_output(tmp_path):
    root = Path(__file__).resolve().parents[3]
    config = root / 'src/FW-VINS/config/FGI_Masala/fgi_mono_imu_gpu.yaml'
    staged, loop_enabled = stage_config(config, tmp_path / 'run')
    assert not loop_enabled and 'pose_graph_save_path:' not in staged.read_text()


@pytest.mark.parametrize('name', [
    'd435i_imu_mono.yaml',
    'cuav_imu_forward_mono.yaml',
    'cuav_imu_45deg_mono.yaml',
])
def test_fwaf_staging_overrides_svd_without_changing_calibration(tmp_path, name):
    root = Path(__file__).resolve().parents[3]
    base = root / 'src/FW-VINS/config/FWAF-VID' / name
    override = tmp_path / 'svd.yaml'
    values = dict(multiframe_svd_enabled=1, multiframe_svd_reprojection_px=2.5,
                  multiframe_svd_min_depth_m=0.12, multiframe_svd_min_ray_cross_sq=1e-8,
                  depth_admission_diagnostics=1)
    override.write_text(''.join(f'{key}: {value:.1e}\n' if key.endswith('_sq') else
                                f'{key}: {value}\n' for key, value in values.items()))
    staged, loop_enabled = stage_config(base, tmp_path / 'run', override)
    assert not loop_enabled
    before = cv2.FileStorage(str(base), cv2.FILE_STORAGE_READ)
    after = cv2.FileStorage(str(staged), cv2.FILE_STORAGE_READ)
    try:
        assert before.getNode('multiframe_svd_enabled').real() == 0
        assert all(after.getNode(key).real() == value for key, value in values.items())
        assert (after.getNode('T_cam_imu0').mat() == before.getNode('T_cam_imu0').mat()).all()
    finally:
        before.release()
        after.release()
