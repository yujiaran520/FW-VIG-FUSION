from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'src/FW-VINS/config/FGI_Masala'
OFFICIAL = Path(__file__).resolve().parent / 'fixtures/fgi_official'


@pytest.mark.parametrize('side', ['left', 'right'])
def test_camera_matches_official_raw_calibration(side):
    official = yaml.safe_load((OFFICIAL / f'{side}_camera.yaml').read_text())
    storage = cv2.FileStorage(str(CONFIG / f'{side}.yaml'), cv2.FILE_STORAGE_READ)
    try:
        assert storage.getNode('model_type').string() == 'PINHOLE'
        assert [storage.getNode(k).real() for k in ('image_width', 'image_height')] == official['resolution']
        projection = storage.getNode('projection_parameters')
        assert [projection.getNode(k).real() for k in ('fx', 'fy', 'cx', 'cy')] == pytest.approx(official['intrinsics'])
        distortion = storage.getNode('distortion_parameters')
        assert [distortion.getNode(k).real() for k in ('k1', 'k2', 'p1', 'p2')] == pytest.approx(official['distortion_coefficients'])
    finally:
        storage.release()


def test_extrinsics_noise_and_topics_match_sources():
    storage = cv2.FileStorage(str(CONFIG / 'fgi_stereo_imu.yaml'), cv2.FILE_STORAGE_READ)
    imu = yaml.safe_load((OFFICIAL / 'imu.yaml').read_text())
    T_body_imu = np.array(imu['T_BS']['data']).reshape(4, 4)
    try:
        transforms = []
        for index, side in enumerate(('left', 'right')):
            source = yaml.safe_load((OFFICIAL / f'{side}_camera.yaml').read_text())
            expected = np.linalg.inv(T_body_imu) @ np.array(source['T_BS']['data']).reshape(4, 4)
            actual = storage.getNode(f'body_T_cam{index}').mat()
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            assert np.linalg.det(actual[:3, :3]) == pytest.approx(1.0, abs=1e-6)
            transforms.append(actual)
        assert np.linalg.norm(transforms[0][:3, 3] - transforms[1][:3, 3]) == pytest.approx(0.30025, abs=1e-4)
        for key, original in {'acc_n': 'accelerometer_noise_density', 'gyr_n': 'gyroscope_noise_density',
                              'acc_w': 'accelerometer_random_walk', 'gyr_w': 'gyroscope_random_walk'}.items():
            assert storage.getNode(key).real() == pytest.approx(imu[original])
        assert storage.getNode('imu_noise_is_density').real() == 1
        assert storage.getNode('imu_topic').string() == '/imu/imu/data'
        assert storage.getNode('image0_topic').string() == '/left/downsample_raw'
        assert storage.getNode('image1_topic').string() == '/right/downsample_raw'
        for key in ('flapping_preintegration_enabled', 'structureless_initialization', 'loop_closure_enabled'):
            assert storage.getNode(key).real() == 0
    finally:
        storage.release()


def test_shared_left_mono_cuda_policy_and_no_double_distortion():
    from fw_vig_fusion.configuration import load_config, camera_setup, camera_topic
    cfg = load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    setup = camera_setup(cfg)
    assert camera_topic(cfg) == setup['output_topic'] == '/fgi/left/image_undistorted'
    assert setup['input_topic'] == '/left/downsample_raw'
    assert cfg['experiment']['playback_rate'] == 1.0
    assert cfg['experiment']['rviz'] is False
    assert cfg['experiment']['loop_closure'] is False
    assert cfg['geometry']['height_m'] == 60.0
    assert cfg['alignment']['mode'] == 'auto_motion'
    official = yaml.safe_load((OFFICIAL / 'left_camera.yaml').read_text())
    assert np.array(setup['body_T_cam']).reshape(4,4) == pytest.approx(np.array(official['T_BS']['data']).reshape(4,4))
    assert np.array(setup['camera_matrix']).reshape(3,3)[[0,1,0,1],[0,1,2,2]] == pytest.approx(official['intrinsics'])
    storage = cv2.FileStorage(setup['output_calibration'], cv2.FILE_STORAGE_READ)
    try:
        d = storage.getNode('distortion_parameters')
        assert all(d.getNode(k).real() == 0 for k in ('k1', 'k2', 'p1', 'p2'))
    finally:
        storage.release()
