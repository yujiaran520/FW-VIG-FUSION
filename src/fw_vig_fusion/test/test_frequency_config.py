from pathlib import Path
import tempfile
import yaml
import pytest

from fw_vig_fusion.configuration import load_config,native_backend_frequency_hz,vio_throttle_parameters


ROOT=Path(__file__).resolve().parents[3]


def test_master_frequency_defaults_and_original_calibration_are_separate():
    import cv2
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    assert 'backend_frequency_hz' not in cfg['vins']
    assert cfg['vins']['ukf_input_frequency_hz']==0.
    assert native_backend_frequency_hz(cfg)==16.
    p=vio_throttle_parameters(cfg)
    assert p['source_frequency_hz']==16. and p['frequency_hz']==0.
    assert p['input_topic']==cfg['alignment']['output_topic']
    assert p['output_topic']!=p['input_topic']
    assert cfg['vps']['common']['schedule']['match_interval_ms']==1000.
    assert cfg['ukf']['frequency']==20.
    assert cfg['vps']['classical']['hamming_backend']=='cuda'
    assert cfg['vps']['common']['schedule']['opencv_threads']==6
    assert 'reuse_knn' not in cfg['vps']['classical']
    fs=cv2.FileStorage(cfg['vins']['config_file'],cv2.FILE_STORAGE_READ)
    try:assert fs.getNode('freq').real()==16. # Original reference file untouched.
    finally:fs.release()


def test_invalid_ukf_input_rate_is_rejected_without_copying_map_credentials():
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    cfg['vps']['map']={'source':'offline'}
    with tempfile.TemporaryDirectory(dir='/tmp/opencode') as d:
        path=Path(d)/'config.yaml'
        for invalid in (-1.,float('nan'),float('inf')):
            cfg['vins']['ukf_input_frequency_hz']=invalid
            path.write_text(yaml.safe_dump(cfg))
            with pytest.raises(ValueError,match='ukf_input_frequency_hz'):load_config(path)


def test_removed_backend_override_cannot_silently_change_estimator():
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml');cfg['vps']['map']={'source':'offline'}
    cfg['vins']['backend_frequency_hz']=10.
    with tempfile.TemporaryDirectory(dir='/tmp/opencode') as d:
        path=Path(d)/'config.yaml';path.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError,match='已移除'):load_config(path)


def test_installed_throttle_is_executable_for_ros_launch():
    import os
    from ament_index_python.packages import get_package_prefix
    binary=Path(get_package_prefix('fw_vig_fusion'))/'lib/fw_vig_fusion/vio_throttle.py'
    assert binary.is_file() and os.access(binary,os.X_OK)
