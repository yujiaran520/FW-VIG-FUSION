"""Dataset separation, total/branch grouping and effective parameter preservation."""
import copy
from pathlib import Path

import pytest
import yaml

from fw_vig_fusion.configuration import load_config
from fw_vps.parameters import CLASSICAL_KEYS, matcher_parameters
from fw_vps.prediction import prediction_settings, prediction_parameters


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT/'src/fw_vig_fusion/config'


def test_fgi_profile_keeps_the_existing_default_settings_and_backend():
    cfg = load_config(CONFIG/'fgi_vig_fusion.yaml')
    assert cfg['profile'] == dict(dataset='FGI_Masala',ready=True,status='tested_on_fgi')
    assert cfg['vps']['backend'] == 'classical'
    assert set(cfg['vps']['classical']) == CLASSICAL_KEYS
    p = matcher_parameters(cfg['vps'])
    assert p['alignment_budget_ms'] == 900. and p['alignment_max_attempts'] == 3
    assert p['alignment_fast_min_confirmed'] == 3 and p['alignment_tile_angle_deg'] == 5.
    assert p['kernel_failure_growth_interval'] == 2 and p['kernel_size_px'] == 300
    assert p['min_inliers'] == 20 and p['min_inlier_ratio'] == .3
    assert p['max_features'] == 16000 and p['akaze_threshold'] == .0003
    assert p['match_interval_ms'] == 1000. and p['opencv_threads'] == 6
    assert p['position_covariance_xy'] == 4.
    assert prediction_settings(cfg['vps'])['enabled'] is False


def test_fw_template_has_no_fgi_map_calibration_height_or_private_credential():
    cfg = yaml.safe_load((CONFIG/'fw_vig_fusion.yaml').read_text())
    assert cfg['profile']['dataset'] == 'FWAF-VID' and cfg['profile']['ready'] is False
    assert cfg['vins']['enabled'] is False and cfg['vps']['enabled'] is False
    assert cfg['vins']['config_file'] == '' and cfg['vps']['reference_image'] == ''
    assert cfg['experiment'] is None and cfg['geometry']['height_m'] is None
    assert cfg['vps']['map']['mapbox']['access_token'] == ''
    assert 'bounds_wgs84' not in cfg['vps']['map']['mapbox']
    with pytest.raises(ValueError,match='尚未验证'):
        load_config(CONFIG/'fw_vig_fusion.yaml')


def test_new_grouping_and_legacy_frozen_flat_mapping_have_the_same_node_contract():
    cfg = load_config(CONFIG/'fgi_vig_fusion.yaml')
    expected = matcher_parameters(cfg['vps'])
    legacy = {'classical':copy.deepcopy(expected)}
    assert matcher_parameters(legacy) == expected
    assert 'expected_scale' not in expected  # Derived from calibration/height, not an independent ROS override.


@pytest.mark.parametrize('group,key', [('search','budegt_ms'),('template','kernel_size_px'),
                                     ('quality','minimum_inliers'),('schedule','thread_count')])
def test_unknown_grouped_fields_fail_instead_of_silently_using_defaults(group,key):
    with pytest.raises(ValueError,match='Unknown'):
        matcher_parameters({'common':{group:{key:1}},'classical':{}})


def test_shared_fields_cannot_be_hidden_in_the_traditional_section():
    with pytest.raises(ValueError,match='move shared fields'):
        matcher_parameters({'common':{'quality':{'min_inliers':20}},'classical':{'min_inliers':10}})


def test_grouped_prediction_and_legacy_prediction_map_to_the_same_ros_parameters():
    camera = dict(camera_matrix=[1.,0.,0.,0.,1.,0.,0.,0.,1.],
        body_T_cam=[1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.],probe_pixel=[0.,0.])
    old = {'frame_id':'map','prediction':{'enabled':True,'max_age_s':.35}}
    new = {'frame_id':'map','common':{'prediction':dict(old['prediction'])}}
    assert prediction_parameters(new,camera,60.) == prediction_parameters(old,camera,60.)
    new['prediction'] = {'enabled':False}
    with pytest.raises(ValueError,match='duplicate'):
        prediction_settings(new)


def test_backend_switch_does_not_change_common_search_or_quality():
    cfg = load_config(CONFIG/'fgi_vig_fusion.yaml')
    before = matcher_parameters(cfg['vps'])
    cfg['vps']['backend'] = 'onnx'
    assert matcher_parameters(cfg['vps']) == before


def test_non_boolean_profile_guard_is_rejected_without_opening_dataset(tmp_path):
    path = tmp_path/'invalid.yaml'
    path.write_text('profile:\n  ready: "false"\n')
    with pytest.raises(ValueError,match='profile.ready'):
        load_config(path)


def test_parameter_description_covers_every_public_grouped_setting():
    cfg = yaml.safe_load((CONFIG/'fgi_vig_fusion.yaml').read_text())
    text = (CONFIG/'VPS参数设置说明.md').read_text()
    for group in cfg['vps']['common'].values():
        assert all('`'+key+'`' in text for key in group)
    assert all('`'+key+'`' in text for key in cfg['vps']['classical'])
    assert all('`'+key+'`' in text for key in cfg['vps']['onnx'])
