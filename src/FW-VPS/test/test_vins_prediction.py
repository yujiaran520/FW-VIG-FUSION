"""Causal motion prior, fail-open search, acquisition timing and configuration."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fw_vps.prediction import PredictionOptions, VinsPrediction, prediction_parameters


def predictor(**kwargs):
    return VinsPrediction(PredictionOptions(enabled=True, min_samples=2, **kwargs),
        [[.5, 0.], [0., -.5]], [[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]],
        np.diag([1., -1., -1., 1.]), [50., 50.], 60.)


def add(p, t, **kwargs):
    return p.add(t, kwargs.pop('position', [t-10., 0., 0.]), kwargs.pop('quaternion', [0., 0., 0., 1.]),
        kwargs.pop('velocity', [1., 0., 0.]), kwargs.pop('frame_id', 'map'), **kwargs)


def test_prediction_uses_relative_motion_not_absolute_position_and_extrapolates_bounded_age():
    p = predictor()
    for t in (10., 10.5, 11.):
        add(p, t)
    result = p.predict(11.2, 10.5, [100., 200.], 0.)
    assert result['valid'] and result['age_s'] == pytest.approx(.2)
    np.testing.assert_allclose(result['centre'], [101.4, 200.])
    p2 = predictor()
    for t in (10., 10.5, 11.):
        add(p2, t, position=[100000.+t-10., -99999., 0.])
    np.testing.assert_allclose(p2.predict(11.2, 10.5, [100., 200.], 0.)['centre'], result['centre'])


def test_world_yaw_converts_to_map_pixel_rotation_with_north_up_sign():
    p = predictor()
    add(p, 10., position=[0., 0., 0.], velocity=[0., 0., 0.])
    add(p, 11., position=[0., 0., 0.], velocity=[0., 0., 0.],
        quaternion=[0., 0., math.sin(math.pi/4), math.cos(math.pi/4)])
    assert p.predict(11., 10., [100., 100.], 0.)['angle'] == pytest.approx(-math.pi/2)


def test_disabled_is_default_and_no_input_no_anchor_stale_and_gap_are_explicit():
    assert PredictionOptions().enabled is False
    p = predictor()
    assert not p.predict(11., 10., [0., 0.], 0.)['valid']
    assert p.predict(11., None, None, 0.)['reason'] == 'waiting_for_vps_anchor'
    for t in (10., 10.5, 11.):
        add(p, t)
    assert p.predict(11.5, 10.5, [0., 0.], 0.)['reason'] == 'vins_stale_or_sync_gap'
    assert p.predict(11., 10.25, [0., 0.], 0.)['reason'] == 'vins_stale_or_sync_gap'
    assert p.predict(15., 10., [0., 0.], 0.)['reason'] == 'vps_anchor_stale'


def test_future_acquisition_samples_cannot_fill_current_pose():
    p = predictor()
    add(p, 10.); add(p, 10.5); add(p, 11.3)
    assert not p.predict(11.2, 10., [0., 0.], 0.)['valid']


@pytest.mark.parametrize('kwargs,reason', [({'frame_id': 'world'}, 'vins_frame_mismatch'),
    ({'child_frame_id': 'body'}, 'vins_frame_mismatch'),
    ({'velocity': [100., 0., 0.]}, 'vins_speed_rejected'),
    ({'position': [float('nan'), 0., 0.]}, 'nonfinite_vins'),
    ({'quaternion': [0., 0., 0., 0.]}, 'invalid_vins_attitude'),
    ({'position_variance': 1000.}, 'vins_covariance_rejected')])
def test_unhealthy_input_clears_history_and_starts_cooldown(kwargs, reason):
    p = predictor(); add(p, 10.); add(p, 10.1)
    assert add(p, 10.2, **kwargs) == reason
    assert not p.history
    assert p.predict(10.3, 10., [0., 0.], 0.)['reason'] == 'vins_health_cooldown'


def test_motion_jump_acceleration_and_time_reset_invalidate_input():
    p = predictor(); add(p, 10.)
    assert add(p, 10.1, position=[100., 0., 0.]) == 'vins_motion_jump'
    p = predictor(); add(p, 10.)
    assert add(p, 10.1, velocity=[5., 0., 0.]) == 'vins_motion_jump'
    p = predictor(); add(p, 10.); add(p, 10.1)
    assert add(p, 9.) == 'vins_time_reset'


def test_near_nadir_and_uncertainty_checks_do_not_supply_a_fake_prior():
    p = predictor(); add(p, 10., quaternion=[1., 0., 0., 0.]); add(p, 11., quaternion=[1., 0., 0., 0.])
    assert p.predict(11., 10., [0., 0.], 0.)['reason'] == 'vins_ray_geometry_rejected'
    p = predictor(max_radius_m=5.)
    add(p, 10.); add(p, 11.)
    assert p.predict(11., 10., [0., 0.], 0.)['reason'] == 'vins_uncertainty_too_large'


@pytest.mark.parametrize('kwargs', [dict(enabled='yes'), dict(topic=''), dict(max_age_s=0.),
    dict(history_s=1.), dict(min_samples=1), dict(max_radius_m=1.), dict(drift_m_s=float('nan'))])
def test_invalid_prediction_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        PredictionOptions(**kwargs).validate()


def test_config_mapper_preserves_explicit_switch_and_calibration():
    camera = dict(camera_matrix=np.eye(3).reshape(-1).tolist(), body_T_cam=np.eye(4).reshape(-1).tolist(), probe_pixel=[1., 2.])
    params = prediction_parameters({'frame_id': 'map', 'prediction': {'enabled': True}}, camera, 80.)
    assert params['prediction_enabled'] is True and params['prediction_height_m'] == 80.
    with pytest.raises(ValueError):
        prediction_parameters({'frame_id': 'map', 'prediction': {'frame_id': 'world', 'enabled': True}}, camera, 80.)
    with pytest.raises(ValueError):
        prediction_parameters({'frame_id': 'map', 'prediction': {'secret_unknown': True}}, camera, 80.)


def test_master_default_off_and_fused_feedback_rejected(tmp_path):
    from pathlib import Path
    import yaml
    from fw_vig_fusion.configuration import load_config
    root = Path(__file__).resolve().parents[3]
    cfg = load_config(root/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    assert cfg['vps']['common']['prediction']['enabled'] is False
    cfg['vps']['map'] = {'source': 'offline'}
    cfg['vps']['common']['prediction'].update(enabled=True, topic=cfg['ukf']['output_topic'])
    path = tmp_path/'credential_free.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='feedback'):
        load_config(path)


def test_guided_first_pass_can_end_early_but_audit_and_missing_prior_keep_old_search():
    from test_tiered_alignment import tracker, run
    s = tracker()
    s.prediction = SimpleNamespace(predict=lambda *a: dict(valid=True, reason='synthetic',
        centre=[501., 500.], angle=0., radius_px=20., radius_m=10.))
    result = run(s)
    assert result['vins_prediction_applied'] and result['vins_prediction_fast_used']
    assert len(result['alignment_attempts']) == 1
    assert result['alignment_attempts'][0]['stage'] == 'vins_predicted_region'
    result = run(s, 15.)
    assert not result['vins_prediction_applied'] and result['ambiguity_audit_performed']
    s = tracker()
    s.prediction = SimpleNamespace(predict=lambda *a: {'valid': False, 'reason': 'no_vins_input'})
    a = run(s)
    b = run(tracker())
    assert a['result'] == b['result'] and len(a['alignment_attempts']) == len(b['alignment_attempts'])


def test_inconsistent_guided_candidate_falls_back_to_ordinary_reference_region():
    from test_tiered_alignment import tracker, run
    s = tracker()
    s.prediction = SimpleNamespace(predict=lambda *a: dict(valid=True, reason='synthetic',
        centre=[700., 500.], angle=0., radius_px=10., radius_m=5.))
    result = run(s)
    assert result['alignment_attempts'][0]['result'] == 'vins_prior_inconsistent'
    assert result['alignment_attempts'][1]['stage'] == 'confirmed_local'
    assert not result['vins_prediction_fast_used']
