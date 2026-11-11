"""Staged scheduling, strong fast-path guards, and exact reusable map templates."""
from types import MethodType

import numpy as np
import pytest

from fw_vps.alignment import AlignmentOptions, AlignmentStrategy, ExposureConfirmation, cache_matcher
from fw_vps.kernel import KernelOptions, kernel_transform, transform_points
from fw_vps.matching import ClassicalMatcher, Options


def tracker(**settings):
    s = AlignmentStrategy(cache_matcher(ClassicalMatcher(Options()), 'synthetic'),
        np.zeros((1000, 1000), np.uint8), KernelOptions(), AlignmentOptions(budget_ms=10000., **settings))
    s.anchor = np.array([500., 500.])
    s.anchor_epoch = 10.
    s.last_audit_epoch = 10.
    s.confirmed_streak = 3
    def match(self, image, probe, centre, angle, size):
        self.base.last_model = {'H': np.eye(3)}
        return dict(result='accepted_ground_point', inliers=40, inlier_ratio=.8,
                    inlier_coverage=.4, reprojection_rms_px=.5, ref_centre=[501., 500.],
                    kernel_size_px=size, kernel_footprint_fill=.3)
    s._match_kernel = MethodType(match, s)
    s._rotation = lambda *args: (0., {'fused': 0.}, None)
    return s


def run(s, epoch=11.):
    return s.match(np.zeros((100, 120), np.uint8), epoch, (60., 50.))


def test_strong_stable_candidate_takes_one_call_but_still_needs_confirmation():
    s = tracker()
    result = run(s)
    assert len(result['alignment_attempts']) == 1 and result['fast_tracking_used']
    assert result['scheduling_phase'] == 'tracking'
    assert not result['ambiguity_audit_performed']
    confirmation = ExposureConfirmation((1000, 1000), .3)
    assert confirmation.apply(result, 11.)['result'] == 'awaiting_confirmation'


def test_periodic_audit_forces_more_than_one_hypothesis():
    result = run(tracker(), 15.)
    assert result['audit_due'] and not result['fast_tracking_used']
    assert len(result['alignment_attempts']) == 3 and result['ambiguity_audit_performed']


def test_periodic_audit_preserves_spatial_ambiguity_rejection():
    s = tracker()
    original = s._match_kernel
    def match(image, probe, centre, angle, size):
        result = original(image, probe, centre, angle, size)
        result['ref_centre'] = [500.+500*angle, 500.]
        return result
    s._match_kernel = match
    result = run(s, 15.)
    assert result['result'] == 'ambiguous_search_candidates'
    assert s.pending is None and s.hint is None


@pytest.mark.parametrize('field,value', [('inliers', 29), ('inlier_ratio', .49),
    ('inlier_coverage', .14), ('reprojection_rms_px', 2.1), ('ref_centre', [600., 500.]),
    ('inliers', float('nan'))])
def test_weak_or_inconsistent_candidate_does_not_early_exit(field, value):
    s = tracker()
    original = s._match_kernel
    def match(*args):
        result = original(*args)
        result[field] = value
        # Keep NaN out of candidate ranking, while checking the guard directly.
        return result
    if field == 'inliers' and not np.isfinite(value):
        assert not s._strong_tracking_candidate({field: value}, 0.)
        return
    s._match_kernel = match
    assert not run(s)['fast_tracking_used']


def test_recovery_new_anchor_and_stale_acquisition_cannot_take_fast_path():
    s = tracker(); s.failures = 1
    assert run(s)['scheduling_phase'] == 'recovery'
    s = tracker(); s.confirmed_streak = 2
    assert not run(s)['fast_tracking_used']
    s = tracker(); s.anchor_epoch = 8.
    assert not run(s)['fast_tracking_used']
    s = tracker(); s.anchor = None; s.anchor_epoch = None
    assert run(s)['scheduling_phase'] == 'acquisition'


def test_excess_yaw_and_stricter_matcher_settings_block_fast_exit():
    s = tracker(); s._rotation = lambda *args: (.2, {'fused': 11.46}, None)
    assert not run(s)['fast_tracking_used']
    s = tracker(); s.base.options.min_inliers = 50
    assert not run(s)['fast_tracking_used']


def test_actual_fixed_grid_template_repeats_without_rotating_descriptors():
    s = tracker(); image = np.zeros((100, 120), np.uint8)
    a = s._reference_tile([501., 501.], .01, 300, image)
    b = s._reference_tile([503., 502.], .02, 300, image)
    np.testing.assert_array_equal(a[0], b[0]); assert a[1:] == b[1:]
    assert a[2] and np.linalg.norm(a[0]-[501., 501.]) <= 300*.125/np.sqrt(2)
    transform = kernel_transform(a[0], a[1], 300, 120, 100)
    np.testing.assert_allclose(transform_points([[59.5, 49.5]], transform)[0], a[0])
    c = s._reference_tile([530., 530.], .02, 300, image)
    assert not np.array_equal(a[0], c[0])


def test_boundary_template_uses_requested_pose_instead_of_invalid_snapping():
    s = tracker(); image = np.zeros((100, 120), np.uint8)
    centre, angle, tiled = s._reference_tile([145., 145.], .1, 300, image)
    assert not tiled and angle == .1
    np.testing.assert_array_equal(centre, [145., 145.])


def test_failed_confirmation_resets_fast_path_streak():
    s = tracker()
    s.observe_outcome({'result': 'awaiting_confirmation'}, 11.)
    assert s.confirmed_streak == 0
    s.observe_outcome({'result': 'too_few_inliers'}, 12.)
    assert s.confirmed_streak == 0


@pytest.mark.parametrize('settings', [dict(audit_interval_s=0.), dict(tile_angle_deg=30.),
    dict(tile_step_fraction=.5), dict(fast_min_confirmed=1), dict(fast_inlier_ratio=.2),
    dict(fast_inliers=10), dict(fast_max_age_s=float('nan'))])
def test_invalid_new_parameters_fail_explicitly(settings):
    with pytest.raises(ValueError):
        AlignmentOptions(**settings).validate()
