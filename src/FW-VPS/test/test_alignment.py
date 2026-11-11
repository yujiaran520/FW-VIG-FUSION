from dataclasses import replace
from types import MethodType

import numpy as np
import pytest

from fw_vps.alignment import (CachedOnnxMatcher, CachedClassicalMatcher, AlignmentOptions, AlignmentStrategy,
                              ExposureConfirmation, FeatureCache,cache_matcher,validate_alignment_parameters)
from fw_vps.kernel import KernelOptions
from fw_vps.matching import ClassicalMatcher, Features, Options
from fw_vps.onnx_matching import OnnxOptions


def strategy(**kwargs):
    return AlignmentStrategy(cache_matcher(ClassicalMatcher(Options()),'synthetic'), np.zeros((1000, 1000), np.uint8),
                             KernelOptions(), AlignmentOptions(**kwargs))


def fake_match(self, image, probe, centre, angle, size):
    return dict(result='too_few_matches', kernel_center=list(centre), kernel_size_px=size,
                kernel_angle_deg=np.degrees(angle), inliers=0)


def test_cold_failure_progresses_orientations_before_scales():
    s = strategy(max_attempts=1)
    s._match_kernel = MethodType(fake_match, s)
    attempts = [s.match(np.zeros((100, 100), np.uint8), float(t), (50, 50))['alignment_attempts'][0]
                for t in range(1, 18)]
    assert [a['angle_deg'] for a in attempts[:8]] == pytest.approx(list(range(0, 360, 45)))
    assert [a['size_px'] for a in attempts] == [300]*8+[240]*8+[375]
    assert s.anchor is None
    with pytest.raises(ValueError, match='strictly increasing'):
        s.match(np.zeros((100, 100), np.uint8), 17., (50, 50))


def test_budget_stops_adding_calls_but_reports_uninterruptible_overrun(monkeypatch):
    clock = [0.]
    monkeypatch.setattr('fw_vps.alignment.time.monotonic', lambda: clock[0])
    s = strategy(budget_ms=10., max_attempts=3)
    def slow(*args):
        clock[0] += .02
        return fake_match(*args)
    s._match_kernel = MethodType(slow, s)
    result = s.match(np.zeros((100, 100), np.uint8), 1., (50, 50))
    assert len(result['alignment_attempts']) == 1 and result['budget_overrun']


def test_confirmation_rejects_duplicates_jumps_bounds_and_nonconsecutive_passes():
    c = ExposureConfirmation((1000, 1000), .3)
    passed = dict(result='accepted_ground_point', ref_centre=[100., 100.],rotation_methods_deg={'fused':0.})
    assert c.apply(passed, 1.)['result'] == 'awaiting_confirmation'
    assert c.apply(passed, 1.)['result'] == 'position_jump_rejected'
    assert c.apply(passed, 2.)['result'] == 'awaiting_confirmation'
    assert c.apply(passed, 3.)['result'] == 'accepted_ground_point'
    c.apply({'result': 'too_few_inliers'}, 4.)
    assert c.apply(passed, 5.)['result'] == 'awaiting_confirmation'
    assert c.apply(dict(passed, ref_centre=[500., 500.]), 6.)['result'] == 'position_jump_rejected'
    assert c.apply(dict(passed, ref_centre=[-1., 100.]), 7.)['result'] == 'outside_reference'


def test_confirmation_rotation_is_wrapped_and_must_agree():
    c = ExposureConfirmation((1000, 1000), .3)
    def candidate(angle):
        return dict(result='accepted_ground_point', ref_centre=[100., 100.], rotation_methods_deg={'fused': angle})
    assert c.apply(candidate(179.), 1.)['result'] == 'awaiting_confirmation'
    assert c.apply(candidate(-179.), 2.)['result'] == 'accepted_ground_point'
    assert c.apply(candidate(90.), 3.)['result'] == 'confirmation_rotation_jump_rejected'


def test_cache_is_bounded_and_identity_separated():
    cache = FeatureCache('map-and-model-hash', max_entries=1, max_bytes=100)
    def make():
        return Features(np.zeros((2, 2)), None, (8, 8))
    assert cache.get('a', make) is cache.get('a', make)
    cache.get('b', make)
    assert len(cache.items) == 1 and cache.bytes == 32
    cache.get('a', make)
    assert cache.hits == 1 and cache.misses == 3
    other = FeatureCache('different-map')
    assert other.get('a', make) is not cache.get('a', make)


def test_classical_cache_matches_real_extraction_and_invalidates_detector_settings():
    image=np.random.default_rng(25).integers(0,256,(128,128),dtype=np.uint8)
    options=Options(akaze_threshold=.0003)
    m=CachedClassicalMatcher(options,FeatureCache('map'),FeatureCache('query',2))
    actual=ClassicalMatcher(options).extract(image)
    cached=m.extract(image)
    assert np.array_equal(cached.points,actual.points)
    assert np.array_equal(cached.descriptors,actual.descriptors)
    assert m.extract(image) is cached
    m.options=replace(options,max_features=20)
    assert len(m.extract(image).points)<=20 and m.reference_cache.misses==2
    local=m.spawn_local(options)
    assert local.reference_cache is m.reference_cache and local.query_cache is m.query_cache
    local.exposure=1.;local.extract(image,True);local.extract(image,True)
    assert m.query_cache.hits==1
    local.exposure=2.;local.extract(image,True)
    assert m.query_cache.misses==2


def test_exact_pixels_exposure_resize_and_template_identity_control_reuse():
    class Runner:
        calls = 0
        def extract(self, image):
            self.calls += 1
            return np.array([[1., 1.]], np.float32), np.ones(1), np.zeros((1, 256), np.float32)
    runner = Runner()
    m = CachedOnnxMatcher(Options(), OnnxOptions(), runner, FeatureCache('map'), FeatureCache('query', 2))
    image = np.zeros((32, 32), np.uint8)
    m.exposure = 1.
    m.extract(image, True); m.extract(image, True)
    assert runner.calls == 1
    m.exposure = 2.; m.extract(image, True)
    m.options = replace(m.options, query_scale=.5); m.extract(image, True)
    m.extract(image); m.extract(image)
    assert runner.calls == 4
    m.context = ('new-angle',); m.extract(image)
    image[0, 0] = 1; m.extract(image)
    assert runner.calls == 6


def test_ambiguous_hypotheses_cannot_create_hint_or_anchor():
    s = strategy(max_attempts=2, budget_ms=10000.)
    def accepted(self, image, probe, centre, angle, size):
        self.base.last_model = {'H': np.eye(3)}
        return dict(result='accepted_ground_point', inliers=20, ref_centre=[100.+100*angle, 100.],
                    kernel_size_px=size)
    s._match_kernel = MethodType(accepted, s)
    s._rotation = lambda *args: (0., {'fused': 0.}, None)
    result = s.match(np.zeros((100, 100), np.uint8), 1., (50, 50))
    assert result['result'] == 'ambiguous_search_candidates'
    assert s.hint is None and s.pending is None and s.anchor is None


def test_hint_does_not_commit_until_independent_confirmation():
    s = strategy(max_attempts=1)
    def accepted(self, image, probe, centre, angle, size):
        self.base.last_model = {'H': np.eye(3)}
        return dict(result='accepted_ground_point', inliers=20, ref_centre=[100., 100.], kernel_size_px=size)
    s._match_kernel = MethodType(accepted, s)
    s._rotation = lambda *args: (0., {'fused': 0.}, None)
    c = ExposureConfirmation((1000, 1000), .3)
    result = c.apply(s.match(np.zeros((100, 100), np.uint8), 1., (50, 50)), 1.)
    s.observe_outcome(result, 1.)
    assert s.anchor is None and s.hint is not None
    result = c.apply(s.match(np.zeros((100, 100), np.uint8), 2., (50, 50)), 2.)
    assert result['alignment_attempts'][0]['stage'] == 'unconfirmed_search_hint'
    s.observe_outcome(result, 2.)
    assert s.anchor == pytest.approx([100., 100.])


@pytest.mark.parametrize('key',['search_strategy','coarse_to_fine','kernel_global_fallback','recovery_motion_guidance'])
def test_retired_alignment_switches_are_rejected(key):
    with pytest.raises(ValueError,match='remove retired parameters'):
        validate_alignment_parameters({key:True})


def test_alignment_cannot_disable_the_feature_cache():
    with pytest.raises(ValueError,match='requires an exact feature cache'):
        AlignmentStrategy(ClassicalMatcher(Options()),np.zeros((1000,1000),np.uint8),KernelOptions(),AlignmentOptions())


@pytest.mark.parametrize('angle',[None,float('nan'),float('inf')])
def test_confirmation_requires_a_finite_rotation(angle):
    c=ExposureConfirmation((1000,1000),.3)
    result=c.apply(dict(result='accepted_ground_point',ref_centre=[100.,100.],rotation_methods_deg={'fused':angle}),1.)
    assert result['result']=='invalid_rotation' and c.count==0


def test_confirmation_uses_the_shared_configured_limits():
    good=dict(result='accepted_ground_point',ref_centre=[100.,100.],rotation_methods_deg={'fused':0.})
    c=ExposureConfirmation((1000,1000),.3,max_speed_m_s=1.,position_slack_m=0.)
    c.apply(good,1.)
    assert c.apply(dict(good,ref_centre=[120.,100.]),2.)['result']=='position_jump_rejected'
    c=ExposureConfirmation((1000,1000),.3,max_gap_s=.5)
    c.apply(good,1.)
    assert c.apply(good,2.)['result']=='awaiting_confirmation'
    c=ExposureConfirmation((1000,1000),.3,max_rotation_change_deg=10.)
    c.apply(good,1.)
    assert c.apply(dict(good,rotation_methods_deg={'fused':20.}),2.)['result']=='confirmation_rotation_jump_rejected'
