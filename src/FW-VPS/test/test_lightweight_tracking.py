"""MNN evidence, same-exposure LG fallback, audit/age/confirmation guards; CPU-only."""
from dataclasses import replace

import numpy as np
import pytest

from fw_vps.alignment import AlignmentOptions, AlignmentStrategy, ExposureConfirmation, cache_matcher
from fw_vps.kernel import KernelOptions
from fw_vps.matching import Options
from fw_vps.onnx_matching import OnnxMatcher, OnnxOptions, mutual_descriptor_matches


def descriptors(n=48):
    return np.random.default_rng(42).normal(size=(n, 256)).astype(np.float32)


def test_mnn_preserves_original_descriptor_indices_and_is_mutual():
    a=descriptors();permutation=np.random.default_rng(7).permutation(len(a));b=a[permutation].copy()
    a[5]=0.;b[permutation==5]=0.
    pairs,scores=mutual_descriptor_matches(a,b)
    assert len(pairs)==47 and len(set(pairs[:,0]))==47 and len(set(pairs[:,1]))==47
    assert all(i==permutation[j] for i,j in pairs)
    assert 5 not in pairs[:,0] and np.min(scores)>.999
    assert np.allclose(a[0],descriptors()[0])


def test_duplicate_ambiguous_descriptors_and_nonmutual_matches_do_not_count():
    a=descriptors(4);b=np.vstack([a[0],a[0],a[1],a[2],a[3]])
    pairs,_=mutual_descriptor_matches(a,b)
    assert 0 not in pairs[:,0]
    a=np.vstack([a[1],a[1],a[2],a[3]])
    pairs,_=mutual_descriptor_matches(a,b)
    assert sum(j==2 for i,j in pairs)==1


@pytest.mark.parametrize('a,b',[(np.zeros((0,256)),np.zeros((2,256))),
    (np.zeros((2,256)),np.zeros((2,256))),(descriptors(1),descriptors(2))])
def test_sparse_or_zero_descriptors_never_pad_evidence(a,b):
    pairs,scores=mutual_descriptor_matches(a,b)
    assert pairs.shape==(0,2) and scores.shape==(0,)


@pytest.mark.parametrize('a,b,ratio,similarity',[
    (np.ones((2,128)),np.ones((2,256)),.8,.7),
    (np.full((2,256),np.nan),np.ones((2,256)),.8,.7),
    (descriptors(2),descriptors(2),1.,.7),(descriptors(2),descriptors(2),.8,0.),
    (descriptors(2),descriptors(2),float('nan'),.7)])
def test_invalid_mnn_contract_rejected(a,b,ratio,similarity):
    with pytest.raises(ValueError):mutual_descriptor_matches(a,b,ratio,similarity)


class Runner:
    def __init__(self):self.lg_calls=0;self.extract_calls=0
    def extract(self,image):
        self.extract_calls+=1;h,w=image.shape
        p=np.array([[x,y] for y in np.linspace(10,h-11,6) for x in np.linspace(10,w-11,8)],np.float32)
        return p,np.ones(len(p),np.float32),descriptors(len(p))
    def match(self,p0,d0,p1,d1):
        self.lg_calls+=1
        return np.column_stack([np.arange(len(p0)),np.arange(len(p0))]).astype(np.int64),np.ones(len(p0),np.float32)


def tracker(enabled=True,**settings):
    runner=Runner();base=OnnxMatcher(Options(),OnnxOptions(onnx_tracking_enabled=enabled,**settings),runner)
    s=AlignmentStrategy(cache_matcher(base,'synthetic'),np.zeros((1000,1000),np.uint8),
        KernelOptions(),AlignmentOptions(budget_ms=10000.))
    s.anchor=np.array([500.,500.]);s.anchor_epoch=10.;s.last_audit_epoch=10.
    s.confirmed_streak=3;s.last_lightglue_confirmed_epoch=10.
    return s,runner


def run(s,epoch=11.):return s.match(np.zeros((100,120),np.uint8),epoch,(60.,50.))


def test_strong_direct_map_match_skips_lg_but_does_not_skip_outer_confirmation():
    s,runner=tracker();r=run(s)
    assert r['result']=='accepted_ground_point' and r['lightweight_tracking']['used']
    assert r['matching_backend']=='superpoint_mnn' and r['confidence_source']=='cosine_similarity'
    assert runner.lg_calls==0 and len(r['alignment_attempts'])==1
    assert not s.local.lightweight_matching and s.anchor_epoch==10.
    c=ExposureConfirmation((1000,1000),.3)
    r=c.apply(r,11.);assert r['result']=='awaiting_confirmation'
    s.observe_outcome(r,11.);assert s.anchor_epoch==10. and s.last_lightglue_confirmed_epoch==10.


def test_empty_mnn_falls_back_same_exposure_same_real_template_without_reextract(monkeypatch):
    s,runner=tracker();monkeypatch.setattr('fw_vps.onnx_matching.mutual_descriptor_matches',
        lambda *args:(np.empty((0,2),np.int64),np.empty(0,np.float32)))
    r=run(s)
    assert r['result']=='accepted_ground_point' and r['matching_backend']=='onnx'
    assert r['lightweight_tracking']['fallback'] and not r['lightweight_tracking']['used']
    assert runner.lg_calls==1 and runner.extract_calls==2
    assert r['lightweight_tracking']['result']=='too_few_matches'
    assert r['alignment_attempts'][0]['actual_centre']==[487.5,487.5]
    s.observe_outcome(r,11.);assert s.last_lightglue_confirmed_epoch==11.


def test_ordinary_pass_without_strong_inlier_count_still_falls_back(monkeypatch):
    from fw_vps.onnx_matching import mutual_descriptor_matches as original
    def weak(*args):
        p,scores=original(*args);return p[:25],scores[:25]
    s,runner=tracker();monkeypatch.setattr('fw_vps.onnx_matching.mutual_descriptor_matches',weak)
    r=run(s)
    assert r['lightweight_tracking']['fallback'] and runner.lg_calls>=1
    assert r['matching_backend']=='onnx'


@pytest.mark.parametrize('condition',('disabled','acquisition','failure','streak','stale_anchor','audit','refresh','no_lg'))
def test_ineligible_paths_use_full_lightglue(condition):
    s,runner=tracker(enabled=condition!='disabled');epoch=11.
    if condition=='acquisition':s.anchor=None;s.anchor_epoch=None
    if condition=='failure':s.failures=1
    if condition=='streak':s.confirmed_streak=2
    if condition=='stale_anchor':s.anchor_epoch=8.
    if condition=='audit':s.last_audit_epoch=5.
    if condition=='refresh':s.last_lightglue_confirmed_epoch=8.
    if condition=='no_lg':s.last_lightglue_confirmed_epoch=None
    r=run(s,epoch)
    assert not r['lightweight_tracking']['attempted'] and runner.lg_calls>=1


def test_lightweight_confirmed_outputs_cannot_renew_lg_lease():
    s,runner=tracker();r=run(s)
    s.observe_outcome(r,11.)
    assert s.anchor_epoch==11. and s.last_lightglue_confirmed_epoch==10.
    r=run(s,12.);s.observe_outcome(r,12.)
    assert runner.lg_calls==0 and s.last_lightglue_confirmed_epoch==10.
    r=run(s,13.);assert runner.lg_calls>=1 and not r['lightweight_tracking']['attempted']
    s.observe_outcome(r,13.);assert s.last_lightglue_confirmed_epoch==13.


@pytest.mark.parametrize('reason',('position_jump_rejected','confirmation_rotation_jump_rejected','ambiguous_search_candidates'))
def test_outer_rejection_invalidates_lg_lease_and_streak(reason):
    s,runner=tracker();r=run(s);r['result']=reason;s.observe_outcome(r,11.)
    assert s.last_lightglue_confirmed_epoch is None and s.confirmed_streak==0
    assert not run(s,12.)['lightweight_tracking']['attempted'] and runner.lg_calls>=1


def test_reset_clears_lease_and_exception_restores_full_matcher_mode(monkeypatch):
    s,_=tracker();s.reset();assert s.last_lightglue_confirmed_epoch is None
    s,_=tracker()
    def broken(*args):raise RuntimeError('injected failure')
    monkeypatch.setattr(s,'_match_kernel',broken)
    with pytest.raises(RuntimeError,match='injected'):run(s)
    assert not s.local.lightweight_matching


def test_tracker_switch_does_not_change_extracted_features_or_cache_identity():
    s,runner=tracker();image=np.zeros((100,120),np.uint8)
    a=s.local.extract(image);s.local.onnx_options=replace(s.local.onnx_options,onnx_tracking_enabled=False)
    b=s.local.extract(image)
    assert runner.extract_calls==1
    np.testing.assert_array_equal(a.points,b.points);np.testing.assert_array_equal(a.descriptors,b.descriptors)


@pytest.mark.parametrize('changes', [dict(onnx_tracking_enabled=1),dict(onnx_tracking_refresh_s=0),
    dict(onnx_tracking_refresh_s=6.),dict(onnx_tracking_refresh_s=float('nan')),
    dict(onnx_tracking_ratio=1.),dict(onnx_tracking_min_similarity=0.)])
def test_invalid_tracking_options_fail_before_gpu_loading(tmp_path,changes):
    p=tmp_path/'model.onnx';p.touch()
    with pytest.raises(ValueError,match='lightweight'):
        OnnxOptions(onnx_superpoint_path=str(p),onnx_lightglue_path=str(p),**changes).validate()
