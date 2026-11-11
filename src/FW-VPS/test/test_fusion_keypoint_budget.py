"""Pure configuration, repeated scheduling and fair offline fusion-window tests."""
import copy
import importlib
from pathlib import Path

import numpy as np
import pytest


def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'experiments'))
    return importlib.import_module('run_fusion_keypoint_budget'),importlib.import_module('fusion_keypoint_metrics')


def test_three_budgets_two_reversed_repetitions_without_mutating_master(monkeypatch):
    run,_=modules(monkeypatch)
    base=dict(vps=dict(map=dict(mapbox=dict(access_token='synthetic-secret')),backend='classical',
        onnx=dict(onnx_max_keypoints=512,onnx_keypoint_selection='score',onnx_tracking_enabled=False),
        common=dict(prediction=dict(enabled=False)),classical=dict(detector='akaze')),
        experiment={},geometry=dict(height_m=60.,height_sigma_m=10.),ukf=dict(measurement_delay_s=1.))
    before=copy.deepcopy(base);spec=dict(bag='/fake/40_2',origin_ns=10**10,start_s=22,end_s=437,height_m=40.)
    for budget in run.BUDGETS:
        cfg=run.configuration(base,spec,'/new/common/map.tif',budget)
        assert cfg['vps']['onnx']['onnx_max_keypoints']==budget and cfg['vps']['backend']=='onnx'
        assert cfg['ukf']==base['ukf'] and cfg['vps']['classical']==base['vps']['classical']
        assert 'map' not in cfg['vps'] and 'synthetic-secret' not in str(cfg)
        assert cfg['experiment']['playback_rate']==1. and not cfg['experiment']['rviz'] and not cfg['experiment']['loop_closure']
    assert base==before
    plan=run.schedule();assert len(plan)==30 and len({tuple(v.values()) for v in plan})==30
    for name in run.SEQUENCES:
        first=[v['budget'] for v in plan if v['sequence']==name and v['repetition']==0]
        second=[v['budget'] for v in plan if v['sequence']==name and v['repetition']==1]
        assert set(first)=={1024,768,512} and first==list(reversed(second))
    with pytest.raises(ValueError):run.configuration(base,spec,'/new/map',256)


def payload(t,truth,v_offset,f_offset,start_at=0.):
    a=np.column_stack([t,t,np.zeros(len(t))]);use=t>=start_at
    return dict(local_truth=truth,arrays=dict(vio=a[use]+[0,v_offset,0],fused=a[use]+[0,f_offset,0]))


def test_cross_budget_errors_use_same_epochs_and_same_rpe_endpoints(monkeypatch):
    _,m=modules(monkeypatch);t=np.arange(0.,20.,.1);truth=np.column_stack([t,t,np.zeros(len(t))])
    a=payload(t,truth,3.,1.,2.);b=payload(t,truth,4.,2.,6.)
    result,series=m.common_accuracy({'1024':a,'768':b},0.,20.,truth)
    assert result['samples']==140 and result['reference_epoch_coverage']==pytest.approx(.7)
    assert series['t'][0]==6.
    assert result['arms']['1024']['fused']['rmse_m']==pytest.approx(1.)
    assert result['arms']['768']['fused']['rmse_m']==pytest.approx(2.)
    assert result['arms']['1024']['relative_displacement_errors']['1.0']['fused']['rmse_m']<1e-12
    assert result['arms']['1024']['relative_displacement_errors']['10.0']['fused']['samples']==result['arms']['768']['relative_displacement_errors']['10.0']['fused']['samples']


def test_failed_arm_is_na_not_removed_and_independent_references_must_match(monkeypatch):
    _,m=modules(monkeypatch);t=np.arange(0.,20.,.1);truth=np.column_stack([t,t,np.zeros(len(t))]);p=payload(t,truth,3.,1.)
    result,series=m.common_accuracy({'1024':p,'512':None},0.,20.,truth)
    assert result['arms'] is None and result['samples']==0 and series is None
    wrong=copy.deepcopy(p);wrong['local_truth'][:,1]+=1.
    with pytest.raises(ValueError,match='references differ'):m.common_accuracy({'1024':p,'512':wrong},0.,20.,truth)


def test_compensated_body_vps_precision_is_not_ground_confirmation_rate(monkeypatch):
    _,m=modules(monkeypatch);t=np.arange(0.,6.,.1);truth=np.column_stack([t,t,np.zeros(len(t))])
    attempts=[dict(stamp=float(i),result='accepted_ground_point',stages={}) for i in (1,2,3,4)]
    p=dict(local_truth=truth,start=0.,end=5.,attempts=attempts,arrays=dict(vps=np.array([[2.,7.,0.],[3.,15.,0.]])),
           diagnostics=[dict(source='ukf',measurement_type=2,result='accepted',stamp=2.)])
    q=m.body_vps_quality(p)
    assert q['confirmation_fraction']==1. and q['corrected_unique_outputs']==2
    assert q['thresholds_m']['10']['position_consistency_precision']==.5
    assert q['thresholds_m']['10']['corrected_output_coverage_per_attempt']==.25
    assert q['ukf_accepted_vps_error_m']['mean']==5. and q['accepted_event_unmatched']==0
    p['arrays']['vps']=np.empty((0,3));p['diagnostics']=[];q=m.body_vps_quality(p)
    assert q['thresholds_m']['10']['position_consistency_precision'] is None
    assert q['thresholds_m']['10']['corrected_output_coverage_per_attempt']==0.


def test_live_overlap_does_not_assume_identical_attempted_exposures(monkeypatch):
    _,m=modules(monkeypatch)
    a=dict(attempts=[dict(stamp=1.,query_pixels_sha256='a'),dict(stamp=2.,query_pixels_sha256='b')])
    b=dict(attempts=[dict(stamp=1.,query_pixels_sha256='a'),dict(stamp=3.,query_pixels_sha256='c')])
    result=m.exposure_overlap({'1024':a,'768':b})
    assert result['common_attempted_exposures']==1 and result['pixel_hash_mismatches']==0
    b['attempts'][0]['query_pixels_sha256']='different'
    assert m.exposure_overlap({'1024':a,'768':b})['pixel_hash_mismatches']==1
