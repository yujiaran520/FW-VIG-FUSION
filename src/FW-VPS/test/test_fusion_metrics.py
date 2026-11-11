"""Synthetic offline fusion accounting and interpolation; never replays datasets."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


EXPERIMENTS = Path(__file__).resolve().parents[1]/'experiments'
SPEC = importlib.util.spec_from_file_location('fusion_metrics_test_target',EXPERIMENTS/'fusion_metrics.py')
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)


def test_interpolation_rejects_gaps_extrapolation_and_single_epoch():
    a = np.array([[10.,0.,0.],[10.1,1.,2.],[11.,10.,20.]])
    xy,valid = METRICS.interpolate(a,np.array([9.,10.,10.05,10.1,10.5,11.,12.]))
    assert valid.tolist()==[False,True,True,True,False,True,False]
    np.testing.assert_allclose(xy[2],[.5,1.])
    _,valid = METRICS.interpolate(a[:1],np.array([10.]))
    assert not valid.any()
    with pytest.raises(ValueError):
        METRICS.interpolate(np.array([[1.,0.,0.],[1.,2.,2.]]),np.array([1.]))


def test_absolute_error_does_not_fit_away_offset():
    a = np.array([[0.,0.],[1.,0.],[1.,1.]])
    s = METRICS.error_stats(a+[3.,4.],a)
    assert s['rmse_m']==pytest.approx(5.)
    assert s['squared_error_sum_m2']==pytest.approx(75.)
    assert METRICS.error_stats(a[:0],a[:0]) is None
    assert METRICS.stats([]) is None


def test_common_window_coverage_and_relative_displacement():
    t = np.arange(0.,10.,.1)
    gt = np.column_stack([t,t,np.zeros(len(t))])
    vio = np.column_stack([t,t+3,np.zeros(len(t))])
    fused = np.column_stack([t,t+1,np.zeros(len(t))])[20:]
    result,series = METRICS.accuracy(vio,fused,gt,0.,10.)
    assert result['samples']==80
    assert result['reference_epoch_coverage']==pytest.approx(.8)
    assert result['vio']['rmse_m']==pytest.approx(3)
    assert result['fused']['rmse_m']==pytest.approx(1)
    assert result['relative_displacement_errors']['1.0']['fused']['rmse_m']<1e-10
    assert series['t'][0]==2.


def test_no_fusion_is_missing_not_zero_accuracy():
    t = np.arange(10.,15.,.1)
    a = np.column_stack([t,t,t])
    result,series = METRICS.accuracy(a,np.empty((0,3)),a,10.,15.)
    assert result is None and series is None
    assert METRICS.pooled_accuracy([{'accuracy':None}]) is None


def test_shape_alignment_does_not_change_scale():
    t = np.arange(40.,45.,.05)
    xy = np.column_stack([np.cos(t),np.sin(2*t)])
    angle = .8
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    raw = np.column_stack([t,xy@rotation.T+[20.,-30.]])
    truth = np.column_stack([t,xy])
    result,_ = METRICS.rigid_shape(raw,truth,40.,45.)
    assert result['rmse_m']<1e-10
    scaled = np.column_stack([t,2*xy@rotation.T+[20.,-30.]])
    result,_ = METRICS.rigid_shape(scaled,truth,40.,45.)
    assert result['rmse_m']>.1


def test_fusion_requires_accepted_vps_and_vio_after_bootstrap():
    a = {'fused':np.array([[1.,2.,3.]])}
    events = [{'source':'ukf','measurement_type':2,'result':'bootstrap'}]
    status = [{'state':'locked','stamp':1.}]
    assert not METRICS.fusion_counts(events,status,a)['fusion_effective']
    events += [{'source':'ukf','measurement_type':2,'result':'accepted'}]
    assert not METRICS.fusion_counts(events,status,a)['fusion_effective']
    events += [{'source':'ukf','measurement_type':3,'result':'accepted'}]
    assert METRICS.fusion_counts(events,status,a)['fusion_effective']
    assert not METRICS.fusion_counts(events,[],a)['fusion_effective']


def test_pooled_error_uses_points_and_excludes_missing_explicitly():
    a = {'accuracy':{'samples':1,'vio':{'squared_error_sum_m2':9.},'fused':{'squared_error_sum_m2':4.}}}
    b = {'accuracy':{'samples':3,'vio':{'squared_error_sum_m2':3.},'fused':{'squared_error_sum_m2':3.}}}
    result = METRICS.pooled_accuracy([a,b,{'accuracy':None}])
    assert result['included_sequences']==2 and result['excluded_sequences']==1
    assert result['vio_pooled_rmse_m']==pytest.approx(np.sqrt(3))
    assert result['fused_pooled_rmse_m']==pytest.approx(np.sqrt(7/4))


def test_sequence_configuration_keeps_defaults_and_removes_credentials():
    spec = importlib.util.spec_from_file_location('fusion_run_test_target',EXPERIMENTS/'run_fusion_multisequence.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    base = {'vps':{'map':{'mapbox':{'access_token':'test-secret'}},'backend':'classical','classical':{'min_inliers':20}},
        'experiment':{},'geometry':{'height_m':60.,'height_sigma_m':10.},'ukf':{'measurement_delay_s':1.}}
    item = dict(bag='/fake/40_2',origin_ns=10000000000,start_s=22,end_s=437,height_m=40)
    result = runner.run_configuration(base,item,'/fake/map.tif')
    assert 'map' not in result['vps'] and 'test-secret' not in str(result)
    assert result['geometry']['height_m']==40.
    assert result['geometry']['height_sigma_m']==10.
    assert result['ukf']==base['ukf'] and result['vps']['classical']==base['vps']['classical']
    assert base['vps']['backend']=='classical' and base['geometry']['height_m']==60.
    assert result['experiment']['bag_start_unix_s']==10.


def test_metrics_preserve_last_value_at_duplicate_epoch(tmp_path):
    p = tmp_path/'trajectory.csv'
    p.write_text('stamp_ns,x,y\n1000000000,1,2\n1000000000,3,4\n2000000000,5,6\n')
    a,records = METRICS.trajectory(p)
    assert len(records)==3 and len(a)==2
    np.testing.assert_allclose(a,[[1,3,4],[2,5,6]])
