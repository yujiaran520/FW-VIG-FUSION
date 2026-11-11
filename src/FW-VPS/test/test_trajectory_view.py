import numpy as np
import pytest

from fw_vps.trajectory_view import TrajectoryOverlay
from fw_vps.visualization import MatchView


def model():
    return TrajectoryOverlay(0.,(0.,0.),(0.,1.,0.,100.,0.,-1.))


def test_unaligned_vins_is_hidden_and_reference_is_not_loaded():
    m=model();m.odom('raw',100.,100.,0.,0.);m.set_clock(102.)
    snapshot=m.snapshot(0.)
    assert 'reference' not in snapshot['tracks'] and 'metrics' not in snapshot
    assert snapshot['tracks']['vins']==[]


def test_alignment_comes_only_from_adapter_and_future_states_are_hidden():
    m=model();m.alignment_event(dict(state='locked',yaw_deg=90.,tx=0.,ty=0.,stamp=99.))
    for t in np.arange(100.,104.01,.25):
        m.odom('raw',float(t),0.,-(t-100.)-2.,float(t))
        m.odom('fused',float(t),t-100.+1.,0.,float(t))
    m.set_clock(103.)
    s=m.snapshot(104.)
    assert len(s['tracks']['vins'])==13
    assert max(r[0] for r in s['tracks']['fused'])==103.
    assert max(r[0] for r in s['tracks']['vins'])==103.
    # Local x=2,y=0 at t100 => map pixel x=1.5,y=99.5 (pixel-centre convention).
    assert s['tracks']['vins'][0][1:]==pytest.approx([1.5,99.5])


def test_repeated_ukf_state_is_not_counted_as_new_position_and_clock_reset_hides_old_fit():
    m=model();m.alignment_event(dict(state='locked',yaw_deg=0.,tx=0.,ty=0.,stamp=99.))
    m.set_clock(101.)
    for i in range(20):m.odom('fused',100.,100.,0.,i*.05)
    s=m.snapshot(1.)
    assert len(s['tracks']['fused'])==1 and s['counts']['fused']==20
    assert s['rates']['fused']['unique_state_hz']==0.
    m.odom('fused',100.,101.,0.,1.)
    assert m.history['fused'][-1][1]==101. and len(m.history['fused'])==1
    m.set_clock(50.);s=m.snapshot(1.)
    assert s['alignment']=='waiting' and not s['tracks']['fused'] and not s['tracks']['vins']


def test_plot_cost_is_bounded_and_chinese_dashboard_handles_missing_and_outside_data():
    m=model()
    for t in np.arange(100.,110.,.01):m.odom('fused',float(t),float(t),0.,float(t))
    m.set_clock(110.);s=m.snapshot(0.,max_points=30)
    assert len(s['tracks']['fused'])==30
    v=MatchView(np.zeros((600,700,3),np.uint8),0.);v.fusion_enabled=True;v.overlay=s
    v.overlay['tracks']['fused']=[[100.,float('nan'),1.],[101.,1e30,1e30],[102.,2.,2.]]
    image=v.render()
    assert image.shape==(800,1640,3) and v.render_ms>0
