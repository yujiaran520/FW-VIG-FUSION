import pytest
import yaml

from fw_vig_fusion.viewer import replay_window,auto_close_due


def test_full_viewer_replays_all_images_without_extending_cruise_matching(tmp_path):
    (tmp_path/'metadata.yaml').write_text(yaml.safe_dump({'rosbag2_bagfile_information':
        {'duration':{'nanoseconds':422470596215}}}))
    cfg={'experiment':{'bag':str(tmp_path),'cruise_start_s':40.,'cruise_end_s':350.}}
    assert replay_window(cfg,None,None)==(40.,350.,40.,350.)
    assert replay_window(cfg,None,None,True)==pytest.approx((0.,422.470596215,40.,350.))
    with pytest.raises(ValueError,match='cannot be combined'):
        replay_window(cfg,40.,None,True)
    with pytest.raises(ValueError,match='finite'):
        replay_window(cfg,float('nan'),350.)


def test_custom_replay_bounds_can_shorten_but_not_widen_vps_matching():
    cfg={'experiment':{'cruise_start_s':40.,'cruise_end_s':350.}}
    assert replay_window(cfg,35.,365.)==(35.,365.,40.,350.)
    assert replay_window(cfg,50.,320.)==(50.,320.,50.,320.)
    with pytest.raises(ValueError,match='overlap'):
        replay_window(cfg,5.,40.)


def test_auto_close_uses_playback_end_and_never_exceeds_ten_second_delay():
    assert not auto_close_due(None,1000.,3.)
    assert not auto_close_due(100.,102.9,3.)
    assert auto_close_due(100.,103.,3.)
    assert not auto_close_due(100.,1000.,None)
    for delay in (-1.,10.1,float('nan')):
        with pytest.raises(ValueError,match='between 0 and 10'):
            auto_close_due(100.,1000.,delay)
