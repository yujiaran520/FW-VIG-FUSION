import math
import numpy as np
import pytest

from fw_vig_fusion.geometry import (footprint_offset, robust_alignment,
                                      rotation2, quaternion_matrix, slerp)


K = np.array([[450, 0, 300], [0, 450, 240], [0, 0, 1]])
T = np.diag([1., -1., -1., 1.])


def test_nadir_ground_offset():
    offset, derivative = footprint_offset([0, 0, 0, 1], K, T, [300, 240], 60)
    assert offset == pytest.approx([0, 0])
    assert derivative == pytest.approx([0, 0])


def test_tilt_and_nonprincipal_image_centre():
    angle = math.radians(10)
    q = [0, math.sin(angle/2), 0, math.cos(angle/2)]
    offset, _ = footprint_offset(q, K, T, [300, 240], 60)
    assert offset == pytest.approx([-60*math.tan(angle), 0])
    offset, _ = footprint_offset([0, 0, 0, 1], K, T, [306, 256], 60)
    assert offset == pytest.approx([60*6/450, -60*16/450])


def test_reject_near_horizon():
    q = [0, math.sin(math.radians(45)), 0, math.cos(math.radians(45))]
    with pytest.raises(ValueError):
        footprint_offset(q, K, T, [300, 240], 60)


def test_rigid_heading_translation_and_outlier_rejection():
    x = np.column_stack((np.linspace(0, 60, 30), 3*np.sin(np.linspace(0, 4, 30))))
    yaw = math.radians(43)
    y = x @ rotation2(yaw).T + [1000, 2000]
    y[3:6] += [40, -30]
    result = robust_alignment(x, y)
    assert result is not None
    assert result['yaw'] == pytest.approx(yaw)
    assert result['offset'] == pytest.approx([1000, 2000])
    assert result['inliers'] == 27


def test_reject_stationary_and_scale_cheating():
    x = np.column_stack((np.linspace(0, 60, 30), np.zeros(30)))
    assert robust_alignment(x*0, x*0+1) is None
    assert robust_alignment(x, x*2+10) is None


def test_interpolate_orientation_not_euler_angles():
    q = slerp([0, 0, 0, 1], [0, 0, 1, 0], 0.5)
    assert quaternion_matrix(q) @ [1, 0, 0] == pytest.approx([0, 1, 0], abs=1e-9)


def test_live_adapter_waits_for_motion_and_corrects_ground_to_body():
    import importlib.util
    from pathlib import Path
    import rclpy
    from nav_msgs.msg import Odometry
    filename = Path(__file__).resolve().parents[1]/'scripts/vio_adapter.py'
    spec = importlib.util.spec_from_file_location('geo_adapter_test_module', filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rclpy.init(args=['--ros-args', '-p', 'mode:=auto_motion', '-p', 'geometry_enabled:=true',
                    '-p', 'min_pairs:=6', '-p', 'min_baseline_m:=10.0',
                    '-p', 'vps_topic:=/test/ground', '-p', 'corrected_vps_topic:=/test/corrected',
                    '-p', f'camera_matrix:={K.astype(float).reshape(-1).tolist()}',
                    '-p', f'body_T_cam:={T.reshape(-1).tolist()}', '-p', 'probe_pixel:=[300.0,240.0]'])
    node = None
    try:
        node = module.VioAdapter()
        corrected, aligned = [], []
        node.vps_pub.publish, node.pub.publish = corrected.append, aligned.append
        yaw = math.radians(37)
        angle = 0.1
        q = [0, math.sin(angle/2), 0, math.cos(angle/2)]
        off, _ = footprint_offset(q, K, T, [300,240], 60)
        for i in range(12):
            vio = Odometry()
            vio.header.stamp.sec = 100+i
            vio.header.frame_id = vio.child_frame_id = 'world'
            vio.pose.pose.position.x = float(i*3)
            for name, value in zip(('x','y','z','w'),q): setattr(vio.pose.pose.orientation,name,float(value))
            vio.twist.twist.linear.x = 3.0
            node.on_vio(vio)
            msg = Odometry()
            msg.header.stamp.sec = 100+i
            msg.header.frame_id = 'map'
            ground = rotation2(yaw) @ (np.array([i*3,0])+off)+[1000,2000]
            msg.pose.pose.position.x,msg.pose.pose.position.y = map(float,ground)
            msg.pose.covariance[0]=msg.pose.covariance[7]=4.0
            node.on_vps(msg)
            if i < 5: assert not corrected and not aligned
        assert node.fit is not None
        assert node.fit['yaw'] == pytest.approx(yaw)
        assert node.fit['offset'] == pytest.approx([1000,2000])
        expected = rotation2(yaw)@[33,0]+[1000,2000]
        assert [corrected[-1].pose.pose.position.x,corrected[-1].pose.pose.position.y] == pytest.approx(expected)
        assert corrected[-1].header.stamp.sec == 111
        assert corrected[-1].pose.covariance[0] > 4.0
        assert aligned
        # Check the actual runtime interpolator, not an unused XY-only helper.
        node.p['max_sync_error_s']=0.6
        assert node.pose_at(110.5)[0]==pytest.approx([31.5,0.,0.])
        assert node.pose_at(99.) is None and node.pose_at(112.) is None
        node.p['max_sync_error_s']=0.15
        assert node.pose_at(110.5) is None
    finally:
        if node is not None: node.destroy_node()
        rclpy.shutdown()
