"""Real ROS subscription glue with synthetic map and no model/network inference."""
import numpy as np
import pytest
import rclpy
from nav_msgs.msg import Odometry
from osgeo import gdal, osr
from std_msgs.msg import Bool

from fw_vps.fw_vps_node import FwVpsNode


@pytest.mark.parametrize('enabled', [False, True])
def test_reset_is_subscribed_even_without_prediction(tmp_path, monkeypatch, enabled):
    path = tmp_path/'map.tif'
    ds = gdal.GetDriverByName('GTiff').Create(str(path), 640, 640, 1, gdal.GDT_Byte)
    crs = osr.SpatialReference(); crs.ImportFromEPSG(32635)
    ds.SetProjection(crs.ExportToWkt()); ds.SetGeoTransform((360000., .5, 0., 6670000., 0., -.5))
    ds.GetRasterBand(1).WriteArray(np.zeros((640,640), np.uint8)); ds.FlushCache(); ds = None
    topics = []
    original = FwVpsNode.create_subscription
    def subscribed(self, kind, topic, *args, **kwargs):
        topics.append(topic)
        return original(self, kind, topic, *args, **kwargs)
    monkeypatch.setattr(FwVpsNode, 'create_subscription', subscribed)
    rclpy.init(args=['--ros-args', '-p', f'ref_tile_path:={path}', '-p',
                    'prediction_enabled:='+str(enabled).lower()])
    node = None
    try:
        node = FwVpsNode()
        assert '/fw_vig_fusion/reset' in topics
        assert ('/odometry/vio' in topics) == enabled
        assert (node.prediction is not None) == enabled
        if enabled:
            for i in range(10):
                msg = Odometry()
                msg.header.frame_id = msg.child_frame_id = 'map'
                msg.header.stamp.sec = 10
                msg.header.stamp.nanosec = i*100000000
                msg.pose.pose.orientation.w = 1.
                msg.pose.covariance[0] = msg.pose.covariance[7] = 25.
                msg.twist.covariance[0] = msg.twist.covariance[7] = .25
                node._prediction_cb(msg)
            assert len(node.prediction.history) == 10
        node._reset_cb(Bool(data=True))
        assert node.alignment.anchor is None
        if enabled:
            assert not node.prediction.history
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
