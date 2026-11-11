import numpy as np
import pytest
import rclpy
from cv_bridge import CvBridge
from osgeo import gdal, osr

from fw_vps.fw_vps_node import FwVpsNode


def test_classical_matching_and_no_duplicate_exposures(tmp_path):
    path = tmp_path / 'synthetic_only.tif'
    image = np.random.default_rng(17).integers(0, 256, (640, 640), dtype=np.uint8)
    ds = gdal.GetDriverByName('GTiff').Create(str(path), 640, 640, 1, gdal.GDT_Byte)
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32635)
    ds.SetProjection(crs.ExportToWkt())
    ds.SetGeoTransform((360000, 0.5, 0, 6670000, 0, -0.5))
    ds.GetRasterBand(1).WriteArray(image)
    ds.FlushCache()
    ds = None
    rclpy.init(args=['--ros-args', '-p', f'ref_tile_path:={path}',
                     '-p', 'min_inliers:=12', '-p', 'roi_size:=384',
                     '-p','kernel_size_px:=384','-p','kernel_max_size_px:=384'])
    node = None
    try:
        node = FwVpsNode()
        fixes = []
        node._publish = lambda x, y, stamp: fixes.append((x, y, stamp.sec))
        msg = CvBridge().cv2_to_imgmsg(image[128:512, 128:512], encoding='mono8')
        msg.header.stamp.sec = 42
        node._image_cb(msg)
        node._match_cb()
        assert not fixes and node.alignment.anchor is None
        node._match_cb()
        assert not fixes  # Duplicate exposure cannot confirm itself.
        msg.header.stamp.sec=43
        node._image_cb(msg);node._match_cb()
        assert len(fixes)==1
        assert fixes[0][:2] == pytest.approx((160.25, -160.25), abs=1.0)
        assert fixes[0][2] == 43
        node._match_cb()
        assert len(fixes) == 1
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
