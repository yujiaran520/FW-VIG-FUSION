import numpy as np
import pytest
from osgeo import gdal, osr

from fw_map.georeference import ProjectedMap


def make_map(path, epsg=32635, transform=(360000, 0.5, 0, 6670000, 0, -0.5)):
    ds = gdal.GetDriverByName('GTiff').Create(str(path), 64, 48, 1, gdal.GDT_Byte)
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(epsg)
    ds.SetProjection(crs.ExportToWkt())
    ds.SetGeoTransform(transform)
    ds.GetRasterBand(1).WriteArray(np.ones((48, 64), dtype=np.uint8))
    ds.FlushCache()
    ds = None


def test_metric_pixel_centres(tmp_path):
    path = tmp_path / 'map.tif'
    make_map(path)
    ref = ProjectedMap(path)
    assert ref.local_xy(0, 0) == pytest.approx((0.25, -0.25))
    assert ref.local_xy(31.5, 23.5) == pytest.approx((16, -12))
    assert ref.read_bgr().shape == (48, 64, 3)


def test_resize_uses_actual_dimensions(tmp_path):
    path = tmp_path / 'map.tif'
    make_map(path)
    ref = ProjectedMap(path)
    assert ref.local_xy(0, 0, 32, 24) == pytest.approx((0.5, -0.5))


def test_explicit_zero_origin_is_supported(tmp_path):
    path = tmp_path / 'map.tif'
    make_map(path)
    assert ProjectedMap(path, True, 0, 0).local_xy(0, 0) == pytest.approx((360000.25, 6669999.75))


@pytest.mark.parametrize('epsg', [4326, 3857])
def test_non_metric_local_crs_rejected(tmp_path, epsg):
    path = tmp_path / 'map.tif'
    make_map(path, epsg)
    with pytest.raises(ValueError):
        ProjectedMap(path)


def test_out_of_map_is_rejected(tmp_path):
    path = tmp_path / 'map.tif'
    make_map(path)
    with pytest.raises(ValueError):
        ProjectedMap(path).local_xy(64, 0)

