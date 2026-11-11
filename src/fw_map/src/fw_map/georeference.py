"""Shared projected GeoTIFF contract for both VPS backends (no neural imports)."""
import math
from pathlib import Path


class ProjectedMap:
    def __init__(self, filename, origin_override=False, origin_easting=0.0, origin_northing=0.0):
        from osgeo import gdal, osr
        gdal.UseExceptions()
        self.path = str(Path(filename).expanduser().resolve())
        if not Path(self.path).is_file():
            raise FileNotFoundError(f'Reference GeoTIFF not found: {self.path}')
        ds = gdal.Open(self.path, gdal.GA_ReadOnly)
        if ds is None or not ds.GetProjection():
            raise ValueError('Reference image must include a projected CRS')
        crs = osr.SpatialReference(wkt=ds.GetProjection())
        if not crs.IsProjected() or abs(crs.GetLinearUnits() - 1.0) > 1e-8:
            raise ValueError('Reference CRS must be projected in metres; reproject before localization')
        if crs.GetAuthorityCode(None) == '3857':
            raise ValueError('Reproject Web Mercator (EPSG:3857) to local UTM/TM before metric fusion')
        self.transform = ds.GetGeoTransform(can_return_null=True)
        if self.transform is None or not all(map(math.isfinite, self.transform)):
            raise ValueError('Reference image has no finite affine GeoTransform')
        gt = self.transform
        if abs(gt[1] * gt[5] - gt[2] * gt[4]) < 1e-15:
            raise ValueError('Reference GeoTransform is singular')
        self.width, self.height = ds.RasterXSize, ds.RasterYSize
        self.crs_wkt = ds.GetProjection()
        self.origin = (float(origin_easting), float(origin_northing)) if origin_override else (gt[0], gt[3])
        if not all(map(math.isfinite, self.origin)):
            raise ValueError('Map origin must be finite')

    def local_xy(self, col, row, working_width=None, working_height=None):
        """OpenCV pixel-centre coordinates -> local projected metres.

        Resize is handled using actual dimensions, including rounding, not an
        approximate scale. GDAL's transform uses pixel corners.
        """
        width, height = working_width or self.width, working_height or self.height
        if not all(map(math.isfinite, (col, row))) or not (0 <= col < width and 0 <= row < height):
            raise ValueError('Matched point is outside the reference image')
        x = (col + 0.5) * self.width / width
        y = (row + 0.5) * self.height / height
        gt = self.transform
        return (gt[0] + x * gt[1] + y * gt[2] - self.origin[0],
                gt[3] + x * gt[4] + y * gt[5] - self.origin[1])

    def read_bgr(self):
        import numpy as np
        from osgeo import gdal
        ds = gdal.Open(self.path, gdal.GA_ReadOnly)
        if ds.GetRasterBand(1).DataType != gdal.GDT_Byte:
            raise ValueError('Reference imagery must be uint8 grayscale or RGB')
        if ds.RasterCount >= 3:
            return np.stack([ds.GetRasterBand(i).ReadAsArray() for i in (3, 2, 1)], axis=-1)
        if ds.RasterCount == 1:
            return np.repeat(ds.GetRasterBand(1).ReadAsArray()[:, :, None], 3, axis=2)
        raise ValueError('Reference image must contain 1 or at least 3 bands')
