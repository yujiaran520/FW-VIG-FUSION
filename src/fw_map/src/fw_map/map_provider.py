"""Bounded Mapbox startup download or a local projected reference image.

No GNSS subscription, runtime tile chasing or token logging. Credentials may
be supplied in the local configuration or, as a fallback, the environment.
Mapbox caching is opt-in, local to the requesting device, bounded by the server
Cache-Control, the configured lifetime and a 30-day upper bound. Account/use-case
authorization remains the user's responsibility; a token is not a license.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fw_map.georeference import ProjectedMap


MERCATOR_RADIUS = 6378137.0
MERCATOR_LIMIT = 85.0511287798066
TILE_SIZE = 256


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return value


def _integer(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low}, {high}]')
    return value


def xyz_pixel(lon, lat, zoom):
    scale = TILE_SIZE * 2**zoom
    return ((lon + 180.0) / 360.0 * scale,
            (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) * 0.5 * scale)


def plan_mapbox(options):
    """Plan all requests and memory/output bounds before reading any credentials."""
    from pyproj import CRS, Transformer
    if any(key in options for key in ('token', 'api_key')):
        raise ValueError('Use mapbox.access_token or token_env for Mapbox credentials')
    bbox = options.get('bounds_wgs84')
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError('mapbox.bounds_wgs84 must be [west, south, east, north]')
    west, south, east, north = [float(value) for value in bbox]
    if not all(map(math.isfinite, (west, south, east, north))) or not (
            -180 <= west < east <= 180 and -MERCATOR_LIMIT <= south < north <= MERCATOR_LIMIT):
        raise ValueError('Invalid Mapbox bounds; antimeridian-spanning regions are not supported')
    zoom = _integer(options.get('zoom', 18), 0, 22, 'zoom')
    max_tiles = _integer(options.get('max_tiles', 128), 1, 256, 'max_tiles')
    source_limit = _integer(options.get('max_source_pixels', 16777216), 1, 67108864, 'max_source_pixels')
    output_limit = _integer(options.get('max_output_pixels', 16777216), 1, 67108864, 'max_output_pixels')
    epsg = _integer(options.get('target_epsg', 32635), 1, 999999, 'target_epsg')
    crs = CRS.from_epsg(epsg)
    if epsg == 3857 or not crs.is_projected or any(
            abs(axis.unit_conversion_factor - 1.0) > 1e-8 for axis in crs.axis_info[:2]):
        raise ValueError('target_epsg must be a local projected metre CRS, not EPSG:3857')
    resolution = _positive(options.get('resolution_m', 0.3), 'resolution_m')
    cache_days = _positive(options.get('cache_days', 0.5), 'cache_days')
    if cache_days > 30:
        raise ValueError('Mapbox cache_days must not exceed 30 (account terms may be stricter)')
    timeout = _positive(options.get('timeout_s', 20.0), 'timeout_s')
    if timeout > 120:
        raise ValueError('timeout_s must not exceed 120')
    retries = _integer(options.get('retries', 2), 0, 3, 'retries')
    x0, y0 = xyz_pixel(west, north, zoom)
    x1, y1 = xyz_pixel(east, south, zoom)
    count = 2**zoom
    xmin, ymin = max(0, math.floor(x0 / TILE_SIZE)), max(0, math.floor(y0 / TILE_SIZE))
    xmax = min(count - 1, math.floor(math.nextafter(x1, -math.inf) / TILE_SIZE))
    ymax = min(count - 1, math.floor(math.nextafter(y1, -math.inf) / TILE_SIZE))
    width, height = (xmax - xmin + 1) * TILE_SIZE, (ymax - ymin + 1) * TILE_SIZE
    tiles = (xmax - xmin + 1) * (ymax - ymin + 1)
    if tiles <= 0 or tiles > max_tiles:
        raise ValueError(f'Region requires {tiles} tiles, limit {max_tiles}; reduce bounds/zoom')
    if width * height > source_limit:
        raise ValueError('Source mosaic exceeds max_source_pixels')
    # Densify the requested boundary before projecting/cropping; do not interpolate latitude linearly.
    xs, ys = [], []
    for step in range(33):
        weight = step / 32
        lon, lat = west + weight * (east - west), south + weight * (north - south)
        xs.extend((lon, lon, west, east))
        ys.extend((south, north, lat, lat))
    xx, yy = Transformer.from_crs(4326, epsg, always_xy=True).transform(xs, ys, errcheck=True)
    bounds = [min(xx), min(yy), max(xx), max(yy)]
    output_width = math.ceil((bounds[2] - bounds[0]) / resolution)
    output_height = math.ceil((bounds[3] - bounds[1]) / resolution)
    if output_width * output_height > output_limit:
        raise ValueError('Projected map exceeds max_output_pixels; increase resolution_m or reduce bounds')
    return {'provider': 'mapbox', 'tileset': 'mapbox.satellite', 'bounds_wgs84': [west, south, east, north],
            'zoom': zoom, 'tile_x_range': [xmin, xmax], 'tile_y_range': [ymin, ymax],
            'tile_count': tiles, 'max_tile_attempts_including_retries': tiles * (retries + 1),
            'source_width': width, 'source_height': height,
            'target_epsg': epsg, 'resolution_m': resolution, 'output_bounds': bounds,
            'output_width': output_width, 'output_height': output_height,
            'cache_seconds': min(cache_days * 86400, 30 * 86400),
            'timeout_s': timeout, 'retries': retries}


def _fingerprint(plan):
    keys = ('provider', 'tileset', 'bounds_wgs84', 'zoom', 'target_epsg', 'resolution_m')
    return hashlib.sha256(json.dumps({key: plan[key] for key in keys}, sort_keys=True).encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def _device_id():
    try:
        machine = Path('/etc/machine-id').read_bytes().strip()
    except OSError:
        import platform
        machine = platform.node().encode()
    return hashlib.sha256(machine).hexdigest()


def _metadata(path):
    sidecar = path.with_suffix(path.suffix + '.mapbox.json')
    if sidecar.exists():
        try:
            data = json.loads(sidecar.read_text())
        except (ValueError, OSError):
            raise ValueError('Invalid Mapbox metadata; refusing to overwrite/reuse cache') from None
        if data.get('provider') != 'mapbox' or data.get('file_sha256') != _file_hash(path):
            raise ValueError('Mapbox cache contents changed; refusing to overwrite/reuse it')
        if data.get('device_id') != _device_id():
            raise ValueError('Mapbox cache must be obtained directly on this device; do not redistribute it')
        return data
    from osgeo import gdal
    ds = gdal.Open(str(path))
    if ds is not None and ds.GetMetadataItem('NGPS_MAP_PROVIDER') == 'mapbox':
        raise ValueError('Mapbox cache is missing its expiry/provenance sidecar')
    return None


def validate_local_map(filename):
    path = Path(filename).expanduser().resolve()
    ProjectedMap(path)
    metadata = _metadata(path)
    if metadata is not None and time.time() >= metadata.get('expires_unix_s', 0):
        raise ValueError('Mapbox cache expired; obtain a new authorized copy in mapbox mode')
    return str(path)


def _fetch_tile(zoom, x, y, token, timeout, retries):
    """Fetch from the fixed Mapbox HTTPS host. Exceptions never include token/URL/body."""
    import cv2
    import numpy as np
    url = (f'https://api.mapbox.com/v4/mapbox.satellite/{zoom}/{x}/{y}.jpg90?'
           + urlencode({'access_token': token}))
    for attempt in range(retries + 1):
        failure = 'Mapbox network request failed'
        retry = True
        try:
            request = Request(url, headers={'User-Agent': 'FW-VIG-FUSION-map-preparation/0.3'})
            with urlopen(request, timeout=timeout) as response:
                cache_control = response.headers.get('Cache-Control', '')
                if re.search(r'\bno-store\b|\bno-cache\b', cache_control, flags=re.I):
                    raise ValueError('Mapbox response does not permit persistent caching')
                match = re.search(r'(?:^|,)\s*max-age=(\d+)', cache_control, flags=re.I)
                lifetime = int(match.group(1)) if match else 43200
                if lifetime <= 0:
                    raise ValueError('Mapbox response has zero cache lifetime')
                payload = response.read(4 * 1024 * 1024 + 1)
                if len(payload) > 4 * 1024 * 1024:
                    raise ValueError('Mapbox tile response exceeds size limit')
            tile = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if tile is None or tile.shape != (TILE_SIZE, TILE_SIZE, 3):
                raise ValueError('Mapbox did not return a 256x256 RGB tile')
            return tile, lifetime
        except HTTPError as error:
            failure = f'Mapbox HTTP {error.code}; check account, token scope, limits and coverage'
            retry = error.code in (429, 500, 502, 503, 504)
        except (URLError, TimeoutError, OSError):
            pass
        if not retry or attempt == retries:
            raise RuntimeError(failure) from None
        time.sleep(min(2**attempt, 4))
    raise RuntimeError('Mapbox request failed')


def _access_token(options):
    """Config takes precedence. Never include a credential value in errors."""
    configured = options.get('access_token', '')
    if not isinstance(configured, str):
        raise ValueError('mapbox.access_token must be a quoted string')
    token = configured.strip()
    if not token:
        env = options.get('token_env', 'MAPBOX_ACCESS_TOKEN')
        if not isinstance(env, str) or not env:
            raise ValueError('mapbox.token_env must name an environment variable')
        token = os.environ.get(env, '').strip()
        if not token and env == 'MAPBOX_ACCESS_TOKEN':
            token = os.environ.get('MAPBOX_API_KEY', '').strip()
    if not token:
        raise ValueError('Set mapbox.access_token in the configuration or the configured environment variable')
    if any(ord(char) <= 32 or ord(char) == 127 for char in token):
        raise ValueError('Mapbox access token contains invalid whitespace/control characters')
    return token


def prepare_mapbox(filename, options):
    import numpy as np
    from osgeo import gdal, osr
    plan = plan_mapbox(options)
    path = Path(filename).expanduser().resolve()
    key = _fingerprint(plan)
    previous_hash = None
    if path.exists():
        previous = _metadata(path)
        if previous is None:
            raise FileExistsError('Refusing to replace an existing non-Mapbox map; choose another reference_image')
        previous_hash = previous['file_sha256']
        allowed_age = min(plan['cache_seconds'], previous.get('server_cache_seconds', 0), 30 * 86400)
        if (previous.get('fingerprint') == key and time.time() < previous.get('expires_unix_s', 0)
                and time.time() < previous.get('created_unix_s', 0) + allowed_age):
            return validate_local_map(path)
    if options.get('download_approved') is not True:
        raise ValueError('Mapbox download requires mapbox.download_approved: true after verifying account/use-case rights')
    token = _access_token(options)
    path.parent.mkdir(parents=True, exist_ok=True)
    mosaic = np.zeros((plan['source_height'], plan['source_width'], 3), dtype=np.uint8)
    xmin, xmax = plan['tile_x_range']
    ymin, ymax = plan['tile_y_range']
    created = time.time()  # Lifetime starts at the first request, conservatively.
    server_lifetime = 30 * 86400
    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):
            tile, lifetime = _fetch_tile(plan['zoom'], x, y, token, plan['timeout_s'], plan['retries'])
            server_lifetime = min(server_lifetime, lifetime)
            row, col = (y - ymin) * TILE_SIZE, (x - xmin) * TILE_SIZE
            mosaic[row:row + TILE_SIZE, col:col + TILE_SIZE] = tile
    expires = created + min(plan['cache_seconds'], server_lifetime, 30 * 86400)
    if time.time() >= expires:
        raise RuntimeError('Mapbox cache expired during preparation; no output committed')
    with tempfile.TemporaryDirectory(prefix='.ngps-map-', dir=path.parent) as directory:
        source, projected = Path(directory) / 'source.tif', Path(directory) / 'projected.tif'
        ds = gdal.GetDriverByName('GTiff').Create(str(source), plan['source_width'], plan['source_height'], 3, gdal.GDT_Byte)
        span = 2 * math.pi * MERCATOR_RADIUS
        metres_per_pixel = span / (TILE_SIZE * 2**plan['zoom'])
        ds.SetGeoTransform((-span / 2 + xmin * TILE_SIZE * metres_per_pixel, metres_per_pixel, 0,
                            span / 2 - ymin * TILE_SIZE * metres_per_pixel, 0, -metres_per_pixel))
        crs = osr.SpatialReference()
        crs.ImportFromEPSG(3857)
        ds.SetProjection(crs.ExportToWkt())
        for band in range(3):
            ds.GetRasterBand(band + 1).WriteArray(mosaic[:, :, 2 - band])
        ds.FlushCache()
        ds = None
        result = gdal.Warp(str(projected), str(source), format='GTiff',
                           dstSRS=f'EPSG:{plan["target_epsg"]}', outputBounds=plan['output_bounds'],
                           xRes=plan['resolution_m'], yRes=plan['resolution_m'], resampleAlg='bilinear',
                           outputType=gdal.GDT_Byte, creationOptions=['COMPRESS=LZW', 'TILED=YES'])
        if result is None:
            raise RuntimeError('GDAL failed to project the Mapbox mosaic')
        result.SetMetadataItem('NGPS_MAP_PROVIDER', 'mapbox')
        result.SetMetadataItem('NGPS_MAP_EXPIRES_UNIX_S', str(expires))
        result.FlushCache()
        result = None
        ProjectedMap(projected)
        metadata = dict(plan, fingerprint=key, created_unix_s=created, expires_unix_s=expires,
                        created_utc=datetime.fromtimestamp(created, timezone.utc).isoformat(),
                        expires_utc=datetime.fromtimestamp(expires, timezone.utc).isoformat(),
                        server_cache_seconds=server_lifetime, device_id=_device_id(),
                        attribution='Mapbox and imagery providers: https://www.mapbox.com/about/maps/',
                        file_sha256=_file_hash(projected), purpose='local evaluation; no redistribution')
        manifest = Path(directory) / 'metadata.json'
        manifest.write_text(json.dumps(metadata, indent=2) + '\n')
        # Never replace a file created/edited by another process while downloading.
        if path.exists() and (previous_hash is None or _file_hash(path) != previous_hash):
            raise FileExistsError('Reference image changed during download; refusing replacement')
        os.replace(projected, path)
        os.replace(manifest, path.with_suffix(path.suffix + '.mapbox.json'))
    return str(path)


def resolve_reference(filename, source='offline', options=None):
    if not filename:
        raise ValueError('vps.reference_image must specify the reference image/cache path')
    if source == 'offline':
        return validate_local_map(filename)
    if source == 'mapbox':
        return prepare_mapbox(filename, options or {})
    raise ValueError('vps.map.source must be offline or mapbox')
