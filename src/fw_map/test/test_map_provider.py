import json
from urllib.error import HTTPError

import numpy as np
import pytest
from osgeo import gdal

from fw_map import map_provider as provider


def options():
    return {'bounds_wgs84': [24.5460, 60.1607, 24.54602, 60.16072],
            'zoom': 18, 'target_epsg': 32635, 'resolution_m': 1.0,
            'download_approved': True, 'cache_days': 0.5}


def fake_tile(*args):
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[:] = [10, 20, 30]  # BGR; the projected GeoTIFF must be RGB.
    return image, 3600


def test_xyz_equator_and_prime_meridian():
    assert provider.xyz_pixel(0, 0, 0) == pytest.approx((128, 128))
    assert provider.xyz_pixel(-180, provider.MERCATOR_LIMIT, 0) == pytest.approx((0, 0), abs=1e-8)


def test_plan_makes_no_requests_or_token_access(monkeypatch):
    monkeypatch.setattr(provider, '_fetch_tile', lambda *args: pytest.fail('No HTTP in plan'))
    monkeypatch.delenv('MAPBOX_ACCESS_TOKEN', raising=False)
    plan = provider.plan_mapbox(options())
    assert plan['tile_count'] <= 4
    assert plan['target_epsg'] == 32635
    assert plan['output_width'] < 20


@pytest.mark.parametrize('bbox', [[25, 60, 24, 61], [-181, 60, 24, 61],
                                  [24, 86, 25, 87], [24, 60, float('nan'), 61]])
def test_invalid_bounds_rejected(bbox):
    params = options()
    params['bounds_wgs84'] = bbox
    with pytest.raises(ValueError):
        provider.plan_mapbox(params)


def test_tile_budget_checked_before_network(monkeypatch):
    params = options()
    params.update(bounds_wgs84=[24, 60, 25, 61], max_tiles=1)
    monkeypatch.setattr(provider, '_fetch_tile', lambda *args: pytest.fail('No HTTP over budget'))
    with pytest.raises(ValueError, match='tiles'):
        provider.plan_mapbox(params)


@pytest.mark.parametrize('updates', [{'target_epsg': 3857}, {'target_epsg': 4326},
                                   {'cache_days': 31}, {'max_tiles': 1000},
                                   {'zoom': True}, {'api_key': 'use-access-token-instead'}])
def test_unsafe_options_rejected(updates):
    params = dict(options(), **updates)
    with pytest.raises(ValueError):
        provider.plan_mapbox(params)


def test_download_requires_approval_and_environment_token(tmp_path, monkeypatch):
    params = options()
    params['download_approved'] = False
    monkeypatch.setattr(provider, '_fetch_tile', lambda *args: pytest.fail('No HTTP without approval'))
    with pytest.raises(ValueError, match='download_approved'):
        provider.prepare_mapbox(tmp_path / 'map.tif', params)
    params['download_approved'] = True
    monkeypatch.delenv('MAPBOX_ACCESS_TOKEN', raising=False)
    monkeypatch.delenv('MAPBOX_API_KEY', raising=False)
    with pytest.raises(ValueError, match='environment'):
        provider.prepare_mapbox(tmp_path / 'map.tif', params)


def test_mock_download_projection_cache_and_secret_redaction(tmp_path, monkeypatch):
    path = tmp_path / 'map.tif'
    calls = []
    monkeypatch.setenv('MAPBOX_ACCESS_TOKEN', 'unit-secret-never-write')
    monkeypatch.setattr(provider, '_fetch_tile', lambda *args: (calls.append(args[:3]) or fake_tile()))
    result = provider.prepare_mapbox(path, options())
    assert result == str(path)
    assert calls
    ds = gdal.Open(result)
    assert ds.GetRasterBand(1).ReadAsArray().max() == 30
    assert ds.GetRasterBand(3).ReadAsArray().max() == 10
    assert ds.GetSpatialRef().GetAuthorityCode(None) == '32635'
    ds = None
    sidecar = path.with_suffix('.tif.mapbox.json')
    metadata = json.loads(sidecar.read_text())
    assert 'unit-secret' not in sidecar.read_text()
    assert metadata['expires_unix_s'] - metadata['created_unix_s'] <= 3600
    monkeypatch.delenv('MAPBOX_ACCESS_TOKEN')
    monkeypatch.setattr(provider, '_fetch_tile', lambda *args: pytest.fail('No HTTP on valid cache reuse'))
    assert provider.prepare_mapbox(path, options()) == str(path)
    assert provider.resolve_reference(path, 'offline') == str(path)


def test_config_token_used_without_environment_and_not_persisted(tmp_path, monkeypatch):
    params = dict(options(), access_token='unit-config-secret')
    monkeypatch.delenv('MAPBOX_ACCESS_TOKEN', raising=False)
    monkeypatch.delenv('MAPBOX_API_KEY', raising=False)
    seen = []

    def fetch(*args):
        seen.append(args[3])
        return fake_tile()

    monkeypatch.setattr(provider, '_fetch_tile', fetch)
    plan = provider.plan_mapbox(params)
    assert 'unit-config-secret' not in json.dumps(plan)
    path = tmp_path / 'map.tif'
    provider.prepare_mapbox(path, params)
    assert seen and set(seen) == {'unit-config-secret'}
    assert 'unit-config-secret' not in path.with_suffix('.tif.mapbox.json').read_text()
    assert 'unit-config-secret' not in str(gdal.Open(str(path)).GetMetadata())


def test_config_token_precedes_environment(monkeypatch):
    monkeypatch.setenv('MAPBOX_ACCESS_TOKEN', 'environment-secret')
    assert provider._access_token({'access_token': ' config-secret '}) == 'config-secret'
    assert provider._access_token({'access_token': ''}) == 'environment-secret'


@pytest.mark.parametrize('token', [123, None, 'secret\nvalue'])
def test_invalid_config_token_errors_do_not_echo_value(token):
    with pytest.raises(ValueError) as error:
        provider._access_token({'access_token': token})
    assert str(token) not in str(error.value)


def test_expired_mapbox_cache_rejected_offline(tmp_path, monkeypatch):
    path = tmp_path / 'map.tif'
    monkeypatch.setenv('MAPBOX_ACCESS_TOKEN', 'unit-secret')
    monkeypatch.setattr(provider, '_fetch_tile', fake_tile)
    provider.prepare_mapbox(path, options())
    sidecar = path.with_suffix('.tif.mapbox.json')
    metadata = json.loads(sidecar.read_text())
    metadata['expires_unix_s'] = 1
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='expired'):
        provider.resolve_reference(path, 'offline')


def test_existing_foreign_map_is_never_overwritten(tmp_path, monkeypatch):
    path = tmp_path / 'user.tif'
    from osgeo import osr
    ds = gdal.GetDriverByName('GTiff').Create(str(path), 2, 2, 1, gdal.GDT_Byte)
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32635)
    ds.SetProjection(crs.ExportToWkt())
    ds.SetGeoTransform((360000, 1, 0, 6670000, 0, -1))
    ds = None
    original = path.read_bytes()
    monkeypatch.setattr(provider, '_fetch_tile', lambda *args: pytest.fail('No HTTP before ownership check'))
    with pytest.raises(FileExistsError):
        provider.prepare_mapbox(path, options())
    assert path.read_bytes() == original
    assert provider.resolve_reference(path, 'offline') == str(path)


def test_http_error_never_exposes_token(monkeypatch):
    secret = 'unit-secret-never-log'

    def fail(*args, **kwargs):
        raise HTTPError(f'https://example.invalid/?access_token={secret}', 403,
                        f'Forbidden {secret}', None, None)

    monkeypatch.setattr(provider, 'urlopen', fail)
    with pytest.raises(RuntimeError) as error:
        provider._fetch_tile(18, 1, 1, secret, 1.0, 0)
    assert secret not in str(error.value)
    assert '403' in str(error.value)
