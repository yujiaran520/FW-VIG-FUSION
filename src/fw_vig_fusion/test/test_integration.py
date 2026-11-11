import math
from pathlib import Path

import pytest
import yaml

from fw_vig_fusion.alignment import rotate_xy, rotate_covariance
from fw_vig_fusion.configuration import load_config, camera_topic, validate_runtime


CONFIG = Path(__file__).resolve().parents[1] / 'config/fgi_vig_fusion.yaml'


def test_reference_existing_vins_without_writes():
    cfg = load_config(CONFIG)
    path = Path(cfg['vins']['config_file'])
    before = path.read_bytes()
    assert path.is_file()
    assert 'FW-VINS/config' in str(path)
    assert camera_topic(cfg)
    assert path.read_bytes() == before


def test_missing_map_fails_explicitly():
    cfg = load_config(CONFIG)
    cfg['vps']['map']['source'] = 'offline'
    cfg['vps']['reference_image'] = ''
    with pytest.raises(ValueError, match='reference_image'):
        validate_runtime(cfg)


def test_no_map_interface_check_is_allowed():
    cfg = load_config(CONFIG)
    cfg['vps']['enabled'] = False
    validate_runtime(cfg)


def test_startup_never_downloads_even_when_map_preparation_is_approved(monkeypatch):
    from fw_map import map_provider
    cfg=load_config(CONFIG)
    cfg['vps']['map']['mapbox']['download_approved']=True
    cfg['vps']['backend']='classical'
    validated=[]
    monkeypatch.setattr(map_provider,'validate_local_map',lambda path: validated.append(path) or path)
    def forbidden(*args,**kwargs):raise AssertionError('Startup must not prepare/download a map')
    monkeypatch.setattr(map_provider,'resolve_reference',forbidden)
    monkeypatch.setattr(map_provider,'prepare_mapbox',forbidden)
    validate_runtime(cfg)
    assert validated==[cfg['vps']['reference_image']]


def test_release_configuration_contains_no_embedded_mapbox_credentials():
    cfg=load_config(CONFIG)
    # Never let pytest's assertion rewriting print a locally configured token.
    credential_is_empty=cfg['vps']['map']['mapbox']['access_token']==''
    assert credential_is_empty is True, 'Local credential present; remove before publishing the configuration'
    assert not cfg['vps']['map']['mapbox']['download_approved']
    assert 'deep' not in cfg['vps']


def test_invalid_backend_is_rejected(tmp_path):
    payload = yaml.safe_load(CONFIG.read_text())
    payload['vps']['map']['mapbox']['access_token'] = ''
    payload['vps']['backend'] = 'both'
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match='backend'):
        load_config(path)


def test_invalid_yaml_does_not_expose_token(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('vps:\n  access_token: "private-unit-secret\n')
    with pytest.raises(ValueError) as error:
        load_config(path)
    assert 'private-unit-secret' not in str(error.value)


def test_planar_rotation():
    assert rotate_xy(1, 0, math.pi / 2) == pytest.approx((0, 1))


def test_covariance_rotation():
    cov = [0.0] * 36
    cov[0], cov[7] = 4.0, 1.0
    result = rotate_covariance(cov, math.pi / 2)
    assert result[0] == pytest.approx(1.0)
    assert result[7] == pytest.approx(4.0)
