"""Product/package naming contracts; no ROS nodes or data replay."""
from pathlib import Path
import os
import re
import xml.etree.ElementTree as ET

import pytest
from ament_index_python.packages import get_package_prefix

from fw_vig_fusion.configuration import load_config
from fw_vig_fusion.runtime import FusionRuntime
from fw_vps.fw_vps_node import FwVpsNode


ROOT=Path(__file__).resolve().parents[3]


@pytest.mark.parametrize('directory,package',[
    ('FW-VINS/fw_vins','fw_vins'),
    ('FW-VINS/fw_loop_fusion','fw_loop_fusion'),
    ('FW-VPS','fw_vps'),
    ('FW-UKF','fw_ukf'),
    ('fw_map','fw_map'),
    ('fw_vig_fusion','fw_vig_fusion'),
])
def test_package_and_build_names_agree(directory,package):
    source=ROOT/'src'/directory
    assert ET.parse(source/'package.xml').getroot().findtext('name')==package
    assert re.search(r'project\('+package+r'\)',(source/'CMakeLists.txt').read_text())
    assert re.fullmatch(r'[a-z][a-z0-9_]*',package)


def test_public_python_class_names():
    assert FwVpsNode.__name__=='FwVpsNode'
    assert FusionRuntime.__name__=='FusionRuntime'
    cmake=(ROOT/'src/FW-VPS/CMakeLists.txt').read_text()
    assert 'src/fw_vps/fw_vps_node.py' in cmake
    assert (ROOT/'src/FW-VPS/src/fw_vps/fw_vps_node.py').is_file()


def test_master_selects_fw_vins_without_changing_sensor_interfaces():
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    assert cfg['vins']['package']=='fw_vins'
    assert cfg['vins']['executable']=='fw_vins_node'
    assert Path(cfg['vins']['config_file']).is_relative_to(ROOT/'src/FW-VINS/config')
    assert cfg['vins']['odometry_topic']=='/odometry'
    assert cfg['vps']['output_topic']=='/odometry/vps'
    assert cfg['ukf']['output_topic']=='/fused/odometry'


@pytest.mark.parametrize('package,executable',[
    ('fw_vins','fw_vins_node'),
    ('fw_vps','fw_vps_node.py'),
    ('fw_ukf','fw_ukf_node'),
    ('fw_vig_fusion','fw_vins_process.py'),
])
def test_renamed_installed_entry_points_are_executable(package,executable):
    path=Path(get_package_prefix(package))/'lib'/package/executable
    assert path.is_file() and os.access(path,os.X_OK)
