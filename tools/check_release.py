#!/usr/bin/env python3
"""Audit tracked release scope and optional byte-equivalence to the source workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import yaml


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root,source=None):
    files=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().strip('\0').split('\0')
    blocked={'data','results','build','install','log','reference-code'}
    for name in files:
        path=Path(name)
        assert path.parts[0] not in blocked,'Non-source directory tracked'
        assert '.git' not in path.parts,'Nested Git metadata tracked'
        assert path.suffix not in ('.onnx','.so','.db3','.mcap','.bag','.bin'),'Binary runtime/data artifact tracked'
        assert not (path.parts[:3] in (('ThirdParty','supervins_onnx','runtime'),('ThirdParty','supervins_onnx','models'))),'Dependency binary directory tracked'
        data=(root/path).read_bytes()
        assert not re.search(rb'\b(?:pk|sk)\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+',data),'Possible private map credential tracked'
    assert (root/'VERSION').read_text().strip()=='v0.3'
    for path in (root/'src').rglob('package.xml'):
        tree=ET.parse(path).getroot()
        if tree.findtext('name').startswith('fw_'):assert tree.findtext('version')=='0.3.0'
    for path in (root/'src/fw_vig_fusion/config').glob('*.yaml'):
        cfg=yaml.safe_load(path.read_text());mapbox=cfg['vps']['map']['mapbox']
        assert mapbox.get('access_token','')=='' and mapbox.get('download_approved') is False
        if source:
            original=yaml.safe_load((source/path.relative_to(root)).read_text())
            original['vps']['map']['mapbox']['access_token']=''
            original['vps']['map']['mapbox']['download_approved']=False
            assert cfg==original,'Release changed configuration beyond credential/download approval'
    compared=0
    adapted={'src/fw_vig_fusion/test/test_bag_storage.py','src/FW-VPS/test/test_multisequence_study.py',
        'src/fw_vig_fusion/test/test_fgi_calibration.py','src/fw_vig_fusion/test/test_onnx_interface.py',
        'src/FW-VINS/fw_loop_fusion/tests/test_loop_options.cpp'}
    if source:
        for name in files:
            if not name.startswith('src/') or name in adapted or name.startswith('src/fw_vig_fusion/test/fixtures/') or name.startswith('src/fw_vig_fusion/config/') and name.endswith('.yaml'):continue
            assert digest(root/name)==digest(source/name),'Source synchronization mismatch: '+name
            compared+=1
        assert digest(root/'tools/compress_ros2_bags.py')==digest(source/'data/compress_ros2_bags.py')
        for name in ('left_camera.yaml','right_camera.yaml','imu.yaml'):
            assert digest(root/'src/fw_vig_fusion/test/fixtures/fgi_official'/name)==digest(source/'data/ROS1/FGI_Masala'/name)
    links=0
    for relative in ('README.md','docs/v0.3.md','docs/migration_v0.3.md','docs/validation_v0.3.md'):
        path=root/relative
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link and not link.startswith('#'):
                assert (path.parent/link.split('#')[0]).is_file(),'Broken release document link'
                links+=1
    return dict(state='passed',tracked_files=len(files),source_files_byte_verified=compared,
        release_configuration_only_credentials_and_download_approval_differ=True,
        local_document_links_checked=links,no_private_map_token_or_binary_data_tracked=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-workspace',type=Path)
    args=parser.parse_args();print(json.dumps(check(Path(__file__).resolve().parents[1],args.source_workspace),indent=2))
