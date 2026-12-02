#!/usr/bin/env python3
"""Audit tracked release scope and optional byte-equivalence to the source workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
from urllib.parse import unquote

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
        credential = rb'\b(?:(?:pk|sk)\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})'
        assert not re.search(credential,data),'Possible credential tracked: '+name
    assert (root/'VERSION').read_text().strip()=='v0.4'
    assert (root/'command.sh').is_file() and not (root/'command.sh').stat().st_mode & 0o111
    for path in (root/'src').rglob('package.xml'):
        tree=ET.parse(path).getroot()
        if tree.findtext('name').startswith('fw_'):assert tree.findtext('version')=='0.4.0'
    for path in (root/'src/fw_vig_fusion/config').glob('*.yaml'):
        cfg=yaml.safe_load(path.read_text());mapbox=cfg['vps']['map']['mapbox']
        assert mapbox.get('access_token','')=='' and mapbox.get('download_approved') is False
        if source:
            original=yaml.safe_load((source/path.relative_to(root)).read_text())
            original['vps']['map']['mapbox']['access_token']=''
            original['vps']['map']['mapbox']['download_approved']=False
            assert cfg==original,'Release changed configuration beyond credential/download approval'
    compared=0
    adapted = {
        'src/FW-VINS/fw_vins/docs/v04_backend_proposal.md',
        'src/FW-VINS/fw_loop_fusion/tests/test_loop_options.cpp',
        'src/FW-VPS/test/test_vins_prediction_node.py',
        'src/fw_vig_fusion/test/test_bag_storage.py',
        'src/fw_vig_fusion/test/test_fgi_calibration.py',
        'src/fw_vig_fusion/test/test_onnx_interface.py',
    }
    if source:
        for name in files:
            if not name.startswith('src/') or not (source/name).is_file() or name in adapted:
                continue
            if name.startswith('src/fw_vig_fusion/config/') and name.endswith('.yaml'):
                continue
            assert digest(root/name)==digest(source/name),'Source synchronization mismatch: '+name
            compared+=1
        for path in (source/'src').rglob('*'):
            if path.suffix not in {'.cpp', '.cu', '.h', '.hpp', '.py', '.yaml', '.xml'}:
                continue
            relative = path.relative_to(source)
            if path.is_file() and '.git' not in relative.parts:
                assert relative.as_posix() in files,'Missing synchronized source: '+str(relative)
        for name in ('VERSION','改进目标.jpeg','build_fw_vig_fusion.bash','setup_fw_vig_fusion.bash'):
            assert digest(root/name)==digest(source/name),'Source synchronization mismatch: '+name
        assert digest(root/'command.sh')==digest(source.parent/'command.sh')
        assert digest(root/'tools/compress_ros2_bags.py')==digest(source/'data/compress_ros2_bags.py')
        for name in ('left_camera.yaml','right_camera.yaml','imu.yaml'):
            assert digest(root/'src/fw_vig_fusion/test/fixtures/fgi_official'/name)==digest(source/'data/ROS1/FGI_Masala'/name)
    links=0
    for relative in ('README.md','CHANGELOG.md','改进目标与进度.md','scripts/README.md',
                     'docs/v0.4.md','docs/release_checks_v0.4.md',
                     'docs/v0.4/中文实验报告.md','docs/v0.4/实验协议.md',
                     'docs/v0.3.md','docs/migration_v0.3.md','docs/validation_v0.3.md'):
        path=root/relative
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link and not link.startswith('#'):
                target = (path.parent/unquote(link.split('#')[0])).resolve().relative_to(root)
                assert target.as_posix() in files,'Broken release document link: '+relative+': '+link
                links+=1
    return dict(state='passed',tracked_files=len(files),source_files_byte_verified=compared,
        release_configuration_only_credentials_and_download_approval_differ=True,
        local_document_links_checked=links,no_private_map_token_or_binary_data_tracked=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-workspace',type=Path)
    args=parser.parse_args();print(json.dumps(check(Path(__file__).resolve().parents[1],args.source_workspace),indent=2))
