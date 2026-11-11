"""Tiny synthetic conversion only; no dataset replay or localization tests."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


SPEC=importlib.util.spec_from_file_location('prepare_fgi',Path(__file__).resolve().parents[1]/'tools/prepare_fgi_sequences.py')
PREP=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(PREP)


def source_bag(path):
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import get_typestore,Stores
    store=get_typestore(Stores.ROS1_NOETIC);t=store.types
    header=t['std_msgs/msg/Header'](99,t['builtin_interfaces/msg/Time'](1626088394,123456789),'original_frame')
    vector=t['geometry_msgs/msg/Vector3'](-0.,2.,3.)
    imu=t['sensor_msgs/msg/Imu'](header,t['geometry_msgs/msg/Quaternion'](0.,0.,0.,1.),
        np.array([-1.,0.,0.,0.,0.,0.,0.,0.,0.]),vector,np.zeros(9),vector,np.zeros(9))
    image=t['sensor_msgs/msg/Image'](header,8,12,'mono8',0,12,np.arange(96,dtype=np.uint8))
    gnss=t['sensor_msgs/msg/NavSatFix'](header,t['sensor_msgs/msg/NavSatStatus'](0,1),
        60.,24.,100.,np.array([float('nan'),0.,0.,0.,2.,0.,0.,0.,3.]),2)
    entries=[('/imu/imu/data',imu),('/left/downsample_raw',image),('/right/downsample_raw',image),('/imu/gnss',gnss)]
    with Writer(path) as writer:
        connections={name:writer.add_connection(name,msg.__msgtype__,typestore=store) for name,msg in entries}
        for index,(name,msg) in enumerate(entries*2):
            writer.write(connections[name],1626088394000000000+index*10000000+123,
                         store.serialize_ros1(msg,msg.__msgtype__))
    return {'filename':path.name,'size':path.stat().st_size,'checksum':'sha256:'+PREP.digest(path)}


def test_explicit_conversion_preserves_all_four_topics_and_only_cleans_verified_owned_source(tmp_path,monkeypatch):
    source=tmp_path/'40_2.bag';item=source_bag(source)
    output=tmp_path/'40_2'
    report=PREP.convert(source,output,item)
    assert report['message_count']==8 and report['all_source_values_roundtrip_verified']
    assert report['lossless_cdr_readback_verified'] and source.exists()
    assert report['readback']['counts']==dict.fromkeys(['/imu/imu/data','/left/downsample_raw','/right/downsample_raw','/imu/gnss'],2)
    assert PREP.readback(output)==report['readback']
    with pytest.raises(FileExistsError):PREP.convert(source,output,item)
    monkeypatch.setattr(PREP,'RAW',tmp_path)
    with pytest.raises(ValueError,match='ownership'):PREP.clean_source(source,output,item)
    PREP.save_new(source.with_suffix('.bag.download.json'),{'created_by_this_tool':True})
    metadata=output/'metadata.yaml';original=metadata.read_bytes()
    metadata.write_bytes(original+b'\n# synthetic tampering\n')
    with pytest.raises(ValueError,match='checksum changed'):PREP.clean_source(source,output,item)
    assert source.exists()
    metadata.write_bytes(original)
    PREP.clean_source(source,output,item)
    assert not source.exists() and (output/'source_cleanup.json').is_file()


def test_failed_conversion_never_removes_source(tmp_path,monkeypatch):
    source=tmp_path/'80_2.bag';item=source_bag(source)
    def fail(*args):raise ValueError('Synthetic value mismatch')
    monkeypatch.setattr(PREP,'assert_values_equal',fail)
    with pytest.raises(ValueError,match='Synthetic value mismatch'):
        PREP.convert(source,tmp_path/'80_2',item)
    assert source.exists() and not (tmp_path/'80_2/conversion_report.json').exists()


def test_disk_reserve_and_bitwise_array_validation(monkeypatch,tmp_path):
    from collections import namedtuple
    Usage=namedtuple('Usage','total used free')
    monkeypatch.setattr(PREP.shutil,'disk_usage',lambda p:Usage(100,99,1))
    with pytest.raises(RuntimeError,match='Insufficient space'):PREP.check_space(tmp_path)
    with pytest.raises(ValueError,match='Array/image bytes changed'):
        PREP.assert_values_equal(np.array([1],np.uint8),np.array([2],np.uint8))
    with pytest.raises(ValueError,match='Float value changed'):
        PREP.assert_values_equal(-0.,0.)


@pytest.mark.parametrize('status,header,body',[
    (200,{},[b'ab',b'cdef',b'gh']),
    (206,{'Content-Range':'bytes 3-7/8'},[b'de',b'fgh']),
])
def test_resume_does_not_duplicate_a_prefix_when_http_range_is_ignored(tmp_path,status,header,body):
    class Response:
        status_code=status
        headers=header
        def iter_content(self,size):return iter(body)
    part=tmp_path/'60_3.bag.part';part.write_bytes(b'abc')
    progress=[]
    assert PREP.receive_response(Response(),part,8,3,lambda *args:progress.append(args))==8
    assert part.read_bytes()==b'abcdefgh'
    assert progress[0][0]==('verifying_saved_prefix' if status==200 else 'downloading')


def test_wrong_prefix_stops_before_appending_corrupt_data(tmp_path):
    class Response:
        status_code=200
        headers={}
        def iter_content(self,size):return iter([b'abXdefgh'])
    part=tmp_path/'60_3.bag.part';part.write_bytes(b'abc')
    with pytest.raises(ValueError,match='prefix differs'):
        PREP.receive_response(Response(),part,8,3,lambda *args:None)
    assert part.read_bytes()==b'abc'
