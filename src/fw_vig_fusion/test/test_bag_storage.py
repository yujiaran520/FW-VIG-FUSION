"""Synthetic native ROS2 storage preservation tests; no localization replay."""
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import yaml

from fw_vig_fusion import bag_storage


def compressor():
    path = Path(__file__).resolve().parents[3] / 'tools/compress_ros2_bags.py'
    spec = importlib.util.spec_from_file_location('compress_ros2_bags', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_bag(root):
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image
    bag = root / 'data/ROS2/test/sequence'
    bag.parent.mkdir(parents=True)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    writer.create_topic(rosbag2_py.TopicMetadata(name='/image', type='sensor_msgs/msg/Image', serialization_format='cdr'))
    msg = Image(height=48, width=64, encoding='mono8', step=64)
    msg.data = np.arange(48 * 64, dtype=np.uint8).tobytes()
    for record_ns in (10000000000, 10000000000, 11000000000):
        msg.header.stamp.sec = 9
        msg.header.stamp.nanosec = 123456789
        writer.write('/image', serialize_message(msg), record_ns)
    del writer
    gc.collect()
    return bag


def test_native_round_trip_old_paths_and_owned_cache_cleanup(tmp_path, monkeypatch):
    module = compressor()
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(module, 'assert_idle', lambda paths: None)
    monkeypatch.setattr(bag_storage, 'ROOT', tmp_path)
    bag = synthetic_bag(tmp_path)
    before = yaml.safe_load((bag / 'metadata.yaml').read_text())
    original = bag / before['rosbag2_bagfile_information']['relative_file_paths'][0]
    identity = bag_storage.storage_identity(original)
    expected_sha = bag_storage.digest(original)
    expected_metadata_sha = bag_storage.digest(bag / 'metadata.yaml')
    expected_messages = module.original_messages(original)
    record = tmp_path / 'receipts'
    record.mkdir()
    result = module.compress_one(bag, record)
    assert result['state'] == 'completed' and result['freed_bytes'] > 0
    assert not original.exists()
    after = yaml.safe_load((bag / 'metadata.yaml').read_text())
    assert after == module.compressed_metadata(before)
    assert bag_storage.storage_identity(original) == identity
    assert bag_storage.file_digest_at_acquisition(original) == expected_sha
    assert bag_storage.file_digest_at_acquisition(bag / 'metadata.yaml') == expected_metadata_sha
    receipt = json.loads((bag / 'lossless_storage.json').read_text())
    assert receipt['files'][original.name]['source_sha256'] == expected_sha
    with bag_storage.readable_sqlite(original) as db:
        assert db.execute('SELECT COUNT(*) FROM messages').fetchone()[0] == 3
    assert not list((tmp_path / 'data/.bag_read_cache').iterdir())
    with bag_storage.playback_bag(bag) as readable:
        assert readable != bag
        assert module.native_messages(readable) == expected_messages
        result = subprocess.run(['ros2', 'bag', 'play', str(readable), '--disable-keyboard-controls', '--rate', '1000'],
            capture_output=True, text=True, timeout=30,
            env=dict(os.environ, ROS_DOMAIN_ID='229', ROS_LOCALHOST_ONLY='1'))
        assert result.returncode == 0, 'Synthetic native compressed playback failed'
    assert not list((tmp_path / 'data/.bag_read_cache').iterdir())
    assert not original.exists()  # Native decompression never persists beside canonical storage.
    assert module.compress_one(bag, record)['state'] == 'already_compressed'
    after['rosbag2_bagfile_information']['message_count'] += 1
    (bag / 'metadata.yaml').write_text(yaml.safe_dump(after))
    with pytest.raises(ValueError, match='beyond verified compression fields'):
        bag_storage.file_digest_at_acquisition(bag / 'metadata.yaml')


def test_failed_native_verification_retains_original_and_metadata(tmp_path, monkeypatch):
    module = compressor()
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(module, 'assert_idle', lambda paths: None)
    bag = synthetic_bag(tmp_path)
    before = (bag / 'metadata.yaml').read_bytes()
    original = bag / yaml.safe_load(before)['rosbag2_bagfile_information']['relative_file_paths'][0]
    sha = bag_storage.digest(original)
    monkeypatch.setattr(module, 'native_messages', lambda path: ({}, {}))
    record = tmp_path / 'receipts'
    record.mkdir()
    with pytest.raises(ValueError):
        module.compress_one(bag, record)
    assert (bag / 'metadata.yaml').read_bytes() == before
    assert bag_storage.digest(original) == sha
    assert not (bag / 'lossless_storage.json').exists()


def test_file_storage_change_does_not_change_other_metadata():
    module = compressor()
    old = dict(rosbag2_bagfile_information=dict(compression_format='', compression_mode='',
        relative_file_paths=['x.db3'], files=[dict(path='x.db3', message_count=3)],
        message_count=3, starting_time={'nanoseconds_since_epoch':123}, duration={'nanoseconds':456}))
    new = module.compressed_metadata(old)
    a, b = old['rosbag2_bagfile_information'], new['rosbag2_bagfile_information']
    assert a['relative_file_paths'] == ['x.db3']
    for key in ('message_count', 'starting_time', 'duration'):
        assert a[key] == b[key]


def test_storage_identity_rejects_unproven_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        bag_storage.storage_identity(tmp_path / 'missing.db3')


def test_older_euroc_style_unknown_size_frames_are_readable(tmp_path, monkeypatch):
    import sqlite3
    import zstandard
    monkeypatch.setattr(bag_storage, 'ROOT', tmp_path)
    path = tmp_path / 'old.db3'
    db = sqlite3.connect(str(path))
    db.execute('CREATE TABLE test(value INTEGER)')
    db.execute('INSERT INTO test VALUES(42)')
    db.commit()
    db.close()
    content = path.read_bytes()
    compressed = path.with_name(path.name + '.zstd')
    with compressed.open('xb') as stream, zstandard.ZstdCompressor().stream_writer(stream, closefd=False) as writer:
        writer.write(content)
    path.unlink()
    assert bag_storage.expanded_size(compressed) == len(content)
    with bag_storage.readable_sqlite(path) as db:
        assert db.execute('SELECT value FROM test').fetchone()[0] == 42
    assert not list((tmp_path / 'data/.bag_read_cache').iterdir())
