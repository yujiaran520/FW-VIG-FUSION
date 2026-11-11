"""Lossless ROS2 file-zstd access with bounded, owned temporary read caches."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

import yaml


ROOT = Path(__file__).resolve().parents[3]
RESERVE = 4 * 1024**3


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def receipt_entry(path):
    path = Path(path).resolve()
    receipt = path.parent / 'lossless_storage.json'
    if not receipt.is_file():
        return None
    data = json.loads(receipt.read_text())
    name = path.name.removesuffix('.zstd')
    return data.get('files', {}).get(name)


def storage_identity(path):
    """Accept old frozen .db3 identities only through a verified compression receipt."""
    path = Path(path).resolve()
    if path.exists():
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns
    entry = receipt_entry(path)
    if not entry:
        raise FileNotFoundError(path)
    compressed = path.parent / entry['compressed_name']
    if digest(compressed) != entry['compressed_sha256']:
        raise ValueError('Compressed storage checksum changed')
    return entry['source_bytes'], entry['source_mtime_ns']


def file_digest_at_acquisition(path):
    """Validate the lossless storage transition without rewriting historical receipts."""
    path = Path(path).resolve()
    receipt = path.parent / 'lossless_storage.json'
    if not receipt.is_file():
        return digest(path)
    proof = json.loads(receipt.read_text())
    if proof['state'] != 'completed':
        raise ValueError('Storage transition not completed')
    if path.name == 'metadata.yaml':
        backup = Path(proof['metadata_backup'])
        if digest(backup) != proof['original_metadata_sha256']:
            raise ValueError('Original metadata receipt checksum changed')
        expected = yaml.safe_load(backup.read_text())
        info = expected['rosbag2_bagfile_information']
        info['compression_format'], info['compression_mode'] = 'zstd', 'file'
        info['relative_file_paths'] = [n + '.zstd' for n in info['relative_file_paths']]
        for item in info.get('files', []):
            item['path'] += '.zstd'
        if yaml.safe_load(path.read_text()) != expected:
            raise ValueError('Current metadata differs beyond verified compression fields')
        return proof['original_metadata_sha256']
    entry = proof['files'].get(path.name)
    if entry:
        if digest(path.parent / entry['compressed_name']) != entry['compressed_sha256']:
            raise ValueError('Compressed storage checksum changed')
        return entry['source_sha256']
    return digest(path)


def expanded_size(source):
    import zstandard
    entry = receipt_entry(source)
    if entry:
        return entry['source_bytes']
    with source.open('rb') as stream:
        header = stream.read(18)
    size = zstandard.frame_content_size(header)
    if size not in (zstandard.CONTENTSIZE_UNKNOWN, zstandard.CONTENTSIZE_ERROR) and size >= 0:
        return size
    # Older EuRoC streaming frames may omit content size. Count without creating a
    # duplicate database instead of guessing a ratio or risking the disk reserve.
    size = 0
    with source.open('rb') as stream, zstandard.ZstdDecompressor().stream_reader(stream) as reader:
        for block in iter(lambda: reader.read(4 * 1024 * 1024), b''):
            size += len(block)
    return size


def cache_root():
    path = ROOT / 'data/.bag_read_cache'
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def readable_sqlite(path):
    """Yield read-only SQLite, including historical paths replaced by file-zstd."""
    import zstandard
    path = Path(path).resolve()
    if path.exists() and path.suffix == '.db3':
        db = sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)
        try:
            yield db
        finally:
            db.close()
        return
    compressed = path if path.suffix == '.zstd' else Path(str(path) + '.zstd')
    entry = receipt_entry(path)
    if not compressed.is_file():
        raise FileNotFoundError(compressed)
    if entry and digest(compressed) != entry['compressed_sha256']:
        raise ValueError('Compressed storage checksum changed')
    size = expanded_size(compressed)
    root = cache_root()
    if shutil.disk_usage(root).free < size + RESERVE:
        raise OSError('Insufficient free space for one temporary SQLite cache plus 4GiB reserve')
    with tempfile.TemporaryDirectory(prefix='sqlite-', dir=root) as directory:
        plain = Path(directory) / compressed.name.removesuffix('.zstd')
        h = hashlib.sha256()
        count = 0
        with compressed.open('rb') as source, zstandard.ZstdDecompressor().stream_reader(source) as reader, plain.open('xb') as target:
            for block in iter(lambda: reader.read(4 * 1024 * 1024), b''):
                count += len(block)
                if count > size:
                    raise ValueError('Decompression exceeds declared original size')
                h.update(block)
                target.write(block)
        if count != size or entry and h.hexdigest() != entry['source_sha256']:
            raise ValueError('Decompressed SQLite differs from original bytes')
        db = sqlite3.connect(f'{plain.as_uri()}?mode=ro', uri=True)
        try:
            yield db
        finally:
            db.close()


@contextmanager
def playback_bag(bag):
    """Native ROS playback; isolate its auto-decompressed files for safe cleanup."""
    bag = Path(bag).resolve()
    metadata = yaml.safe_load((bag / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
    if not metadata.get('compression_format'):
        yield bag
        return
    if (metadata.get('compression_format'), metadata.get('compression_mode')) != ('zstd', 'file'):
        raise ValueError('Unsupported bag compression; expected EuRoC-compatible file zstd')
    root = cache_root()
    sizes = []
    for name in metadata['relative_file_paths']:
        source = bag / name
        if Path(name).name != name:
            raise ValueError('Nested storage filenames are not supported')
        sizes.append(expanded_size(source))
    if shutil.disk_usage(root).free < sum(sizes) + RESERVE:
        raise OSError('Insufficient space for native playback cache plus 4GiB reserve')
    with tempfile.TemporaryDirectory(prefix='playback-', dir=root) as directory:
        target = Path(directory)
        shutil.copyfile(bag / 'metadata.yaml', target / 'metadata.yaml')
        for name in metadata['relative_file_paths']:
            os.symlink(bag / name, target / name)
        yield target
