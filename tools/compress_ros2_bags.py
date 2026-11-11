#!/usr/bin/env python3
"""Sequential byte-preserving ROS2 file-zstd compression with native readback.

Metadata/storage only. Never filter messages, rewrite CDR, change timestamps,
remove truth/calibration/results, or delete an unverified source database.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import tempfile

import yaml
import zstandard

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESERVE = 4 * 1024**3


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data, replace=False):
    path = Path(path)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temp = path.with_name(path.name + '.writing')
    with temp.open('x') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_space(additional=0):
    free = shutil.disk_usage(DATA).free
    if free < RESERVE + additional:
        raise OSError('Insufficient disk space; keep 4GiB reserve and retain source')
    return free


def update_hash(hashes, counts, topic, stamp, payload):
    if topic not in hashes:
        hashes[topic] = hashlib.sha256()
    hashes[topic].update(struct.pack('<qQ', stamp, len(payload)))
    hashes[topic].update(payload)
    counts[topic] += 1


def original_messages(path):
    hashes, counts = {}, Counter()
    db = sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=ro', uri=True)
    try:
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Source SQLite integrity check failed')
        for topic, stamp, payload in db.execute('SELECT t.name,m.timestamp,m.data FROM messages m JOIN topics t ON t.id=m.topic_id ORDER BY m.timestamp,m.id'):
            update_hash(hashes, counts, topic, stamp, payload)
    finally:
        db.close()
    return dict(counts), {k: v.hexdigest() for k, v in hashes.items()}


def native_messages(bag):
    import rosbag2_py
    hashes, counts = {}, Counter()
    reader = rosbag2_py.SequentialCompressionReader()
    try:
        reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='sqlite3'),
                    rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
        while reader.has_next():
            topic, payload, stamp = reader.read_next()
            update_hash(hashes, counts, topic, stamp, payload)
    finally:
        del reader
    return dict(counts), {k: v.hexdigest() for k, v in hashes.items()}


def compressed_metadata(original):
    info = original['rosbag2_bagfile_information']
    result = yaml.safe_load(yaml.safe_dump(original))
    target = result['rosbag2_bagfile_information']
    target['compression_format'], target['compression_mode'] = 'zstd', 'file'
    target['relative_file_paths'] = [name + '.zstd' for name in info['relative_file_paths']]
    for item in target.get('files', []):
        item['path'] += '.zstd'
    return result


def assert_idle(paths):
    import psutil
    paths = {str(Path(p).resolve()) for p in paths}
    for process in psutil.process_iter(['pid', 'name']):
        if process.pid == os.getpid():
            continue
        try:
            if any(f.path in paths for f in process.open_files()):
                raise RuntimeError(f'Bag is in use by PID {process.pid}; source retained')
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def compress_one(bag, records, level=6):
    bag = Path(bag).resolve()
    if not bag.is_relative_to(DATA / 'ROS2'):
        raise ValueError('Only workspace data/ROS2 storage may be replaced')
    metadata = bag / 'metadata.yaml'
    raw_metadata = metadata.read_bytes()
    original = yaml.safe_load(raw_metadata)
    info = original['rosbag2_bagfile_information']
    if info.get('compression_format'):
        return dict(bag=str(bag), state='already_compressed', freed_bytes=0)
    names = info['relative_file_paths']
    if len(names) != 1 or any(Path(n).name != n or not n.endswith('.db3') for n in names):
        raise ValueError('This verified replacement handles one plain SQLite file per bag')
    source = bag / names[0]
    target = bag / (source.name + '.zstd')
    receipt = bag / 'lossless_storage.json'
    if target.exists() or receipt.exists():
        raise FileExistsError('Existing compression evidence/target: refuse ambiguous replacement')
    if any(Path(str(source) + suffix).exists() for suffix in ('-wal', '-journal', '-shm')):
        raise ValueError('SQLite sidecar present; refuse active/incomplete database')
    assert_idle([source, metadata])
    stat = source.stat()
    check_space(stat.st_size)  # Worst-case compressed output, before any source removal.
    relative = bag.relative_to(DATA / 'ROS2')
    record = records / relative
    record.mkdir(parents=True, exist_ok=False)
    (record / 'metadata.before.yaml').write_bytes(raw_metadata)
    replacement = compressed_metadata(original)
    work_root = DATA / '.compression_work'
    work_root.mkdir(exist_ok=True)
    print('START', str(relative), stat.st_size, utc(), flush=True)
    with tempfile.TemporaryDirectory(prefix='verified-', dir=work_root) as work:
        stage = Path(work)
        compressed = stage / target.name
        original_hash = hashlib.sha256()
        with source.open('rb') as src, compressed.open('xb') as dst:
            compressor = zstandard.ZstdCompressor(level=level, threads=2, write_checksum=True)
            with compressor.stream_writer(dst, size=stat.st_size, closefd=False) as writer:
                for block in iter(lambda: src.read(4 * 1024 * 1024), b''):
                    check_space()
                    original_hash.update(block)
                    writer.write(block)
            dst.flush()
            os.fsync(dst.fileno())
        if compressed.stat().st_size >= stat.st_size:
            return dict(bag=str(bag), state='not_smaller_source_retained', freed_bytes=0)
        check_space(stat.st_size)  # Native reader temporarily expands its owned staging copy.
        (stage / 'metadata.yaml').write_text(yaml.safe_dump(replacement, sort_keys=False))
        expected = original_messages(source)
        expected_counts = {t['topic_metadata']['name']: t['message_count'] for t in info['topics_with_message_count']}
        if expected[0] != expected_counts or sum(expected_counts.values()) != info['message_count']:
            raise ValueError('Metadata message counts differ from source')
        actual = native_messages(stage)
        plain = stage / source.name
        if not plain.exists():
            raise ValueError('Native decompressed SQLite cache not found for byte verification')
        source_sha = original_hash.hexdigest()
        if actual != expected or plain.stat().st_size != stat.st_size or digest(plain) != source_sha:
            raise ValueError('Native readback or exact decompressed database differs; source retained')
        plain.unlink()  # Owned staging cache only, after successful full verification.
        if digest(source) != source_sha or metadata.read_bytes() != raw_metadata:
            raise ValueError('Source/metadata changed while compressing')
        now = source.stat()
        if (now.st_size, now.st_mtime_ns, now.st_ino) != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
            raise ValueError('Source file identity changed')
        assert_idle([source, metadata])
        entry = dict(source_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
            source_sha256=source_sha, compressed_name=target.name, compressed_bytes=compressed.stat().st_size,
            compressed_sha256=digest(compressed), native_counts=actual[0],
            native_record_and_cdr_sha256=actual[1], byte_identical_decompression=True)
        proof = dict(state='verified_pending_source_removal', created_utc=utc(),
            method='ROS2 file-zstd, level 6, checksum; no message reserialization',
            original_metadata_sha256=hashlib.sha256(raw_metadata).hexdigest(),
            metadata_backup=str(record / 'metadata.before.yaml'), files={source.name: entry})
        save(record / 'verified.json', proof)
        save(receipt, proof)
        # Crash-safe transition: both physical versions exist until metadata is durable.
        os.replace(compressed, target)
        sync_directory(bag)
        staged_meta = bag / '.metadata.lossless_zstd.yaml'
        with staged_meta.open('x') as stream:
            stream.write(yaml.safe_dump(replacement, sort_keys=False))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged_meta, metadata)
        sync_directory(bag)
        result = subprocess.run(['ros2', 'bag', 'info', str(bag)], capture_output=True, text=True, timeout=60)
        (record / 'ros2_bag_info.txt').write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError('Native bag info rejected committed metadata; both storage copies retained')
        if digest(target) != entry['compressed_sha256']:
            raise ValueError('Compressed target changed; original retained')
        # The explicitly requested replacement removes only this verified database.
        source.unlink()
        sync_directory(bag)
        proof.update(state='completed', completed_utc=utc(), source_removed_after_verification=True)
        save(receipt, proof, replace=True)
        save(record / 'completed.json', proof)
    freed = stat.st_size - entry['compressed_bytes']
    print('COMPLETE', str(relative), 'freed', freed, utc(), flush=True)
    return dict(bag=str(bag), state='completed', source_bytes=stat.st_size,
                compressed_bytes=entry['compressed_bytes'], freed_bytes=freed)


def protected_files():
    paths = list((DATA / 'ROS1').rglob('*'))
    for folder in ('euroc/GT', 'FWAF-VID/GT'):
        paths += list((DATA / 'ROS2' / folder).rglob('*'))
    paths += list((ROOT / 'src/FW-VINS/config/FGI_Masala').glob('*.yaml'))
    paths += [ROOT / 'src/fw_vig_fusion/config/fw_vig_fusion.yaml']
    # Existing result data, reports and imagery are protected, not regenerated.
    paths += list((ROOT / 'results/FGI_Masala').rglob('*'))
    return {str(p): digest(p) for p in paths if p.is_file()}


def run(args):
    record_root = DATA / 'storage_maintenance' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    record_root.mkdir(parents=True, exist_ok=False)
    lock = (DATA / '.lossless_compression.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        candidates, skipped = [], []
        for family in ('FWAF-VID', 'FGI_Masala', 'euroc'):
            for meta in sorted((DATA / 'ROS2' / family).glob('*/metadata.yaml')):
                info = yaml.safe_load(meta.read_text())['rosbag2_bagfile_information']
                if info.get('compression_format'):
                    skipped.append(str(meta.parent))
                else:
                    candidates.append((sum((meta.parent / n).stat().st_size for n in info['relative_file_paths']), meta.parent))
        candidates.sort()
        save(record_root / 'plan.json', dict(created_utc=utc(), compression='zstd/file', level=6,
            candidates=[str(p) for _, p in candidates], already_compressed=skipped,
            uncompressed_bytes=sum(n for n, _ in candidates), reserve_bytes=RESERVE,
            free_before_bytes=shutil.disk_usage(DATA).free, execute=args.execute))
        print('RECORDS', record_root, flush=True)
        if not args.execute:
            print('Plan only:', len(candidates), 'plain bags;', len(skipped), 'already compressed', flush=True)
            return
        protection = protected_files()
        save(record_root / 'protection.json', protection)
        results = []
        for _, bag in candidates:
            save(record_root / 'status.json', dict(state='compressing', bag=str(bag), completed=len(results), utc=utc()), replace=(record_root / 'status.json').exists())
            results.append(compress_one(bag, record_root))
            save(record_root / 'progress.json', results, replace=(record_root / 'progress.json').exists())
        if protected_files() != protection:
            raise ValueError('A protected truth/calibration/configuration/result file changed')
        summary = dict(state='completed_verified', completed_utc=utc(), results=results,
            already_compressed=len(skipped), freed_bytes=sum(r['freed_bytes'] for r in results),
            free_after_bytes=shutil.disk_usage(DATA).free, protected_files_unchanged=True,
            sensor_values_and_timestamps_unchanged=True, shutdown_requested=False)
        save(record_root / 'completed.json', summary)
        save(record_root / 'status.json', dict(state='completed_verified', utc=utc()), replace=True)
        os.sync()
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except BaseException as error:
        save(record_root / 'failure.json', dict(state='failed_sources_retained_unless_already_verified',
            error_type=type(error).__name__, error=str(error), utc=utc()))
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    run(parser.parse_args())
