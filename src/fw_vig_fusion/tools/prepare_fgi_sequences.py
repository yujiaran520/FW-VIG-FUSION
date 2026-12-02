#!/usr/bin/env python3
"""Bounded, sequential FGI downloads and lossless ROS1 -> ROS2 preparation.

No localization, map requests, timestamp repair, or sensor timing audit.
Only selected, checksum-verified source bags may be removed after verification.
"""
import argparse
from contextlib import ExitStack
import fcntl
from dataclasses import fields,is_dataclass
from datetime import datetime,timezone
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import time

import requests
import yaml


ROOT=Path(__file__).resolve().parents[3]
RAW=ROOT/'data/ROS1/FGI_Masala'
ROS2=ROOT/'data/ROS2/FGI_Masala'
DATASET='50c898c9-a8f9-4935-80f0-08fc661e88b3'
SEQUENCES=('40_2','80_2','60_3','60_4')
RESERVE=4*1024**3


def utc():
    return datetime.now(timezone.utc).isoformat()


def save_new(path,data):
    with Path(path).open('x') as stream:
        json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def expected_hash(item):
    algorithm,value=item['checksum'].split(':',1)
    if algorithm!='sha256':raise ValueError('Official SHA-256 required')
    return value


def check_space(path,needed=0):
    free=shutil.disk_usage(path).free
    if free<RESERVE+needed:
        raise RuntimeError(f'Insufficient space: {free/1024**3:.2f}GiB free; '
                           f'{(RESERVE+needed)/1024**3:.2f}GiB required including reserve')
    return free


def verify_file(path,item):
    if Path(path).stat().st_size!=item['size'] or digest(path)!=expected_hash(item):
        raise ValueError(f'Official size/SHA-256 mismatch: {item["filename"]}')


def authorize(session,item):
    try:
        response=session.post('https://etsin.fairdata.fi/api/v3/download/authorize',
            json={'cr_id':DATASET,'file':item['pathname']},timeout=(20,90))
        if response.status_code!=200:
            raise RuntimeError(f'Fairdata authorization HTTP {response.status_code}')
        from urllib.parse import urlsplit
        url=response.json()['url'];parts=urlsplit(url)
        if parts.scheme!='https' or parts.hostname!='download.fairdata.fi':
            raise ValueError('Unexpected Fairdata download host')
        return url  # Ephemeral authorization URL: never logged or persisted.
    except (requests.RequestException,KeyError,ValueError) as error:
        raise RuntimeError(f'Fairdata authorization failed ({type(error).__name__})') from None


def receive_response(response,part,total,offset,notify):
    """Append a real range, or verify/skip an ignored range's complete prefix.

    A200 response is never blindly appended to a partial file. Prefix comparison
    uses bounded memory and does not create another large download on disk.
    """
    if response.status_code not in (200,206):raise RuntimeError(f'Download HTTP {response.status_code}')
    start=0
    if response.status_code==206:
        match=re.fullmatch(r'bytes\s+(\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''),re.I)
        if not match or int(match[3])!=total:raise RuntimeError('Invalid Content-Range; partial preserved')
        start=int(match[1])
        if start not in (0,offset):raise RuntimeError('Unexpected Content-Range offset; partial preserved')
    skip=offset if start==0 else 0
    received=verified=last_report=0
    last_time=time.monotonic()
    notify('verifying_saved_prefix' if skip else 'downloading',offset,received,verified)
    with ExitStack() as stack:
        prefix=stack.enter_context(part.open('rb')) if skip else None
        stream=stack.enter_context(part.open('ab' if part.exists() else 'xb'))
        for block in response.iter_content(4*1024*1024):
            if not block:continue
            received+=len(block)
            check_space(part.parent)
            if skip:
                count=min(skip,len(block))
                if prefix.read(count)!=block[:count]:raise ValueError('Saved download prefix differs; partial preserved')
                skip-=count;verified+=count;block=block[count:]
            if block:
                if offset+len(block)>total:raise ValueError('Response exceeds official size')
                stream.write(block);offset+=len(block)
            now=time.monotonic()
            if last_report==0 or received-last_report>=64*1024*1024 or now-last_time>=30:
                notify('verifying_saved_prefix' if skip else 'downloading',offset,received,verified)
                last_report=received;last_time=now
        stream.flush();os.fsync(stream.fileno())
    if skip or offset!=total:raise RuntimeError('Incomplete HTTP body; partial file preserved')
    return offset


def download(item):
    path=RAW/item['filename'];part=path.with_suffix(path.suffix+'.part')
    receipt=path.with_suffix(path.suffix+'.download.json')
    identity={k:item[k] for k in ('id','filename','size','checksum','pathname')}
    if path.exists():
        verify_file(path,item)
        return path
    if part.exists():
        if not receipt.exists() or json.loads(receipt.read_text())['official']!=identity:
            raise FileExistsError(f'Unowned partial file: {part.name}')
    elif not receipt.exists():
        save_new(receipt,dict(created_utc=utc(),official=identity,dataset_id=DATASET,
            ephemeral_authorization_url_recorded=False,created_by_this_tool=True))
    elif json.loads(receipt.read_text())['official']!=identity:
        raise FileExistsError(f'Download receipt conflicts: {receipt.name}')
    session=requests.Session()
    progress=path.with_suffix(path.suffix+'.progress.json')
    def mark(state,count,received=0,verified=0):
        progress.write_text(json.dumps(dict(updated_utc=utc(),filename=path.name,state=state,
            downloaded_bytes=count,expected_bytes=item['size'],received_bytes_this_request=received,
            verified_saved_prefix_bytes=verified),indent=2)+'\n')
    try:
        for attempt in range(3):
            offset=part.stat().st_size if part.exists() else 0
            if offset==item['size']:break
            if offset>item['size']:raise ValueError('Partial file exceeds official size')
            check_space(RAW,item['size']-offset)
            headers={'Accept-Encoding':'identity'}
            if offset:headers['Range']=f'bytes={offset}-'
            try:
                url=authorize(session,item)
                with session.get(url,headers=headers,stream=True,timeout=(20,120)) as response:
                    print(f'DOWNLOAD START {path.name}: resume at {offset} bytes, {utc()}',flush=True)
                    def notify(state,count,received,verified):
                        mark(state,count,received,verified)
                        print(f'TRANSFER {path.name}: {state}, saved {count/1024**2:.1f}MiB, '
                              f'network received {received/1024**2:.1f}MiB, prefix verified {verified/1024**2:.1f}MiB, {utc()}',flush=True)
                    offset=receive_response(response,part,item['size'],offset,notify)
                break
            except requests.RequestException as error:
                if attempt==2:raise RuntimeError(f'Download failed: {path.name} ({type(error).__name__})') from None
                print(f'RETRY {path.name}: partial retained; attempt {attempt+2}/3',flush=True)
                time.sleep(2)
        verify_file(part,item)
        if path.exists():raise FileExistsError(f'Download target appeared: {path.name}')
        part.rename(path)
        mark('checksum_verified',item['size'])
        print('VERIFIED DOWNLOAD',path.name,flush=True)
        return path
    finally:
        session.close()


def metadata():
    return {f['filename']:f for f in json.loads((RAW/'files_metadata.json').read_text())['results']}


def assert_values_equal(source,target,path='message'):
    """Compare every value, including image bytes; only ROS1 Header.seq is omitted."""
    import numpy as np
    if is_dataclass(source):
        for field in fields(source):
            if field.name=='__msgtype__' or (getattr(source,'__msgtype__','')=='std_msgs/msg/Header' and field.name=='seq'):
                continue
            if not hasattr(target,field.name):raise ValueError(f'Missing ROS2 field: {path}.{field.name}')
            assert_values_equal(getattr(source,field.name),getattr(target,field.name),path+'.'+field.name)
    elif isinstance(source,np.ndarray):
        if source.dtype!=target.dtype or source.shape!=target.shape or source.tobytes()!=target.tobytes():
            raise ValueError(f'Array/image bytes changed: {path}')
    elif isinstance(source,(list,tuple)):
        if len(source)!=len(target):raise ValueError(f'Array length changed: {path}')
        for i,(a,b) in enumerate(zip(source,target)):assert_values_equal(a,b,f'{path}[{i}]')
    elif isinstance(source,(float,np.floating)):
        if struct.pack('<d',source)!=struct.pack('<d',target):raise ValueError(f'Float value changed: {path}')
    elif source!=target:
        raise ValueError(f'Value changed: {path}')


def update_stream(hashes,counts,topic,timestamp,cdr):
    hashes.setdefault(topic,hashlib.sha256()).update(struct.pack('<qQ',timestamp,len(cdr))+cdr)
    counts[topic]=counts.get(topic,0)+1


def readback(output):
    from contextlib import ExitStack
    import rosbag2_py
    from fw_vig_fusion.bag_storage import playback_bag
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    with ExitStack() as stack:
        readable=stack.enter_context(playback_bag(output))
        metadata=yaml.safe_load((Path(output)/'metadata.yaml').read_text())['rosbag2_bagfile_information']
        reader=(rosbag2_py.SequentialCompressionReader() if metadata.get('compression_format') else rosbag2_py.SequentialReader())
        try:
            reader.open(rosbag2_py.StorageOptions(uri=str(readable),storage_id='sqlite3'),
                        rosbag2_py.ConverterOptions(input_serialization_format='cdr',output_serialization_format='cdr'))
            topics={item.name:item.type for item in reader.get_all_topics_and_types()}
            hashes={};counts={};native_checked=set()
            while reader.has_next():
                topic,cdr,timestamp=reader.read_next()
                update_stream(hashes,counts,topic,timestamp,cdr)
                if topic not in native_checked:
                    deserialize_message(cdr,get_message(topics[topic]))
                    native_checked.add(topic)
        finally:
            del reader
    return dict(topics=topics,counts=counts,record_and_cdr_sha256={k:v.hexdigest() for k,v in hashes.items()})


def verified_output(output,item):
    from fw_vig_fusion.bag_storage import file_digest_at_acquisition
    report=json.loads((output/'conversion_report.json').read_text())
    if (report['source_sha256']!=expected_hash(item) or not report['lossless_cdr_readback_verified'] or
            not report['all_source_values_roundtrip_verified']):raise ValueError('Conversion report is not verified')
    for name,sha in report['output_files_sha256'].items():
        if file_digest_at_acquisition(output/name)!=sha:raise ValueError('Converted file checksum changed')
    if readback(output)!=report['readback']:raise ValueError('Converted CDR/readback changed')
    return report


def convert(source,output,item):
    """Explicit ROS1 deserialize -> ROS2 CDR. No raw-copy shortcut for source IMU."""
    import rosbag2_py
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import get_typestore,Stores
    if output.exists():raise FileExistsError(f'Output exists; refusing overwrite: {output}')
    verify_file(source,item)
    check_space(output.parent,round(item['size']*1.15))
    source_store=get_typestore(Stores.ROS1_NOETIC);target_store=get_typestore(Stores.ROS2_HUMBLE)
    counts={};hashes={};topic_types={}
    started=utc()
    with Reader(source) as reader:
        expected_count=reader.message_count
        for connection in reader.connections:
            if connection.msgtype not in source_store.types or connection.msgtype not in target_store.types:
                raise ValueError(f'Unsupported message type: {connection.msgtype}')
            if source_store.generate_msgdef(connection.msgtype,ros_version=1)[1]!=connection.digest:
                raise ValueError(f'ROS1 definition differs from standard type: {connection.topic}')
            if connection.topic in topic_types and topic_types[connection.topic]!=connection.msgtype:
                raise ValueError('Multiple types on one topic are not supported')
            topic_types[connection.topic]=connection.msgtype
        writer=rosbag2_py.SequentialWriter()
        writer.open(rosbag2_py.StorageOptions(uri=str(output),storage_id='sqlite3'),
                    rosbag2_py.ConverterOptions(input_serialization_format='cdr',output_serialization_format='cdr'))
        try:
            for topic,kind in topic_types.items():
                writer.create_topic(rosbag2_py.TopicMetadata(name=topic,type=kind,serialization_format='cdr'))
            for i,(connection,timestamp,data) in enumerate(reader.messages(),1):
                original=source_store.deserialize_ros1(data,connection.msgtype)
                cdr=bytes(target_store.serialize_cdr(original,connection.msgtype))
                decoded=target_store.deserialize_cdr(cdr,connection.msgtype)
                assert_values_equal(original,decoded)
                writer.write(connection.topic,cdr,timestamp)
                update_stream(hashes,counts,connection.topic,timestamp,cdr)
                if i%500==0:check_space(output.parent)
                if i%5000==0:print(f'CONVERT {source.name}: {i}/{expected_count} messages',flush=True)
        finally:
            writer.close();del writer
    if sum(counts.values())!=expected_count:raise ValueError('Source message count differs')
    expected=dict(topics=topic_types,counts=counts,record_and_cdr_sha256={k:v.hexdigest() for k,v in hashes.items()})
    actual=readback(output)
    if actual!=expected:raise ValueError('Full native ROS2 CDR/timestamp/count readback differs')
    info=subprocess.run(['ros2','bag','info',str(output)],capture_output=True,text=True,timeout=60)
    if info.returncode:raise RuntimeError('Native ros2 bag info rejected converted bag')
    (output/'ros2_bag_info.txt').write_text(info.stdout)
    output_hashes={}
    for path in sorted(output.iterdir()):
        if path.suffix=='.db3' or path.name=='metadata.yaml':
            with path.open('rb') as stream:os.fsync(stream.fileno())
            output_hashes[path.name]=digest(path)
    report=dict(source=str(source),source_sha256=expected_hash(item),source_bytes=item['size'],
        output=str(output),started_utc=started,completed_utc=utc(),message_count=expected_count,
        lossless_cdr_readback_verified=True,all_source_values_roundtrip_verified=True,readback=actual,
        output_files_sha256=output_hashes,header_seq_note='Only ROS1 Header.seq omitted; ROS2 has no counterpart',
        timestamps='Original bag record timestamps and acquisition/header timestamps preserved unchanged',
        gnss_use='Storage only; no localization or map preparation',sensor_timing_audit=False,
        localization_run=False,tool_sha256=digest(Path(__file__)))
    save_new(output/'conversion_report.json',report)
    print('VERIFIED CONVERSION',output.name,expected_count,'messages',flush=True)
    return report


def clean_source(source,output,item):
    if source.parent.resolve()!=RAW.resolve() or source.name not in {s+'.bag' for s in SEQUENCES}:
        raise ValueError('Cleanup is restricted to the four selected raw bags')
    receipt=source.with_suffix(source.suffix+'.download.json')
    if not receipt.exists() or json.loads(receipt.read_text()).get('created_by_this_tool') is not True:
        raise ValueError('No ownership receipt; refusing source deletion')
    verified_output(output,item)
    verify_file(source,item)  # Never delete a source modified while converting.
    source.unlink()
    save_new(output/'source_cleanup.json',dict(removed_utc=utc(),source=str(source),
        removed_bytes=item['size'],source_sha256=expected_hash(item),
        reason='Explicit user request: sequential download/convert/verify/cleanup; verified ROS2 retained'))
    print('CLEANED VERIFIED SOURCE',source.name,flush=True)


def execute(delete_source,sequences=SEQUENCES):
    files=metadata()
    for name in ('imu.yaml','left_camera.yaml','right_camera.yaml'):verify_file(RAW/name,files[name])
    record=RAW/'preparation_records'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    record.mkdir(parents=True,exist_ok=False)
    original=ROS2/'60_2'
    existing=yaml.safe_load((original/'metadata.yaml').read_text())['rosbag2_bagfile_information']['relative_file_paths']
    protected={str(p.relative_to(ROOT)):digest(p) for p in
        [original/'metadata.yaml',*[original/name for name in existing],RAW/'60_2.txt',ROOT/'results/FGI_Masala/60_2/vins_mono_gpu/vio.csv',
         *[RAW/name for name in ('imu.yaml','left_camera.yaml','right_camera.yaml')]]}
    save_new(record/'plan.json',dict(created_utc=utc(),sequence_order=sequences,
        source_cleanup_requested=delete_source,reserve_bytes=RESERVE,free_bytes_before=shutil.disk_usage(RAW).free,
        official_files={s:{ext:files[s+ext] for ext in ('.bag','.txt')} for s in sequences},
        protected=protected,tool_sha256=digest(Path(__file__)),no_localization_tests=True,no_map_downloads=True))
    done=[]
    try:
        for sequence in sequences:
            item=files[sequence+'.bag'];output=ROS2/sequence;source=RAW/item['filename']
            print('START SEQUENCE',sequence,utc(),flush=True)
            download(files[sequence+'.txt'])
            if output.exists():
                verified_output(output,item)
            else:
                part=source.with_suffix(source.suffix+'.part')
                present=source.stat().st_size if source.exists() else part.stat().st_size if part.exists() else 0
                needed=round(item['size']*1.15)+max(0,item['size']-present)
                check_space(RAW,needed)
                download(item)
                convert(source,output,item)
            if delete_source and source.exists():clean_source(source,output,item)
            status=dict(sequence=sequence,completed_utc=utc(),source_retained=source.exists(),
                        output_bytes=sum(p.stat().st_size for p in output.iterdir() if p.is_file()),
                        free_bytes=shutil.disk_usage(RAW).free)
            save_new(record/(sequence+'.json'),status);done.append(status)
            print('END SEQUENCE',sequence,'free GiB:',status['free_bytes']/1024**3,flush=True)
        if any(digest(ROOT/name)!=sha for name,sha in protected.items()):
            raise ValueError('Existing 60_2/calibration/protected trajectory changed')
        save_new(record/'completed.json',dict(completed_utc=utc(),sequences=done,protected_unchanged=True))
        print('ALL SEQUENCES VERIFIED',record,flush=True)
    except BaseException as error:
        save_new(record/'failure.json',dict(failed_utc=utc(),completed_sequences=done,error_type=type(error).__name__,
            source_preserved_on_conversion_failure=True))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-only',choices=SEQUENCES)
    parser.add_argument('--execute',action='store_true',help='Sequentially acquire and verify all four ROS2 bags')
    parser.add_argument('--delete-verified-source',action='store_true',help='Remove only owned raw bags after complete verification')
    parser.add_argument('--sequences',nargs='+',choices=SEQUENCES,default=None,help='Resume a specified subset of the four approved sequences')
    args=parser.parse_args()
    if args.download_only and args.execute:parser.error('Choose download-only or execute')
    if args.delete_verified_source and not args.execute:parser.error('Cleanup requires --execute')
    if args.download_only and args.sequences:parser.error('Sequence subset requires execute/plan mode')
    sequences=tuple(args.sequences or SEQUENCES)
    if len(set(sequences))!=len(sequences):parser.error('Repeated sequences are not allowed')
    try:
        files=metadata()
    except FileNotFoundError as error:
        parser.error(f'Missing official Fairdata file list: {error.filename}. '
                     'Save the original file-list response before planning or downloading.')
    if args.execute or args.download_only:
        with (RAW/'.preparation.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('Another preparation process is already running') from None
            if args.execute:
                execute(args.delete_verified_source,sequences)
            else:
                item=files[args.download_only+'.bag']
                check_space(RAW,round(item['size']*2.15))
                download(files[args.download_only+'.txt'])
                download(item)
    else:
        print('Selected order:',', '.join(sequences))
        print('Free GiB:',shutil.disk_usage(RAW).free/1024**3)
        print('Original download GiB:',sum(files[s+'.bag']['size'] for s in sequences)/1024**3)


if __name__=='__main__':main()
