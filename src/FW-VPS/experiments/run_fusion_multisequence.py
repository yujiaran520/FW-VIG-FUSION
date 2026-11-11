#!/usr/bin/env python3
"""V0.3: sequential full-bag FGI ONNX VPS/VINS/UKF validation, no truth-fed runtime."""
import argparse
import copy
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
import yaml


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).resolve()
SEQUENCES = ('60_2', '40_2', '80_2', '60_3', '60_4')
PRIOR = ROOT/'results/FGI_Masala/vps_multisequence/20261022_current_alignment_v1/protocol.json'
ANCHORS = ROOT/'results/FGI_Masala/vps_multisequence/20261023_map_overlays_v1/manifest.json'
RESERVE = 4*1024**3


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value, replace=False):
    path = Path(path)
    if replace:
        temp = path.with_suffix(path.suffix+'.writing')
    else:
        temp = path
    with temp.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(temp, path)


def space(extra=0):
    if psutil.disk_usage(ROOT).free < RESERVE+extra:
        raise OSError('Insufficient disk space; preserve datasets/results and 4GiB reserve')


def sequence_specs():
    """Reuse historical, predeclared windows; do not inspect truth to tune a run."""
    frozen = json.loads(PRIOR.read_text())['sequences']
    present = {p.parent.name for p in (ROOT/'data/ROS2/FGI_Masala').glob('*/metadata.yaml')}
    if present != set(SEQUENCES):
        raise ValueError('Downloaded FGI sequence set changed; review scope before running')
    result = {}
    for name in SEQUENCES:
        bag = ROOT/'data/ROS2/FGI_Masala'/name
        info = yaml.safe_load((bag/'metadata.yaml').read_text())['rosbag2_bagfile_information']
        previous = frozen[name]
        origin = info['starting_time']['nanoseconds_since_epoch']
        if origin != previous['origin_ns']:
            raise ValueError('Historical sequence origin changed')
        result[name] = dict(sequence=name, bag=str(bag), origin_ns=origin,
            duration_s=info['duration']['nanoseconds']/1e9,
            start_s=previous['start_s'], end_s=previous['end_s'],
            height_m=previous['height_m'], nominal_speed_m_s=previous['nominal_speed_m_s'],
            expected_topics={x['topic_metadata']['name']: x['message_count'] for x in info['topics_with_message_count']},
            storage_files=[str(bag/f) for f in info['relative_file_paths']],
            truth_path=str(ROOT/'data/ROS1/FGI_Masala'/(name+'.txt')))
    return result


def run_configuration(base, spec, map_path):
    cfg = copy.deepcopy(base)
    cfg['vps'].pop('map', None)
    cfg['vps']['backend'] = 'onnx'
    cfg['vps']['reference_image'] = str(map_path)
    cfg['experiment'].update(bag=spec['bag'], bag_start_unix_s=spec['origin_ns']/1e9,
        cruise_start_s=spec['start_s'], cruise_end_s=spec['end_s'], playback_rate=1., rviz=False, loop_closure=False)
    cfg['geometry']['height_m'] = float(spec['height_m'])
    return cfg


def wait_ready(node, processes, names):
    import rclpy
    from rcl_interfaces.srv import GetParameters
    for name in names:
        client = node.create_client(GetParameters, f'/{name}/get_parameters')
        future = None; deadline = time.monotonic()+45
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError('Runtime component exited during startup')
            if future is None and client.service_is_ready():
                future = client.call_async(GetParameters.Request(names=['use_sim_time']))
            rclpy.spin_once(node, timeout_sec=.03)
            if future is not None and future.done():
                response = future.result()
                if response and response.values[0].bool_value:
                    break
                future = None
        else:
            raise TimeoutError(f'{name} use_sim_time readiness timed out')
        node.destroy_client(client)


def monitor(directory):
    """Independent timing monitor; timestamps only, no GNSS/truth subscription."""
    import csv
    import rclpy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image, Imu
    from rclpy.qos import qos_profile_sensor_data
    protocol = json.loads((directory/'protocol.json').read_text())
    camera = protocol['camera']
    rclpy.init(args=[])
    node = rclpy.create_node('fw_fusion_study_clock_monitor')
    counts = {}; first = {}; last = {}; clock_last = [-1e20]
    with (directory/'clock.csv').open('x', newline='') as clock_stream:
        writer = csv.writer(clock_stream)
        writer.writerow(['monotonic_s','wall_ns','clock_s'])
        def clock(msg):
            now = time.monotonic()
            if now-clock_last[0] >= .25:
                writer.writerow([now,time.time_ns(),msg.clock.sec+msg.clock.nanosec*1e-9])
                clock_stream.flush(); clock_last[0] = now
        def sensor(label, msg):
            stamp = msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
            counts[label] = counts.get(label,0)+1
            first.setdefault(label,stamp); last[label] = stamp
        node.create_subscription(Clock,'/clock',clock,qos_profile_sensor_data)
        for label, topic, kind in [('raw_left',camera['input_topic'],Image),
            ('rectified_left',camera['output_topic'],Image),('imu',camera['imu_topic'],Imu)]:
            node.create_subscription(kind,topic,lambda msg,key=label:sensor(key,msg),qos_profile_sensor_data)
        node.declare_parameter('ready',True)
        save(directory/'monitor_ready.json',dict(utc=utc()))
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            save(directory/'sensor_delivery.json',dict(counts=counts,first_stamp_ns=first,last_stamp_ns=last,
                interpretation='independent best-effort monitor counts, not proof of estimator-internal processing'))
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


def worker(directory):
    import rclpy
    from fw_vig_fusion.bag_storage import playback_bag
    from fw_vig_fusion.runtime import FusionRuntime,ros_parameter_args,stop
    from fw_vps.fw_vps_node import FwVpsNode
    from fw_vps.onnx_matching import onnx_parameters
    protocol = json.loads((directory/'protocol.json').read_text())
    cfg,camera,spec = (protocol[k] for k in ('configuration','camera','sequence'))
    origin = spec['origin_ns']/1e9
    from fw_vps.parameters import matcher_parameters
    params = dict(matcher_parameters(cfg['vps']),camera_topic=camera['output_topic'],camera_compressed=False,
        ref_tile_path=cfg['vps']['reference_image'],output_frame=cfg['vps']['frame_id'],use_sim_time=True,
        origin_override=cfg['vps']['origin_override'],origin_easting=float(cfg['vps']['origin_easting']),
        origin_northing=float(cfg['vps']['origin_northing']),
        ground_sample_distance_m=spec['height_m']/math.sqrt(camera['camera_matrix'][0]*camera['camera_matrix'][4]),
        active_start_unix_s=origin+spec['start_s'],active_end_unix_s=origin+spec['end_s'])
    params.update(onnx_parameters(cfg['vps']))
    from fw_vps.prediction import prediction_parameters
    params.update(prediction_parameters(cfg['vps'],camera,cfg['geometry']['height_m']))
    save(directory/'effective_vps_parameters.json',params)
    rclpy.init(args=['--ros-args','-r',f'~/fix/odometry:={cfg["vps"]["ground_topic"]}',*ros_parameter_args(params)])
    node = fusion = rectifier = player = observer = None
    replay = ExitStack(); started = time.monotonic(); attempts = 0
    try:
        with (directory/'processes.log').open('x') as log,(directory/'vps_attempts.jsonl').open('x') as stream:
            node = FwVpsNode()
            def observed(frame,probe,details,trace):
                nonlocal attempts
                stream.write(json.dumps(dict(details,observed_wall_ns=time.time_ns(),observed_monotonic_s=time.monotonic()),allow_nan=False)+'\n')
                stream.flush(); attempts += 1
            node.match_observer = observed
            fusion = FusionRuntime(cfg,camera,directory,log)
            save(directory/'fusion_runtime.json',fusion.metadata); fusion.start()
            rect_params = {k:camera[k] for k in ('raw_calibration','output_calibration','input_topic','output_topic')}
            rect_params.update(use_sim_time=True,use_gpu=True)
            rectifier = subprocess.Popen(['ros2','run','fw_vig_fusion','rectify_left','--ros-args',*ros_parameter_args(rect_params)],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            wait_ready(node,[rectifier,*[p for _,p in fusion.children]],
                ('fw_left_rectifier','fw_vins_estimator','fw_vio_adapter','fw_vio_throttle','fw_ukf_node','fw_trajectory_recorder'))
            observer = subprocess.Popen([sys.executable,str(SCRIPT),'--directory',str(directory),'--monitor'],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline = time.monotonic()+25
            while not (directory/'monitor_ready.json').exists():
                if observer.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('Independent monitor startup failed')
                rclpy.spin_once(node,timeout_sec=.03)
            bag = replay.enter_context(playback_bag(spec['bag']))
            command = ['ros2','bag','play',str(bag),'--clock','100','--rate','1.0','--delay','2.0',
                '--disable-keyboard-controls','--topics',camera['input_topic'],camera['imu_topic']]
            save(directory/'playback_command.json',command)
            save(directory/'playback_start.json',dict(utc=utc(),monotonic_s=time.monotonic(),setup_s=time.monotonic()-started))
            player = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline = time.monotonic()+spec['duration_s']*2+180
            while player.poll() is None:
                rclpy.spin_once(node,timeout_sec=.01); fusion.check()
                if rectifier.poll() is not None or observer.poll() is not None:
                    raise RuntimeError('Rectifier or timing monitor exited')
                if time.monotonic()>deadline:
                    raise TimeoutError('Full playback deadline exceeded')
            if player.returncode:
                raise RuntimeError('Bag playback failed')
            finished = time.monotonic(); until = finished+5
            while time.monotonic()<until:
                rclpy.spin_once(node,timeout_sec=.01); fusion.check()
            if not attempts or node._latest_stamp is None:
                raise RuntimeError('No live VPS exposure attempts')
            last = node._latest_stamp.sec+node._latest_stamp.nanosec*1e-9-origin
            if last<spec['duration_s']-3:
                raise RuntimeError('End of original left stream was not received')
            save(directory/'runtime_completion.json',dict(state='completed',utc=utc(),attempts=attempts,
                player_exit_code=player.returncode,last_image_bag_offset_s=last,worker_wall_s=time.monotonic()-started,
                player_finished_monotonic_s=finished,full_bag=True,rviz=False,gui=False,gnss_replayed=False,
                truth_used_by_runtime=False,ukf_delay_not_hidden=True))
    finally:
        stop(player); stop(rectifier); replay.close()
        if fusion is not None:
            fusion.close()
        stop(observer)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def telemetry():
    result = {}
    gpu = Path('/sys/class/devfreq/17000000.gpu/device/load')
    if gpu.exists():
        try:
            result['gpu_busy_percent'] = float(gpu.read_text())/10
        except (OSError,ValueError):
            pass
    return result


def launch(directory,index,duration):
    from fw_vig_fusion.runtime import stop
    env = dict(os.environ,ROS_DOMAIN_ID=str(220+index),ROS_LOCALHOST_ONLY='1',MPLBACKEND='Agg',TMPDIR='/tmp/opencode',PYTHONUNBUFFERED='1')
    for key in ('DISPLAY','WAYLAND_DISPLAY','MAPBOX_ACCESS_TOKEN','MAPBOX_API_KEY'):
        env.pop(key,None)
    with (directory/'worker.log').open('x') as log,(directory/'resources.jsonl').open('x') as resources:
        child = subprocess.Popen([sys.executable,str(SCRIPT),'--directory',str(directory),'--worker'],
            env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        parent = psutil.Process(child.pid); deadline = time.monotonic()+2*duration+420
        try:
            while child.poll() is None:
                space()
                if time.monotonic()>deadline:
                    raise TimeoutError('Independent full-run supervisor deadline exceeded')
                try:
                    tree = [parent,*parent.children(recursive=True)]
                except psutil.Error:
                    tree = []
                processes = []
                for p in tree:
                    try:
                        cpu = p.cpu_times()
                        processes.append(dict(pid=p.pid,name=p.name(),cpu_s=cpu.user+cpu.system,rss_bytes=p.memory_info().rss))
                    except psutil.Error:
                        pass
                resources.write(json.dumps(dict(monotonic_s=time.monotonic(),wall_ns=time.time_ns(),processes=processes,
                    memory_available_bytes=psutil.virtual_memory().available,swap_used_bytes=psutil.swap_memory().used,**telemetry()))+'\n')
                resources.flush(); time.sleep(.5)
            return child.returncode
        finally:
            stop(child)


def protected_files(cfg,specs):
    paths = [ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml',Path(cfg['vins']['config_file']),PRIOR,ANCHORS,
        ROOT/'results/FGI_Masala/60_2/vins_mono_gpu/vio.csv',ROOT/'VERSION']
    for folder in ('src/FW-VPS/src/fw_vps','src/fw_vig_fusion/fw_vig_fusion','src/fw_vig_fusion/scripts'):
        paths += list((ROOT/folder).glob('*.py'))
    paths += list((ROOT/'src/FW-UKF').rglob('*.cpp'))
    paths += list((ROOT/'src/FW-VINS/config/FGI_Masala').glob('*.yaml'))
    paths += [Path(v) for k,v in cfg['vps']['onnx'].items() if k.endswith('_path')]
    for s in specs.values():
        paths += [Path(s['truth_path']),Path(s['bag'])/'metadata.yaml',Path(s['bag'])/'lossless_storage.json']
    old = ROOT/'results/FGI_Masala/60_2/fusion_current_alignment/20261030_onnx_default_v1'
    paths += [p for p in old.rglob('*') if p.is_file() and '__pycache__' not in str(p)]
    return {str(p):digest(p) for p in paths}


def supervise(directory,allow_refresh):
    from fw_vig_fusion.configuration import load_config,camera_setup
    from fw_map.map_provider import prepare_mapbox,plan_mapbox,validate_local_map
    from fw_map.georeference import ProjectedMap
    from fw_vps.onnx_matching import library
    import cv2
    if not allow_refresh:
        raise ValueError('This study requires explicit same-region map refresh approval')
    directory.mkdir(parents=True,exist_ok=False)
    cfg = load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    token = cfg['vps'].get('map',{}).get('mapbox',{}).get('access_token','')
    try:
        space(); specs = sequence_specs(); camera = camera_setup(cfg); library()
        fs = cv2.FileStorage(cfg['vins']['config_file'],cv2.FILE_STORAGE_READ)
        try:
            for k in ('flapping_preintegration_enabled','structureless_initialization','loop_closure_enabled','show_track'):
                if fs.getNode(k).real()!=0:
                    raise ValueError('Requested VINS disabled module is enabled: '+k)
        finally:
            fs.release()
        protection = protected_files(cfg,specs); save(directory/'protected_hashes.json',protection)
        save(directory/'study_protocol.json',dict(label='V0.3 多序列融合验证',created_utc=utc(),sequences=specs,
            groups=dict(height_at_2m_s=['40_2','60_2','80_2'],speed_at_60m=['60_2','60_3','60_4']),
            repetitions_per_sequence=1,order=list(SEQUENCES),window_source=str(PRIOR),anchor_source=str(ANCHORS),
            required_settings='1x; RViz/GUI off; original CUDA mono+IMU VINS; improvements/loop off; ONNX orientation_scale_cache; default UKF',
            permitted_sequence_changes=['bag/origin','historically frozen cruise window','nominal 40/60/80m height prior'],
            new_dataset_downloaded=False,shutdown_requested=False,
            interpretation='Single flight per condition; paired same-run VINS vs fused; not a causal altitude/speed ablation'))
        provenance = directory/'provenance'; provenance.mkdir()
        for path in (SCRIPT,SCRIPT.with_name('report_fusion_multisequence.py'),SCRIPT.with_name('fusion_metrics.py')):
            (provenance/path.name).write_bytes(path.read_bytes())
        for name in ('fgi-v03-fusion-regression-20261104.log','fgi-v03-fusion-report-smoke-20261104.log'):
            path = ROOT/'log'/name
            if path.exists():
                (provenance/name).write_bytes(path.read_bytes())
        test_path = ROOT/'src/FW-VPS/test/test_fusion_metrics.py'
        (provenance/test_path.name).write_bytes(test_path.read_bytes())
        save(directory/'hardware.json',dict(device=Path('/proc/device-tree/model').read_bytes().decode().strip('\x00'),
            cpu_count=os.cpu_count(),memory_total_bytes=psutil.virtual_memory().total,
            power_profile=subprocess.run(['nvpmodel','-q'],capture_output=True,text=True).stdout,
            note='Native VINS/rectifier use CUDA OpenCV; Python cv2 need not be CUDA; no power profile changes'))
        options = dict(cfg['vps']['map']['mapbox'],download_approved=True)
        plan = plan_mapbox(options); save(directory/'authorized_map_plan.json',plan)
        map_index = 0; current = None; runs = []
        for index,name in enumerate(SEQUENCES):
            spec = specs[name]
            save(directory/'status.json',dict(state='preparing',sequence=name,completed_runs=len(runs),utc=utc()),replace=True)
            if current is None or time.time()+2*spec['duration_s']+600>=current['expires_unix_s']:
                path = ROOT/'data/maps/FGI_Masala'/f'{directory.name}_{map_index:02d}.tif'
                if path.exists():
                    raise FileExistsError('Study map already exists; refuse overwrite')
                print('Preparing authorized bounded reference map',path.name,utc(),flush=True)
                prepare_mapbox(path,options); validate_local_map(path)
                meta = json.loads(Path(str(path)+'.mapbox.json').read_text())
                ref = ProjectedMap(path,cfg['vps']['origin_override'],cfg['vps']['origin_easting'],cfg['vps']['origin_northing'])
                current = dict(meta,path=str(path),origin=list(ref.origin),crs_wkt=ref.crs_wkt,transform=list(ref.transform))
                save(directory/f'map_{map_index:02d}.json',current); map_index += 1
            run = directory/'runs'/name; run.mkdir(parents=True,exist_ok=False)
            effective = run_configuration(cfg,spec,current['path'])
            worker_spec = {k:v for k,v in spec.items() if k!='truth_path'}
            save(run/'protocol.json',dict(configuration=effective,camera=camera,sequence=worker_spec,map=current,
                truth_used_by_runtime=False,network_in_worker=False))
            for file in spec['storage_files']:
                receipt = json.loads((Path(spec['bag'])/'lossless_storage.json').read_text())
                entry = receipt['files'][Path(file).name.removesuffix('.zstd')]
                if digest(file)!=entry['compressed_sha256']:
                    raise ValueError('Compressed source checksum mismatch')
            save(directory/'status.json',dict(state='running',sequence=name,completed_runs=len(runs),utc=utc()),replace=True)
            print('START',name,'1x ONNX + VINS + default UKF',utc(),flush=True)
            code = launch(run,index,spec['duration_s'])
            record = dict(sequence=name,exit_code=code,utc=utc(),runtime_completed=(run/'runtime_completion.json').exists())
            if code or not record['runtime_completed']:
                save(run/'failure.json',dict(record,note='Runtime failure retained; do not substitute previous successful flight'))
            runs.append(record); save(directory/'progress.json',runs,replace=True)
            for file in spec['storage_files']:
                receipt = json.loads((Path(spec['bag'])/'lossless_storage.json').read_text())
                entry = receipt['files'][Path(file).name.removesuffix('.zstd')]
                if digest(file)!=entry['compressed_sha256']:
                    raise ValueError('Compressed source changed during replay')
            for p,sha in protection.items():
                if digest(p)!=sha:
                    raise ValueError('Protected original source/configuration/result changed')
            cache = ROOT/'data/.bag_read_cache'
            if cache.exists() and any(cache.iterdir()):
                raise RuntimeError('A read cache remains; refuse another concurrent expansion')
            print('FINISH',name,record['runtime_completed'],utc(),flush=True)
        save(directory/'status.json',dict(state='reporting',utc=utc()),replace=True)
        subprocess.run([sys.executable,str(SCRIPT.with_name('report_fusion_multisequence.py')),'--directory',str(directory)],check=True)
        if token and any(token.encode() in p.read_bytes() for p in directory.rglob('*') if p.is_file()):
            raise ValueError('Credential copy detected; refuse successful completion')
        if any(digest(p)!=sha for p,sha in protection.items()):
            raise ValueError('Protected inputs changed after reporting')
        artifacts = {str(p.relative_to(directory)):digest(p) for p in (directory/'analysis').rglob('*') if p.is_file()}
        save(directory/'verification.json',dict(state='verified',utc=utc(),protected_inputs_unchanged=True,
            full_replays=sum(r['runtime_completed'] and r['exit_code']==0 for r in runs),report_artifact_sha256=artifacts,
            credentials_copied=False,new_dataset_downloaded=False,shutdown_requested=False))
        state = 'completed_verified' if all(r['exit_code']==0 and r['runtime_completed'] for r in runs) else 'completed_with_runtime_failures'
        save(directory/'completed.json',dict(state=state,utc=utc(),report='analysis/中文V0.3多序列融合分析报告.md',runs=runs,shutdown_requested=False))
        save(directory/'status.json',dict(state=state,utc=utc()),replace=True); os.sync()
        print('COMPLETE',directory,utc(),flush=True)
    except BaseException as error:
        message = str(error).replace(token,'[REDACTED]') if token else str(error)
        save(directory/'failure.json',dict(type=type(error).__name__,error=message,utc=utc(),shutdown_requested=False))
        print('FAILED',type(error).__name__,message,flush=True)
        raise SystemExit(1)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--allow-map-refresh',action='store_true')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--monitor',action='store_true')
    args = parser.parse_args()
    if not args.monitor:
        signal.signal(signal.SIGTERM,lambda signum,frame:sys.exit(130))
    if args.monitor:
        monitor(args.directory.resolve())
    elif args.worker:
        worker(args.directory.resolve())
    else:
        supervise(args.directory.resolve(),args.allow_map_refresh)
