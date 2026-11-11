#!/usr/bin/env python3
"""Headless current-VPS FGI study; exclusive evidence, no VINS/UKF/GNSS replay.

The supervisor alone reads truth (protocol only) and map credentials. Workers
receive a credential-free frozen protocol. Poweroff is opt-in and success-only.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEQUENCES = ('60_2', '40_2', '80_2', '60_3', '60_4')
SCRIPT = Path(__file__).resolve()


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data, exclusive=True):
    with Path(path).open('x' if exclusive else 'w') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def space():
    if shutil.disk_usage(ROOT).free < 4 * 1024**3:
        raise RuntimeError('Below 4GiB disk reserve; stop without deleting existing data')


def sequence_protocol(sequence):
    import yaml
    bag = ROOT / 'data/ROS2/FGI_Masala' / sequence
    info = yaml.safe_load((bag / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
    origin_ns = info['starting_time']['nanoseconds_since_epoch']
    duration = info['duration']['nanoseconds'] / 1e9
    truth = ROOT / 'data/ROS1/FGI_Masala' / (sequence + '.txt')
    data = np.loadtxt(truth)
    if data.ndim != 2 or data.shape[1] != 8 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError('Invalid offline truth profile')
    offsets = data[:, 0] - origin_ns / 1e9
    # Terrain/reference offset makes z unsuitable as measured AGL. Only detect
    # the broad flight plateau, with fixed margins, never tune against VPS output.
    threshold = float(np.percentile(data[:, 3], 90) - 12.)
    high = np.flatnonzero(data[:, 3] >= threshold)
    start, end = math.ceil(offsets[high[0]] + 5), math.floor(offsets[high[-1]] - 5)
    if sequence == '60_2':
        start, end = 40, 350  # Historical baseline, fixed before new inference.
    if not 0 <= start < end <= duration or end - start < 90:
        raise ValueError('Insufficient cruise interval')
    speed = np.linalg.norm(np.diff(data[:, 1:3], axis=0), axis=1) / np.diff(data[:, 0])
    middle = (offsets[:-1] + offsets[1:]) / 2
    active = (offsets >= start) & (offsets < end)
    active_speed = speed[(middle >= start) & (middle < end)]
    height, nominal_speed = map(int, sequence.split('_'))
    return dict(sequence=sequence, bag=str(bag), origin_ns=origin_ns, duration_s=duration,
        height_m=height, nominal_speed_m_s=nominal_speed, start_s=start, end_s=end,
        window_rule='baseline 40–350s' if sequence == '60_2' else 'relative-z P90 minus 12m plateau, trimmed 5s each side',
        relative_z_threshold_m=threshold, truth_path=str(truth), truth_sha256=digest(truth),
        relative_z_p10_p50_p90_m=np.percentile(data[active, 3], [10, 50, 90]).tolist(),
        horizontal_speed_p10_p50_p90_m_s=np.percentile(active_speed, [10, 50, 90]).tolist(),
        fixed_offsets_s=[*range(start, start + 30), *range(end - 30, end)],
        bag_metadata_sha256=digest(bag / 'metadata.yaml'),
        bag_files=[dict(path=str(bag / f), bytes=(bag / f).stat().st_size,
                        mtime_ns=(bag / f).stat().st_mtime_ns) for f in info['relative_file_paths']])


def isolated_environment(index):
    env = dict(os.environ, ROS_DOMAIN_ID=str(60 + index % 150), ROS_LOCALHOST_ONLY='1',
               MPLBACKEND='Agg', TMPDIR='/tmp/opencode', PYTHONUNBUFFERED='1')
    env.pop('DISPLAY', None)
    env.pop('WAYLAND_DISPLAY', None)
    return env


def telemetry_sources():
    result = {}
    gpu = Path('/sys/class/devfreq/17000000.gpu/device/load')
    if gpu.is_file():
        result['gpu_load_tenths_percent'] = str(gpu)
    for label in Path('/sys/bus/i2c/drivers/ina3221').glob('*/hwmon/hwmon*/in*_label'):
        try:
            if label.read_text().strip() == 'VDD_IN':
                channel = label.name.split('_')[0][2:]
                result['board_voltage_mv'] = str(label.with_name(f'in{channel}_input'))
                result['board_current_ma'] = str(label.with_name(f'curr{channel}_input'))
                break
        except OSError:
            pass
    return result


def telemetry(sources):
    values = {}
    for key, filename in sources.items():
        try:
            values[key] = float(Path(filename).read_text().strip())
        except (OSError, ValueError):
            pass
    load = values.get('gpu_load_tenths_percent')
    return dict(gpu_busy_percent=load / 10 if load is not None and 0 <= load <= 1000 else None,
        board_power_w=(values['board_voltage_mv'] * values['board_current_ma'] / 10**6
                       if 'board_voltage_mv' in values and 'board_current_ma' in values else None))


def wait_ready(node, process, camera):
    from rcl_interfaces.srv import GetParameters
    import rclpy
    client = node.create_client(GetParameters, '/fw_left_rectifier/get_parameters')
    future = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError('CUDA rectifier exited')
        if future is None and client.service_is_ready():
            future = client.call_async(GetParameters.Request(names=['use_gpu']))
        rclpy.spin_once(node, timeout_sec=.02)
        if future is not None and future.done() and future.result().values[0].bool_value:
            node.destroy_client(client)
            return
    raise TimeoutError('CUDA rectifier startup timeout')


def start_rectifier(camera, log, use_sim_time=False):
    from fw_vig_fusion.runtime import ros_parameter_args
    params = {key: camera[key] for key in ('raw_calibration', 'output_calibration', 'input_topic', 'output_topic')}
    params['use_gpu'] = True
    params['use_sim_time'] = use_sim_time
    return subprocess.Popen(['ros2', 'run', 'fw_vig_fusion', 'rectify_left', '--ros-args',
                             *ros_parameter_args(params)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def raw_samples(spec, topic):
    """Read-only selection by original bag record time; retain original headers."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    from contextlib import ExitStack
    from fw_vig_fusion.bag_storage import readable_sqlite
    with ExitStack() as stack:
        databases = []
        for entry in spec['bag_files']:
            path = Path(entry['path'])
            db = stack.enter_context(readable_sqlite(path))
            row = db.execute('SELECT id,type FROM topics WHERE name=?', (topic,)).fetchone()
            if row:
                if row[1] != 'sensor_msgs/msg/Image':
                    raise ValueError('Expected original left sensor_msgs/Image')
                databases.append((db, row[0]))
        for target in spec['fixed_offsets_s']:
            candidates = []
            for db, topic_id in databases:
                row = db.execute('SELECT timestamp,data FROM messages WHERE topic_id=? AND timestamp>=? ORDER BY timestamp LIMIT 1',
                                 (topic_id, spec['origin_ns'] + target * 10**9)).fetchone()
                if row:
                    candidates.append(row)
            if not candidates:
                raise ValueError('Missing fixed exposure')
            stamp, payload = min(candidates, key=lambda row: row[0])
            yield target, stamp, deserialize_message(payload, Image)


def prepare_inputs(directory, sequence):
    import cv2
    import rclpy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from fw_vig_fusion.runtime import stop
    protocol = json.loads((directory / 'protocol.json').read_text())
    spec = protocol['sequences'][sequence]
    camera = protocol['camera']
    out = directory / 'inputs' / sequence
    out.mkdir(parents=True, exist_ok=False)
    rclpy.init(args=[])
    node = rclpy.create_node('fw_vps_fixed_cuda_preparation')
    received = {}
    bridge = CvBridge()
    def image(msg):
        received[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = msg
    node.create_subscription(Image, camera['output_topic'], image, 10)
    publisher = node.create_publisher(Image, camera['input_topic'], 10)
    rectifier = None
    frames = []
    try:
        with (out / 'processes.log').open('x') as log:
            rectifier = start_rectifier(camera, log)
            wait_ready(node, rectifier, camera)
            deadline = time.monotonic() + 15
            while publisher.get_subscription_count() < 1 or node.count_publishers(camera['output_topic']) < 1:
                if time.monotonic() > deadline:
                    raise TimeoutError('CUDA preparation discovery timeout')
                rclpy.spin_once(node, timeout_sec=.05)
            for index, (target, record_ns, msg) in enumerate(raw_samples(spec, camera['input_topic'])):
                key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
                publisher.publish(msg)
                deadline = time.monotonic() + 15
                while key not in received:
                    if time.monotonic() > deadline or rectifier.poll() is not None:
                        raise TimeoutError('Missing original-stamp CUDA exposure')
                    rclpy.spin_once(node, timeout_sec=.02)
                output = received.pop(key)
                pixels = bridge.imgmsg_to_cv2(output, desired_encoding='mono8')
                path = out / f'{index:03d}.png'
                if not cv2.imwrite(str(path), pixels):
                    raise OSError('Cannot persist fixed CUDA image')
                frames.append(dict(file=str(path.relative_to(directory)), sha256=digest(path),
                    pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                    stamp_ns=key[0] * 10**9 + key[1], record_ns=record_ns,
                    requested_record_offset_s=target, window=index // 30))
            if len(frames) != 60 or len({f['stamp_ns'] for f in frames}) != 60:
                raise ValueError('Incomplete/non-independent fixed inputs')
            save(out / 'frames.json', frames)
            save(out / 'completion.json', dict(state='completed', count=len(frames), utc=utc(), cuda=True))
    finally:
        stop(rectifier)
        node.destroy_node()
        rclpy.shutdown()


def worker(directory, sequence, backend, mode, cap):
    from contextlib import ExitStack
    import cv2
    import rclpy
    from cv_bridge import CvBridge
    from fw_vps.fw_vps_node import FwVpsNode
    from fw_vig_fusion.runtime import ros_parameter_args, stop
    from fw_vig_fusion.bag_storage import playback_bag
    protocol = json.loads((directory / 'protocol.json').read_text())
    spec, camera = protocol['sequences'][sequence], protocol['camera']
    map_state = json.loads((directory / 'active_map.json').read_text())
    label = backend + ('_cap1024' if cap else '')
    out = directory / mode / sequence / label
    out.mkdir(parents=True, exist_ok=False)
    params = dict(protocol['shared_parameters'], camera_topic=camera['output_topic'],
        camera_compressed=False, ref_tile_path=map_state['path'], output_frame='map',
        origin_override=False, ground_sample_distance_m=spec['height_m'] / math.sqrt(camera['camera_matrix'][0] * camera['camera_matrix'][4]),
        active_start_unix_s=spec['origin_ns'] / 1e9 + spec['start_s'],
        active_end_unix_s=spec['origin_ns'] / 1e9 + spec['end_s'], use_sim_time=(mode == 'live'))
    if backend == 'onnx':
        params.update(protocol['onnx_parameters'])
    if cap:
        params['max_features'] = 1024
    save(out / 'session.json', dict(sequence=sequence, backend=backend, mode=mode,
        parameters=params, map=map_state, started_utc=utc(), gui=False,
        gnss_replayed=False, vins_started=False, ukf_started=False, cache_disabled=False))
    rclpy.init(args=['--ros-args', *ros_parameter_args(params)])
    node = rectifier = player = None
    started = time.monotonic()
    rows = published = received_count = 0
    arrivals = {}
    playback = ExitStack()
    try:
        with (out / 'processes.log').open('x') as log, (out / 'diagnostics.jsonl').open('x') as diagnostics, (out / 'fixes.jsonl').open('x') as fixes:
            node = FwVpsNode()
            setup_s = time.monotonic() - started
            original_image, original_publish = node._image_cb, node._publish
            last_publish_latency = None
            # The live subscription was created with the bound method already.
            # Replace it explicitly, without changing QoS, images or scheduling.
            from rclpy.qos import QoSPresetProfiles
            from sensor_msgs.msg import Image
            node.destroy_subscription(node._img_sub)
            def image(msg):
                nonlocal received_count
                key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
                arrivals.clear()
                arrivals[key] = time.monotonic()
                received_count += 1
                original_image(msg)
            node._img_sub = node.create_subscription(Image, camera['output_topic'], image, QoSPresetProfiles.SENSOR_DATA.value)
            def publish(x, y, stamp):
                nonlocal published, last_publish_latency
                original_publish(x, y, stamp)
                key = (stamp.sec, stamp.nanosec)
                last_publish_latency = (time.monotonic() - arrivals[key]) * 1000 if key in arrivals else None
                fixes.write(json.dumps(dict(stamp_ns=stamp.sec * 10**9 + stamp.nanosec,
                    x_m=x, y_m=y, receipt_callback_to_publish_ms=last_publish_latency)) + '\n')
                fixes.flush()
                published += 1
            node._publish = publish
            fixed_context = {}
            def observe(frame, probe, details, trace):
                nonlocal rows
                stamp = node._latest_stamp
                data = dict(details, stamp_ns=stamp.sec * 10**9 + stamp.nanosec, **fixed_context)
                if details['result'] == 'accepted_ground_point':
                    data['receipt_callback_to_publish_ms'] = last_publish_latency
                diagnostics.write(json.dumps(data, allow_nan=False) + '\n')
                diagnostics.flush()
                rows += 1
            node.match_observer = observe
            if mode == 'paired':
                node._timer.cancel()
                bridge = CvBridge()
                frames = json.loads((directory / 'inputs' / sequence / 'frames.json').read_text())
                for index, item in enumerate(frames):
                    if index == 30:
                        node.alignment.reset()
                        node.confirmation.reset()
                    path = directory / item['file']
                    if digest(path) != item['sha256']:
                        raise ValueError('Frozen paired input changed')
                    pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if hashlib.sha256(pixels.tobytes()).hexdigest() != item['pixels_sha256']:
                        raise ValueError('Frozen CUDA pixels changed')
                    msg = bridge.cv2_to_imgmsg(pixels, encoding='mono8')
                    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(item['stamp_ns'], 10**9)
                    fixed_context.update(window=item['window'], fixed_index=index)
                    image(msg)
                    node._match_cb()
                if rows != 60:
                    raise ValueError('Paired run did not process exactly 60 original exposures')
            else:
                rectifier = start_rectifier(camera, log, use_sim_time=True)
                wait_ready(node, rectifier, camera)
                readable_bag = playback.enter_context(playback_bag(spec['bag']))
                command = ['ros2', 'bag', 'play', str(readable_bag), '--clock', '100', '--rate', '1.0',
                    '--delay', '2.0', '--disable-keyboard-controls', '--topics', camera['input_topic']]
                save(out / 'playback_command.json', command)
                player = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic() + spec['duration_s'] * 2 + 120
                while player.poll() is None:
                    rclpy.spin_once(node, timeout_sec=.01)
                    if rectifier.poll() is not None:
                        raise RuntimeError('Live CUDA rectifier exited')
                    if time.monotonic() > deadline:
                        raise TimeoutError('Full playback timeout')
                if player.returncode != 0:
                    raise RuntimeError('Full bag playback failed')
                # Drain the last original input; duplicate guards forbid extra fixes.
                until = time.monotonic() + 2
                while time.monotonic() < until:
                    rclpy.spin_once(node, timeout_sec=.01)
                if rows == 0 or node._latest_stamp is None:
                    raise RuntimeError('No live exposures; transport/startup failure')
                last_offset = node._latest_stamp.sec + node._latest_stamp.nanosec * 1e-9 - spec['origin_ns'] / 1e9
                if last_offset < spec['duration_s'] - 3:
                    raise RuntimeError('Playback did not deliver the end of the original left stream')
            save(out / 'completion.json', dict(state='completed', rows=rows, published=published,
                received_images=received_count, setup_s=setup_s, wall_s=time.monotonic() - started,
                finished_utc=utc(), full_playback=(mode == 'live')))
    finally:
        stop(player)
        stop(rectifier)
        playback.close()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


def launch_child(directory, arguments, task, index):
    import psutil
    space()
    with (directory / (task + '.log')).open('x') as log, (directory / (task + '_resources.jsonl')).open('x') as resources:
        command = [sys.executable, str(SCRIPT), '--directory', str(directory), *arguments]
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=isolated_environment(index))
        parent = psutil.Process(process.pid)
        last_t = last_cpu = None
        sources = telemetry_sources()
        spec = json.loads((directory / 'protocol.json').read_text())['sequences'][arguments[arguments.index('--sequence') + 1]]
        limit = spec['duration_s'] * 2 + 300 if '--mode' in arguments and arguments[arguments.index('--mode') + 1] == 'live' else 360
        deadline = time.monotonic() + limit
        try:
            while process.poll() is None:
                now = time.monotonic()
                if now > deadline:
                    raise TimeoutError(f'{task} exceeded its independent supervisor deadline')
                try:
                    tree = [parent, *parent.children(recursive=True)]
                except psutil.Error:
                    tree = []
                rss = cpu = 0
                for p in tree:
                    try:
                        rss += p.memory_info().rss
                        t = p.cpu_times()
                        cpu += t.user + t.system
                    except psutil.Error:
                        pass
                sample = dict(monotonic_s=now, rss_mib=rss / 1024**2,
                    cpu_one_core_percent=None if last_t is None else max(0., 100 * (cpu - last_cpu) / (now - last_t)))
                sample.update(telemetry(sources))
                resources.write(json.dumps(sample) + '\n')
                resources.flush()
                last_t, last_cpu = now, cpu
                time.sleep(.5)
                space()
            if process.returncode:
                raise RuntimeError(f'{task} failed with code {process.returncode}; inspect its dedicated log')
        finally:
            from fw_vig_fusion.runtime import stop
            stop(process)


def ensure_map(directory, cfg, index):
    from fw_map.map_provider import prepare_mapbox, validate_local_map
    options = dict(cfg['vps']['map']['mapbox'], download_approved=True)
    path = ROOT / 'data/maps/FGI_Masala' / (directory.name + f'_{index:02d}.tif')
    # New owned path, never overwrite the existing master map/cache.
    if path.exists():
        raise FileExistsError('Study map path already exists')
    print('Preparing authorized, bounded study map', path.name, utc(), flush=True)
    prepare_mapbox(path, options)
    validate_local_map(path)
    metadata = json.loads(path.with_suffix(path.suffix + '.mapbox.json').read_text())
    result = dict(path=str(path), sha256=digest(path), expires_unix_s=metadata['expires_unix_s'],
        expires_utc=metadata['expires_utc'], created_utc=metadata['created_utc'],
        resolution_m=metadata['resolution_m'], bounds_wgs84=metadata['bounds_wgs84'],
        attribution=metadata['attribution'])
    save(directory / f'map_{index:02d}.json', result)
    save(directory / 'active_map.json', result, exclusive=not (directory / 'active_map.json').exists())
    return result


def protected(cfg):
    files = [ROOT / 'src/fw_vig_fusion/config/fgi_vig_fusion.yaml', Path(cfg['vins']['config_file']),
        ROOT / 'results/FGI_Masala/60_2/vins_mono_gpu/vio.csv', SCRIPT,
        SCRIPT.with_name('report_multisequence.py'), ROOT / 'scripts/run_fgi_vps_study.bash']
    files += list((ROOT / 'src/FW-VPS/src/fw_vps').glob('*.py'))
    files += list((ROOT / 'src/FW-VINS/config/FGI_Masala').glob('left*.yaml'))
    files += [Path(cfg['vps']['onnx'][key]) for key in ('onnx_superpoint_path', 'onnx_lightglue_path')]
    return {str(p): digest(p) for p in files}


def finalize(directory, verification, shutdown_on_success):
    """The only poweroff path: require validated evidence and durable artifacts."""
    if (verification.get('state') != 'verified' or verification.get('full_replays') != 10 or
            verification.get('paired_runs') != 15 or verification.get('paired_exposures') != 900 or
            not verification.get('protected_inputs_unchanged')):
        raise ValueError('Cannot finalize or shut down an unverified study')
    save(directory / 'verification.json', dict(**verification, utc=utc()))
    save(directory / 'completed.json', dict(state='completed_verified', utc=utc(),
        report='analysis/中文多序列对照报告.md', shutdown_requested=shutdown_on_success))
    os.sync()
    if shutdown_on_success:
        if Path('/run/systemd/shutdown/scheduled').exists():
            raise RuntimeError('Another shutdown is already scheduled; refusing to replace it')
        save(directory / 'shutdown_intent.json', dict(user_confirmed=True, delay_minutes=1, utc=utc(),
            prerequisite='completed.json and verification.json saved and synced'))
        os.sync()
        action = subprocess.run(['shutdown', '-h', '+1', 'FGI VPS测试、图表和中文报告已完成并校验保存'], capture_output=True, text=True)
        try:
            save(directory / 'shutdown_result.json', dict(returncode=action.returncode, stdout=action.stdout,
                stderr=action.stderr, utc=utc()))
            save(directory / 'status.json', dict(state='completed_verified', shutdown_scheduled=action.returncode == 0, utc=utc()), exclusive=False)
            os.sync()
        except BaseException:
            if action.returncode == 0:
                subprocess.run(['shutdown', '-c'], capture_output=True, text=True)
            raise
        if action.returncode:
            raise RuntimeError('Report succeeded, but shutdown authorization failed; machine remains on')
    save(directory / 'status.json', dict(state='completed_verified', shutdown_scheduled=shutdown_on_success, utc=utc()), exclusive=False)
    os.sync()


def supervise(args):
    from fw_vig_fusion.configuration import load_config, camera_setup
    from fw_vps.onnx_matching import onnx_parameters
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    try:
        if not args.allow_map_refresh:
            raise ValueError('This complete study requires explicit bounded map-refresh authorization')
        cfg = load_config(ROOT / 'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
        from fw_vps.parameters import matcher_parameters
        protocol = dict(created_utc=utc(), baseline='60_2', method='orientation_scale_cache',
            camera=camera_setup(cfg), shared_parameters=matcher_parameters(cfg['vps']),
            onnx_parameters=onnx_parameters(cfg['vps']),
            sequences={s: sequence_protocol(s) for s in SEQUENCES},
            protected=protected(cfg), gui=False, shutdown_on_success=args.shutdown_on_success,
            interpretation='confirmation availability, not geographic accuracy; truth only for offline protocol/profile',
            paired_rule='60 CUDA exposures: first 30 and last 30 cruise seconds; reset search/confirmation between windows; exact caches retained',
            live_rule='full original left-only bag, 1x, cruise-only current VPS, no GUI/VINS/UKF/GNSS',
            order_rule='baseline classical first; alternate first backend by sequence; paired control follows both deployment backends')
        protocol['authorizations'] = dict(map_refresh_same_bounds=True, offline_truth_profiles_only=True,
                                          shutdown_only_after_verified_success=args.shutdown_on_success)
        save(directory / 'protocol.json', protocol)
        hardware = subprocess.run(['uname', '-a'], capture_output=True, text=True, check=True).stdout.strip()
        save(directory / 'hardware.json', dict(uname=hardware, cpu_count=os.cpu_count(),
            platform='Jetson Orin, integrated shared GPU memory; RSS is not dedicated GPU VRAM',
            telemetry_sysfs=telemetry_sources(),
            power_profile=subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True).stdout if shutil.which('nvpmodel') else None))
        map_index = 0
        current = ensure_map(directory, cfg, map_index)
        index = 0
        for sequence in SEQUENCES:
            save(directory / 'status.json', dict(state='preparing_cuda_inputs', sequence=sequence, utc=utc()), exclusive=False)
            launch_child(directory, ['--prepare', '--sequence', sequence], f'prepare_{sequence}', index)
            index += 1
        if os.environ.get('NOTIFY_SOCKET'):
            subprocess.run(['systemd-notify', '--ready', '--status=Map and all frozen CUDA inputs ready; running full headless replays'],
                           capture_output=True, text=True, check=True)
        for seq_index, sequence in enumerate(SEQUENCES):
            # A fresh map must outlast all live+paired workers of this sequence.
            required = 2 * protocol['sequences'][sequence]['duration_s'] + 1200
            if time.time() + required >= current['expires_unix_s']:
                map_index += 1
                current = ensure_map(directory, cfg, map_index)
                if time.time() + required >= current['expires_unix_s']:
                    raise RuntimeError('Authorized map lifetime insufficient for a complete sequence block')
            order = ('classical', 'onnx') if seq_index % 2 == 0 else ('onnx', 'classical')
            for mode in ('live', 'paired'):
                for backend in order:
                    task = f'{mode}_{sequence}_{backend}'
                    save(directory / 'status.json', dict(state='running', task=task, utc=utc()), exclusive=False)
                    print('START', task, utc(), flush=True)
                    launch_child(directory, ['--worker', '--sequence', sequence, '--backend', backend, '--mode', mode], task, index)
                    index += 1
                if mode == 'paired':
                    task = f'paired_{sequence}_classical_cap1024'
                    save(directory / 'status.json', dict(state='running', task=task, utc=utc()), exclusive=False)
                    launch_child(directory, ['--worker', '--sequence', sequence, '--backend', 'classical', '--mode', mode, '--cap1024'], task, index)
                    index += 1
        if protected(cfg) != protocol['protected']:
            raise ValueError('Protected configuration/source/calibration/model/trajectory changed')
        for spec in protocol['sequences'].values():
            if digest(Path(spec['bag']) / 'metadata.yaml') != spec['bag_metadata_sha256'] or digest(spec['truth_path']) != spec['truth_sha256']:
                raise ValueError('Dataset metadata/truth changed')
            for entry in spec['bag_files']:
                from fw_vig_fusion.bag_storage import storage_identity
                if storage_identity(entry['path']) != (entry['bytes'], entry['mtime_ns']):
                    raise ValueError('Original ROS2 bag changed')
        from report_multisequence import report, verify
        save(directory / 'status.json', dict(state='generating_report', utc=utc()), exclusive=False)
        report(directory)
        verification = verify(directory)
        token = cfg['vps']['map'].get('mapbox', {}).get('access_token', '')
        if token:
            needle = token.encode()
            for path in directory.rglob('*'):
                if path.is_file() and needle in path.read_bytes():
                    raise ValueError('Credential copy found in study artifacts; refusing completion or shutdown')
        finalize(directory, dict(**verification, protected_inputs_unchanged=True,
                                  credential_copies_found=False), args.shutdown_on_success)
        print('COMPLETE', directory, utc(), flush=True)
    except BaseException as error:
        # Never dump a configuration, token, request URL, or traceback locals.
        text = str(error)
        if 'cfg' in locals():
            token = cfg['vps']['map'].get('mapbox', {}).get('access_token', '')
            if token:
                text = text.replace(token, '[REDACTED]')
        save(directory / 'failure.json', dict(state='failed_no_shutdown', error_type=type(error).__name__, error=text, utc=utc()))
        save(directory / 'status.json', dict(state='failed_no_shutdown', utc=utc()), exclusive=False)
        print('FAILED, no shutdown:', type(error).__name__, text, flush=True)
        raise SystemExit(1)


def main():
    import signal
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Study interrupted; no shutdown')
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--allow-map-refresh', action='store_true')
    parser.add_argument('--shutdown-on-success', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--sequence', choices=SEQUENCES)
    parser.add_argument('--backend', choices=('classical', 'onnx'))
    parser.add_argument('--mode', choices=('live', 'paired'))
    parser.add_argument('--cap1024', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare_inputs(args.directory.resolve(), args.sequence)
    elif args.worker:
        worker(args.directory.resolve(), args.sequence, args.backend, args.mode, args.cap1024)
    else:
        supervise(args)


if __name__ == '__main__':
    main()
