#!/usr/bin/env python3
"""Paired frozen before/after VPS scheduling study; no runtime truth or VINS feedback."""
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


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).resolve()
SEQUENCES = ('60_2', '40_2', '80_2', '60_3', '60_4')
INPUTS = ROOT/'results/FGI_Masala/vps_multisequence/20261022_current_alignment_v1'


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


class Profiler:
    """Identical CPU steady-clock wrappers for both frozen implementations."""
    def __init__(self):
        self.totals = {}

    def wrap(self, owner, attribute, label):
        original = getattr(owner, attribute)
        def measured(*args, **kwargs):
            key = label(*args, **kwargs) if callable(label) else label
            start = time.monotonic()
            try:
                return original(*args, **kwargs)
            finally:
                record = self.totals.setdefault(key, {'calls': 0, 'ms': 0.})
                record['calls'] += 1
                record['ms'] += (time.monotonic()-start)*1000
        setattr(owner, attribute, measured)


def matcher_parameters(vps):
    """Use the same grouped/legacy YAML normalization as production launch."""
    from fw_vps.parameters import matcher_parameters as shared_parameters
    return shared_parameters(vps)


def worker(directory, sequence, backend, variant, repetition, *, prediction_enabled=None, vins_path=None,
           onnx_override=None, source_variant=None):
    # The before implementation is an immutable copy, never a production switch.
    sys.path.insert(0, str(directory/'provenance'/(source_variant or variant)))
    import cv2
    from dataclasses import asdict
    from fw_map.georeference import ProjectedMap
    from fw_map.map_provider import validate_local_map
    from fw_vps.alignment import AlignmentOptions, AlignmentStrategy, ExposureConfirmation, cache_matcher
    from fw_vps.kernel import KernelOptions
    from fw_vps.matching import ClassicalMatcher, Options
    from fw_vps.onnx_matching import OnnxMatcher, OnnxOptions, OnnxRunner
    protocol = json.loads((directory/'protocol.json').read_text())
    spec = protocol['sequences'][sequence]
    settings = protocol['matcher_parameters']
    cv2.setNumThreads(settings['opencv_threads'])
    map_info = json.loads((directory/'active_map.json').read_text())
    validate_local_map(map_info['path'])
    if digest(map_info['path']) != map_info['sha256']:
        raise ValueError('Frozen map checksum mismatch')
    projected = ProjectedMap(map_info['path'])
    gray = cv2.cvtColor(projected.read_bgr(), cv2.COLOR_BGR2GRAY)
    sampling = math.sqrt(abs(projected.transform[1]*projected.transform[5]-projected.transform[2]*projected.transform[4]))
    camera = protocol['camera']
    options = {k: settings[k] for k in asdict(Options()) if k in settings}
    options['expected_scale'] = spec['height_m']/math.sqrt(camera['camera_matrix'][0]*camera['camera_matrix'][4])/sampling
    if backend == 'onnx':
        onnx_settings = dict(protocol['onnx_parameters'])
        onnx_settings.update(onnx_override or {})
        base = OnnxMatcher(Options(**options), OnnxOptions(**onnx_settings))
    else:
        base = ClassicalMatcher(Options(**options))
    frames = json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text())
    warm = cv2.imread(str(INPUTS/frames[0]['file']), cv2.IMREAD_GRAYSCALE)
    start = time.monotonic()
    base.prepare(warm); base.match(warm)
    warmup_s = time.monotonic()-start
    base = cache_matcher(base, (map_info['sha256'], backend, json.dumps(options, sort_keys=True)))
    kernel = KernelOptions(**{k: settings[k] for k in asdict(KernelOptions()) if k in settings})
    alignment_options = AlignmentOptions(**{k: settings['alignment_'+k]
        for k in asdict(AlignmentOptions()) if 'alignment_'+k in settings})
    strategy = AlignmentStrategy(base, gray, kernel, alignment_options)
    predictor = None
    causal_rows = []
    causal_index = 0
    if prediction_enabled is not None:
        import csv
        from fw_vps.prediction import PredictionOptions, VinsPrediction
        prediction_settings = dict(protocol['prediction_options'], enabled=prediction_enabled)
        predictor = VinsPrediction(PredictionOptions(**prediction_settings),
            [[projected.transform[1], projected.transform[2]], [projected.transform[4], projected.transform[5]]],
            camera['camera_matrix'], camera['body_T_cam'], camera['probe_pixel'], spec['height_m'])
        strategy.prediction = predictor
        with Path(vins_path).open() as source:
            causal_rows = list(csv.DictReader(source))
        # Receipt AND acquisition must precede the tested exposure. Never expose
        # a future recorded pose by looking up a nearest epoch in a whole trace.
        causal_rows.sort(key=lambda r: max(float(r['receipt_ros_s']), int(r['stamp_ns'])/1e9))
    confirmation = ExposureConfirmation(gray.shape, sampling, settings['confirmation_frames'],
        max_gap_s=settings['max_confirmation_gap_s'], max_speed_m_s=settings['max_ground_speed_m_s'],
        position_slack_m=settings['position_jump_slack_m'], max_rotation_change_deg=settings['kernel_max_rotation_change_deg'])
    profiler = Profiler()
    # Extraction wrappers are inside the exact-cache misses; hits do not count as extraction.
    owner = OnnxMatcher if backend == 'onnx' else ClassicalMatcher
    profiler.wrap(owner, 'extract', lambda self, gray, query=False: 'query_extract' if query else 'reference_extract')
    if backend == 'onnx':
        profiler.wrap(OnnxRunner, 'match', 'lightglue')
        import fw_vps.onnx_matching as onnx_module
        if hasattr(onnx_module,'grid_keypoint_indices'):
            profiler.wrap(onnx_module,'grid_keypoint_indices','spatial_selection')
        if hasattr(onnx_module,'mutual_descriptor_matches'):
            profiler.wrap(onnx_module,'mutual_descriptor_matches','lightweight_matcher')
    else:
        profiler.wrap(ClassicalMatcher, '_estimate', 'correspondence_and_ransac')
        profiler.wrap(ClassicalMatcher, '_matcher', 'reference_index')
    profiler.wrap(cv2, 'findHomography', 'ransac')
    profiler.wrap(cv2, 'warpPerspective', 'map_warp')
    out = directory/'runs'/sequence/backend/f'{variant}_r{repetition}'
    out.mkdir(parents=True, exist_ok=False)
    save(out/'session.json', dict(variant=variant, backend=backend, sequence=sequence,
        repetition=repetition, map=map_info, matcher=asdict(base.options), kernel=asdict(kernel),
        alignment=asdict(alignment_options), warmup_s=warmup_s, input_frames=len(frames),
        runtime_truth=False, vins_started=False, ukf_started=False, gui=False))
    if backend == 'onnx':
        save(out/'onnx_settings.json',asdict(base.onnx_options))
    if prediction_enabled is not None:
        save(out/'prediction_session.json',dict(enabled=prediction_enabled, source=str(vins_path),
            source_sha256=digest(vins_path), input_rows=len(causal_rows),
            feed_rule='max(receipt_ros_s, acquisition_epoch) <= camera_epoch; no future pose lookup',
            velocity_variance_assumption=protocol['vins_velocity_variance_m2_s2']))
    with (out/'diagnostics.jsonl').open('x') as stream:
        for index, item in enumerate(frames):
            if index == 30:
                strategy.reset(); confirmation.reset()
            path = INPUTS/item['file']
            if digest(path) != item['sha256']:
                raise ValueError('Protected original CUDA exposure changed')
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if hashlib.sha256(image.tobytes()).hexdigest() != item['pixels_sha256']:
                raise ValueError('Protected original CUDA pixels changed')
            guard_start = time.monotonic()
            validate_local_map(map_info['path'])
            guard_ms = (time.monotonic()-guard_start)*1000
            profiler.totals = {}
            epoch = item['stamp_ns']/1e9
            feed_start = time.monotonic()
            if predictor is not None:
                while causal_index < len(causal_rows):
                    row = causal_rows[causal_index]
                    if max(float(row['receipt_ros_s']), int(row['stamp_ns'])/1e9) > epoch:
                        break
                    predictor.add(int(row['stamp_ns'])/1e9, [float(row[k]) for k in ('x','y','z')],
                        [float(row[k]) for k in ('qx','qy','qz','qw')], [float(row[k]) for k in ('vx','vy','vz')],
                        row['frame'], row['child_frame'],
                        velocity_variance=protocol['vins_velocity_variance_m2_s2'],
                        position_variance=max(float(row['cov_xx']),float(row['cov_yy'])))
                    causal_index += 1
            feed_ms = (time.monotonic()-feed_start)*1000
            start = time.monotonic()
            result = strategy.match(image, epoch, (image.shape[1]/2., image.shape[0]/2.))
            result['single_frame_result'] = result['result']
            result = confirmation.apply(result, epoch)
            strategy.observe_outcome(result, epoch)
            ms = (time.monotonic()-start)*1000
            result.update(stamp_ns=item['stamp_ns'], record_ns=item['record_ns'], fixed_index=index,
                window=item['window'], processing_ms=ms, map_validation_ms=guard_ms,
                stages=profiler.totals, query_cache_hits=base.query_cache.hits,
                query_cache_misses=base.query_cache.misses, reference_cache_hits=base.reference_cache.hits,
                reference_cache_misses=base.reference_cache.misses)
            if predictor is not None:
                result.update(prediction_feed_ms=feed_ms, causal_vins_rows_delivered=causal_index,
                    compute_with_vins_feed_ms=ms+feed_ms)
            if result['result'] == 'accepted_ground_point':
                validate_local_map(map_info['path'])
                result['local_xy_m'] = list(projected.local_xy(*result['ref_centre']))
            stream.write(json.dumps(result, allow_nan=False)+'\n'); stream.flush()
    save(out/'completion.json', dict(state='completed', frames=len(frames), utc=utc()))


def check_inputs(directory):
    protected = json.loads((directory/'protected_inputs.json').read_text())
    if any(digest(ROOT/p) != expected for p, expected in protected.items()):
        raise ValueError('Protected original input changed')
    for name in SEQUENCES:
        for item in json.loads((INPUTS/'inputs'/name/'frames.json').read_text()):
            if digest(INPUTS/item['file']) != item['sha256']:
                raise ValueError('Frozen CUDA image changed')
    for variant in ('before', 'after'):
        hashes = json.loads((directory/'provenance'/(variant+'_sha256.json')).read_text())
        if any(digest(directory/p) != expected for p, expected in hashes.items()):
            raise ValueError('Frozen source snapshot changed')
    protocol = json.loads((directory/'protocol.json').read_text())
    if any(digest(p) != expected for p, expected in protocol['model_sha256'].items()):
        raise ValueError('Frozen ONNX models changed')


def supervise(directory, reference_map=None):
    from fw_vig_fusion.configuration import load_config, camera_setup
    from fw_map.map_provider import prepare_mapbox, validate_local_map
    from fw_map.georeference import ProjectedMap
    from run_multisequence import telemetry, telemetry_sources
    cfg = load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    token = cfg['vps']['map']['mapbox'].get('access_token', '')
    try:
        authorization = json.loads((directory/'authorization.json').read_text())
        if not authorization['map_refresh_same_region']:
            raise ValueError('Map refresh not authorized')
        if shutil.disk_usage(ROOT).free < 4*1024**3:
            raise OSError('Below 4GiB disk reserve')
        after = directory/'provenance/after/fw_vps'; after.mkdir(parents=True, exist_ok=False)
        for file in (ROOT/'src/FW-VPS/src/fw_vps').glob('*.py'):
            shutil.copy2(file, after/file.name)
        save(directory/'provenance/after_sha256.json',
            {str(p.relative_to(directory)): digest(p) for p in after.glob('*.py')})
        old = json.loads((INPUTS/'protocol.json').read_text())
        settings = matcher_parameters(cfg['vps'])
        save(directory/'protocol.json', dict(created_utc=utc(), sequences=old['sequences'],
            camera=camera_setup(cfg), matcher_parameters=settings, onnx_parameters=cfg['vps']['onnx'],
            model_sha256={str(p): digest(p) for k, p in cfg['vps']['onnx'].items() if k.endswith('_path')},
            variants=['before', 'after'], repetitions=2, input_root=str(INPUTS),
            input_rule='Same protected 60 CUDA-rectified original exposures per sequence, first/last 30 cruise seconds; reset state between windows, retain exact bounded caches',
            timing_rule='Warmed models; extraction, matching, geometry, confirmation included; map guard measured separately; no ROS/playback/transport latency certification',
            accuracy_rule='Offline only: independently anchored official pose and nominal flat-ground camera ray; report position-consistency precision at 5/10/20m and correct-output coverage; NOT true pixel correspondence precision',
            gates_frozen=dict(min_inliers=20, min_inlier_ratio=.3, confirmation_frames=2),
            order_rule='Two isolated repeats; alternate backend and before/after order, reverse on repetition 2; no simultaneous GPU jobs',
            no_vins_feedback=True, no_gnss_runtime=True, new_dataset_downloaded=False, shutdown_requested=False))
        for file in (SCRIPT, SCRIPT.with_name('report_strategy_revision.py')):
            shutil.copy2(file, directory/'provenance'/file.name)
        for filename in ('test_tiered_alignment.py', 'test_strategy_revision_metrics.py'):
            shutil.copy2(ROOT/'src/FW-VPS/test'/filename, directory/'provenance'/filename)
        shutil.copy2(ROOT/'log/vps-strategy-revision-regression-20261104-v2.log',
                     directory/'provenance/regression.log')
        check_inputs(directory)
        if reference_map is None:
            map_path = ROOT/'data/maps/FGI_Masala'/(directory.name+'_00.tif')
            if map_path.exists():
                raise FileExistsError('Refuse overwrite of existing map')
            print('Preparing authorized same-region map', utc(), flush=True)
            prepare_mapbox(map_path, dict(cfg['vps']['map']['mapbox'], download_approved=True))
        else:
            previous_map = json.loads(Path(reference_map).read_text())
            map_path = Path(previous_map['path'])
            validate_local_map(map_path)
            if digest(map_path) != previous_map['sha256']:
                raise ValueError('Previously authorized map changed')
            save(directory/'map_reuse.json', dict(source=str(reference_map), sha256=digest(map_path),
                note='Reuse valid same-study authorized map; no expiry metadata changed, no extra download'))
        validate_local_map(map_path)
        meta = json.loads(Path(str(map_path)+'.mapbox.json').read_text())
        projected = ProjectedMap(map_path)
        save(directory/'active_map.json', dict(path=str(map_path), sha256=digest(map_path),
            expires_unix_s=meta['expires_unix_s'], crs_wkt=projected.crs_wkt,
            origin=list(projected.origin), transform=list(projected.transform),
            created_utc=meta['created_utc'], bounds_wgs84=meta['bounds_wgs84'],
            resolution_m=meta['resolution_m'], attribution=meta['attribution']))
        resources = telemetry_sources()
        save(directory/'hardware.json', dict(cpu_count=os.cpu_count(),
            device=Path('/proc/device-tree/model').read_bytes().decode().strip('\x00'),
            power_profile=subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True).stdout))
        task_index = 0
        for seq_index, name in enumerate(SEQUENCES):
            for repetition in range(2):
                backends = ('classical', 'onnx') if (seq_index+repetition) % 2 == 0 else ('onnx', 'classical')
                for backend in backends:
                    variants = ('before', 'after') if (seq_index+repetition) % 2 == 0 else ('after', 'before')
                    for variant in variants:
                        if time.time()+300 >= meta['expires_unix_s']:
                            raise RuntimeError('Map expires before complete paired study; no expiry bypass')
                        label = f'{name}_{backend}_{variant}_r{repetition}'
                        print('START', label, utc(), flush=True)
                        env = dict(os.environ, MPLBACKEND='Agg', TMPDIR='/tmp/opencode', PYTHONUNBUFFERED='1')
                        for key in ('DISPLAY', 'WAYLAND_DISPLAY', 'MAPBOX_ACCESS_TOKEN', 'MAPBOX_API_KEY'):
                            env.pop(key, None)
                        with (directory/(label+'.log')).open('x') as log:
                            child = subprocess.Popen([sys.executable, str(SCRIPT), '--directory', str(directory),
                                '--worker', '--sequence', name, '--backend', backend, '--variant', variant,
                                '--repetition', str(repetition)], env=env, stdout=log, stderr=subprocess.STDOUT)
                            import psutil
                            process = psutil.Process(child.pid)
                            samples = []
                            deadline = time.monotonic()+300
                            try:
                                while child.poll() is None:
                                    if time.monotonic() > deadline:
                                        raise TimeoutError('Independent per-session deadline exceeded')
                                    if shutil.disk_usage(ROOT).free < 4*1024**3:
                                        raise OSError('Below reserve; no files deleted')
                                    sample = dict(monotonic_s=time.monotonic(), **telemetry(resources))
                                    try:
                                        sample['rss_bytes'] = process.memory_info().rss
                                    except psutil.Error:
                                        pass
                                    samples.append(sample); time.sleep(.5)
                                if child.returncode:
                                    raise RuntimeError('Study worker failed: '+label)
                            finally:
                                if child.poll() is None:
                                    child.terminate()
                                    try:
                                        child.wait(timeout=20)
                                    except subprocess.TimeoutExpired:
                                        child.kill(); child.wait()
                        save(directory/(label+'_resources.json'), samples)
                        task_index += 1
                        print('FINISH', label, f'{task_index}/40', utc(), flush=True)
        check_inputs(directory)
        from report_strategy_revision import report
        report(directory)
        if token and any(token.encode() in p.read_bytes() for p in directory.rglob('*')
                         if p.is_file() and p.suffix in ('.json', '.jsonl', '.log', '.md', '.py')):
            raise ValueError('Credential copied to study evidence')
        check_inputs(directory)
        save(directory/'verification.json', dict(state='verified', sessions=task_index, expected_sessions=40,
            exposures=2400, protected_inputs_unchanged=True, paired_exposures_verified=True,
            artifacts={str(p.relative_to(directory)): digest(p) for p in (directory/'analysis').iterdir() if p.is_file()},
            utc=utc(), credentials_copied=False, new_dataset_downloaded=False, shutdown_requested=False))
        save(directory/'completed.json', dict(state='completed_verified', utc=utc(), sessions=task_index,
            report='analysis/中文VPS策略改进对照报告.md', shutdown_requested=False))
        os.sync(); print('COMPLETE', directory, utc(), flush=True)
    except BaseException as error:
        message = str(error).replace(token, '[REDACTED]') if token else str(error)
        save(directory/'failure.json', dict(error_type=type(error).__name__, error=message, utc=utc()))
        print('FAILED', type(error).__name__, message, flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--reference-map', type=Path, help='Existing valid authorized map manifest; never alter expiry')
    parser.add_argument('--sequence', choices=SEQUENCES)
    parser.add_argument('--backend', choices=('classical', 'onnx'))
    parser.add_argument('--variant', choices=('before', 'after'))
    parser.add_argument('--repetition', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    if args.worker:
        worker(args.directory.resolve(), args.sequence, args.backend, args.variant, args.repetition)
    else:
        supervise(args.directory.resolve(), args.reference_map)
