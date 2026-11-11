#!/usr/bin/env python3
"""V0.3 full 1x FGI VINS/VPS/UKF: 1024/768/512 score FP32, two reversed repeats."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import run_fusion_multisequence as full


ROOT=full.ROOT
SCRIPT=Path(__file__).resolve()
SEQUENCES=full.SEQUENCES
BUDGETS=(1024,768,512)
REPETITIONS=2
save,digest=full.save,full.digest


def utc():return datetime.now(timezone.utc).isoformat()


def controls(cfg):
    """Reject unintended settings; never silently retune or rewrite the master."""
    import cv2
    from fw_vps.parameters import matcher_parameters
    from fw_vps.onnx_matching import OnnxOptions
    onnx=OnnxOptions(**cfg['vps']['onnx']);onnx.validate()
    if (onnx.onnx_keypoint_selection!='score' or onnx.onnx_tracking_enabled or
        cfg['vps']['common']['prediction']['enabled'] or not cfg['preprocessing']['use_gpu'] or
        cfg['experiment']['playback_rate']!=1. or cfg['experiment']['rviz'] or cfg['experiment']['loop_closure']):
        raise ValueError('Requested FP32 score / no tracking / VINS off / 1x headless controls differ')
    if (not cfg['vins']['enabled'] or not cfg['vps']['enabled'] or not cfg['geometry']['enabled'] or
        not cfg['use_sim_time']):raise ValueError('Full live pipeline controls are disabled')
    # Source model identity, not filename-based precision claims.
    original=json.loads((ROOT/'ThirdParty/supervins_onnx/manifest.json').read_text())['files']
    expected={str((ROOT/f['copy']).resolve()):f['sha256'] for f in original if f['copy'].endswith('.onnx')}
    for path in (onnx.onnx_superpoint_path,onnx.onnx_lightglue_path):
        p=Path(path).resolve()
        if str(p) not in expected or digest(p)!=expected[str(p)]:raise ValueError('Not the protected original FP32 model')
    fs=cv2.FileStorage(cfg['vins']['config_file'],cv2.FILE_STORAGE_READ)
    required=dict(imu=1,num_of_cam=1,use_gpu=1,use_gpu_acc_flow=1,use_gpu_ceres=0,show_track=0,
        flapping_preintegration_enabled=0,structureless_initialization=0,loop_closure_enabled=0,load_previous_pose_graph=0)
    try:
        if not fs.isOpened():raise ValueError('Cannot open original VINS calibration')
        for key,value in required.items():
            if fs.getNode(key).empty() or fs.getNode(key).real()!=value:raise ValueError('Unexpected VINS option: '+key)
    finally:fs.release()
    # Preserve the same documented V0.3 UKF and coordinate-alignment defaults.
    previous=ROOT/'results/FGI_Masala/fusion_multisequence/20261104_v03_onnx_default_v1/runs/60_2/protocol.json'
    baseline=json.loads(previous.read_text())['configuration']
    if cfg['ukf']!=baseline['ukf'] or cfg['alignment']!=baseline['alignment']:
        raise ValueError('UKF or VINS-to-map default controls differ from V0.3 baseline')
    return matcher_parameters(cfg['vps'])


def configuration(base,spec,map_path,budget):
    if budget not in BUDGETS:raise ValueError('Unsupported study point budget')
    cfg=full.run_configuration(base,spec,map_path)
    cfg['vps']['onnx'].update(onnx_max_keypoints=budget,onnx_keypoint_selection='score',onnx_tracking_enabled=False)
    return cfg


def schedule():
    result=[]
    for index,sequence in enumerate(SEQUENCES):
        shift=index%len(BUDGETS);order=BUDGETS[shift:]+BUDGETS[:shift]
        for repetition in range(REPETITIONS):
            for budget in order if repetition==0 else reversed(order):
                result.append(dict(sequence=sequence,budget=budget,repetition=repetition))
    return result


def prepare_reference(directory,cfg):
    from fw_map.map_provider import prepare_mapbox,plan_mapbox,validate_local_map
    from fw_map.georeference import ProjectedMap
    approval=json.loads((directory/'authorization.json').read_text())
    if not approval['same_region_map_refresh']:raise ValueError('Explicit study map refresh approval required')
    manifest=directory/'active_map.json'
    if manifest.exists():
        meta=json.loads(manifest.read_text());validate_local_map(meta['path'])
        if digest(meta['path'])!=meta['sha256']:raise ValueError('Shared study map changed')
        return meta
    path=ROOT/'data/maps/FGI_Masala'/(directory.name+'_00.tif')
    if path.exists():raise FileExistsError('Refuse overwriting an existing map')
    options=dict(cfg['vps']['map']['mapbox'],download_approved=True)
    save(directory/'authorized_map_plan.json',plan_mapbox(options))
    print('Preparing authorized same-region map',path.name,utc(),flush=True)
    prepare_mapbox(path,options);validate_local_map(path)
    receipt=json.loads(Path(str(path)+'.mapbox.json').read_text())
    projected=ProjectedMap(path,cfg['vps']['origin_override'],cfg['vps']['origin_easting'],cfg['vps']['origin_northing'])
    meta=dict(receipt,path=str(path),sha256=digest(path),origin=list(projected.origin),crs_wkt=projected.crs_wkt,transform=list(projected.transform))
    save(manifest,meta);return meta


def verify(directory,storage=False):
    for path,sha in json.loads((directory/'protected_hashes.json').read_text()).items():
        if digest(path)!=sha:raise ValueError('Protected source/configuration/history changed: '+path)
    p=directory/'study_protocol.json'
    if p.exists():
        protocol=json.loads(p.read_text())
        for path,sha in protocol['study_source_sha256'].items():
            if digest(ROOT/path)!=sha:raise ValueError('Study implementation changed: '+path)
        if storage:
            for name,spec in protocol['sequences'].items():
                receipt=json.loads((Path(spec['bag'])/'lossless_storage.json').read_text())
                for filename in spec['storage_files']:
                    expected=receipt['files'][Path(filename).name.removesuffix('.zstd')]['compressed_sha256']
                    if digest(filename)!=expected:raise ValueError('Original compressed bag changed: '+name)
    if (directory/'active_map.json').exists():
        meta=json.loads((directory/'active_map.json').read_text())
        if digest(meta['path'])!=meta['sha256']:raise ValueError('Shared study map changed')


def worker(directory):
    """Add equal, observer-only stage timing; native algorithms/publications unchanged."""
    import cv2
    import fw_vps.fw_vps_node as module
    from fw_vps.onnx_matching import OnnxMatcher,OnnxRunner
    from run_strategy_revision import Profiler
    protocol=json.loads((directory/'protocol.json').read_text());cfg=protocol['configuration']
    if (cfg['vps']['onnx']['onnx_tracking_enabled'] or cfg['vps']['common']['prediction']['enabled'] or
        cfg['vps']['onnx']['onnx_keypoint_selection']!='score'):raise ValueError('Worker controls changed')
    profiler=Profiler();profiler.wrap(OnnxRunner,'match','lightglue')
    profiler.wrap(OnnxMatcher,'extract',lambda self,image,query=False:'query_extract' if query else 'reference_extract')
    profiler.wrap(cv2,'findHomography','ransac');profiler.wrap(cv2,'warpPerspective','map_warp')
    original=module.FwVpsNode
    class InstrumentedNode(original):
        def _match_cb(self):
            profiler.totals={};observer=self.match_observer
            if observer is not None:
                def enriched(frame,probe,details,trace):
                    observer(frame,probe,dict(details,stages={k:dict(v) for k,v in profiler.totals.items()},
                        query_pixels_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),query_shape=list(frame.shape)),trace)
                self.match_observer=enriched
            try:return super()._match_cb()
            finally:self.match_observer=observer
    module.FwVpsNode=InstrumentedNode
    full.SCRIPT=SCRIPT
    try:return full.worker(directory)
    finally:module.FwVpsNode=original


def extra_telemetry():
    result={}
    for key,path in (('gpu_clock_hz','/sys/class/devfreq/17000000.gpu/cur_freq'),
                     ('cpu0_clock_khz','/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')):
        try:result[key]=float(Path(path).read_text())
        except (OSError,ValueError):pass
    for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            kind=(zone/'type').read_text().strip()
            if kind.lower().startswith(('cpu','gpu','soc')):result[kind+'_temperature_c']=float((zone/'temp').read_text())/1000.
        except (OSError,ValueError):pass
    return result


def supervise(directory):
    import psutil
    from fw_vig_fusion.configuration import load_config,camera_setup
    from fw_map.map_provider import validate_local_map
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml');token=cfg['vps']['map']['mapbox'].get('access_token','')
    try:
        full.space();matcher=controls(cfg);specs=full.sequence_specs();before=json.loads((directory/'before_effective.json').read_text())
        if (digest(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')!=before['master_sha256'] or matcher!=before['matcher'] or
            cfg['vps']['onnx']!=before['onnx'] or cfg['ukf']!=before['ukf'] or cfg['alignment']!=before['alignment']):
            raise ValueError('Master or deployment controls changed since authorization')
        # One common map must remain valid for all arms/repetitions; never alter expiry.
        reference=prepare_reference(directory,cfg)
        expected_seconds=sum(s['duration_s'] for s in specs.values())*len(BUDGETS)*REPETITIONS+len(schedule())*120+1800
        if time.time()+expected_seconds>=reference['expires_unix_s']:raise RuntimeError('Insufficient common-map lifetime for planned study')
        provenance=directory/'provenance';sources=[]
        for name in ('run_fusion_keypoint_budget.py','report_fusion_keypoint_budget.py','run_fusion_multisequence.py',
                     'report_fusion_multisequence.py','fusion_metrics.py','fusion_keypoint_metrics.py',
                     'smoke_fusion_keypoint_budget.py','run_strategy_revision.py'):
            p=SCRIPT.with_name(name);sources.append(p);shutil.copy2(p,provenance/name)
        for name in ('test_fusion_keypoint_budget.py','test_fusion_keypoint_report.py'):
            p=ROOT/'src/FW-VPS/test'/name;sources.append(p);shutil.copy2(p,provenance/name)
        shutil.copy2(ROOT/'log/fusion-keypoint-regression-20261110.log',provenance/'regression.log')
        camera=camera_setup(cfg)
        save(directory/'study_protocol.json',dict(label='V0.3 全序列实时融合点数对照',created_utc=utc(),sequences=specs,
            budgets=list(BUDGETS),repetitions=REPETITIONS,schedule=schedule(),camera=camera,
            baseline_matcher=matcher,baseline_onnx=cfg['vps']['onnx'],ukf=cfg['ukf'],alignment=cfg['alignment'],
            study_source_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources},
            required_settings='Full original bag, 1x, RViz/GUI/loop/VINS improvements OFF; OpenCV CUDA mono+IMU; ONNX score FP32 orientation-scale-cache; default UKF',
            map_sha256=reference['sha256'],anchor_source=str(full.ANCHORS),window_source=str(full.PRIOR),
            controls_only_change='Point budget; per-sequence original bag/origin/frozen cruise window/nominal height',
            causal_limits='Same input messages, not necessarily same VPS attempted epochs or identical VINS trajectories; shared GPU and asynchronous scheduling are part of live-system outcome',
            metrics_rule='Same-run VINS vs fused common epochs, plus pairwise/all-budget shared reference epochs; no truth fitting; failed alignment is N/A, never zero error',
            truth_used_by_runtime=False,new_dataset_downloaded=False,shutdown_requested=False))
        save(directory/'hardware.json',dict(device=Path('/proc/device-tree/model').read_bytes().decode().strip('\x00'),
            cpu_count=os.cpu_count(),memory_total_bytes=psutil.virtual_memory().total,
            power_profile=subprocess.run(['nvpmodel','-q'],capture_output=True,text=True).stdout,
            note='No power or thermal policy changes; sequential full pipeline workers'))
        verify(directory,storage=True);full.SCRIPT=SCRIPT
        original_telemetry=full.telemetry
        full.telemetry=lambda:dict(original_telemetry(),**extra_telemetry())
        progress=[]
        for index,item in enumerate(schedule()):
            sequence,budget,repetition=(item[k] for k in ('sequence','budget','repetition'));spec=specs[sequence]
            validate_local_map(reference['path'])
            if time.time()+spec['duration_s']*2+600>=reference['expires_unix_s']:raise RuntimeError('Map lifetime insufficient for next full replay')
            full.space();cache=ROOT/'data/.bag_read_cache'
            if cache.exists() and any(cache.iterdir()):raise RuntimeError('Another owned/unresolved bag read cache is present')
            run=directory/'runs'/sequence/f'score{budget}_r{repetition}';run.mkdir(parents=True,exist_ok=False)
            effective=configuration(cfg,spec,reference['path'],budget)
            worker_spec={k:v for k,v in spec.items() if k!='truth_path'}
            save(run/'protocol.json',dict(configuration=effective,camera=camera,sequence=worker_spec,map=reference,
                study_arm=dict(item),truth_used_by_runtime=False,network_in_worker=False))
            save(directory/'status.json',dict(state='running',active=item,completed_runs=len(progress),utc=utc()),replace=True)
            print('START',sequence,budget,'r'+str(repetition),'full 1x VINS+VPS+UKF',utc(),flush=True)
            code=full.launch(run,index%5,spec['duration_s'])
            record=dict(item,exit_code=code,runtime_completed=(run/'runtime_completion.json').exists(),utc=utc())
            if code or not record['runtime_completed']:save(run/'failure.json',dict(record,note='Runtime failure retained; no automatic retry/substitution'))
            progress.append(record);save(directory/'progress.json',progress,replace=True)
            verify(directory)
            receipt=json.loads((Path(spec['bag'])/'lossless_storage.json').read_text())
            for filename in spec['storage_files']:
                if digest(filename)!=receipt['files'][Path(filename).name.removesuffix('.zstd')]['compressed_sha256']:
                    raise ValueError('Original compressed input changed during replay')
            if cache.exists() and any(cache.iterdir()):raise RuntimeError('Read cache remains after full replay')
            print('FINISH',sequence,budget,'r'+str(repetition),record['runtime_completed'],utc(),flush=True)
        # Truth is first read by metric code only after all runtime workers exited.
        save(directory/'status.json',dict(state='reporting',completed_runs=len(progress),utc=utc()),replace=True)
        from report_fusion_keypoint_budget import report
        report(directory);verify(directory,storage=True)
        if token and any(token.encode() in p.read_bytes() for p in directory.rglob('*')
                         if p.is_file() and p.suffix in ('.json','.jsonl','.log','.md','.py','.csv')):raise ValueError('Private credential copied')
        save(directory/'verification.json',dict(state='verified',utc=utc(),protected_inputs_unchanged=True,
            full_replays=sum(r['runtime_completed'] and not r['exit_code'] for r in progress),planned_replays=len(schedule()),
            artifacts={str(p.relative_to(directory)):digest(p) for p in (directory/'analysis').rglob('*') if p.is_file()},
            new_dataset_downloaded=False,shutdown_requested=False))
        state='completed_verified' if all(not r['exit_code'] and r['runtime_completed'] for r in progress) else 'completed_with_runtime_failures'
        save(directory/'completed.json',dict(state=state,utc=utc(),report='analysis/中文V0.3融合点数深入对照报告.md',runs=progress))
        save(directory/'status.json',dict(state=state,completed_runs=len(progress),utc=utc()),replace=True)
        os.sync();print('COMPLETE',directory,utc(),flush=True)
    except BaseException as error:
        message=str(error).replace(token,'[REDACTED]') if token else str(error)
        save(directory/'failure.json',dict(error_type=type(error).__name__,error=message,utc=utc()))
        print('FAILED',type(error).__name__,message,flush=True);raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--prepare-map-only',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--monitor',action='store_true')
    args=p.parse_args();full.SCRIPT=SCRIPT
    if not args.monitor:signal.signal(signal.SIGTERM,lambda signum,frame:sys.exit(130))
    if args.monitor:full.monitor(args.directory.resolve())
    elif args.worker:worker(args.directory.resolve())
    elif args.prepare_map_only:
        from fw_vig_fusion.configuration import load_config
        prepare_reference(args.directory.resolve(),load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml'))
    else:supervise(args.directory.resolve())
