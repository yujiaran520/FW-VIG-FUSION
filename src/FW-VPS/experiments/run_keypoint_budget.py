#!/usr/bin/env python3
"""FGI step 1: fixed point budgets and deterministic grid selection, FP32 only."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_strategy_revision import ROOT, INPUTS, SEQUENCES, digest, save, utc


SCRIPT = Path(__file__).resolve()
ARMS = {
    'score1024': dict(onnx_max_keypoints=1024,onnx_keypoint_selection='score'),
    'score768': dict(onnx_max_keypoints=768,onnx_keypoint_selection='score'),
    'grid768': dict(onnx_max_keypoints=768,onnx_keypoint_selection='grid'),
    'score512': dict(onnx_max_keypoints=512,onnx_keypoint_selection='score'),
    'grid512': dict(onnx_max_keypoints=512,onnx_keypoint_selection='grid'),
}
FIXED_INDICES = (5,10,15,20,25,35,40,45,50,55)


def prepare_reference(directory):
    from fw_vig_fusion.configuration import load_config
    from fw_map.map_provider import prepare_mapbox,validate_local_map
    from fw_map.georeference import ProjectedMap
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    approval=json.loads((directory/'authorization.json').read_text())
    if not approval['map_refresh_same_region']:
        raise ValueError('Explicit map refresh approval required')
    manifest=directory/'active_map.json'
    if manifest.exists():
        meta=json.loads(manifest.read_text());validate_local_map(meta['path'])
        if digest(meta['path'])!=meta['sha256']:
            raise ValueError('Study map changed')
        return meta
    path=ROOT/'data/maps/FGI_Masala'/(directory.name+'_00.tif')
    if path.exists():
        raise FileExistsError('Refuse overwrite of an existing map')
    print('Preparing authorized same-region map',utc(),flush=True)
    prepare_mapbox(path,dict(cfg['vps']['map']['mapbox'],download_approved=True))
    validate_local_map(path)
    receipt=json.loads(Path(str(path)+'.mapbox.json').read_text())
    projected=ProjectedMap(path)
    meta=dict(path=str(path),sha256=digest(path),expires_unix_s=receipt['expires_unix_s'],
        created_utc=receipt['created_utc'],bounds_wgs84=receipt['bounds_wgs84'],
        resolution_m=receipt['resolution_m'],attribution=receipt['attribution'],
        crs_wkt=projected.crs_wkt,origin=list(projected.origin),transform=list(projected.transform))
    save(manifest,meta)
    return meta


def freeze_fixed_hypotheses(directory,sequence):
    data=[json.loads(line) for line in (directory/'runs'/sequence/'onnx/score1024_r0/diagnostics.jsonl').read_text().splitlines()]
    selected=[]
    for index in FIXED_INDICES:
        first=data[index]['alignment_attempts'][0]
        selected.append(dict(fixed_index=index,centre=first['actual_centre'],
            angle_deg=first['angle_deg'],size_px=first['size_px']))
    save(directory/(sequence+'_fixed_hypotheses.json'),dict(
        rule='Predeclared frame indices, first candidate from score1024_r0; never filter by success/inliers/truth',
        source_sha256=digest(directory/'runs'/sequence/'onnx/score1024_r0/diagnostics.jsonl'),hypotheses=selected))


def micro_worker(directory,sequence,arm,repetition):
    sys.path.insert(0,str(directory/'provenance/current'))
    import cv2
    import numpy as np
    from dataclasses import asdict
    from fw_map.map_provider import validate_local_map
    from fw_map.georeference import ProjectedMap
    from fw_vps.alignment import AlignmentStrategy,AlignmentOptions,cache_matcher
    from fw_vps.kernel import KernelOptions
    from fw_vps.matching import Options
    from fw_vps.onnx_matching import OnnxOptions,OnnxMatcher,OnnxRunner
    import fw_vps.onnx_matching as onnx_module
    from run_strategy_revision import Profiler
    protocol=json.loads((directory/'protocol.json').read_text())
    settings=protocol['matcher_parameters'];cv2.setNumThreads(settings['opencv_threads'])
    reference=json.loads((directory/'active_map.json').read_text());validate_local_map(reference['path'])
    if digest(reference['path'])!=reference['sha256']:
        raise ValueError('Reference changed')
    projected=ProjectedMap(reference['path']);gray=cv2.cvtColor(projected.read_bgr(),cv2.COLOR_BGR2GRAY)
    spec=protocol['sequences'][sequence];camera=protocol['camera']
    sampling=math.sqrt(abs(projected.transform[1]*projected.transform[5]-projected.transform[2]*projected.transform[4]))
    options={k:settings[k] for k in asdict(Options()) if k in settings}
    options['expected_scale']=spec['height_m']/math.sqrt(camera['camera_matrix'][0]*camera['camera_matrix'][4])/sampling
    onnx=dict(protocol['onnx_parameters'],**ARMS[arm])
    base=OnnxMatcher(Options(**options),OnnxOptions(**onnx))
    frames=json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text())
    warm=cv2.imread(str(INPUTS/frames[0]['file']),cv2.IMREAD_GRAYSCALE)
    base.prepare(warm);base.match(warm)
    base=cache_matcher(base,(reference['sha256'],arm))
    strategy=AlignmentStrategy(base,gray,KernelOptions(**{k:settings[k] for k in asdict(KernelOptions())}),
        AlignmentOptions(**{k:settings['alignment_'+k] for k in asdict(AlignmentOptions())}))
    profiler=Profiler()
    profiler.wrap(OnnxMatcher,'extract',lambda self,gray,query=False:'query_extract' if query else 'reference_extract')
    profiler.wrap(OnnxRunner,'match','lightglue')
    profiler.wrap(onnx_module,'grid_keypoint_indices','spatial_selection')
    profiler.wrap(cv2,'warpPerspective','map_warp')
    out=directory/'fixed_hypothesis'/sequence/f'{arm}_r{repetition}';out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((directory/(sequence+'_fixed_hypotheses.json')).read_text())
    def occupied(points,shape):
        if not len(points):return 0
        h,w=shape
        cell=np.minimum((points[:,1]*6/h).astype(int),5)*8+np.minimum((points[:,0]*8/w).astype(int),7)
        return len(np.unique(cell))
    def effective_cells(points,shape):
        if not len(points):return 0.
        h,w=shape
        cell=np.minimum((points[:,1]*6/h).astype(int),5)*8+np.minimum((points[:,0]*8/w).astype(int),7)
        counts=np.bincount(cell,minlength=48);p=counts[counts>0]/len(points)
        return float(np.exp(-np.sum(p*np.log(p))))
    with (out/'diagnostics.jsonl').open('x') as stream:
        for entry in manifest['hypotheses']:
            frame=frames[entry['fixed_index']];path=INPUTS/frame['file']
            if digest(path)!=frame['sha256']:
                raise ValueError('Protected query image changed')
            image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            validate_local_map(reference['path'])
            strategy.local.exposure=frame['stamp_ns']/1e9
            profiler.totals={};start=time.monotonic()
            result=strategy._match_kernel(image,[image.shape[1]/2.,image.shape[0]/2.],
                entry['centre'],math.radians(entry['angle_deg']),entry['size_px'])
            ms=(time.monotonic()-start)*1000
            stages={k:dict(v) for k,v in profiler.totals.items()}
            # Inspect exact cached features OUTSIDE measured single-hypothesis cost.
            query=strategy.local.extract(image,query=True)
            ref=None if result['result']=='kernel_outside_map' else strategy.local.reference
            result.update(fixed_index=entry['fixed_index'],stamp_ns=frame['stamp_ns'],
                processing_ms=ms,stages=stages,query_feature_count=len(query.points),
                reference_feature_count=len(ref.points) if ref is not None else 0,
                query_occupied_grid_cells=occupied(query.points,query.shape),
                reference_occupied_grid_cells=occupied(ref.points,ref.shape) if ref is not None else 0,
                query_effective_cells=effective_cells(query.points,query.shape),
                reference_effective_cells=effective_cells(ref.points,ref.shape) if ref is not None else 0.,
                hypothesis=entry,arm=arm,repetition=repetition)
            if sequence=='60_2' and entry['fixed_index']==15 and repetition==0:
                result.update(query_points=query.points.tolist(),query_shape=list(query.shape))
            stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush()
    save(out/'completion.json',dict(state='completed',pairs=len(manifest['hypotheses']),onnx=onnx,
        independent_exposure_confirmation=False,not_a_publication_or_localization_precision_test=True))


def worker(directory,sequence,arm,repetition,micro):
    if micro:
        return micro_worker(directory,sequence,arm,repetition)
    from run_strategy_revision import worker as stateful_worker
    return stateful_worker(directory,sequence,'onnx',arm,repetition,
        onnx_override=ARMS[arm],source_variant='current')


def verify_inputs(directory):
    protocol=json.loads((directory/'protocol.json').read_text())
    protected=json.loads((directory/'protected_inputs.json').read_text())
    if any(digest(ROOT/p)!=h for p,h in protected.items()):
        raise ValueError('Protected original changed')
    for snapshot in ('before','current'):
        hashes=json.loads((directory/f'provenance/{snapshot}_sha256.json').read_text())
        if any(digest(directory/p)!=h for p,h in hashes.items()):
            raise ValueError('Frozen source changed')
    if digest(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')!=protocol['master_sha256']:
        raise ValueError('Master defaults changed during study')
    if any(digest(p)!=h for p,h in protocol['model_sha256'].items()):
        raise ValueError('Model weights changed')
    for sequence in SEQUENCES:
        for item in json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text()):
            if digest(INPUTS/item['file'])!=item['sha256']:
                raise ValueError('Frozen CUDA exposure changed')


def launch(directory,sequence,arm,repetition,micro):
    from run_multisequence import telemetry,telemetry_sources
    label=f'{"fixed" if micro else "stateful"}_{sequence}_{arm}_r{repetition}'
    env=dict(os.environ,TMPDIR='/tmp/opencode',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
    for key in ('DISPLAY','WAYLAND_DISPLAY','MAPBOX_ACCESS_TOKEN','MAPBOX_API_KEY'):
        env.pop(key,None)
    args=[sys.executable,str(SCRIPT),'--directory',str(directory),'--worker','--sequence',sequence,
          '--arm',arm,'--repetition',str(repetition)]
    if micro:args.append('--micro')
    print('START',label,utc(),flush=True)
    with (directory/(label+'.log')).open('x') as log:
        child=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+300;resources=[];sources=telemetry_sources()
        try:
            while child.poll() is None:
                if time.monotonic()>deadline:raise TimeoutError('Worker deadline exceeded: '+label)
                if shutil.disk_usage(ROOT).free<4*1024**3:raise OSError('Below 4GiB reserve')
                resources.append(dict(monotonic_s=time.monotonic(),**telemetry(sources)))
                time.sleep(.5)
            if child.returncode:raise RuntimeError('Worker failed: '+label)
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:child.kill();child.wait()
    save(directory/(label+'_resources.json'),resources)
    print('FINISH',label,utc(),flush=True)


def supervise(directory):
    from dataclasses import asdict
    from fw_vig_fusion.configuration import load_config,camera_setup
    from fw_vps.parameters import matcher_parameters
    from fw_vps.onnx_matching import OnnxOptions
    from fw_map.map_provider import validate_local_map
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    token=cfg['vps']['map']['mapbox'].get('access_token','')
    try:
        if cfg['vps']['common']['prediction']['enabled']:
            raise ValueError('Step-1 study requires the existing prediction OFF control')
        folder=directory/'provenance/current/fw_vps';folder.mkdir(parents=True,exist_ok=False)
        for path in (ROOT/'src/FW-VPS/src/fw_vps').glob('*.py'):shutil.copy2(path,folder/path.name)
        save(directory/'provenance/current_sha256.json',{str(p.relative_to(directory)):digest(p) for p in folder.glob('*.py')})
        old=json.loads((INPUTS/'protocol.json').read_text())
        before=json.loads((directory/'before_effective.json').read_text())
        if matcher_parameters(cfg['vps'])!=before['matcher']:
            raise ValueError('Shared search/quality controls changed')
        if cfg['vps']['common']['prediction']!=before['prediction']:
            raise ValueError('VINS assistance controls changed')
        for k,v in before['onnx'].items():
            if cfg['vps']['onnx'][k]!=v:raise ValueError('Existing model/resource/threshold default changed')
        save(directory/'protocol.json',dict(created_utc=utc(),sequences=old['sequences'],camera=camera_setup(cfg),
            matcher_parameters=matcher_parameters(cfg['vps']),onnx_parameters=asdict(OnnxOptions(**cfg['vps']['onnx'])),
            arms=ARMS,repetitions=2,master_sha256=digest(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml'),
            model_sha256={str(p):digest(p) for k,p in cfg['vps']['onnx'].items() if k.endswith('_path')},
            input_root=str(INPUTS),point_pool=1024,grid_shape=[6,8],fixed_indices=list(FIXED_INDICES),
            main_rule='Same 60 original CUDA exposures, two cold-start windows, exact caches retained; warmed models, no VINS/UKF/GUI/truth input',
            order_rule='Five-arm rotating order by sequence; repeat 2 reversed; serial GPU sessions',
            micro_rule='10 predeclared frame indices/sequence, first baseline candidate frozen regardless of success; same exact pixel hypotheses across arms, no adaptive search or confirmation',
            no_fp16=True,no_lightweight_matcher=True,prediction_enabled=False,shutdown_requested=False))
        for name in ('run_keypoint_budget.py','report_keypoint_budget.py','run_strategy_revision.py','report_strategy_revision.py'):
            shutil.copy2(SCRIPT.with_name(name),directory/'provenance'/name)
        shutil.copy2(ROOT/'src/FW-VPS/test/test_keypoint_selection.py',directory/'provenance/test_keypoint_selection.py')
        shutil.copy2(ROOT/'log/keypoint-budget-regression-20261105.log',directory/'provenance/regression.log')
        verify_inputs(directory);reference=prepare_reference(directory)
        if time.time()+5400>=reference['expires_unix_s']:
            raise RuntimeError('Valid map lifetime insufficient for the whole study')
        order=list(ARMS);sessions=pairs=0
        for index,sequence in enumerate(SEQUENCES):
            rotated=order[index:]+order[:index]
            for micro in (False,True):
                if micro:freeze_fixed_hypotheses(directory,sequence)
                for repetition in (0,1):
                    for arm in rotated if repetition==0 else reversed(rotated):
                        validate_local_map(reference['path'])
                        if time.time()+300>=reference['expires_unix_s']:raise RuntimeError('Map nearing expiry')
                        launch(directory,sequence,arm,repetition,micro)
                        if micro:pairs+=len(FIXED_INDICES)
                        else:sessions+=1
        verify_inputs(directory)
        from report_keypoint_budget import report
        report(directory)
        if token and any(token.encode() in p.read_bytes() for p in directory.rglob('*')
                         if p.is_file() and p.suffix in ('.json','.jsonl','.log','.md','.py')):
            raise ValueError('Private credential copied')
        verify_inputs(directory)
        save(directory/'verification.json',dict(state='verified',stateful_sessions=sessions,exposure_processings=3000,
            fixed_hypothesis_evaluations=pairs,protected_inputs_unchanged=True,model_weights_unchanged=True,
            same_exposures_and_fixed_hypotheses_verified=True,no_threshold_retuning=True,
            artifacts={str(p.relative_to(directory)):digest(p) for p in (directory/'analysis').iterdir() if p.is_file()},
            utc=utc(),new_dataset_downloaded=False,shutdown_requested=False))
        save(directory/'completed.json',dict(state='completed_verified',utc=utc(),
            report='analysis/中文LightGlue点数与均匀选点对照报告.md',shutdown_requested=False))
        os.sync();print('COMPLETE',directory,utc(),flush=True)
    except BaseException as error:
        message=str(error).replace(token,'[REDACTED]') if token else str(error)
        save(directory/'failure.json',dict(error_type=type(error).__name__,error=message,utc=utc()))
        print('FAILED',type(error).__name__,message,flush=True);raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--prepare-map-only',action='store_true')
    parser.add_argument('--worker',action='store_true');parser.add_argument('--micro',action='store_true')
    parser.add_argument('--sequence',choices=SEQUENCES);parser.add_argument('--arm',choices=tuple(ARMS))
    parser.add_argument('--repetition',type=int,choices=(0,1),default=0)
    args=parser.parse_args()
    if args.prepare_map_only:prepare_reference(args.directory.resolve())
    elif args.worker:worker(args.directory.resolve(),args.sequence,args.arm,args.repetition,args.micro)
    else:supervise(args.directory.resolve())
