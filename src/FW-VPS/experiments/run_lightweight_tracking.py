#!/usr/bin/env python3
"""Step 2: frozen FP32 LG vs guarded direct-map SuperPoint MNN + LG recovery."""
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


SCRIPT=Path(__file__).resolve()
ARMS={
    'lg1024':dict(onnx_max_keypoints=1024,onnx_keypoint_selection='score',onnx_tracking_enabled=False),
    'hybrid1024':dict(onnx_max_keypoints=1024,onnx_keypoint_selection='score',onnx_tracking_enabled=True),
    'lg512':dict(onnx_max_keypoints=512,onnx_keypoint_selection='score',onnx_tracking_enabled=False),
    'hybrid512':dict(onnx_max_keypoints=512,onnx_keypoint_selection='score',onnx_tracking_enabled=True),
}
FIXED_INDICES=(5,10,15,20,25,35,40,45,50,55)


def fixed_hypotheses(directory,sequence):
    source=directory/'runs'/sequence/'onnx/lg1024_r0/diagnostics.jsonl'
    data=[json.loads(line) for line in source.read_text().splitlines()]
    fixed=[]
    for index in FIXED_INDICES:
        first=data[index]['alignment_attempts'][0]
        fixed.append(dict(fixed_index=index,centre=first['actual_centre'],angle_deg=first['angle_deg'],size_px=first['size_px']))
    save(directory/(sequence+'_fixed_hypotheses.json'),dict(source_sha256=digest(source),hypotheses=fixed,
        rule='Predeclared indices; first lg1024_r0 candidate irrespective of success/truth; direct matcher counterfactual, NOT a publication'))


def micro_worker(directory,sequence,arm,repetition):
    sys.path.insert(0,str(directory/'provenance/current'))
    import cv2
    from dataclasses import asdict
    from fw_map.georeference import ProjectedMap
    from fw_map.map_provider import validate_local_map
    from fw_vps.alignment import AlignmentOptions,AlignmentStrategy,cache_matcher
    from fw_vps.kernel import KernelOptions
    from fw_vps.matching import Options
    from fw_vps.onnx_matching import OnnxOptions,OnnxMatcher,OnnxRunner
    import fw_vps.onnx_matching as onnx_module
    from run_strategy_revision import Profiler
    protocol=json.loads((directory/'protocol.json').read_text());settings=protocol['matcher_parameters']
    cv2.setNumThreads(settings['opencv_threads'])
    reference=json.loads((directory/'active_map.json').read_text());validate_local_map(reference['path'])
    if digest(reference['path'])!=reference['sha256']:raise ValueError('Map changed')
    projected=ProjectedMap(reference['path']);gray=cv2.cvtColor(projected.read_bgr(),cv2.COLOR_BGR2GRAY)
    spec=protocol['sequences'][sequence];camera=protocol['camera'];transform=projected.transform
    sampling=math.sqrt(abs(transform[1]*transform[5]-transform[2]*transform[4]))
    options={k:settings[k] for k in asdict(Options()) if k in settings}
    options['expected_scale']=spec['height_m']/math.sqrt(camera['camera_matrix'][0]*camera['camera_matrix'][4])/sampling
    onnx=asdict(OnnxOptions(**dict(protocol['onnx_parameters'],**ARMS[arm])))
    base=OnnxMatcher(Options(**options),OnnxOptions(**onnx))
    frames=json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text())
    warm=cv2.imread(str(INPUTS/frames[0]['file']),cv2.IMREAD_GRAYSCALE);base.prepare(warm);base.match(warm)
    features=base.extract(warm,query=True)
    onnx_module.mutual_descriptor_matches(features.descriptors,features.descriptors,
        onnx['onnx_tracking_ratio'],onnx['onnx_tracking_min_similarity'])
    base=cache_matcher(base,(reference['sha256'],arm))
    strategy=AlignmentStrategy(base,gray,KernelOptions(**{k:settings[k] for k in asdict(KernelOptions())}),
        AlignmentOptions(**{k:settings['alignment_'+k] for k in asdict(AlignmentOptions())}))
    strategy.local.lightweight_matching=onnx['onnx_tracking_enabled']
    profiler=Profiler();profiler.wrap(OnnxRunner,'match','lightglue')
    profiler.wrap(onnx_module,'mutual_descriptor_matches','lightweight_matcher')
    profiler.wrap(OnnxMatcher,'extract',lambda self,gray,query=False:'query_extract' if query else 'reference_extract')
    profiler.wrap(cv2,'findHomography','ransac');profiler.wrap(cv2,'warpPerspective','map_warp')
    out=directory/'fixed_hypothesis'/sequence/f'{arm}_r{repetition}';out.mkdir(parents=True,exist_ok=False)
    hypotheses=json.loads((directory/(sequence+'_fixed_hypotheses.json')).read_text())['hypotheses']
    with (out/'diagnostics.jsonl').open('x') as stream:
        for hypothesis in hypotheses:
            frame=frames[hypothesis['fixed_index']];path=INPUTS/frame['file']
            if digest(path)!=frame['sha256']:raise ValueError('Input image changed')
            image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE);validate_local_map(reference['path'])
            strategy.local.exposure=frame['stamp_ns']/1e9
            profiler.totals={};start=time.monotonic()
            result=strategy._match_kernel(image,[image.shape[1]/2.,image.shape[0]/2.],
                hypothesis['centre'],math.radians(hypothesis['angle_deg']),hypothesis['size_px'])
            ms=(time.monotonic()-start)*1000
            result.update(fixed_index=hypothesis['fixed_index'],stamp_ns=frame['stamp_ns'],hypothesis=hypothesis,
                processing_ms=ms,stages={k:dict(v) for k,v in profiler.totals.items()},arm=arm,repetition=repetition,
                direct_matcher_counterfactual=True,not_a_confirmed_output=True)
            stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush()
    save(out/'completion.json',dict(state='completed',pairs=len(hypotheses),onnx=onnx,
        runtime_truth=False,not_a_publication=True))


def worker(directory,sequence,arm,repetition,micro):
    if micro:return micro_worker(directory,sequence,arm,repetition)
    from run_strategy_revision import worker as stateful_worker
    return stateful_worker(directory,sequence,'onnx',arm,repetition,onnx_override=ARMS[arm],source_variant='current')


def verify(directory):
    for p,h in json.loads((directory/'protected_inputs.json').read_text()).items():
        if digest(ROOT/p)!=h:raise ValueError('Protected input or historical result changed: '+p)
    protocol=json.loads((directory/'protocol.json').read_text())
    for p,h in protocol['source_runtime_sha256'].items():
        if digest(ROOT/p)!=h:raise ValueError('Source/runtime changed: '+p)
    for p,h in protocol['model_sha256'].items():
        if digest(p)!=h:raise ValueError('Model changed')
    for variant in ('before','current'):
        for p,h in json.loads((directory/f'provenance/{variant}_sha256.json').read_text()).items():
            if digest(directory/p)!=h:raise ValueError('Frozen source changed')
    for sequence in SEQUENCES:
        for frame in json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text()):
            if digest(INPUTS/frame['file'])!=frame['sha256']:raise ValueError('Input exposure changed')


def launch(directory,sequence,arm,repetition,micro):
    from run_multisequence import telemetry,telemetry_sources
    label=f'{"fixed" if micro else "stateful"}_{sequence}_{arm}_r{repetition}'
    args=[sys.executable,str(SCRIPT),'--directory',str(directory),'--worker','--sequence',sequence,
        '--arm',arm,'--repetition',str(repetition)]
    if micro:args.append('--micro')
    env=dict(os.environ,TMPDIR='/tmp/opencode',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
    for key in ('DISPLAY','WAYLAND_DISPLAY','MAPBOX_ACCESS_TOKEN','MAPBOX_API_KEY'):env.pop(key,None)
    print('START',label,utc(),flush=True)
    with (directory/(label+'.log')).open('x') as log:
        child=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+300;resources=[];sources=telemetry_sources()
        try:
            while child.poll() is None:
                if time.monotonic()>deadline:raise TimeoutError('Worker deadline exceeded: '+label)
                if shutil.disk_usage(ROOT).free<4*1024**3:raise OSError('Below 4GiB reserve')
                resources.append(dict(monotonic_s=time.monotonic(),**telemetry(sources)));time.sleep(.5)
            if child.returncode:raise RuntimeError('Worker failed: '+label)
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:child.kill();child.wait()
    save(directory/(label+'_resources.json'),resources);print('FINISH',label,utc(),flush=True)


def supervise(directory):
    from dataclasses import asdict
    from fw_vig_fusion.configuration import load_config,camera_setup
    from fw_vps.parameters import matcher_parameters
    from fw_vps.onnx_matching import OnnxOptions
    from fw_map.map_provider import validate_local_map
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml');token=cfg['vps']['map']['mapbox'].get('access_token','')
    try:
        before=json.loads((directory/'before_effective.json').read_text())
        if (matcher_parameters(cfg['vps'])!=before['matcher'] or cfg['vps']['common']['prediction']!=before['prediction'] or
            cfg['vps']['backend']!=before['backend'] or any(cfg['vps']['onnx'][k]!=v for k,v in before['onnx'].items())):
            raise ValueError('Existing deployment settings changed')
        if cfg['vps']['common']['prediction']['enabled'] or cfg['vps']['onnx']['onnx_tracking_enabled']:
            raise ValueError('Deployment prediction/tracking must remain OFF')
        reference=json.loads((directory/'active_map.json').read_text());validate_local_map(reference['path'])
        if digest(reference['path'])!=reference['sha256'] or time.time()+5400>=reference['expires_unix_s']:
            raise ValueError('Existing map invalid/insufficient lifetime; no refresh authorization')
        folder=directory/'provenance/current/fw_vps';folder.mkdir(parents=True,exist_ok=False)
        for p in (ROOT/'src/FW-VPS/src/fw_vps').glob('*.py'):shutil.copy2(p,folder/p.name)
        save(directory/'provenance/current_sha256.json',{str(p.relative_to(directory)):digest(p) for p in folder.glob('*.py')})
        sources=list((ROOT/'src/FW-VPS/src/fw_vps').glob('*.py'))
        for package in ('fw_map','fw_vig_fusion'):
            sources+=list((ROOT/'src'/package).rglob('*.py'))
        for name in ('run_lightweight_tracking.py','report_lightweight_tracking.py','run_strategy_revision.py',
                     'report_strategy_revision.py','fusion_metrics.py','run_multisequence.py'):
            p=SCRIPT.with_name(name);sources.append(p);shutil.copy2(p,directory/'provenance'/name)
        sources+=[ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml',
                  ROOT/'install/fw-vig-fusion/fw_vps/lib/libfw_vps_onnx.so']
        save(directory/'protocol.json',dict(created_utc=utc(),sequences=json.loads((INPUTS/'protocol.json').read_text())['sequences'],
            camera=camera_setup(cfg),matcher_parameters=matcher_parameters(cfg['vps']),
            onnx_parameters=asdict(OnnxOptions(**cfg['vps']['onnx'])),arms=ARMS,repetitions=2,input_root=str(INPUTS),
            model_sha256={str(p):digest(p) for k,p in cfg['vps']['onnx'].items() if k.endswith('_path')},
            source_runtime_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources},
            fixed_indices=list(FIXED_INDICES),no_fp16=True,prediction_enabled=False,new_map_downloaded=False,
            no_dataset_download=True,shutdown_requested=False,
            primary_comparison='Same-budget on/off at 1024; 512 separately retains user point-budget context',
            tracking_rule='Only stable confirmed fast-eligible first real template; MNN ratio .8 cosine >=.7; original local/native geometry plus strong fast gates; failed trial same-exposure LG; outer rejection next-exposure LG',
            lease_rule='3 seconds since last confirmed LG; lightweight outputs never renew lease; periodic multi-hypothesis audit unchanged',
            micro_rule='Same baseline first hypotheses, no success/truth filtering; forced direct MNN vs LG is only a kernel counterfactual, not localization precision',
            order_rule='Rotate four arms by sequence; reverse repeat 2; sequential isolated GPU workers'))
        for name in ('test_lightweight_tracking.py',):
            shutil.copy2(ROOT/'src/FW-VPS/test'/name,directory/'provenance'/name)
        shutil.copy2(ROOT/'log/lightweight-tracking-regression-20261105.log',directory/'provenance/regression.log')
        verify(directory);order=list(ARMS);sessions=evaluations=0
        for index,sequence in enumerate(SEQUENCES):
            shift=index%len(order);rotated=order[shift:]+order[:shift]
            for micro in (False,True):
                if micro:fixed_hypotheses(directory,sequence)
                for repetition in (0,1):
                    for arm in rotated if repetition==0 else reversed(rotated):
                        validate_local_map(reference['path'])
                        if time.time()+300>=reference['expires_unix_s']:raise ValueError('Map nearing expiry')
                        launch(directory,sequence,arm,repetition,micro)
                        if micro:evaluations+=len(FIXED_INDICES)
                        else:sessions+=1
        verify(directory)
        from report_lightweight_tracking import report
        report(directory)
        if token and any(token.encode() in p.read_bytes() for p in directory.rglob('*')
                         if p.is_file() and p.suffix in ('.json','.jsonl','.log','.md','.py','.csv')):
            raise ValueError('Credential copied')
        verify(directory)
        save(directory/'verification.json',dict(state='verified',stateful_sessions=sessions,exposure_processings=sessions*60,
            fixed_evaluations=evaluations,protected_inputs_unchanged=True,source_models_unchanged=True,
            no_threshold_retuning=True,new_map_downloaded=False,shutdown_requested=False,
            artifacts={str(p.relative_to(directory)):digest(p) for p in (directory/'analysis').iterdir() if p.is_file()},utc=utc()))
        save(directory/'completed.json',dict(state='completed_verified',utc=utc(),report='analysis/中文轻量跟踪与LightGlue恢复对照报告.md'))
        os.sync();print('COMPLETE',directory,utc(),flush=True)
    except BaseException as error:
        message=str(error).replace(token,'[REDACTED]') if token else str(error)
        save(directory/'failure.json',dict(error_type=type(error).__name__,error=message,utc=utc()))
        print('FAILED',type(error).__name__,message,flush=True);raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--micro',action='store_true')
    parser.add_argument('--sequence',choices=SEQUENCES);parser.add_argument('--arm',choices=tuple(ARMS))
    parser.add_argument('--repetition',type=int,choices=(0,1),default=0);args=parser.parse_args()
    if args.worker:worker(args.directory.resolve(),args.sequence,args.arm,args.repetition,args.micro)
    else:supervise(args.directory.resolve())
