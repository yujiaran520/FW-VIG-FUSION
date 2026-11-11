#!/usr/bin/env python3
"""Step 3: 512-score FP32 / LG-half / SP-half / both-half, unchanged native ABI."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_strategy_revision import ROOT,INPUTS,SEQUENCES,digest,save,utc


SCRIPT=Path(__file__).resolve()
ARMS=('fp32','lg16','sp16','both16')
FIXED_INDICES=(5,10,15,20,25,35,40,45,50,55)


def overrides(directory,arm):
    models=json.loads((directory/'models.json').read_text())
    return dict(onnx_max_keypoints=512,onnx_keypoint_selection='score',onnx_tracking_enabled=False,
        onnx_superpoint_path=models['sp16' if arm in ('sp16','both16') else 'sp32']['path'],
        onnx_lightglue_path=models['lg16' if arm in ('lg16','both16') else 'lg32']['path'])


def hypotheses(directory,sequence):
    source=directory/'runs'/sequence/'onnx/fp32_r0/diagnostics.jsonl'
    data=[json.loads(line) for line in source.read_text().splitlines()]
    fixed=[]
    for index in FIXED_INDICES:
        first=data[index]['alignment_attempts'][0]
        fixed.append(dict(fixed_index=index,centre=first['actual_centre'],angle_deg=first['angle_deg'],size_px=first['size_px']))
    save(directory/(sequence+'_fixed_hypotheses.json'),dict(source_sha256=digest(source),hypotheses=fixed,
        rule='Predeclared indices; first fp32_r0 candidate regardless of success/truth'))


def micro_worker(directory,sequence,arm,repetition):
    sys.path.insert(0,str(directory/'provenance/current'))
    import cv2
    import numpy as np
    from dataclasses import asdict
    from fw_map.georeference import ProjectedMap
    from fw_map.map_provider import validate_local_map
    from fw_vps.alignment import AlignmentOptions,AlignmentStrategy,cache_matcher
    from fw_vps.kernel import KernelOptions
    from fw_vps.matching import Options
    from fw_vps.onnx_matching import OnnxOptions,OnnxMatcher,OnnxRunner,normalized_keypoints
    from run_strategy_revision import Profiler
    protocol=json.loads((directory/'protocol.json').read_text());settings=protocol['matcher_parameters']
    cv2.setNumThreads(settings['opencv_threads'])
    reference=json.loads((directory/'active_map.json').read_text());validate_local_map(reference['path'])
    if digest(reference['path'])!=reference['sha256']:raise ValueError('Map changed')
    projected=ProjectedMap(reference['path']);gray=cv2.cvtColor(projected.read_bgr(),cv2.COLOR_BGR2GRAY)
    transform=projected.transform;camera=protocol['camera'];spec=protocol['sequences'][sequence]
    sampling=math.sqrt(abs(transform[1]*transform[5]-transform[2]*transform[4]))
    options={k:settings[k] for k in asdict(Options()) if k in settings}
    options['expected_scale']=spec['height_m']/math.sqrt(camera['camera_matrix'][0]*camera['camera_matrix'][4])/sampling
    onnx=dict(protocol['onnx_parameters'],**overrides(directory,arm));base=OnnxMatcher(Options(**options),OnnxOptions(**onnx))
    frames=json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text())
    warm=cv2.imread(str(INPUTS/frames[0]['file']),cv2.IMREAD_GRAYSCALE);base.prepare(warm);base.match(warm)
    base=cache_matcher(base,(reference['sha256'],arm))
    strategy=AlignmentStrategy(base,gray,KernelOptions(**{k:settings[k] for k in asdict(KernelOptions())}),
        AlignmentOptions(**{k:settings['alignment_'+k] for k in asdict(AlignmentOptions())}))
    profiler=Profiler();profiler.wrap(OnnxRunner,'match','lightglue')
    profiler.wrap(OnnxMatcher,'extract',lambda self,gray,query=False:'query_extract' if query else 'reference_extract')
    profiler.wrap(cv2,'findHomography','ransac');profiler.wrap(cv2,'warpPerspective','map_warp')
    out=directory/'fixed_hypothesis'/sequence/f'{arm}_r{repetition}';out.mkdir(parents=True,exist_ok=False)
    fixed=json.loads((directory/(sequence+'_fixed_hypotheses.json')).read_text())['hypotheses']
    descriptor_dir=directory/'fixed_descriptors'/sequence
    if arm=='fp32' and repetition==0:descriptor_dir.mkdir(parents=True,exist_ok=False)
    with (out/'diagnostics.jsonl').open('x') as stream:
        for hypothesis in fixed:
            frame=frames[hypothesis['fixed_index']];path=INPUTS/frame['file']
            if digest(path)!=frame['sha256']:raise ValueError('Original query changed')
            image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE);validate_local_map(reference['path'])
            strategy.local.exposure=frame['stamp_ns']/1e9;profiler.totals={};start=time.monotonic()
            result=strategy._match_kernel(image,[image.shape[1]/2.,image.shape[0]/2.],
                hypothesis['centre'],math.radians(hypothesis['angle_deg']),hypothesis['size_px'])
            ms=(time.monotonic()-start)*1000;stages={k:dict(v) for k,v in profiler.totals.items()}
            # Feature inspection/export is outside all reported timed kernels.
            query=strategy.local.extract(image,query=True)
            ref=None if result['result'] in ('kernel_outside_map','too_few_kernel_features') else strategy.local.reference
            result.update(fixed_index=hypothesis['fixed_index'],stamp_ns=frame['stamp_ns'],hypothesis=hypothesis,
                arm=arm,repetition=repetition,processing_ms=ms,stages=stages,
                query_features=len(query.points),reference_features=0 if ref is None else len(ref.points),
                not_a_confirmed_output=True)
            if sequence=='60_2' and hypothesis['fixed_index']==15 and repetition==0:
                result.update(query_points=query.points.tolist(),query_shape=list(query.shape))
            if arm=='fp32' and repetition==0:
                available=bool(ref is not None and stages.get('lightglue',{}).get('calls')==1)
                meta=dict(available=available,stamp_ns=frame['stamp_ns'],hypothesis=hypothesis,source_arm='fp32_r0')
                if available:
                    target=descriptor_dir/(str(hypothesis['fixed_index'])+'.npz')
                    with target.open('xb') as binary:
                        np.savez(binary,p0=normalized_keypoints(query.points,query.shape),d0=query.descriptors,
                                 p1=normalized_keypoints(ref.points,ref.shape),d1=ref.descriptors)
                    meta.update(path=str(target),sha256=digest(target),n0=len(query.points),n1=len(ref.points))
                save(descriptor_dir/(str(hypothesis['fixed_index'])+'.json'),meta)
            stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush()
    save(out/'completion.json',dict(state='completed',pairs=len(fixed),onnx=onnx,runtime_truth=False,not_a_publication=True))


def descriptor_worker(directory,sequence,arm,repetition):
    if arm not in ('fp32','lg16'):raise ValueError('Only LG precision varies on frozen FP32 descriptors')
    sys.path.insert(0,str(directory/'provenance/current'))
    import numpy as np
    from fw_vps.onnx_matching import OnnxOptions,OnnxRunner,independent_matches
    protocol=json.loads((directory/'protocol.json').read_text())
    options=OnnxOptions(**dict(protocol['onnx_parameters'],**overrides(directory,arm)))
    runner=OnnxRunner(options);metadata=[json.loads((directory/'fixed_descriptors'/sequence/(str(i)+'.json')).read_text()) for i in FIXED_INDICES]
    def get(meta):
        if digest(meta['path'])!=meta['sha256']:raise ValueError('Frozen descriptor pair changed')
        with np.load(meta['path'],allow_pickle=False) as arrays:return [arrays[k].copy() for k in ('p0','d0','p1','d1')]
    valid=next((m for m in metadata if m['available']),None)
    if valid is not None:runner.match(*get(valid))
    out=directory/'same_descriptors'/sequence/f'{arm}_r{repetition}';out.mkdir(parents=True,exist_ok=False)
    with (out/'diagnostics.jsonl').open('x') as stream:
        for index,meta in zip(FIXED_INDICES,metadata):
            row=dict(fixed_index=index,stamp_ns=meta['stamp_ns'],arm=arm,repetition=repetition,
                     actual_calls=0,ms=None,pairs=[],scores=[],descriptor_sha256=meta.get('sha256'))
            if meta['available']:
                inputs=get(meta);start=time.monotonic();pairs,scores=runner.match(*inputs);ms=(time.monotonic()-start)*1000
                pairs,scores=independent_matches(pairs,scores,len(inputs[0]),len(inputs[2]),options.onnx_match_threshold)
                row.update(actual_calls=1,ms=ms,pairs=pairs.tolist(),scores=scores.tolist())
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
    save(out/'completion.json',dict(state='completed',pairs=len(metadata),onnx=vars(options),not_a_geometry_or_precision_test=True))


def worker(directory,sequence,arm,repetition,mode):
    if mode=='fixed':return micro_worker(directory,sequence,arm,repetition)
    if mode=='descriptors':return descriptor_worker(directory,sequence,arm,repetition)
    from run_strategy_revision import worker as shared_worker
    return shared_worker(directory,sequence,'onnx',arm,repetition,onnx_override=overrides(directory,arm),source_variant='current')


def verify(directory):
    protocol=json.loads((directory/'protocol.json').read_text())
    for p,h in json.loads((directory/'protected_inputs.json').read_text()).items():
        if digest(ROOT/p)!=h:raise ValueError('Protected original/history changed: '+p)
    for p,h in protocol['source_runtime_sha256'].items():
        if digest(ROOT/p)!=h:raise ValueError('Study source/runtime changed: '+p)
    for model in json.loads((directory/'models.json').read_text()).values():
        if digest(model['path'])!=model['sha256']:raise ValueError('Model artifact changed')
    for variant in ('before','current'):
        if any(digest(directory/p)!=h for p,h in json.loads((directory/f'provenance/{variant}_sha256.json').read_text()).items()):
            raise ValueError('Source snapshot changed')
    for sequence in SEQUENCES:
        for frame in json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text()):
            if digest(INPUTS/frame['file'])!=frame['sha256']:raise ValueError('Frozen exposure changed')


def launch(directory,sequence,arm,repetition,mode):
    from run_multisequence import telemetry,telemetry_sources
    label=f'{mode}_{sequence}_{arm}_r{repetition}';env=dict(os.environ,TMPDIR='/tmp/opencode',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
    for key in ('DISPLAY','WAYLAND_DISPLAY','MAPBOX_ACCESS_TOKEN','MAPBOX_API_KEY'):env.pop(key,None)
    args=[sys.executable,str(SCRIPT),'--directory',str(directory),'--worker','--sequence',sequence,'--arm',arm,
          '--repetition',str(repetition),'--mode',mode]
    print('START',label,utc(),flush=True)
    with (directory/(label+'.log')).open('x') as log:
        child=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT);deadline=time.monotonic()+300
        resources=[];sources=telemetry_sources()
        try:
            while child.poll() is None:
                if time.monotonic()>deadline:raise TimeoutError(label)
                if shutil.disk_usage(ROOT).free<4*1024**3:raise OSError('Below 4GiB disk reserve')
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
        if (digest(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')!=before['master_sha256'] or
            matcher_parameters(cfg['vps'])!=before['matcher'] or cfg['vps']['onnx']!=before['onnx'] or
            cfg['vps']['common']['prediction']['enabled'] or cfg['vps']['onnx']['onnx_tracking_enabled']):
            raise ValueError('Deployment changed / tracking or VINS not OFF')
        reference=json.loads((directory/'active_map.json').read_text());validate_local_map(reference['path'])
        if digest(reference['path'])!=reference['sha256'] or time.time()+5400>=reference['expires_unix_s']:
            raise ValueError('Map invalid or lifetime insufficient; no download authorization')
        folder=directory/'provenance/current/fw_vps';folder.mkdir(parents=True,exist_ok=False)
        for p in (ROOT/'src/FW-VPS/src/fw_vps').glob('*.py'):shutil.copy2(p,folder/p.name)
        save(directory/'provenance/current_sha256.json',{str(p.relative_to(directory)):digest(p) for p in folder.glob('*.py')})
        sources=list((ROOT/'src/FW-VPS/src/fw_vps').glob('*.py'))
        for package in ('fw_map','fw_vig_fusion'):sources+=list((ROOT/'src'/package).rglob('*.py'))
        for name in ('run_fp16.py','report_fp16.py','prepare_fp16_models.py','onnx_cuda_probe.cpp',
                     'run_strategy_revision.py','report_strategy_revision.py','fusion_metrics.py','run_multisequence.py'):
            p=SCRIPT.with_name(name);sources.append(p);shutil.copy2(p,directory/'provenance'/name)
        sources+=[ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml',ROOT/'src/FW-VPS/native/onnx_matcher.cpp',
                  ROOT/'install/fw-vig-fusion/fw_vps/lib/libfw_vps_onnx.so']
        models=json.loads((directory/'models.json').read_text());profile=json.loads((directory/'provenance/cuda_profiles_v3/summary.json').read_text())
        if not all(profile[k]['critical_half_kernel_events']>0 for k in ('sp16','lg16')):raise ValueError('No actual half CUDA kernels')
        save(directory/'protocol.json',dict(created_utc=utc(),sequences=json.loads((INPUTS/'protocol.json').read_text())['sequences'],
            camera=camera_setup(cfg),matcher_parameters=matcher_parameters(cfg['vps']),onnx_parameters=asdict(OnnxOptions(**cfg['vps']['onnx'])),
            arms={a:overrides(directory,a) for a in ARMS},repetitions=2,input_root=str(INPUTS),fixed_indices=list(FIXED_INDICES),
            source_runtime_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources},
            models=models,point_budget=512,keypoint_selection='score',prediction_enabled=False,tracking_enabled=False,
            precision='mixed internal FP16; FP32 external ABI and blocked normalization/scoring; not TensorRT',
            micro_rule='Frozen baseline first hypotheses irrespective of outcome; same-descriptor LG precision benchmark uses exact FP32 exported features',
            order_rule='Four arms rotating by sequence; reverse repeat 2; sequential isolated CUDA workers',
            deployment_unchanged=True,no_threshold_retuning=True,new_map_downloaded=False,new_dataset_downloaded=False,shutdown_requested=False))
        for name in ('test_fp16_models.py','test_fp16_report.py'):shutil.copy2(ROOT/'src/FW-VPS/test'/name,directory/'provenance'/name)
        shutil.copy2(ROOT/'log/fp16-regression-20261105.log',directory/'provenance/regression.log')
        verify(directory);sessions=fixed_evaluations=descriptor_evaluations=0
        for index,sequence in enumerate(SEQUENCES):
            shift=index%len(ARMS);order=ARMS[shift:]+ARMS[:shift]
            for mode in ('stateful','fixed','descriptors'):
                if mode=='fixed':hypotheses(directory,sequence)
                for repetition in (0,1):
                    arms=('fp32','lg16') if mode=='descriptors' else order
                    for arm in arms if repetition==0 else reversed(arms):
                        validate_local_map(reference['path'])
                        if time.time()+300>=reference['expires_unix_s']:raise ValueError('Map nearing expiry')
                        launch(directory,sequence,arm,repetition,mode)
                        if mode=='stateful':sessions+=1
                        elif mode=='fixed':fixed_evaluations+=len(FIXED_INDICES)
                        else:descriptor_evaluations+=len(FIXED_INDICES)
        verify(directory)
        from report_fp16 import report
        report(directory)
        if token and any(token.encode() in p.read_bytes() for p in directory.rglob('*')
                         if p.is_file() and p.suffix in ('.json','.jsonl','.log','.md','.py','.csv')):raise ValueError('Private credential copied')
        verify(directory)
        save(directory/'verification.json',dict(state='verified',stateful_sessions=sessions,exposure_processings=sessions*60,
            fixed_hypothesis_evaluations=fixed_evaluations,same_descriptor_evaluations=descriptor_evaluations,
            originals_history_models_unchanged=True,deployment_unchanged=True,no_threshold_retuning=True,
            artifacts={str(p.relative_to(directory)):digest(p) for p in (directory/'analysis').iterdir() if p.is_file()},utc=utc()))
        save(directory/'completed.json',dict(state='completed_verified',utc=utc(),report='analysis/中文FP16混合精度对照报告.md'))
        os.sync();print('COMPLETE',directory,utc(),flush=True)
    except BaseException as error:
        message=str(error).replace(token,'[REDACTED]') if token else str(error)
        save(directory/'failure.json',dict(error_type=type(error).__name__,error=message,utc=utc()))
        print('FAILED',type(error).__name__,message,flush=True);raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--sequence',choices=SEQUENCES)
    parser.add_argument('--arm',choices=ARMS);parser.add_argument('--repetition',type=int,choices=(0,1),default=0)
    parser.add_argument('--mode',choices=('stateful','fixed','descriptors'),default='stateful');args=parser.parse_args()
    if args.worker:worker(args.directory.resolve(),args.sequence,args.arm,args.repetition,args.mode)
    else:supervise(args.directory.resolve())
