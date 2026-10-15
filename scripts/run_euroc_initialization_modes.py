#!/usr/bin/env python3
"""One full sequential EuRoC pass per sequence/method: SfM + four DRT/BA modes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import run_euroc_initialization as base
from euroc_initialization_metrics import sha,save
from euroc_seed_audit_metrics import truth_audit

ROOT=base.ROOT
MODES={
    'sfm':dict(label='原SfM',enabled=0,drt_mode=0,refine=0),
    'drt_l':dict(label='DRT-L',enabled=1,drt_mode=0,refine=0),
    'drt_l_viba':dict(label='DRT-L＋VI-BA',enabled=1,drt_mode=0,refine=1),
    'drt_t':dict(label='DRT-T',enabled=1,drt_mode=1,refine=0),
    'drt_t_viba':dict(label='DRT-T＋VI-BA',enabled=1,drt_mode=1,refine=1),
}

def make_jobs():
    unique={j['sequence']:j for j in base.make_jobs()}
    jobs=[];names=list(MODES)
    for index,(seq,source) in enumerate(sorted(unique.items())):
        # Balanced cyclic ordering: each method occupies each ordinal once.
        for mode in names[index:]+names[:index]:
            jobs.append({**source,'variant':mode,'key':seq+'__'+mode})
    if len(unique)!=5 or len(jobs)!=25:raise ValueError('expected exactly five MH sequences / 25 unique passes')
    return jobs

def plan(output,estimator,loop,native):
    if (output/'plan.json').exists():return json.loads((output/'plan.json').read_text())
    if output.exists() and any(output.iterdir()):raise ValueError('use a new output directory')
    provenance=output/'provenance';provenance.mkdir(parents=True)
    for package in ('vins','loop_fusion'):shutil.copytree(base.SOURCE/package,provenance/package)
    shutil.copytree(base.SOURCE/'config/euroc',provenance/'config')
    shutil.copytree(base.SOURCE/'support_files',provenance/'support_files')
    for binary,name in ((estimator,'vins_node'),(loop,'loop_fusion_node')):
        shutil.copy2(binary,provenance/name);(provenance/name).chmod(0o755)
    scripts=('run_euroc_initialization_modes.py','report_euroc_initialization_modes.py','test_euroc_initialization_modes.py',
             'run_euroc_initialization.py','report_euroc_initialization.py','euroc_initialization_metrics.py',
              'euroc_seed_audit_metrics.py','merge_runtime_config.py','record_loop_benchmark.py','euroc_initialization_modes_protocol.md',
              'euroc_test_fixture.py','validate_exhaustive_initialization.py','validate_initialization_windows.py')
    for name in scripts:shutil.copy2(base.SOURCE/'scripts'/name,provenance/name)
    shutil.copy2(base.SOURCE/'setup_vins.bash',provenance/'environment_setup.bash')
    shutil.copy2(base.DATA/'manifest.csv',provenance/'manifest.csv')
    save(provenance/'runtime_profile.json',dict(name='five_modes_single_full_pass',implementation='burhan_viba_port',
        initialization_options=base.INITIAL_OPTIONS,modes=MODES))
    jobs=make_jobs();(provenance/'native_truth').mkdir();audits={}
    for job in {j['sequence']:j for j in jobs}.values():
        name=job['sequence']+'.csv';shutil.copy2(native/name,provenance/'native_truth'/name)
        destination=provenance/job['gt'];destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(base.DATA/job['gt'],destination)
        audits[job['sequence']]=truth_audit(provenance/'native_truth'/name,destination)
    save(provenance/'truth_audit.json',audits)
    print('Hashing read-only EuRoC input files before any playback',flush=True)
    inputs={str(f.relative_to(base.DATA)):sha(f) for f in sorted(base.DATA.rglob('*')) if f.is_file()}
    save(provenance/'input_sha256.json',inputs)
    protocol=dict(created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),jobs=jobs,modes=MODES,expected_available=25,
        estimator_sha256=sha(provenance/'vins_node'),loop_sha256=sha(provenance/'loop_fusion_node'),no_retry=True,
        conditions=dict(rate=1.,mono=1,imu=1,use_gpu=1,use_gpu_acc_flow=1,use_gpu_ceres=0,rviz=0,
            loop_closure_enabled=1,loop_gpu_brief=0,loop_gpu_matching=0,flapping_preintegration_enabled=0,
            initialization_options=base.INITIAL_OPTIONS,initialization_backend='burhan_viba_port',modes=MODES,
            loop_options=base.LOOP_OPTIONS,startup_s=6,bag_delay_s=3,drain_s=15,repetitions=1,domain_id=174,
            capture_all_windows=False,empty_graph=True,noise='unchanged',execution='sequential, cyclic balanced order'),
        scoring=dict(main='fixed-scale gravity-preserving posyaw, same rotation for P/R/V',
            full='individual coverage + all-five common grids + per-mode/SfM paired grids; local/loop separate',
            init='first accepted pre-backend window only; native velocity/bias; failures retained as missing, no survivor-only success rate',
            limitation='online rejected candidates have reasons/times but no complete exported states; no unconditional candidate-accuracy claim',
            gt='native 17-column EuRoC, evaluation only; native/TUM equivalence verified',
            rpe='1s/5s translation RPE without crossing gaps',init_wait='bag image time and wall time separate',
            no_additional_window_solves=True,no_paper_reproduction=True,no_shutdown=True))
    save(output/'plan.json',protocol);save(provenance/'plan.json',protocol)
    (provenance/'planned_configs').mkdir()
    for job in jobs:
        (provenance/'planned_configs'/(job['key']+'.yaml')).write_text(base.effective_text(output,job['variant'],output/'runs'/job['key']))
    save(provenance/'sha256.json',{str(p.relative_to(provenance)):sha(p) for p in sorted(provenance.rglob('*')) if p.is_file()})
    return protocol

def environment(protocol):
    env={**os.environ,'ROS_DOMAIN_ID':str(protocol['conditions']['domain_id']),'RCUTILS_LOGGING_BUFFERED_STREAM':'0',
         'PYTHONDONTWRITEBYTECODE':'1','VINS_INITIALIZATION_CAPTURE_WINDOWS':'0'}
    for key in ('VINS_CONFIG_OVERRIDE','FW_LOOP_EVALUATION_DIR','FW_LOOP_VINS_TOPIC_PREFIX'):env.pop(key,None)
    return env

def preflight(output,protocol):
    receipt=output/'preflight/verification.json'
    if receipt.exists():
        if not json.loads(receipt.read_text())['complete']:raise RuntimeError('prior preflight failed; no silent retry')
        return
    cases=[];env=environment(protocol)
    for mode in MODES:
        directory=output/'preflight'/mode;directory.mkdir(parents=True,exist_ok=False);(directory/'pose_graph').mkdir()
        base.setup_config(output,mode,directory);processes={};handles=[]
        commands=dict(estimator=[str(output/'provenance/vins_node'),str(directory/'effective_config.yaml')],
            loop=[str(output/'provenance/loop_fusion_node'),str(directory/'effective_config.yaml')],
            recorder=['python3',str(output/'provenance/record_loop_benchmark.py'),str(directory),'/imu0',
                '--image-topic','/cam0/image_raw','--node-name','five_mode_preflight_recorder'])
        alive=False
        try:
            for name,args in commands.items():
                stream=(directory/(name+'.log')).open('w');handles.append(stream)
                extra=dict(FW_LOOP_EVALUATION_DIR=str(directory),FW_LOOP_VINS_TOPIC_PREFIX='') if name=='loop' else {}
                processes[name]=subprocess.Popen(args,env={**env,**extra},stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            time.sleep(protocol['conditions']['startup_s'])
            alive=all(p.poll() is None for p in processes.values()) and (directory/'recorder_ready').exists()
        finally:
            exits={name:base.stop(p) for name,p in processes.items()}
            for stream in handles:stream.close()
        case=dict(mode=mode,alive_before_stop=alive,exits=exits,bag_replayed=False,
                  complete=alive and all(c==0 for c in exits.values()))
        cases.append(case);save(directory/'verification.json',case)
        if not case['complete']:
            save(receipt,dict(complete=False,cases=cases));raise RuntimeError('no-bag preflight failed: '+mode)
    save(receipt,dict(complete=True,cases=cases))

def run(output,protocol):
    with (output/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        provenance=output/'provenance'
        for name,digest in json.loads((provenance/'sha256.json').read_text()).items():
            if sha(provenance/name)!=digest:raise ValueError('frozen provenance changed: '+name)
        if sha(output/'plan.json')!=sha(provenance/'plan.json'):raise ValueError('plan changed')
        if sha(base.SOURCE/'setup_vins.bash')!=sha(provenance/'environment_setup.bash'):raise ValueError('environment changed')
        save(output/'progress.json',dict(phase='preflight',complete=False))
        preflight(output,protocol);env=environment(protocol)
        for index,job in enumerate(protocol['jobs']):
            state=output/'state'/(job['key']+'.json')
            if state.exists():continue # Includes failed/interrupted runs: never retry.
            if not job['available']:
                save(state,{**job,'status':'SKIP','run_dir':''});continue
            save(output/'progress.json',dict(phase='playback',complete=False,current=job['key'],ordinal=index+1,total=25))
            save(state,{**job,'status':'RUNNING','run_dir':str(output/'runs'/job['key'])})
            print('RUN',index+1,'/25',job['key'],flush=True)
            info=base.run_one(output,job,env,protocol['conditions'])
            save(state,{**job,**info,'run_dir':str(output/'runs'/job['key'])})
            print(info['status'],job['key'],info.get('reason',''),flush=True)
        save(output/'progress.json',dict(phase='report',complete=False))
        from report_euroc_initialization_modes import generate
        verification=generate(output)
        save(output/'progress.json',dict(phase='finished',complete=verification['complete'],runs=25))
        if not verification['complete']:raise RuntimeError('batch incomplete; inspect verification.json, do not replay failed runs')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('plan','run','report'));parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--estimator',type=Path,default=ROOT/'install/initialization/vins/lib/vins/vins_node')
    parser.add_argument('--loop',type=Path,default=ROOT/'install/loop_fusion/lib/loop_fusion/loop_fusion_node')
    parser.add_argument('--native-truth',type=Path,default=ROOT/'data/euroc_native_truth')
    args=parser.parse_args();output=args.output.resolve()
    if args.command=='report':
        from report_euroc_initialization_modes import generate
        generate(output);return
    protocol=plan(output,args.estimator,args.loop,args.native_truth)
    print('Fixed plan:',len(protocol['jobs']),'full passes, no repetitions/window solves',flush=True)
    if args.command=='run':run(output,protocol)

if __name__=='__main__':main()
