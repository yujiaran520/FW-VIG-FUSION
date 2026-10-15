#!/usr/bin/env python3
"""EuRoC Machine Hall initializer 0/1, full single passes, fixed loop closure on."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import json

import yaml
from merge_runtime_config import merge_config_text
from euroc_initialization_metrics import sha, save, rows, config_values

ROOT=Path(os.environ.get('VINS_WORKSPACE_ROOT',Path(__file__).resolve().parent.parent))
SOURCE=Path(os.environ.get('VINS_SOURCE_ROOT',ROOT))
DATA=Path(os.environ.get('EUROC_DATA_ROOT',ROOT/'data/ROS2/euroc'))
INITIAL_OPTIONS=dict(refine=1,drt_mode=0,diagnostics=1,reject_clipped_imu=1,min_tracks=30,min_pair_tracks=15,
    iterations=1000,relinearizations=3,min_span_s=.5,max_span_s=5.,min_parallax_px=1.5,min_baseline_m=.005,
    pixel_sigma=1.5,solver_time_s=.5,huber_sigma=1.,function_tolerance=1e-20,gradient_tolerance=1e-20,parameter_tolerance=1e-20,
    min_condition_ratio=1e-6,max_visual_rms=3.,max_imu_rms=5.,
    min_depth_fraction=.6,max_speed_mps=30.,max_acc_bias=2.5,max_gyr_bias=1.,max_acc_bias_step=.2,max_gyr_bias_step=.02)
LOOP_OPTIONS=dict(closure_enabled=1,diagnostics=1,gpu_brief=0,gpu_matching=0,vins_topic_prefix='',skip_first_keyframes=10,
    skip_keyframes=0,query_results=4,temporal_exclusion=50,min_keyframe_index=50,fast_threshold=20,hamming_threshold=80,
    min_matches=25,pnp_iterations=100,solver_iterations=5,skip_distance_m=0.,best_score=.05,secondary_score=.015,
    pnp_reprojection_threshold=10./460.,pnp_confidence=.99,max_yaw_deg=30.,max_translation_m=20.,optimization_interval_s=2.,
    solver_time_s=0.,graph_huber_delta=.1)

def controls(output,variant):
    profile_path=output/'provenance/runtime_profile.json'
    initial=json.loads(profile_path.read_text())['initialization_options'] if profile_path.exists() else INITIAL_OPTIONS
    profile=json.loads(profile_path.read_text()) if profile_path.exists() else {}
    selected=profile.get('modes',{}).get(variant)
    initial=dict(initial)
    if selected:initial.update(drt_mode=selected['drt_mode'],refine=selected['refine'])
    enabled=selected['enabled'] if selected else int(variant=='on')
    return dict(structureless_initialization=enabled,flapping_preintegration_enabled=0,
        imu_clipping_limits=[0.,0.,0.,0.,0.,0.],diagnostics=1,mechanism_diagnostics=0,ablation_force_oldest_marginalization=0,
        **{'structureless_init_'+k:v for k,v in initial.items()},**{'loop_'+k:v for k,v in LOOP_OPTIONS.items()},
        loop_vocabulary_file=str(output/'provenance/support_files/brief_k10L6.bin'),
        loop_brief_pattern_file=str(output/'provenance/support_files/brief_pattern.yml'))

def effective_text(output,variant,directory):
    text=(output/'provenance/config/euroc_mono_imu_config.yaml').read_text()
    text=merge_config_text(text,yaml.safe_dump(controls(output,variant),sort_keys=False))
    override=dict(output_path=str(directory),pose_graph_save_path=str(directory/'pose_graph'),
        show_track=0,save_image=0,load_previous_pose_graph=0,use_gpu=1,use_gpu_acc_flow=1,use_gpu_ceres=0)
    for key,value in override.items():
        replacement=key+': '+json.dumps(value)
        text,count=re.subn(r'^'+key+r':[^\n]*',lambda _:replacement,text,flags=re.M)
        if count==0:text+='\n'+replacement+'\n'
        if count>1:raise ValueError('duplicate config '+key)
    return text

def setup_config(output,variant,directory):
    (directory/'effective_config.yaml').write_text(effective_text(output,variant,directory))
    for key in ('cam0_calib','cam1_calib'):
        name=config_values(output/'provenance/config/euroc_mono_imu_config.yaml')[key]
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('expected preserved relative camera calibration')
        destination=directory/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(output/'provenance/config'/name,destination)
    parsed=config_values(directory/'effective_config.yaml')
    expected={**controls(output,variant),'imu':1.,'num_of_cam':1.,'use_gpu':1.,'use_gpu_acc_flow':1.,'use_gpu_ceres':0.}
    issues=[k for k,v in expected.items() if parsed.get(k)!=v]
    if issues:raise ValueError('effective config mismatch '+str(issues))

def make_jobs():
    jobs=[]
    with (DATA/'manifest.csv').open() as stream:manifest=list(csv.DictReader(stream))
    for index,row in enumerate(manifest):
        if not row['sequence'].startswith('MH_'):continue
        meta=yaml.safe_load((DATA/row['bag']/'metadata.yaml').read_text())['rosbag2_bagfile_information']
        counts={t['topic_metadata']['name']:t['message_count'] for t in meta['topics_with_message_count']}
        for variant in (('off','on') if index%2==0 else ('on','off')):
            jobs.append(dict(sequence=row['sequence'],variant=variant,key=row['sequence']+'__init_'+variant,
                bag=row['bag'],gt=row['ground_truth'],duration_s=meta['duration']['nanoseconds']/1e9,
                bag_start=meta['starting_time']['nanoseconds_since_epoch']/1e9,image_count=counts.get('/cam0/image_raw',0),
                imu_count=counts.get('/imu0',0),available=counts.get('/cam0/image_raw',0)>0 and counts.get('/imu0',0)>0))
    return jobs

def plan(output,estimator,loop,profile='default',replay=None,drt_mode=0,refine=1):
    if (output/'plan.json').exists():return json.loads((output/'plan.json').read_text())
    if output.exists() and any(output.iterdir()):raise ValueError('output must be new')
    p=output/'provenance';p.mkdir(parents=True)
    for package in ('vins','loop_fusion'):shutil.copytree(SOURCE/package,p/package)
    shutil.copytree(SOURCE/'config/euroc',p/'config')
    for source,name in ((estimator,'vins_node'),(loop,'loop_fusion_node')):
        shutil.copyfile(source,p/name);(p/name).chmod(0o755)
    if profile=='relinearized':
        if replay is None or not replay.is_file():raise ValueError('relinearized batch needs fixed-window replay binary')
        shutil.copyfile(replay,p/'replay_initialization');(p/'replay_initialization').chmod(0o755)
        options=dict(INITIAL_OPTIONS)
    else:options=dict(INITIAL_OPTIONS)
    options.update(drt_mode=drt_mode,refine=refine)
    save(p/'runtime_profile.json',dict(name=profile,implementation='burhan_viba_port',initialization_options=options,
        parameter_basis='official DRT-L/T gyro fixed 200; Burhan VI-BA port, native 1000/DOGLEG/SPARSE_SCHUR/1e-20 with engineering .5s cumulative cap',
        acceptance_gates='unchanged; bias step values now trigger reintegration, not absolute-bias rejection'))
    (p/'support_files').mkdir()
    for name in ('brief_k10L6.bin','brief_pattern.yml'):shutil.copyfile(SOURCE/'support_files'/name,p/'support_files'/name)
    for name in ('run_euroc_initialization.py','run_euroc_initialization.bash','report_euroc_initialization.py',
                 'euroc_initialization_metrics.py','test_euroc_initialization.py','record_loop_benchmark.py','merge_runtime_config.py',
                 'euroc_initialization_protocol.md','validate_initialization_windows.py','build_initialization.bash',
                 'validate_exhaustive_initialization.py',
                 'preflight_initialization.py','euroc_test_fixture.py'):shutil.copyfile(SOURCE/'scripts'/name,p/name)
    shutil.copyfile(SOURCE/'setup_vins.bash',p/'environment_setup.bash')
    shutil.copyfile(DATA/'manifest.csv',p/'manifest.csv')
    paper=ROOT/'reference-code/Improving Monocular Visual-Inertial Initialization with Structureless Visual-Inertial Bundle Adjustment.pdf'
    if paper.is_file():
        shutil.copyfile(paper,p/'paper.pdf')
        subprocess.run(['pdftotext','-layout',str(p/'paper.pdf'),str(p/'paper.txt')],check=True)
    jobs=make_jobs()
    inputs={str(f.relative_to(DATA)):sha(f) for f in sorted(DATA.rglob('*')) if f.is_file() and f.name!='manifest.csv'}
    save(p/'input_sha256.json',inputs)
    result=dict(created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),jobs=jobs,expected_available=sum(j['available'] for j in jobs),
        estimator_sha256=sha(p/'vins_node'),loop_sha256=sha(p/'loop_fusion_node'),no_retry=True,
        conditions=dict(rate=1.,mono=1,imu=1,use_gpu=1,use_gpu_acc_flow=1,use_gpu_ceres=0,rviz=0,loop_closure_enabled=1,
            loop_gpu_brief=0,loop_gpu_matching=0,flapping_preintegration_enabled=0,initialization_options=options,
             loop_options=LOOP_OPTIONS,initialization_backend='burhan_viba_port',source_config='preserved current euroc_mono_imu_config.yaml',noise='unchanged',
            startup_s=6,bag_delay_s=3,drain_s=15,repetitions=1,domain_id=74,empty_graph=True,profile=profile,
            capture_all_windows=profile=='relinearized'),
        scoring=dict(translation_alignment='posyaw, no scale correction',rotation='SO(3) geodesic after same posyaw',
            gt_max_gap_s=.02,vio_max_gap_s=.25,first_initializer_states='before first backend solve; first accepted only',
            post10='later handoff to +10s on identical reference timestamps; local and online loop output separate',
            full='four-way intersection: off/on local and online output, same GT grid',
            velocity='not scored: local GT is TUM poses only, no native velocity',
            paper_reproduction='engineering validation, NOT exhaustive initialization Table I reproduction',
            reasons='all attempts/rejections retained; no fallback, no tuning, no replays',
            thresholds='none invented for physical accuracy acceptance'))
    save(output/'plan.json',result)
    save(p/'plan.json',result)
    # Keep independently auditable effective configs in the plan before the first playback.
    (p/'planned_configs').mkdir()
    for job in jobs:(p/'planned_configs'/(job['key']+'.yaml')).write_text(effective_text(output,job['variant'],output/'runs'/job['key']))
    save(p/'sha256.json',{str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file()})
    return result

def stop(process):
    if process is None:return None
    if process.poll() is None:
        for sig,seconds in ((signal.SIGINT,20),(signal.SIGTERM,3),(signal.SIGKILL,5)):
            try:os.killpg(process.pid,sig)
            except ProcessLookupError:break
            try:process.wait(timeout=seconds);break
            except subprocess.TimeoutExpired:continue
    return process.poll()

def stage_bag(job,directory):
    target=directory/'bag_cache';target.mkdir()
    source=DATA/job['bag'];meta=yaml.safe_load((source/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    shutil.copyfile(source/'metadata.yaml',target/'metadata.yaml')
    for name in meta['relative_file_paths']:
        if Path(name).name!=name:raise ValueError('bag file must be flat')
        (target/name).symlink_to((source/name).resolve())
    return target

def cleanup_cache(directory):
    # Only caches created inside this run, never original input files or metadata.
    removed=[];cache=directory/'bag_cache'
    if cache.exists():
        for path in cache.glob('*.db3'):
            if path.is_symlink():continue
            if path.resolve().parent!=cache.resolve():raise ValueError('cache path escaped')
            removed.append(dict(name=path.name,size=path.stat().st_size));path.unlink()
    save(directory/'cache_cleanup.json',dict(removed=removed,source_files_modified=False))

def run_one(output,job,env,conditions):
    directory=output/'runs'/job['key'];directory.mkdir(parents=True,exist_ok=False);(directory/'pose_graph').mkdir()
    setup_config(output,job['variant'],directory)
    info={**job,'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'conditions':conditions,
        'estimator_sha256':sha(output/'provenance/vins_node'),'loop_sha256':sha(output/'provenance/loop_fusion_node'),
        'loop_started':True,'rviz_started':False,'effective_config_sha256':sha(directory/'effective_config.yaml')}
    processes={};handles=[];phase='startup';save(directory/'run_info.json',info)
    def publish():save(directory/'processes.json',dict(phase=phase,**{k:p.pid for k,p in processes.items()}))
    def launch(name,args,extra=None):
        handle=(directory/(name+'.log')).open('w');handles.append(handle)
        p=subprocess.Popen(args,env={**env,**(extra or {})},stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        processes[name]=p;publish();return p
    try:
        launch('estimator',['stdbuf','-oL','-eL',str(output/'provenance/vins_node'),str(directory/'effective_config.yaml')])
        launch('loop',['stdbuf','-oL','-eL',str(output/'provenance/loop_fusion_node'),str(directory/'effective_config.yaml')],
            dict(FW_LOOP_EVALUATION_DIR=str(directory),FW_LOOP_VINS_TOPIC_PREFIX=''))
        launch('recorder',['python3',str(output/'provenance/record_loop_benchmark.py'),str(directory),'/imu0',
            '--image-topic','/cam0/image_raw','--node-name','euroc_initialization_recorder'])
        tegra=shutil.which('tegrastats')
        if tegra:launch('tegra',[tegra,'--interval','1000'])
        time.sleep(conditions['startup_s'])
        if any(processes[n].poll() is not None for n in ('estimator','loop','recorder')):raise RuntimeError('node exited before bag')
        if not (directory/'recorder_ready').exists():raise RuntimeError('recorder not ready')
        staged=stage_bag(job,directory);phase='playback';start=time.monotonic();publish()
        bag=launch('bag',['ros2','bag','play',str(staged),'--rate','1.0','--delay',str(conditions['bag_delay_s']),
            '--disable-keyboard-controls','--topics','/cam0/image_raw','/imu0'])
        try:bag_code=bag.wait(timeout=job['duration_s']*2+180)
        except subprocess.TimeoutExpired:stop(bag);raise RuntimeError('playback timeout')
        end=time.monotonic();info.update(bag_exit=bag_code,playback_wall_s=end-start,
            playback_monotonic_start=start,playback_monotonic_end=end,
            estimator_alive_after_playback=processes['estimator'].poll() is None,loop_alive_after_playback=processes['loop'].poll() is None)
        phase='drain';publish();time.sleep(conditions['drain_s'])
        for name in ('estimator','loop','recorder','tegra'):info[name+'_exit']=stop(processes.get(name))
        events=rows(directory/'initialization_events.csv');accepted=any(r['event']=='initializer' and r['accepted']=='1' for r in events)
        handoff=any(r['event']=='handoff' and r['accepted']=='1' for r in events)
        complete=bag_code==0 and all(info[n+'_exit']==0 for n in ('estimator','loop','recorder')) and info['estimator_alive_after_playback'] and info['loop_alive_after_playback']
        complete=complete and all((directory/name).exists() for name in ('loop_events.csv','graph_final.csv','recorder_counts.json'))
        info.update(execution_complete=complete,initializer_accepted=accepted,handoff_completed=handoff,
            status=('SUCCESS' if handoff else 'NO_INITIALIZATION') if complete else 'FAILED',
            reason='' if complete and handoff else '完整运行但无初始化交接' if complete else '检查退出码、节点状态与留证')
    except Exception as error:info.update(status='FAILED',execution_complete=False,reason=str(error))
    finally:
        for p in processes.values():stop(p)
        for handle in handles:handle.close()
        cleanup_cache(directory);info['finished_at']=time.strftime('%Y-%m-%dT%H:%M:%S%z');save(directory/'run_info.json',info)
        (directory/'status.txt').write_text(info.get('status','FAILED')+'\n')
    return info

def run(output,protocol):
    with (output/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        expected=json.loads((output/'provenance/sha256.json').read_text())
        if any(sha(output/'provenance'/n)!=h for n,h in expected.items()):raise ValueError('frozen source changed')
        if sha(output/'plan.json')!=sha(output/'provenance/plan.json'):raise ValueError('plan changed')
        if sha(SOURCE/'setup_vins.bash')!=sha(output/'provenance/environment_setup.bash'):raise ValueError('environment setup changed')
        env={**os.environ,'ROS_DOMAIN_ID':'74','RCUTILS_LOGGING_BUFFERED_STREAM':'0'}
        for key in ('VINS_CONFIG_OVERRIDE','FW_LOOP_EVALUATION_DIR','FW_LOOP_VINS_TOPIC_PREFIX'):env.pop(key,None)
        env['VINS_INITIALIZATION_CAPTURE_WINDOWS']='1' if protocol['conditions'].get('capture_all_windows') else '0'
        save(output/'progress.json',dict(phase='playback',complete=False))
        for job in protocol['jobs']:
            state=output/'state'/(job['key']+'.json')
            if state.exists():continue
            if not job['available']:save(state,{**job,'status':'SKIP','run_dir':''});continue
            save(state,{**job,'status':'RUNNING','run_dir':str(output/'runs'/job['key'])})
            print('RUN',job['key'],flush=True);info=run_one(output,job,env,protocol['conditions'])
            save(state,{**job,**info,'run_dir':str(output/'runs'/job['key'])});print(info['status'],job['key'],info.get('reason',''),flush=True)
        if (output/'provenance/replay_initialization').exists():
            save(output/'progress.json',dict(phase='selected_fixed_windows',complete=False))
            from validate_initialization_windows import validate
            validate(output)
            save(output/'progress.json',dict(phase='exhaustive_fixed_windows',complete=False))
            from validate_exhaustive_initialization import validate_exhaustive
            validate_exhaustive(output)
        save(output/'progress.json',dict(phase='report',complete=False))
        from report_euroc_initialization import generate
        verification=generate(output)
        save(output/'progress.json',dict(phase='finished',complete=verification['complete']))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('plan','run','report'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--estimator',type=Path,default=ROOT/'install/initialization/vins/lib/vins/vins_node')
    parser.add_argument('--loop',type=Path,default=ROOT/'install/loop_fusion/lib/loop_fusion/loop_fusion_node')
    parser.add_argument('--profile',choices=('default','relinearized'),default='default')
    parser.add_argument('--replay',type=Path,default=ROOT/'install/initialization/vins/lib/vins/replay_initialization')
    parser.add_argument('--drt-mode',type=int,choices=(0,1),default=0,help='0: DRT-L; 1: DRT-T; only new plans')
    parser.add_argument('--refine',type=int,choices=(0,1),default=1,help='third-party BA off/on; only new plans')
    args=parser.parse_args();output=args.output.resolve()
    if args.command=='report':
        from report_euroc_initialization import generate
        generate(output);return
    protocol=plan(output,args.estimator,args.loop,args.profile,args.replay,args.drt_mode,args.refine);print('available',protocol['expected_available'],flush=True)
    if args.command=='run':run(output,protocol)

if __name__=='__main__':main()
