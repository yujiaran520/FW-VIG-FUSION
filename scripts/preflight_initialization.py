#!/usr/bin/env python3
"""No-bag startup/exit of both initializer settings; never a dataset trial."""
import argparse
import os
from pathlib import Path
import subprocess
import time
import json

from euroc_initialization_metrics import sha,save
from run_euroc_initialization import setup_config,stop

def preflight(output):
    protocol=json.loads((output/'plan.json').read_text());cases=[]
    env={**os.environ,'ROS_DOMAIN_ID':str(protocol['conditions']['domain_id']),
        'VINS_INITIALIZATION_CAPTURE_WINDOWS':'1' if protocol['conditions'].get('capture_all_windows') else '0'}
    for key in ('VINS_CONFIG_OVERRIDE','FW_LOOP_EVALUATION_DIR','FW_LOOP_VINS_TOPIC_PREFIX'):env.pop(key,None)
    for variant in ('off','on'):
        directory=output/'preflight'/('startup_'+variant);directory.mkdir(parents=True,exist_ok=False);(directory/'pose_graph').mkdir()
        setup_config(output,variant,directory)
        commands=dict(estimator=[str(output/'provenance/vins_node'),str(directory/'effective_config.yaml')],
            loop=[str(output/'provenance/loop_fusion_node'),str(directory/'effective_config.yaml')],
            recorder=['python3',str(output/'provenance/record_loop_benchmark.py'),str(directory),'/imu0',
                '--image-topic','/cam0/image_raw','--node-name','initialization_preflight_recorder'])
        processes={};handles=[];alive=False;ready=False
        try:
            for name,args in commands.items():
                stream=(directory/(name+'.log')).open('w');handles.append(stream)
                extra=dict(FW_LOOP_EVALUATION_DIR=str(directory),FW_LOOP_VINS_TOPIC_PREFIX='') if name=='loop' else {}
                processes[name]=subprocess.Popen(args,env={**env,**extra},stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            time.sleep(protocol['conditions']['startup_s'])
            alive=all(p.poll() is None for p in processes.values());ready=(directory/'recorder_ready').exists()
        finally:
            exits={name:stop(p) for name,p in processes.items()}
            for stream in handles:stream.close()
        case=dict(variant=variant,bag_replayed=False,alive_before_stop=alive,recorder_ready=ready,exits=exits,
            graph_snapshot_saved=(directory/'graph_final.csv').exists(),backend_diagnostic_created=(directory/'backend_frame.csv').exists())
        case['complete']=alive and ready and all(code==0 for code in exits.values()) and case['graph_snapshot_saved'] and case['backend_diagnostic_created']
        save(directory/'verification.json',case);cases.append(case)
        if not case['complete']:raise RuntimeError('no-bag startup preflight failed: '+variant)
    save(output/'preflight/startup_verification.json',dict(complete=all(c['complete'] for c in cases),cases=cases,
        estimator_sha256=sha(output/'provenance/vins_node'),loop_sha256=sha(output/'provenance/loop_fusion_node')))
    print(json.dumps(cases,ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();preflight(args.output.resolve())
