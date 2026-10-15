#!/usr/bin/env python3
"""Start VIO and optional loop_fusion from one staged configuration; no bag/RViz."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import cv2
from merge_runtime_config import merge_config_text

ROOT = Path(__file__).resolve().parent.parent

def stage_config(config, output, overlay=None):
    config=config.resolve();output=output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be new or empty; existing results are never overwritten')
    output.mkdir(parents=True,exist_ok=True)
    text=config.read_text()
    if overlay: text=merge_config_text(text,overlay.read_text())
    storage=cv2.FileStorage(text,cv2.FILE_STORAGE_READ|cv2.FILE_STORAGE_MEMORY)
    if not storage.isOpened():raise ValueError('Cannot read configuration')
    enabled_node=storage.getNode('loop_closure_enabled')
    if not enabled_node.empty() and not (enabled_node.isInt() or enabled_node.isReal()):
        raise ValueError('loop_closure_enabled must be numeric 0/1')
    enabled=1. if enabled_node.empty() else enabled_node.real()
    if enabled not in (0.,1.):raise ValueError('loop_closure_enabled must be 0/1')
    replacements={'output_path':str(output),'pose_graph_save_path':str(output/'pose_graph')}
    for key in ('cam0_calib','cam1_calib','loop_vocabulary_file','loop_brief_pattern_file'):
        node=storage.getNode(key)
        if node.empty():continue
        value=node.string()
        if not value:continue # Empty loop resource means package-installed asset.
        path=Path(value)
        if not path.is_absolute():path=config.parent/path
        if key.startswith('cam') or enabled:
            if not path.is_file():raise ValueError('Missing resource: '+str(path))
        replacements[key]=str(path.resolve())
    storage.release()
    for key,value in replacements.items():
        text,count=re.subn(r'^'+key+r':[^\n]*',lambda _:key+': '+json.dumps(value),text,flags=re.M)
        if count!=1:raise ValueError('Missing/duplicate key: '+key)
    (output/'pose_graph').mkdir()
    destination=output/'effective_config.yaml';destination.write_text(text)
    return destination,bool(enabled)

def stop(process):
    if process.poll() is not None:return
    os.killpg(process.pid,signal.SIGINT)
    try:process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=3)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--override',type=Path,default=os.environ.get('VINS_CONFIG_OVERRIDE'))
    parser.add_argument('--vins-binary',type=Path,default=os.environ.get('VINS_NODE_BINARY',ROOT/'install/vins/lib/vins/vins_node'))
    parser.add_argument('--loop-binary',type=Path,default=os.environ.get('LOOP_NODE_BINARY',ROOT/'install/loop_fusion/lib/loop_fusion/loop_fusion_node'))
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    config,enabled=stage_config(args.config,args.output,args.override)
    commands={'vins':[str(args.vins_binary.resolve()),str(config)]}
    if enabled:commands['loop']=[str(args.loop_binary.resolve()),str(config)]
    print(json.dumps(commands,ensure_ascii=False,indent=2),flush=True)
    if args.dry_run:return 0
    for command in commands.values():
        if not os.access(command[0],os.X_OK):raise ValueError('Node not executable: '+command[0])
    processes=[];logs=[]
    try:
        for name,command in commands.items():
            log=(args.output/(name+'.log')).open('w');logs.append(log)
            processes.append(subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        while all(process.poll() is None for process in processes):time.sleep(.2)
        # Unexpected clean exit also stops the other node instead of leaving a partial system.
        print('A node exited; stopping the remaining node. See logs in '+str(args.output),flush=True)
        return 1
    except KeyboardInterrupt:return 0
    finally:
        for process in reversed(processes):stop(process)
        for log in logs:log.close()

if __name__=='__main__':raise SystemExit(main())
