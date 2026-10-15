#!/usr/bin/env python3
"""DRT-only / VI-BA on IDENTICAL frozen features and IMU; GT used only after solving."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

from euroc_initialization_metrics import (sha,save,rows,ground_truth,initialization_score,stats)

ROOT=Path(os.environ.get('VINS_WORKSPACE_ROOT',Path(__file__).resolve().parent.parent))
OLD=ROOT/'results/structureless_initialization/20261014_euroc_mh_loop_on_single'

def validate(output,first_only=False):
    output=Path(output);protocol=json.loads((output/'plan.json').read_text());base=output/'fixed_windows';base.mkdir(exist_ok=True)
    binary=output/'provenance/replay_initialization'
    if not binary.is_file():raise ValueError('fixed replay executable missing')
    results=[]
    for job in protocol['jobs']:
        if job['variant']!='on':continue
        candidates=[('old_first',OLD/'runs'/job['key'],'first')]
        if not first_only:
            candidates +=[('new_off_accepted',output/'runs'/(job['sequence']+'__init_off'),'accepted'),
                         ('new_on_accepted',output/'runs'/job['key'],'accepted')]
        config=output/'provenance/planned_configs'/(job['key']+'.yaml')
        for origin,directory,kind in candidates:
            window=base/(job['sequence']+'__'+origin)
            if (window/'summary.json').exists():
                results.append(json.loads((window/'summary.json').read_text()));continue
            window.mkdir(exist_ok=False)
            source_files=[directory/('initialization_'+kind+'_'+suffix+'.csv') for suffix in ('features','imu')]
            if not all(f.exists() for f in source_files):
                result=dict(sequence=job['sequence'],origin=origin,status='MISSING_INPUT',solutions=[])
                save(window/'summary.json',result);results.append(result);continue
            for source,suffix in zip(source_files,('features','imu')):
                shutil.copyfile(source,window/('initialization_first_'+suffix+'.csv'))
            input_hash={str(f):sha(f) for f in source_files};vio=directory/'vio.csv'
            vio_hash=sha(vio) if vio.exists() else None
            solutions=[]
            for refined in (0,1):
                name='vi_ba' if refined else 'drt_only';prefix=window/name
                with (window/(name+'.log')).open('w') as stream:
                    completed=subprocess.run([str(binary),str(config),str(window),str(prefix),str(refined)],
                        stdout=stream,stderr=subprocess.STDOUT,timeout=90)
                if completed.returncode:raise RuntimeError('fixed window executable failed: '+str(prefix))
                solution=rows(str(prefix)+'_result.csv')[0];solution.update(method=name)
                states=rows(str(prefix)+'_states.csv')
                for state in states:state.update(event='initializer',attempt='1',segment='0')
                gt=ground_truth(ROOT/'data/ROS2/euroc'/job['gt'])
                solution['score']=initialization_score(states,dict(attempt='1',segment='0'),gt) if states else None
                solutions.append(solution)
            assert all(sha(Path(f))==h for f,h in input_hash.items()),'fixed source input modified'
            assert (sha(vio) if vio.exists() else None)==vio_hash,'replay modified original VIO output'
            result=dict(sequence=job['sequence'],origin=origin,status='COMPLETE',solutions=solutions,
                input_sha256=input_hash,binary_sha256=sha(binary),config_sha256=sha(config),
                source_output_unchanged=True,gt_in_solver=False)
            if all(s.get('score') for s in solutions):
                result['vi_ba_minus_drt_position_m']=solutions[1]['score']['ate_posyaw_rmse_m']-solutions[0]['score']['ate_posyaw_rmse_m']
                result['vi_ba_minus_drt_rotation_deg']=solutions[1]['score']['rotation_posyaw_rmse_deg']-solutions[0]['score']['rotation_posyaw_rmse_deg']
            save(window/'summary.json',result);results.append(result)
    summary=dict(windows=len(results),complete=sum(r['status']=='COMPLETE' for r in results),
        methods={m:dict(accepted=sum(s['accepted']=='1' for r in results for s in r['solutions'] if s['method']==m),
            attempted=sum(s['method']==m for r in results for s in r['solutions']),
            scored=sum(s.get('score') is not None for r in results for s in r['solutions'] if s['method']==m)) for m in ('drt_only','vi_ba')},
        paired_scored=sum('vi_ba_minus_drt_position_m' in r for r in results),
        vi_ba_position_improved=sum(r.get('vi_ba_minus_drt_position_m',0.)<0. for r in results),
        position_delta_m=stats([r['vi_ba_minus_drt_position_m'] for r in results if 'vi_ba_minus_drt_position_m' in r]),
        protocol='selected first / accepted windows only; NOT exhaustive paper protocol',
        first_only=first_only,no_gt_in_solver=True,no_source_or_vio_modified=True)
    save(base/'metrics.json',dict(summary=summary,windows=results));print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--first-only',action='store_true')
    args=parser.parse_args();validate(args.output,args.first_only)
