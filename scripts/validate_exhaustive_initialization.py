#!/usr/bin/env python3
"""All recorded off-reference retained windows; identical DRT-only / VI-BA input."""
import json
import os
from pathlib import Path
import subprocess
from collections import Counter

from euroc_initialization_metrics import sha,save,rows,ground_truth,initialization_score,stats

ROOT=Path(os.environ.get('VINS_WORKSPACE_ROOT',Path(__file__).resolve().parent.parent))

def validate_exhaustive(output):
    output=Path(output);protocol=json.loads((output/'plan.json').read_text());base=output/'exhaustive_windows';base.mkdir(exist_ok=True)
    binary=output/'provenance/replay_initialization';results=[];sequences=[]
    for job in protocol['jobs']:
        if job['variant']!='off':continue
        source=output/'runs'/job['key']/'initialization_windows'
        inputs=sorted(source.glob('*_features.csv'),key=lambda p:float(p.name[:-len('_features.csv')]))
        frames=rows(output/'runs'/job['key']/'backend_frame.csv')
        counts=Counter(r['segment'] for r in frames if r['accepted']=='1')
        expected_windows=sum(max(0,n-10) for n in counts.values())
        gt=ground_truth(ROOT/'data/ROS2/euroc'/job['gt']);config=output/'provenance/planned_configs'/(job['key']+'.yaml')
        binary_hash=sha(binary);config_hash=sha(config);data=[]
        for index,features in enumerate(inputs):
            stamp=features.name[:-len('_features.csv')];imu=source/(stamp+'_imu.csv')
            folder=base/job['sequence']/stamp;summary=folder/'summary.json'
            if summary.exists():result=json.loads(summary.read_text())
            else:
                folder.mkdir(parents=True,exist_ok=False)
                original_hash=dict(features=sha(features),imu=sha(imu))
                for name,path in (('features',features),('imu',imu)):(folder/('initialization_first_'+name+'.csv')).symlink_to(path.resolve())
                solutions=[]
                for refined,name in ((0,'drt_only'),(1,'vi_ba')):
                    prefix=folder/name
                    with (folder/(name+'.log')).open('w') as stream:
                        done=subprocess.run([str(binary),str(config),str(folder),str(prefix),str(refined)],
                            stdout=stream,stderr=subprocess.STDOUT,timeout=90)
                    if done.returncode:raise RuntimeError('exhaustive solver harness failure: '+str(prefix))
                    solution=rows(str(prefix)+'_result.csv')[0];solution.update(method=name)
                    states=rows(str(prefix)+'_states.csv')
                    for state in states:state.update(event='initializer',attempt='1',segment='0')
                    solution['score']=initialization_score(states,dict(attempt='1',segment='0'),gt) if states else None
                    solutions.append(solution)
                assert original_hash==dict(features=sha(features),imu=sha(imu)),'fixed input modified'
                result=dict(sequence=job['sequence'],window_time=float(stamp),source_sha256=original_hash,
                    binary_sha256=binary_hash,config_sha256=config_hash,solutions=solutions,gt_in_solver=False)
                if all(s.get('score') for s in solutions):
                    result['vi_ba_minus_drt_position_m']=solutions[1]['score']['ate_posyaw_rmse_m']-solutions[0]['score']['ate_posyaw_rmse_m']
                    result['vi_ba_minus_drt_rotation_deg']=solutions[1]['score']['rotation_posyaw_rmse_deg']-solutions[0]['score']['rotation_posyaw_rmse_deg']
                save(summary,result)
            data.append(result);results.append(result)
            if index%100==0:print('EXHAUSTIVE',job['sequence'],index+1,'/',len(inputs),flush=True)
        methods={}
        for name in ('drt_only','vi_ba'):
            all_solutions=[s for r in data for s in r['solutions'] if s['method']==name]
            accepted=[s for s in all_solutions if s['accepted']=='1'];scored=[s for s in all_solutions if s.get('score')]
            methods[name]=dict(windows=len(all_solutions),accepted=len(accepted),scored=len(scored),
                position_ate_m=stats([s['score']['ate_posyaw_rmse_m'] for s in scored]),
                rotation_rmse_deg=stats([s['score']['rotation_posyaw_rmse_deg'] for s in scored]),
                total_ms_all=stats([float(s['total_ms']) for s in all_solutions]),
                total_ms_accepted=stats([float(s['total_ms']) for s in accepted]),
                rejections=dict(Counter(s['stage']+'/'+s['reason'] for s in all_solutions if s['accepted']!='1')))
        paired=[r for r in data if 'vi_ba_minus_drt_position_m' in r]
        sequences.append(dict(sequence=job['sequence'],windows=len(inputs),expected_windows=expected_windows,
            capture_count_matches=len(inputs)==expected_windows,methods=methods,
            paired_scored=len(paired),position_improved=sum(r['vi_ba_minus_drt_position_m']<0 for r in paired),
            paired_position_m={name:stats([r['solutions'][index]['score']['ate_posyaw_rmse_m'] for r in paired])
                for index,name in enumerate(('drt_only','vi_ba'))},
            paired_delta_m=stats([r['vi_ba_minus_drt_position_m'] for r in paired])))
        save(base/job['sequence']/'metrics.json',sequences[-1])
    result=dict(complete=bool(sequences) and all(s['windows']>0 and s['capture_count_matches'] for s in sequences),sequences=sequences,
        total_windows=len(results),window_states=11,native_velocity_gt_available=False,
        reference_frontend='all retained windows captured before solve in new off/SfM runs; reflects original backend feature filtering',
        gt_in_solver=False,source_modified=False,no_retry=True,
        paper_equivalent=False,limitations=['five MH sequences only','11 states; paper size-10 exact interpretation unconfirmed',
            'native velocity GT unavailable','quality gate selection reported, not hidden','implementation/noise/weights/budgets differ from author'])
    save(base/'metrics.json',result);print('EXHAUSTIVE COMPLETE',len(results),flush=True)
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    validate_exhaustive(args.output)
