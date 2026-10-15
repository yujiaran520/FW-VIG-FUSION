#!/usr/bin/env python3
"""Read-only, five-way complete-trajectory and first-initialization report."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from euroc_initialization_metrics import (sha,save,rows,stats,numbers,common_score,interpolate,
    config_values,first_input_match,TRACE_GAP,clean)
from euroc_seed_audit_metrics import native_truth,score_states,STATE_KEYS
from report_euroc_initialization import record,first,write_csv,offline_html,fmt

COLORS=['#2878b5','#26936c','#e87524','#9b5bb5','#d44750']
plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False

def evaluate(gt,traces,start,end,velocity=False):
    value=common_score(gt[:,:8],traces,start,end)
    if value is None:return None
    if velocity:
        times=value['times'];rv,valid=interpolate(np.column_stack((gt[:,0],gt[:,8:11])),times,.02)
        for trace,score in zip(traces,value['scores']):
            if trace.shape[1]<11:continue
            ev,ok=interpolate(np.column_stack((trace[:,0],trace[:,8:11])),times,TRACE_GAP)
            mask=valid&ok
            if not mask.all():raise ValueError('velocity coverage differs from the evaluated pose grid')
            rotation=Rotation.from_euler('z',score['alignment']['yaw_rad'])
            score['velocity_norm_rmse_mps']=float(np.sqrt(np.mean((np.linalg.norm(ev,axis=1)-np.linalg.norm(rv,axis=1))**2)))
            score['velocity_vector_posyaw_rmse_mps']=float(np.sqrt(np.mean(np.sum((rotation.apply(ev)-rv)**2,axis=1))))
    return value

def native_initial_window(output,result,detail,gt):
    accepted=first(detail['events'],'initializer')
    if not accepted:return None
    directory=Path(result['run_dir'])
    selected=[r for r in rows(directory/'initialization_states.csv') if r['event']=='initializer' and
              r['attempt']==accepted['attempt'] and r['segment']==accepted['segment']]
    if not selected:return None
    gravity=config_values(directory/'effective_config.yaml')['g_norm']
    destination=output/'evaluations'/(result['key']+'_initial_states.csv');destination.parent.mkdir(exist_ok=True)
    with destination.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=STATE_KEYS);writer.writeheader()
        for row in selected:
            values={**row,'gx':0.,'gy':0.,'gz':gravity};writer.writerow({k:values[k] for k in STATE_KEYS})
    return score_states(destination,gt)

def score_summary(value):return value['scores'] if value else None

def compare_sequence(output,records,details,modes,gt):
    start=records[0]['bag_start'];end=start+records[0]['duration_s']
    result=dict(sequence=records[0]['sequence'],keys=[r['key'] for r in records],pairs_vs_sfm={})
    valid_config=not any(r.get('config_issues') for r in records)
    local=[d['local'] for d in details];online=[d['online'] for d in details]
    all_local=evaluate(gt,local,start,end,True) if valid_config else None
    all_online=evaluate(gt,online,start,end) if valid_config else None
    result['full_common_five_local']=score_summary(all_local)
    result['full_common_five_online_loop']=score_summary(all_online)
    if all(r['handoff_completed'] for r in records) and valid_config:
        t0=max(r['handoff_time'] for r in records)
        result['common10_start']=t0
        result['common10_five_local']=score_summary(evaluate(gt,local,t0,min(t0+10.,end),True))
    for index in range(1,len(records)):
        mode=records[index]['variant'];two=[records[0],records[index]]
        pair=dict(both_handoff=all(r['handoff_completed'] for r in two))
        if all(r['run_dir'] for r in two):pair.update(first_input_match([r['run_dir'] for r in two]))
        if not any(r.get('config_issues') for r in two):
            pair['full_local_scores']=score_summary(evaluate(gt,[local[0],local[index]],start,end,True))
            pair['full_online_loop_scores']=score_summary(evaluate(gt,[online[0],online[index]],start,end))
            if pair['both_handoff']:
                t0=max(r['handoff_time'] for r in two)
                pair['common10_local_scores']=score_summary(evaluate(gt,[local[0],local[index]],t0,min(t0+10,end),True))
            for field in ('full_local','full_online_loop','common10_local'):
                scores=pair.get(field+'_scores')
                if scores:pair[field+'_delta_vs_sfm_m']=scores[1]['ate_posyaw_rmse_m']-scores[0]['ate_posyaw_rmse_m']
        result['pairs_vs_sfm'][mode]=pair
    figure_sequence(output,records,details,modes,gt,all_local,all_online)
    result['figure']='figures/'+result['sequence']+'.png'
    return result

def figure_sequence(output,records,details,modes,gt,local,online):
    fig,axes=plt.subplots(3,2,figsize=(16,14),constrained_layout=True)
    xy,error,closed,waiting,timing,backend=axes.flat
    origin=records[0]['bag_start']
    for index,(r,d,color) in enumerate(zip(records,details,COLORS)):
        label=modes[r['variant']]['label']
        if local:
            p=local['aligned'][index];xy.plot(p[:,0],p[:,1],color=color,label=label,lw=.8)
            error.plot(local['times']-origin,local['residuals'][index],color=color,label=label,lw=.7)
        elif d['local'] is not None:
            individual=evaluate(gt,[d['local']],origin,origin+r['duration_s'])
            if individual:
                p=individual['aligned'][0];xy.plot(p[:,0],p[:,1],color=color,label=label+'（自身覆盖）',lw=.8)
        if online:closed.plot(online['times']-origin,online['residuals'][index],color=color,label=label,lw=.7)
        delay=r.get('handoff_delay_from_bag_s')
        if delay is not None:waiting.bar(index,delay,color=color)
        else:waiting.text(index,0,'未交接',ha='center',rotation=90,color=color)
        attempts=[e for e in d['events'] if e['event']=='initializer']
        if attempts:timing.plot(np.asarray(numbers(attempts,'image_time'))-origin,numbers(attempts,'elapsed_ms'),'.-',ms=2,lw=.7,color=color,label=label)
        if d['frames']:backend.plot(np.asarray(numbers(d['frames'],'image_time'))-origin,numbers(d['frames'],'frame_ms'),color=color,label=label,lw=.5)
    if local:
        p=local['reference'];xy.plot(p[:,0],p[:,1],'k--',label='EuRoC GT',lw=1.3)
    else:
        xy.text(.02,.98,'非五法共同覆盖，不能直接按图排名',transform=xy.transAxes,va='top')
        error.text(.05,.8,'无全部五法共同轨迹评分条件',transform=error.transAxes)
    if not online:closed.text(.05,.8,'无全部五法共同闭环轨迹评分条件',transform=closed.transAxes)
    xy.set(title='固定尺度posyaw局部轨迹',xlabel='X(m)',ylabel='Y(m)');xy.set_aspect('equal',adjustable='box')
    error.set(title='五法共同时间局部位置误差',xlabel='bag相对时间(s)',ylabel='m')
    closed.set(title='五法共同时间在线闭环位置误差（非初始化净收益）',xlabel='bag相对时间(s)',ylabel='m')
    waiting.set(title='首次后端交接等待（图像时间）',ylabel='s',xticks=range(5),xticklabels=[modes[r['variant']]['label'] for r in records])
    waiting.tick_params(axis='x',rotation=20)
    timing.set(title='全部初始化尝试函数耗时（含失败）',xlabel='bag相对时间(s)',ylabel='ms')
    backend.set(title='后端逐帧耗时（含初始化，不含前端）',xlabel='bag相对时间(s)',ylabel='ms')
    for ax in (error,closed,timing,backend):ax.set_yscale('symlog',linthresh=.01 if ax in (error,closed) else 1.)
    for ax in axes.flat:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    fig.suptitle(records[0]['sequence']+' | 五法各完整单次，回环均开，原噪声/标定\n'+
                 '；'.join(modes[r['variant']]['label']+': '+r['status'] for r in records),fontsize=12)
    fig.savefig(output/'figures'/(records[0]['sequence']+'.png'),dpi=145);plt.close(fig)

def overview(output,records,sequences,modes):
    fig,axes=plt.subplots(2,2,figsize=(16,11),constrained_layout=True)
    success,delay,ate,init=axes.flat;names=list(modes)
    for index,(name,color) in enumerate(zip(names,COLORS)):
        data=[r for r in records if r['variant']==name];offset=(index-2)*.16
        success.bar(np.arange(3)+offset,[sum(r.get(k,False) for r in data) for k in ('initializer_accepted','handoff_completed','finite10')],.15,color=color,label=modes[name]['label'])
        for si,sequence in enumerate(sequences):
            r=next(r for r in data if r['sequence']==sequence['sequence'])
            if r.get('handoff_delay_from_bag_s') is not None:delay.scatter(si+offset,r['handoff_delay_from_bag_s'],color=color)
            scores=sequence.get('full_common_five_local')
            if scores:ate.bar(si+offset,scores[index]['ate_posyaw_rmse_m'],.15,color=color)
            value=r.get('native_initial_window')
            if value:init.bar(si+offset,value['ate_posyaw_rmse_m'],.15,color=color)
    success.set(title='每方法分母5：失败/未初始化不剔除',xticks=range(3),xticklabels=['算法接受','后端交接','有限连续10s'],ylabel='序列数',ylim=(0,5.8));success.legend(fontsize=9)
    labels=[s['sequence'].split('_')[1] for s in sequences]
    for ax in (delay,ate,init):ax.set_xticks(range(5),labels);ax.set_xlabel('MH序列')
    delay.set(title='首次交接等待（缺点为未交接）',ylabel='s')
    ate.set(title='完整轨迹：五法共同时间局部位置ATE',ylabel='m')
    init.set(title='各自首次接受窗口位置误差（窗口不同，非同输入排名）',ylabel='m')
    for ax in axes.flat:ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'figures/overview.png',dpi=150);plt.close(fig)

def generate(output):
    output=Path(output);protocol=json.loads((output/'plan.json').read_text());modes=protocol['modes'];p=output/'provenance'
    (output/'figures').mkdir(exist_ok=True);records=[];details={};errors=[]
    gt_by_seq={seq:native_truth(p/'native_truth'/(seq+'.csv')) for seq in sorted({j['sequence'] for j in protocol['jobs']})}
    for job in protocol['jobs']:
        try:r,d=record(output,job,protocol)
        except Exception as error:
            errors.append(dict(key=job['key'],error=str(error)))
            r={**job,'status':'REPORT_INPUT_ERROR','run_dir':'','reason':str(error),'initializer_accepted':False,'handoff_completed':False,'finite10':False}
            d=dict(local=None,online=None,events=[],resources=[],frames=[])
        gt=gt_by_seq[job['sequence']];start=job['bag_start'];end=start+job['duration_s']
        try:r['native_initial_window']=native_initial_window(output,r,d,gt)
        except Exception as error:
            r['native_initial_window']=None;errors.append(dict(key=job['key'],stage='initial_window_score',error=str(error)))
        for key in ('local','online'):
            value=evaluate(gt,[d[key]],start,end,key=='local') if not r.get('config_issues') else None
            r['full_'+key+'_individual']=value['scores'][0] if value else None
        if r['run_dir']:
            diagnostics=rows(Path(r['run_dir'])/'initialization_diagnostics.csv')
            r['module_diagnostics_count']=len(diagnostics)
            for name in ('seed_ms','refinement_ms','total_ms','joint_passes','solver_iterations'):
                r['module_'+name]=stats(numbers(diagnostics,name))
            r['native_converged_attempts']=sum(row.get('native_converged')=='1' for row in diagnostics)
        records.append(r);details[r['key']]=d
    bykey={r['key']:r for r in records};sequences=[]
    for sequence in gt_by_seq:
        group=[next(r for r in records if r['sequence']==sequence and r['variant']==mode) for mode in modes]
        sequences.append(compare_sequence(output,group,[details[r['key']] for r in group],modes,gt_by_seq[sequence]))
    overview(output,records,sequences,modes)
    frozen_changes=[name for name,digest in json.loads((p/'sha256.json').read_text()).items() if sha(p/name)!=digest]
    from run_euroc_initialization import DATA
    input_changes=[name for name,digest in json.loads((p/'input_sha256.json').read_text()).items() if sha(DATA/name)!=digest]
    unfinished=[r['key'] for r in records if r['status'] in ('PENDING','RUNNING')]
    config_issues=[r['key'] for r in records if r.get('config_issues')]
    execution_failures=[r['key'] for r in records if not r.get('execution_complete',False)]
    verification=dict(complete=not (unfinished or frozen_changes or input_changes or errors or config_issues) and len(records)==25,
        data_complete=not unfinished and len(records)==25,all_processes_clean=not execution_failures,
        runs=len(records),expected=25,unfinished=unfinished,frozen_changes=frozen_changes,input_changes=input_changes,
        report_errors=errors,config_issues=config_issues,execution_failures=execution_failures,
        single_full_pass_per_sequence_method=True,no_solver_replay=True,no_parameter_tuning=True,
        unconditional_initial_candidate_accuracy_available=False,strict_paper_reproduction=False)
    summary={}
    for name in modes:
        data=[r for r in records if r['variant']==name]
        pair_data=[s['pairs_vs_sfm'][name] for s in sequences] if name!='sfm' else []
        comparable=[v['full_local_delta_vs_sfm_m'] for v in pair_data if v.get('full_local_delta_vs_sfm_m') is not None]
        summary[name]=dict(n=len(data),statuses=dict(Counter(r['status'] for r in data)),
            accepted=sum(r['initializer_accepted'] for r in data),handoff=sum(r['handoff_completed'] for r in data),
            finite10=sum(r['finite10'] for r in data),handoff_delay_s=stats([r['handoff_delay_from_bag_s'] for r in data if r.get('handoff_delay_from_bag_s') is not None]),
            paired_comparable_sequences=len(comparable),paired_local_improved=sum(v<0 for v in comparable))
    save(output/'metrics.json',dict(records=records,sequences=sequences,summary=summary))
    write_csv(output/'runs.csv',records);write_csv(output/'comparisons.csv',sequences)
    lines=['# 旋翼EuRoC MH：原SfM与四种新初始化模式完整单次对照','',
        f'25项计划，报告完整：**{verification["complete"]}**；全部进程正常：**{verification["all_processes_clean"]}**。',
        '每个序列/方法完整回放一次；同一已核验二进制、原标定/噪声、1.0×单目+IMU、GPU前端/CPU Ceres；回环全部开启，扑翼模块关闭。',
        '主指标为固定尺度posyaw；完整轨迹、初始化窗口、局部VIO、闭环在线输出分别列出。GT仅事后评分，无失败重跑、择优、SfM回退或额外穷举窗口。','',
        '## 1. 成功/等待（每方法分母均为5）','',
        '| 方法 | 接受/5 | 后端交接/5 | 连续有限10s/5 | 交接等待中位s | 对SfM局部ATE改善/可比序列 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,label in modes.items():
        r=summary[name];lines.append(f'| {label["label"]} | {r["accepted"]} | {r["handoff"]} | {r["finite10"]} | {fmt(r["handoff_delay_s"].get("median"))} | '+('—' if name=='sfm' else f'{r["paired_local_improved"]}/{r["paired_comparable_sequences"]}')+' |')
    lines+=['','![总览](figures/overview.png)','','## 2. 完整轨迹：同一序列全部五法共同网格','',
        '所有轨迹保留首个有限单调前缀。缺输出/无共同覆盖不填零。各自完整覆盖与逐法对SfM共同网格的结果另存CSV/metrics；共同覆盖率低时不能称完成整段精度认证。','',
        '| 序列 | 方法 | 局部位置ATE m | 局部绝对姿态RMSE ° | 局部RPE 1s/5s m | 速度模长/向量RMSE m/s | 在线闭环ATE m | 共同覆盖比例 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for seq in sequences:
        for index,name in enumerate(modes):
            local=(seq.get('full_common_five_local') or [{}]*5)[index];online=(seq.get('full_common_five_online_loop') or [{}]*5)[index]
            lines.append(f'| {seq["sequence"]} | {modes[name]["label"]} | {fmt(local.get("ate_posyaw_rmse_m"),4)} | {fmt(local.get("rotation_posyaw_rmse_deg"))} | {fmt(local.get("rpe_1s_rmse_m"),4)}/{fmt(local.get("rpe_5s_rmse_m"),4)} | {fmt(local.get("velocity_norm_rmse_mps"),4)}/{fmt(local.get("velocity_vector_posyaw_rmse_mps"),4)} | {fmt(online.get("ate_posyaw_rmse_m"),4)} | {fmt(local.get("reference_samples_fraction"))} |')
    lines+=['','## 3. 初始化指标：各自首次接受的后端求解前窗口','',
        '**窗口/接受时刻可能不同，下面不是同窗口精度排名，也不是全量有限候选平均。** 未接受项保留在上表分母，误差缺失不填0；拒绝原因与全部尝试耗时见runs.csv。',
        '在线接口只导出首次接受的完整状态；拒绝候选只有原因/耗时/部分代理。不能把下表当作无条件初始化精度优势证明。','',
        '| 序列 | 方法 | 状态 | 交接等待 图像/墙钟 s | 尝试数 | 累计初始化 ms | 窗口位置 m | 绝对姿态 ° | 速度模长 m/s |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for seq in sequences:
        for name in modes:
            r=bykey[next(k for k in seq['keys'] if bykey[k]['variant']==name)];i=r.get('native_initial_window') or {}
            lines.append(f'| {r["sequence"]} | {modes[name]["label"]} | {r["status"]} | {fmt(r.get("handoff_delay_from_bag_s"))}/{fmt(r.get("handoff_wall_from_received_image_s"))} | {r.get("attempts",0)} | {fmt(r.get("attempt_total_ms"))} | {fmt(i.get("ate_posyaw_rmse_m"),4)} | {fmt(i.get("rotation_posyaw_rmse_deg"))} | {fmt(i.get("velocity_norm_rmse_mps"),4)} |')
    lines+=['','## 4. 逐序列轨迹、误差与耗时','']
    for seq in sequences:lines+=['### '+seq['sequence'],'',f'![{seq["sequence"]}]({seq["figure"]})','']
    lines+=['## 5. 边界与留证','',
        '- 共同交接后10s、各自全覆盖、逐新法对SfM的共同网格、绝对/相对旋转、bias、分项时间、丢输入/尾部积压、进程资源与拒绝原因见metrics.json/runs.csv/comparisons.csv。',
        '- 后端接收到图像后的墙钟延迟不是采集到输出端到端延迟；种子时间/BA时间/整个尝试耗时不可混用。',
        '- 有限输出、Ceres收敛或工程接受不是物理正确认证；failureDetection仍禁用。原生EuRoC GT为融合参考，单次实验不能证明重复鲁棒性。',
        '- 回环轨迹不是初始化净收益；SE(3)仅诊断，不做尺度校正，不宣称论文表I严格复现。',
        '- [固定协议](provenance/euroc_initialization_modes_protocol.md)；[实现/预算/修正边界](provenance/vins/docs/structureless_initialization.md)；[完整指标](metrics.json)；[逐运行CSV](runs.csv)；[逐序列CSV](comparisons.csv)。',
        '- 没有新增扑翼运行，没有自动关机。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    missing=offline_html(output);verification['missing_report_links']=missing
    verification['complete']=verification['complete'] and not missing
    save(output/'verification.json',verification)
    save(output/'report_manifest.json',{str(f.relative_to(output)):sha(f) for f in [output/'report.md',output/'report.html',output/'metrics.json',output/'runs.csv',output/'comparisons.csv',output/'verification.json',*sorted((output/'figures').glob('*.png'))]})
    print(json.dumps(verification,ensure_ascii=False,indent=2),flush=True)
    return verification

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);generate(parser.parse_args().output.resolve())
