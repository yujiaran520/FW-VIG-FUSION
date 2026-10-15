#!/usr/bin/env python3
"""Read-only EuRoC first-start validation; never label it exhaustive paper reproduction."""
from collections import Counter
import html
import json
import os
from pathlib import Path
import re
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from euroc_initialization_metrics import (sha,save,clean,rows,numbers,stats,config_values,load_trace,ground_truth,
    common_score,initialization_score,first_input_match,coverage)

ROOT=Path(os.environ.get('VINS_WORKSPACE_ROOT',Path(__file__).resolve().parent.parent))
DATA=Path(os.environ.get('EUROC_DATA_ROOT',ROOT/'data/ROS2/euroc'))
LABELS=['原SfM（关）','无结构VI-BA（开）'];COLORS=['#2878b5','#e87524']
plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
PAPER_MH=[(.046,.027,.101,.031,67.95,36.73),(.039,.019,.128,.031,65.61,36.12),
    (.143,.132,.182,.033,57.96,34.69),(.179,.054,.173,.051,66.76,35.57),(.162,.057,.178,.030,63.65,34.77)]

def fmt(value,digits=3):return f'{value:.{digits}f}' if value is not None and np.isfinite(value) else '—'
def first(events,event):return next((r for r in events if r['event']==event and r['accepted']=='1'),None)
def select(data,start,end,key='image_time'):return [r for r in data if start<=float(r[key])<=end]

def record(output,job,protocol):
    file=output/'state'/(job['key']+'.json');state=json.loads(file.read_text()) if file.exists() else {'status':'PENDING','run_dir':''}
    result={**job,'status':state['status'],'run_dir':state.get('run_dir',''),'reason':state.get('reason',''),
        'initializer_accepted':False,'handoff_completed':False,'finite10':False}
    detail=dict(local=None,online=None,events=[],resources=[],frames=[])
    if not result['run_dir']:return result,detail
    directory=Path(result['run_dir']);info=json.loads((directory/'run_info.json').read_text())
    result.update({k:info.get(k) for k in ('execution_complete','bag_exit','estimator_exit','loop_exit','recorder_exit',
        'playback_wall_s','started_at','finished_at')})
    planned=output/'provenance/planned_configs'/(job['key']+'.yaml')
    actual=directory/'effective_config.yaml';issues=[]
    if sha(planned)!=sha(actual):issues.append('effective config differs from pre-playback plan')
    if info.get('conditions')!=protocol['conditions']:issues.append('conditions')
    for node in ('estimator','loop'):
        if info.get(node+'_sha256')!=protocol[node+'_sha256']:issues.append(node+'_binary')
    if info.get('rviz_started') or not info.get('loop_started'):issues.append('process_conditions')
    for key in ('cam0_calib','cam1_calib'):
        name=config_values(actual)[key]
        if sha(directory/name)!=sha(output/'provenance/config'/name):issues.append(key)
    result['config_issues']=issues
    local,local_audit=load_trace(directory/'vio.csv',True);online,online_audit=load_trace(directory/'corrected_online.csv')
    result.update(local_trace_audit=local_audit,online_trace_audit=online_audit)
    events=rows(directory/'initialization_events.csv');attempts=[r for r in events if r['event']=='initializer']
    accepted=first(events,'initializer');handoff=first(events,'handoff')
    result.update(initializer_accepted=accepted is not None,handoff_completed=handoff is not None,attempts=len(attempts),
        attempts_ms=stats(numbers(attempts,'elapsed_ms')),accepted_ms=stats(numbers([r for r in attempts if r['accepted']=='1'],'elapsed_ms')),
        rejected_ms=stats(numbers([r for r in attempts if r['accepted']=='0'],'elapsed_ms')),attempt_total_ms=sum(numbers(attempts,'elapsed_ms')),
        reject_reasons=dict(Counter(r['reason'] for r in attempts if r['accepted']=='0')),
        handoff_ms=stats(numbers([r for r in events if r['event']=='handoff'],'elapsed_ms')))
    arrivals=rows(directory/'arrivals.csv');images=[r for r in arrivals if r['stream']=='image']
    result.update(input_images_received=len(images),input_images_expected=job['image_count'],
        recorder_input_missing_proxy=job['image_count']-len(images),input_imu_received=sum(r['stream']=='imu' for r in arrivals))
    for event,label in ((accepted,'initializer'),(handoff,'handoff')):
        result[label+'_time']=float(event['image_time']) if event else None
        result[label+'_delay_from_bag_s']=float(event['image_time'])-job['bag_start'] if event else None
        result[label+'_wall_from_received_image_s']=float(event['monotonic_s'])-float(images[0]['monotonic_s']) if event and images else None
    frames=rows(directory/'backend_frame.csv');resources=[r for r in rows(directory/'resources.csv') if r['phase']=='playback']
    if images and frames:result['unprocessed_input_tail_s']=max(0.,float(images[-1]['image_time'])-float(frames[-1]['image_time']))
    result['restart_segments']=max([int(r['segment']) for r in frames],default=0)
    for key in ('estimator_cpu_pct','loop_cpu_pct','total_cpu_pct','estimator_rss_mib','loop_rss_mib','total_rss_mib','recorder_cpu_pct','bag_cpu_pct'):
        result[key]=stats(numbers(resources,key))
    tegra=(directory/'tegra.log').read_text(errors='replace') if (directory/'tegra.log').exists() else ''
    result['board_gpu_pct']=stats([float(v) for v in re.findall(r'\bGR3D_FREQ\s+(\d+(?:\.\d+)?)%',tegra)])
    loops=rows(directory/'loop_events.csv');connections=[r for r in loops if r['accepted']=='1'];optimizations=rows(directory/'loop_optimizations.csv')
    result.update(loop_keyframes=len(loops),loop_candidates=sum(int(r['candidate_index'])>=0 for r in loops),
        loop_connections=len(connections),graph_optimizations=len(optimizations),
        first_loop_time=float(connections[0]['image_time']) if connections else None,
        loop_frame_ms=stats(numbers(rows(directory/'loop_frame.csv'),'frame_ms')),
        loop_solver_ms=stats(numbers(optimizations,'solver_ms')),graph_unusable=sum(r['usable']!='1' for r in optimizations))
    gt=ground_truth(DATA/job['gt'])
    result['gt_start']=float(gt[0,0]);result['gt_end']=float(gt[-1,0])
    if accepted:result['initial_window']=initialization_score(rows(directory/'initialization_states.csv'),accepted,gt)
    if handoff:
        t0=float(handoff['image_time']);t1=t0+10.;post=select(frames,t0,t1)
        result['own10_coverage']=coverage(local,t0,t1)
        result['finite10']=result['own10_coverage']['finite10'] and handoff.get('finite_states')=='1' and all(r['segment']==handoff['segment'] for r in post)
        for key in ('frame_ms','imu_backlog_s','feature_queue'):result['post10_'+key]=stats(numbers(post,key))
        score=common_score(gt,[local],t0,t1)
        result['own10_local_score']=score['scores'][0] if score else None
        result['loops_in_own10']=sum(t0<=float(r['image_time'])<=t1 for r in connections)
        result['handoff_state_proxies']={k:float(handoff[k]) for k in ('g_norm','newest_speed_mps','newest_ba_norm','newest_bg_norm')}
    detail.update(local=local,online=online,events=events,resources=resources,frames=frames)
    return result,detail

def pair(output,records,details):
    off,on=records;seq=off['sequence'];gt=ground_truth(DATA/off['gt']);four=[details[0]['local'],details[1]['local'],details[0]['online'],details[1]['online']]
    result=dict(sequence=seq,keys=[r['key'] for r in records],both_handoff=all(r['handoff_completed'] for r in records))
    if all(r['run_dir'] for r in records):result.update(first_input_match([r['run_dir'] for r in records]))
    else:result['first_attempt_inputs_equal']=False
    start=off['bag_start'];end=start+off['duration_s'];full=None;short=None;local_full=None
    if not any(r.get('config_issues') for r in records):
        full=common_score(gt,four,start,end);local_full=common_score(gt,four[:2],start,end)
        if result['both_handoff']:
            t0=max(r['handoff_time'] for r in records);t1=min(t0+10.,end)
            short=common_score(gt,four,t0,t1)
            result.update(common10_start=t0,common10_end=t1,loops_in_common10=[sum(t0<=float(r['image_time'])<=t1 and r['accepted']=='1'
                for r in rows(Path(record['run_dir'])/'loop_events.csv')) for record in records])
    for evaluation,label in ((full,'full_fourway'),(short,'common10_fourway'),(local_full,'full_local_pair')):
        if evaluation:
            scores=evaluation['scores'];result[label+'_scores']=scores
            result[label+'_local_delta_m']=scores[1]['ate_posyaw_rmse_m']-scores[0]['ate_posyaw_rmse_m']
            if len(scores)==4:result[label+'_online_delta_m']=scores[3]['ate_posyaw_rmse_m']-scores[2]['ate_posyaw_rmse_m']
    figure(output,result,records,details,gt,full,short)
    return result

def figure(output,result,records,details,gt,full,short):
    fig,axes=plt.subplots(3,2,figsize=(16,13),constrained_layout=True);xy,error,zoom,timing,cpu,backend=axes.flat
    styles=[(LABELS[0]+'局部',COLORS[0],'-'),(LABELS[1]+'局部',COLORS[1],'-'),
        (LABELS[0]+'闭环在线',COLORS[0],'--'),(LABELS[1]+'闭环在线',COLORS[1],'--')]
    if full:
        ref=full['reference'];xy.plot(ref[:,0],ref[:,1],'k-',lw=2,label='EuRoC GT')
        for aligned,residual,(label,color,style) in zip(full['aligned'],full['residuals'],styles):
            xy.plot(aligned[:,0],aligned[:,1],color=color,ls=style,label=label,lw=1.)
            error.plot(full['times']-records[0]['bag_start'],residual,color=color,ls=style,label=label,lw=.8)
    else:
        xy.text(.05,.9,'无四条轨迹共同评分条件\n失败/无输出不填零ATE',transform=xy.transAxes)
    if short:
        for residual,(label,color,style) in zip(short['residuals'],styles):zoom.plot(short['times']-result['common10_start'],residual,color=color,ls=style,label=label)
    else:zoom.text(.05,.9,'没有共同初始化后10s评分条件',transform=zoom.transAxes)
    for record,detail,label,color in zip(records,details,LABELS,COLORS):
        attempts=[r for r in detail['events'] if r['event']=='initializer']
        if attempts:timing.plot(np.asarray(numbers(attempts,'image_time'))-record['bag_start'],numbers(attempts,'elapsed_ms'),'.-',color=color,label=label,ms=2,lw=.8)
        resource=[r for r in detail['resources'] if r.get('total_cpu_pct') not in (None,'')]
        if resource:
            origin=float(resource[0]['monotonic_s']);cpu.plot(np.asarray(numbers(resource,'monotonic_s'))-origin,numbers(resource,'total_cpu_pct'),color=color,label=label,lw=.8)
        frames=detail['frames']
        if frames:backend.plot(np.asarray(numbers(frames,'image_time'))-record['bag_start'],numbers(frames,'frame_ms'),color=color,label=label,lw=.7)
    xy.set(title='全段共同时间posyaw轨迹（无尺度/倾斜校正）',xlabel='X(m)',ylabel='Y(m)');xy.set_aspect('equal',adjustable='box')
    error.set(title='全段共同时间位置误差',xlabel='bag相对图像时间(s)',ylabel='m');error.set_yscale('symlog',linthresh=.01)
    zoom.set(title='较晚交接后的共同10s位置误差',xlabel='共同窗口时间(s)',ylabel='m')
    timing.set(title='逐次初始化函数耗时（含该算法自身诊断）',xlabel='bag相对图像时间(s)',ylabel='ms');timing.set_yscale('symlog',linthresh=1)
    cpu.set(title='VIO＋回环进程CPU采样（非模块净资源）',xlabel='资源首采样起墙钟(s)',ylabel='CPU(%)')
    backend.set(title='后端逐帧耗时（含初始化/发布，不含前端）',xlabel='bag相对图像时间(s)',ylabel='ms');backend.set_yscale('symlog',linthresh=10)
    for ax in axes.flat:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    fig.suptitle(result['sequence']+' | 两组回环开，初始化0/1，1.0×、OpenCV GPU、单目＋IMU\n'+
        '关 '+records[0]['status']+' / 开 '+records[1]['status']+'；不是论文穷举窗口结果',fontsize=14)
    name=result['sequence']+'.png';fig.savefig(output/'figures'/name,dpi=150);plt.close(fig);result['figure']='figures/'+name

def overview(output,records,pairs):
    fig,axes=plt.subplots(2,2,figsize=(15,10),constrained_layout=True);success,delay,ate,cost=axes.flat
    keys=['initializer_accepted','handoff_completed','finite10']
    for v,label,color,offset in zip(('off','on'),LABELS,COLORS,(-.18,.18)):
        data=[r for r in records if r['variant']==v and r['available']]
        success.bar(np.arange(3)+offset,[sum(r[k] for r in data) for k in keys],.35,label=label,color=color)
        for index,r in enumerate(data):
            if r.get('handoff_delay_from_bag_s') is not None:delay.scatter(index+offset,r['handoff_delay_from_bag_s'],color=color,label=label if index==0 else None)
        cost.bar(np.arange(len(data))+offset,[r.get('attempts_ms',{}).get('p95',np.nan) for r in data],.35,label=label,color=color)
    scored=[p for p in pairs if p.get('full_fourway_scores')]
    for i,label,color in zip((0,1,2,3),(LABELS[0]+'局部',LABELS[1]+'局部',LABELS[0]+'闭环在线',LABELS[1]+'闭环在线'),('#2878b5','#e87524','#669fca','#eda877')):
        ate.bar(np.arange(len(scored))+(i-1.5)*.2,[p['full_fourway_scores'][i]['ate_posyaw_rmse_m'] for p in scored],.19,label=label,color=color)
    success.set(xticks=np.arange(3),xticklabels=['算法接受','首次后端交接','连续有限10s'],ylabel='次数',title='全部可运行项为分母：有限输出不是物理正确')
    seqs=[r['sequence'].replace('MH_','') for r in records if r['variant']=='off']
    delay.set(xticks=np.arange(len(seqs)),xticklabels=seqs,ylabel='秒',title='首次交接距固定bag起点的等待；缺点为未交接')
    cost.set(xticks=np.arange(len(seqs)),xticklabels=seqs,ylabel='ms',title='逐次初始化p95：每条完整运行单次')
    ate.set(xticks=np.arange(len(scored)),xticklabels=[p['sequence'].replace('MH_','') for p in scored],ylabel='m',title='全段四轨迹共同时间posyaw位置ATE（不是表I）')
    for ax in axes.flat:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    fig.savefig(output/'figures/overview.png',dpi=155);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,7),constrained_layout=True)
    delta=[p['full_fourway_local_delta_m'] for p in scored];ax.barh(np.arange(len(scored)),delta,color=['#26936c' if v<0 else '#cf593e' for v in delta])
    ax.set_yticks(np.arange(len(scored)),[p['sequence'] for p in scored]);ax.axvline(0,color='black',lw=.8)
    ax.set_xscale('symlog',linthresh=.001);ax.set(title='全段局部VIO逐对ATE差：负值改善、正值变差',xlabel='开−关位置ATE RMSE(m)，对称对数坐标');ax.grid(axis='x',alpha=.2)
    for i,v in enumerate(delta):ax.annotate(f'{v:+.4f}',(v,i),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center')
    ax.margins(x=.25);fig.savefig(output/'figures/paired_delta.png',dpi=150);plt.close(fig)

def write_csv(path,records):
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for r in records:writer.writerow({k:json.dumps(clean(v),ensure_ascii=False,allow_nan=False) if isinstance(v,(list,dict)) else clean(v) for k,v in r.items()})

def offline_html(output):
    lines=(output/'report.md').read_text().splitlines();body=[];table=False
    def inline(s):
        s=html.escape(s)
        s=re.sub(r'`([^`]+)`',r'<code>\1</code>',s)
        s=re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',s)
        return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',s)
    for line in lines:
        if table and not line.startswith('|'):body.append('</tbody></table></div>');table=False
        if line.startswith('|'):
            cells=[c.strip() for c in line.strip('|').split('|')]
            if not table:body.append('<div class="table"><table><thead><tr>'+''.join('<th>'+inline(c)+'</th>' for c in cells)+'</tr></thead><tbody>');table=True
            elif not all(re.fullmatch(r'[-:]+',c) for c in cells):body.append('<tr>'+''.join('<td>'+inline(c)+'</td>' for c in cells)+'</tr>')
        elif line.startswith('#'):
            n=len(line)-len(line.lstrip('#'));body.append(f'<h{n}>'+inline(line[n:].strip())+f'</h{n}>')
        elif line.startswith('!['):
            match=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',line)
            if match:body.append('<figure><img src="'+html.escape(match[2])+'" alt="'+html.escape(match[1])+'"><figcaption>'+html.escape(match[1])+'</figcaption></figure>')
        elif line.strip():body.append('<p>'+inline(line)+'</p>')
    if table:body.append('</tbody></table></div>')
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>EuRoC Hall无结构初始化对照</title><style>body{font:16px/1.7 sans-serif;max-width:1450px;margin:auto;padding:24px;color:#263238}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ddd;padding:8px;text-align:left}th{background:#edf3f8}.table{overflow-x:auto}code{background:#eee;padding:2px}figcaption{color:#555}</style><body>'+''.join(body)+'</body></html>'
    (output/'report.html').write_text(document)
    return sorted({link for link in re.findall(r'(?:href|src)="([^"]+)"',document) if not (output/link).is_file()})

def generate(output):
    output=Path(output);protocol=json.loads((output/'plan.json').read_text());records=[];details={};pairs=[]
    controls=protocol['conditions'];mode=controls.get('initialization_options',{})
    ported=controls.get('initialization_backend')=='burhan_viba_port'
    selected=('DRT-L' if mode.get('drt_mode',0)==0 else 'DRT-T')+('＋第三方VI-BA修正移植' if mode.get('refine',1) else '（无VI-BA）')
    LABELS[1]=(selected+'（开）') if ported else '无结构VI-BA（开）'
    (output/'figures').mkdir(exist_ok=True)
    for job in protocol['jobs']:
        r,d=record(output,job,protocol);records.append(r);details[r['key']]=d
    bykey={r['key']:r for r in records}
    for index in range(0,len(protocol['jobs']),2):
        jobs=sorted(protocol['jobs'][index:index+2],key=lambda j:j['variant']);two=[bykey[j['key']] for j in jobs]
        pairs.append(pair(output,two,[details[r['key']] for r in two]))
    overview(output,records,pairs)
    summary={}
    for variant in ('off','on'):
        data=[r for r in records if r['available'] and r['variant']==variant]
        summary[variant]=dict(n=len(data),statuses=dict(Counter(r['status'] for r in data)),
            accepted=sum(r['initializer_accepted'] for r in data),handoff=sum(r['handoff_completed'] for r in data),finite10=sum(r['finite10'] for r in data),
            handoff_wait_s=stats([r['handoff_delay_from_bag_s'] for r in data if r.get('handoff_delay_from_bag_s') is not None]),
            initialization_attempt_p95_ms=stats([r.get('attempts_ms',{}).get('p95',np.nan) for r in data]),
            loop_connections=sum(r.get('loop_connections',0) for r in data),graph_optimizations=sum(r.get('graph_optimizations',0) for r in data),
            deadline_success={str(s):sum(r.get('handoff_delay_from_bag_s') is not None and r['handoff_delay_from_bag_s']<=s for r in data) for s in (5,10,20,30,60)},
            wall_deadline_success={str(s):sum(r.get('handoff_wall_from_received_image_s') is not None and r['handoff_wall_from_received_image_s']<=s for r in data) for s in (5,10,20,30,60)})
    for field in ('full_fourway','common10_fourway','full_local_pair'):
        chosen=[p for p in pairs if field+'_scores' in p];delta=[p[field+'_local_delta_m'] for p in chosen]
        summary[field]=dict(n=len(chosen),local_improved=sum(d<0 for d in delta),local_delta_m=stats(delta),
            local_off_m=stats([p[field+'_scores'][0]['ate_posyaw_rmse_m'] for p in chosen]),local_on_m=stats([p[field+'_scores'][1]['ate_posyaw_rmse_m'] for p in chosen]))
    summary['first_input_equal_pairs']=sum(p['first_attempt_inputs_equal'] for p in pairs)
    summary['strict_paper_reproduction']='NOT_ESTABLISHED: five MH only; 11-state/window interpretation, native velocity and author implementation/budgets not matched'
    save(output/'metrics.json',dict(summary=summary,records=records,pairs=pairs,conditions=protocol['conditions'],scoring=protocol['scoring']))
    write_csv(output/'runs.csv',records);write_csv(output/'pairs.csv',pairs)
    expected=json.loads((output/'provenance/sha256.json').read_text());changed=[n for n,h in expected.items() if sha(output/'provenance'/n)!=h]
    if (output/'provenance/plan.json').exists() and sha(output/'plan.json')!=sha(output/'provenance/plan.json'):changed.append('external plan.json')
    inputs=json.loads((output/'provenance/input_sha256.json').read_text());input_changes=[n for n,h in inputs.items() if sha(DATA/n)!=h]
    unfinished=[r['key'] for r in records if r['status'] in ('PENDING','RUNNING')];audit=[r['key'] for r in records if r.get('config_issues')]
    verification=dict(complete=not unfinished and not changed and not input_changes and not audit,
        unfinished=unfinished,frozen_changes=changed,input_changes=input_changes,config_issues=audit,
        statuses=dict(Counter(r['status'] for r in records)),expected_available=protocol['expected_available'],
        actual_available=sum(r['available'] for r in records),retries=0,strict_paper_reproduction=False,
        figure_count=len(list((output/'figures').glob('*.png'))))
    verification['complete'] &=verification['actual_available']==verification['expected_available']
    a,b=summary['off'],summary['on'];full=summary['full_fourway'];short=summary['common10_fourway']
    lines=['# EuRoC Machine Hall：无结构初始化0/1工程对照','',
        f'初始化实现：{selected if ported else "冻结历史实现，见provenance源码/配置"}；参数以冻结配置为准，不复用其他实现的精度结论。','',
        '## 结果与复现判定','',
        f'- 执行/留证完整性：`{verification["complete"]}`；计划{len(records)}条，状态`{verification["statuses"]}`，不重跑、不调参、不回退。',
        f'- 初始化交接：关 {a["handoff"]}/{a["n"]}，开 {b["handoff"]}/{b["n"]}；连续有限10s输出 {a["finite10"]}/{a["n"]} 与 {b["finite10"]}/{b["n"]}。成功表示交接，不认证物理精度。',
        f'- 已交接样本距bag起点等待中位：关 {fmt(a["handoff_wait_s"].get("median"))}s，开 {fmt(b["handoff_wait_s"].get("median"))}s；10s数据时间内交接 {a["deadline_success"]["10"]}/{a["n"]} 与 {b["deadline_success"]["10"]}/{b["n"]}。',
        f'- 全段共同时间局部VIO posyaw ATE中位：关 {fmt(full["local_off_m"].get("median"))}m，开 {fmt(full["local_on_m"].get("median"))}m；ATE变小 {full["local_improved"]}/{full["n"]}，逐对开−关中位 {fmt(full["local_delta_m"].get("median"))}m。',
        f'- 交接后共同10s局部ATE变小 {short["local_improved"]}/{short["n"]}；本参数档初始化逐次p95跨序列中位 {fmt(a["initialization_attempt_p95_ms"].get("median"))}/{fmt(b["initialization_attempt_p95_ms"].get("median"))}ms。',
        f'- 两组均启动回环，几何验收连接关/开 {a["loop_connections"]}/{b["loop_connections"]}，图优化 {a["graph_optimizations"]}/{b["graph_optimizations"]}；开启进程不等于发生有效闭环，亦不能把局部与在线误差混作初始化指标。',
        '- **论文表I严格复现：尚未完成。** 实时测试为从头单次运行；新修正档另加全序列固定11状态窗口离线评测，结果单独列出。不能以整段ATE下降或一次首成功窗口误差相近宣布论文复现成功。','',
        '## 论文口径核对','',
        '- 论文第VI节与表I使用左相机、VINS-Mono共同前端/关键帧选择，穷举初始化窗口、posyaw平移＋偏航对齐，不修正尺度；统计窗口位置ATE、姿态ATE、速度模长RMSE和平均求解时间。',
        '- 论文没有报告闭环开关；初始化窗口精度不依赖后续闭环。本轮按用户要求两组均开启闭环，同时单独导出首次后端求解前状态、局部VIO与在线闭环轨迹。',
        '- 论文45.7%位置ATE降低是相对DRT-l、全部11条EuRoC平均；本轮只对原SfM/无结构VI-BA，只有5条MH，不能套用该预期降幅。',
        '- [当前实现与参数依据](provenance/vins/docs/structureless_initialization.md)：bias步长触发准确重积分，绝对bias/残差/几何质量门槛保留；历史版本以其冻结源码和报告为准。',
        ('- 本轮采用第三方修正移植：全部有效共视帧对、Log-IMU、固定重力，已修正流形/Jacobian并保持VINS协方差/验收；不是未经修改的第三方原入口或作者官方代码。' if ported else '- 冻结历史独立实现含复合帧对权重、白化、bias线性化和工程验收差异；不是作者完整源码。')+' WINDOW_SIZE=10包含11状态；论文size=10精确状态数尚未独立确认。',
        '- 本轮保留当前Euroc配置freq=10Hz的后端发送频率，原相机20Hz仍用于前端；论文没有完整报告同一调度实现，不能假定窗口跨度、噪声权重或预算完全一致。',
        '- 本地TUM GT提供位置与四元数，不含原生速度、bias；未报告论文速度RMSE，未使用差分速度冒充真值。GT按EuRoC标准IMU位姿解释，当前TUM缺原始导出元数据，坐标语义未通过原生state CSV再次核验。','',
        '## 固定实验与评分边界','',
        '- 1.0×、无RViz、cam0+IMU0、OpenCV CUDA前端/CPU Ceres，扑翼预积分0；回环两组都1、GPU BRIEF/匹配两组都0，空图启动。只有初始化开关变化。保留原Euroc配置/相机标定/噪声/freq/后端预算。',
        f'- 本批参数档：`{protocol["conditions"].get("profile","default")}`；gyro/联合迭代、预算与重线性化次数见[冻结参数](provenance/runtime_profile.json)。质量门槛不按GT放宽；bias步长仅触发重积分，不作为绝对bias拒绝。',
        '- 6s启动、bag延迟3s、全量回放、15s排空。原压缩bag软链接只读，在本轮目录解压；只移除本轮生成的cache，不修改原数据。失败/未初始化进入成功率分母，指标空缺不填0。',
        '- 第一接受窗口在第一次后端求解前评分，至少4有效GT点、0.3s跨度；不同组首次窗口可能不相同，静止/短XY跨度时偏航配准弱并标记。此值不是沿序列平均穷举ATE。',
        '- 主要位置指标posyaw，仅Z轴旋转和平移、固定尺度；同一变换用于SO(3)姿态误差。SE(3)仅诊断，不消除主指标中的重力倾斜误差。GT gap<=0.02s、VIO gap<=0.25s，不跨缺口插值。',
        '- 全段局部/闭环四条轨迹使用相同有效20Hz参考网格；额外给局部两组共同评分覆盖。较晚首次交接到+10s作短时共同评分；早初始化组已积累更长后端历史，不是相同初态实验。1s/5s RPE终点不越窗口且排除内部缺口。',
        f'- 首次尝试特征与完整预积分IMU一致 {summary["first_input_equal_pairs"]}/{len(pairs)}；不证明后续输入/剔除/边缘化一致。记录器输入缺帧只是接收覆盖代理，不等于估计器真实丢帧。',
        '- 只保留第一个有限单调输出前缀，遇坏行/重启截断，不跳过。95%连续有限10s仅指输出可用，不指物理准确；failureDetection仍禁用。CPU/RSS与板级GPU为采样代理，接收回调延迟不是端到端延迟。','',
        '## 总览','', '![初始化、全段ATE与计算效率](figures/overview.png)','',
        '![全段共同时间局部VIO配对ATE差值](figures/paired_delta.png)','',
        '## 初始化成功率与计算效率','',
        '| 序列 | 模块 | 状态 | 尝试数 | 交接等待s | 累计初始化ms | 逐次p95 ms | 连续有限10s | 后10s后端p95 ms | VIO+回环CPU均值% | VIO+回环RSS峰值MiB | 几何闭环/图优化 |',
        '|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|']
    for r in records:
        lines.append(f'| {r["sequence"]} | {r["variant"]} | {r["status"]} | {r.get("attempts",0)} | '+
            ' | '.join(fmt(v) for v in (r.get('handoff_delay_from_bag_s'),r.get('attempt_total_ms'),r.get('attempts_ms',{}).get('p95')))+
            f' | {r["finite10"]} | '+ ' | '.join(fmt(v) for v in (r.get('post10_frame_ms',{}).get('p95'),r.get('total_cpu_pct',{}).get('mean'),r.get('total_rss_mib',{}).get('max')))+
            f' | {r.get("loop_connections",0)}/{r.get("graph_optimizations",0)} |')
    lines+=['','## 首次接受窗口：闭环前初始化状态（不是穷举平均）','',
        '| 序列 | 模块 | 初始化窗口GT点数/状态数 | 跨度s | 位置posyaw ATE m | 姿态误差RMSE deg | 弱偏航配准 |',
        '|---|---|---|---:|---:|---:|---|']
    for r in records:
        w=r.get('initial_window') or {}
        lines.append(f'| {r["sequence"]} | {r["variant"]} | {w.get("n",0)}/{w.get("total_window_states",0)} | {fmt(w.get("span_s"))} | '+
            f'{fmt(w.get("ate_posyaw_rmse_m"))} | {fmt(w.get("rotation_posyaw_rmse_deg"))} | {w.get("alignment",{}).get("weak_yaw_fit","—")} |')
    lines+=['','## 共同时间位置ATE：局部与在线闭环分开','',
        '| 序列 | 窗口 | 共同点数 | 关局部m | 开局部m | 关闭环在线m | 开闭环在线m | 局部开−关m |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for p in pairs:
        for field,label in (('full_fourway','全段'),('common10_fourway','共同10s')):
            scores=p.get(field+'_scores',[{}, {}, {}, {}])
            lines.append(f'| {p["sequence"]} | {label} | {scores[0].get("n",0)} | '+
                ' | '.join(fmt(s.get('ate_posyaw_rmse_m')) for s in scores)+' | '+fmt(p.get(field+'_local_delta_m'))+' |')
    lines+=['','## 论文表I的MH数值（仅作背景，不能直接与本轮首次窗口比较）','',
        '| 序列 | VINS-Mono/Ours位置ATE m | VINS-Mono/Ours姿态ATE deg | VINS-Mono/Ours平均求解ms |',
        '|---|---|---|---|']
    for p,values in zip(pairs,PAPER_MH):lines.append('| '+p['sequence']+' | '+' | '.join(fmt(values[i])+'/'+fmt(values[i+1]) for i in (0,2,4))+' |')
    lines+=['','## 逐序列图表','']
    for p in pairs:lines+=['### '+p['sequence'],'',f'![{p["sequence"]}轨迹、误差、耗时与资源]({p["figure"]})','']
    exhaustive=output/'exhaustive_windows/metrics.json'
    if exhaustive.exists():
        exhaustive_data=json.loads(exhaustive.read_text());summary['exhaustive_windows']=exhaustive_data
        save(output/'metrics.json',dict(summary=summary,records=records,pairs=pairs,conditions=protocol['conditions'],scoring=protocol['scoring']))
        verification['exhaustive_complete']=exhaustive_data['complete'];verification['complete'] &=exhaustive_data['complete']
        seq_data=exhaustive_data['sequences'];fig,axes=plt.subplots(2,2,figsize=(15,11),constrained_layout=True)
        positions,angles,availability,solve=axes.flat;x=np.arange(len(seq_data));labels=[s['sequence'].replace('MH_','') for s in seq_data]
        for index,name,label,color,offset in zip((0,1),('drt_only','vi_ba'),('修正DRT-only','无结构VI-BA'),COLORS,(-.18,.18)):
            positions.bar(x+offset,[s['paired_position_m'][name].get('mean',np.nan) for s in seq_data],.35,label=label,color=color)
            angles.bar(x+offset,[s['methods'][name]['rotation_rmse_deg'].get('mean',np.nan) for s in seq_data],.35,label=label+'各自可评分样本',color=color)
            availability.bar(x+offset,[s['methods'][name]['accepted']/s['windows'] if s['windows'] else 0. for s in seq_data],.35,label=label,color=color)
            solve.bar(x+offset,[s['methods'][name]['total_ms_accepted'].get('mean',np.nan) for s in seq_data],.35,label=label+'接受样本',color=color)
        positions.plot(x,[values[1] for values in PAPER_MH[:len(seq_data)]],'ko--',label='论文Ours（非同窗口/实现，背景）')
        positions.set(title='全序列固定同输入：共同接受窗口位置ATE均值',ylabel='m');angles.set(title='窗口姿态RMSE均值：样本集合可不同，见表',ylabel='deg')
        availability.set(title='所有保留窗口接受率（不隐藏失败）',ylabel='比例');solve.set(title='接受窗口函数总耗时均值（不同于Xeon论文时间）',ylabel='ms')
        for ax in axes.flat:ax.set_xticks(x,labels);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
        fig.savefig(output/'figures/exhaustive_windows.png',dpi=150);plt.close(fig)
        verification['figure_count']=len(list((output/'figures').glob('*.png')))
        lines+=['## 全序列固定窗口：更接近论文的初始化状态评估','',
            f'- 已处理 {exhaustive_data["total_windows"]} 个原SfM参考运行的保留滑窗，每个输入分别单次运行修正DRT-only与VI-BA，无GT参与求解、不选择较好解、不失败重跑。',
            '- 两组实时回放均采集窗口；离线以新off组求解前的特征/IMU窗口作为共同参考，所以**两种离线方法输入严格一致**。保留帧选择和特征剔除来自原后端，不等同于独立作者前端。',
            '- 每窗固定11状态、posyaw位置ATE和同一变换下的SO(3)姿态RMSE，各序列取窗口指标算术均值；主位置比较使用共同接受且GT可评分窗口。另报各自接受数/误差和全部拒绝原因，显式保留选择偏差。',
            '- 仅5条MH、未确认论文size=10口径、没有原生速度GT、数值权重/预算和硬件不同。比首启动轨迹更接近论文指标，但仍不能称完整严格复现或承诺达到所有论文数值。',
            '| 序列 | 全部窗口 | DRT/VI-BA接受 | 各自GT评分数 | 共同评分数 | DRT共同位置均值m | VI-BA共同位置均值m | 论文Ours位置均值m（背景） | 逐窗改善数 | 逐窗差中位m |',
            '|---|---:|---|---|---:|---:|---:|---:|---:|---:|']
        for s,paper in zip(seq_data,PAPER_MH):
            d=s['methods']['drt_only'];v=s['methods']['vi_ba']
            lines.append(f'| {s["sequence"]} | {s["windows"]} | {d["accepted"]}/{v["accepted"]} | {d["scored"]}/{v["scored"]} | {s["paired_scored"]} | '+
                f'{fmt(s["paired_position_m"]["drt_only"].get("mean"))} | {fmt(s["paired_position_m"]["vi_ba"].get("mean"))} | {paper[1]:.3f} | '+
                f'{s["position_improved"]} | {fmt(s["paired_delta_m"].get("median"))} |')
        lines+=['','![固定同输入全序列初始化窗口评估](figures/exhaustive_windows.png)','',
            '[全序列窗口指标与完整拒绝原因](exhaustive_windows/metrics.json)。原始每窗口输入软链接与求解/状态CSV在exhaustive_windows/，不改输入或实时轨迹。','']
    fixed=output/'fixed_windows/metrics.json'
    if fixed.exists():
        windows=json.loads(fixed.read_text());summary['fixed_windows']=windows['summary']
        save(output/'metrics.json',dict(summary=summary,records=records,pairs=pairs,conditions=protocol['conditions'],scoring=protocol['scoring']))
        ws=windows['summary']
        lines+=['## 固定相同输入窗口：DRT-only与VI-BA辅助消融','',
            '- 本节求解只读同一特征/完整IMU输入，不用GT初始化或选解。历史首次窗口和新批次两组首接受窗口全部保留，不是全序列穷举；接受样本选择偏差仍存在。',
            f'- 窗口 {ws["complete"]}/{ws["windows"]} 完成；DRT-only/VI-BA接受 {ws["methods"]["drt_only"]["accepted"]}/{ws["methods"]["vi_ba"]["accepted"]}；共同GT可评分窗口 {ws["paired_scored"]}，VI-BA位置ATE下降 {ws["vi_ba_position_improved"]}，逐对开−关中位 {fmt(ws["position_delta_m"].get("median"))}m。',
            '- 未成功或GT覆盖不足不填0误差。仅接受后的状态评分；不能把未接受候选的缺失当零ATE，也不能把首接受窗口当表I平均。',
            '| 序列 | 输入来源 | DRT-only阶段/原因 | VI-BA阶段/原因 | DRT位置ATE m | VI-BA位置ATE m | VI-BA−DRT m |',
            '|---|---|---|---|---:|---:|---:|']
        for window in windows['windows']:
            if len(window['solutions'])!=2:
                lines.append(f'| {window["sequence"]} | {window["origin"]} | {window["status"]} | — | — | — | — |');continue
            x,y=window['solutions'];xs=x.get('score') or {};ys=y.get('score') or {}
            lines.append(f'| {window["sequence"]} | {window["origin"]} | {x["stage"]}/{x["reason"]} | {y["stage"]}/{y["reason"]} | '+
                f'{fmt(xs.get("ate_posyaw_rmse_m"))} | {fmt(ys.get("ate_posyaw_rmse_m"))} | {fmt(window.get("vi_ba_minus_drt_position_m"))} |')
        lines+=['','[固定窗口原始结果](fixed_windows/metrics.json)。新参数档解法与公开DRT-l仍有鲁棒核/残差/白化/帧对选择差异，不能仅凭局部匹配数值宣布逐行复现。','']
    lines+=['## 留证与下一步','',
        '- [metrics.json](metrics.json)、[runs.csv](runs.csv)、[pairs.csv](pairs.csv)、[plan.json](plan.json)、[verification.json](verification.json)。',
        '- [预注册协议](provenance/euroc_initialization_protocol.md)、[论文全文](provenance/paper.pdf)、[冻结SHA256](provenance/sha256.json)。',
        '- runs/保留全部配置、接受/拒绝理由、初始状态/特征/IMU、局部与在线轨迹、终态图、进程与资源日志。provenance/冻结源码、参数、二进制、脚本和输入校验。',
        '- 严格论文复现还需确认作者的窗口帧数/前端与状态定义，补齐原生速度GT并核对噪声与预算。已有同输入全序列离线结果可检验优化效果，但不得把首成功或闭环后整段ATE冒充表I。']
    save(output/'verification.json',verification)
    (output/'report.md').write_text('\n'.join(lines)+'\n');verification['missing_report_links']=offline_html(output)
    verification['complete'] &=not verification['missing_report_links'];save(output/'verification.json',verification)
    print(json.dumps(clean(dict(verification=verification,summary=summary)),ensure_ascii=False,indent=2),flush=True)
    return verification
