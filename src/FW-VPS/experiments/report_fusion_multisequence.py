#!/usr/bin/env python3
"""Offline Chinese report, figures and CSV for frozen V0.3 FGI fusion runs."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np

from fusion_metrics import (accuracy,anchored_truth,fusion_counts,jsonlines,pooled_accuracy,
                            rigid_shape,timing,trajectory)
from run_fusion_multisequence import ANCHORS,SEQUENCES,digest,save


def analyze(run,spec,anchor_source):
    if not (run/'runtime_completion.json').exists():
        return dict(sequence=spec['sequence'],runtime_completed=False,fusion_effective=False,
            accuracy=None,failure='Runtime did not complete; inspect failure.json and worker.log'),None
    completion = json.loads((run/'runtime_completion.json').read_text())
    if completion['state']!='completed':
        raise ValueError('Unrecognized runtime completion')
    protocol = json.loads((run/'protocol.json').read_text())
    arrays = {}; records = {}
    for name in ('raw','vio','ukf_vio','ground','vps','fused'):
        arrays[name],records[name] = trajectory(run/'trajectories'/f'{name}.csv')
    attempts = jsonlines(run/'vps_attempts.jsonl')
    diagnostics = jsonlines(run/'trajectories/diagnostics.jsonl')
    alignment = jsonlines(run/'trajectories/alignment.jsonl')
    counts = fusion_counts(diagnostics,alignment,arrays)
    # Every corrected VPS input must have one UKF consumption or explicit rejection.
    seen = sum(x['count'] for x in counts['ukf_events'] if x['measurement_type']==2)
    if seen!=len(records['vps']):
        raise ValueError(f'{spec["sequence"]}: corrected VPS inputs and UKF events disagree')
    if len(records['ground'])!=sum(x['result']=='accepted_ground_point' for x in attempts):
        raise ValueError('VPS published fixes differ from diagnostic accepted count')
    truth_file = Path(spec['truth_path'])
    if digest(truth_file)!=anchor_source['sources']['truth']['sha256']:
        raise ValueError('Official truth checksum changed')
    truth = np.loadtxt(truth_file)
    local_truth = anchored_truth(truth,anchor_source['anchor'],protocol['map'])
    origin = spec['origin_ns']/1e9; start,end = origin+spec['start_s'],origin+spec['end_s']
    metric,series = accuracy(arrays['vio'],arrays['fused'],local_truth,start,end)
    shape,shape_series = rigid_shape(arrays['raw'],truth,start,end)
    clocks = timing(run,origin,start,end,attempts,arrays,records)
    lock_s = counts['lock']['stamp']-origin if counts['lock'] else None
    runtime_ok = bool(clocks['effective_clock_rate']>=.98 and clocks['output_age_s']['raw'] and
        clocks['output_age_s']['raw']['p95']<=.5 and clocks['vps_processing_ms']['p95']<=1000)
    fused_age = clocks['output_age_s']['fused']
    summary = dict(sequence=spec['sequence'],runtime_completed=True,height_m=spec['height_m'],
        nominal_speed_m_s=spec['nominal_speed_m_s'],duration_s=spec['duration_s'],
        cruise_start_s=spec['start_s'],cruise_end_s=spec['end_s'],**counts,lock_bag_s=lock_s,
        lock_latency_from_cruise_start_s=lock_s-spec['start_s'] if lock_s is not None else None,
        trajectory_rows={k:len(v) for k,v in records.items()},unique_epochs={k:len(v) for k,v in arrays.items()},
        vps_attempts=len(attempts),vps_results=dict(Counter(r['result'] for r in attempts)),
        confirmation_fraction=len(records['ground'])/len(attempts),accuracy=metric,raw_vins_shape_ate=shape,timing=clocks,
        soft_1x_pipeline_supported=runtime_ok,
        soft_1x_fusion_supported=bool(runtime_ok and fused_age and fused_age['p95']<=1.5) if counts['fusion_effective'] else None,
        hard_realtime_certified=False,anchor=anchor_source['anchor'],truth_sha256=digest(truth_file))
    if len(records['vps']) and counts['vps_bootstrap']+counts['vps_updates_accepted']+counts['vps_late_rejected']+counts['vps_innovation_rejected']!=len(records['vps']):
        summary['other_ukf_vps_events_present'] = True
    return summary,dict(arrays=arrays,local_truth=local_truth,series=series,shape_series=shape_series,
        attempts=attempts,diagnostics=diagnostics,origin=origin,start=start,end=end)


def graphics(directory,summaries,payloads):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    face = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(face)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=face).get_name(),
        'axes.unicode_minus':False,'font.size':10,'axes.grid':True,'grid.alpha':.23})
    colors = {'vio':'#3477B9','fused':'#DF7726','truth':'#202C35'}
    plots = []
    def finish(fig,name):
        for extension in ('png','pdf'):
            path = directory/(name+'.'+extension)
            fig.savefig(path,dpi=190,bbox_inches='tight')
        plt.close(fig); plots.append(name)
    by = {s['sequence']:s for s in summaries}
    for name in SEQUENCES:
        s = by[name]; p = payloads[name]
        if p is None:
            continue
        origin = p['origin']; fig,axes = plt.subplots(1,3,figsize=(18,5.5),constrained_layout=True)
        a = axes[0]; use = (p['local_truth'][:,0]>=p['start'])&(p['local_truth'][:,0]<p['end'])
        if s['locked']:
            a.plot(*p['local_truth'][use,1:3].T,color=colors['truth'],lw=1.8,label='官方参考（独立单点锚定）')
            for key,label in [('vio','同次VINS（运行时对齐）'),('fused','UKF融合')]:
                if len(p['arrays'][key]):
                    a.plot(*p['arrays'][key][:,1:3].T,color=colors[key],lw=1.1,label=label)
            a.set_title('地图坐标轨迹：不另拟合真值')
        elif p['shape_series'] is not None:
            _,gt,raw = p['shape_series']
            a.plot(*gt.T,color=colors['truth'],label='官方相对参考')
            a.plot(*raw.T,color=colors['vio'],label='VINS离线SE(2)形状对齐')
            a.set_title('未锁定：仅展示VINS形状，非融合轨迹',color='#B32930')
        a.set_aspect('equal',adjustable='datalim'); a.set_xlabel('东向 / m'); a.set_ylabel('北向 / m'); a.legend(fontsize=8)
        series = p['series']
        if series is not None:
            for key,label in [('vio','VINS'),('fused','UKF融合')]:
                axes[1].plot(series['t']-origin,np.linalg.norm(series[key]-series['gt'],axis=1),color=colors[key],lw=1,label=label)
            axes[1].legend()
        else:
            axes[1].text(.5,.5,'无可评分共同融合窗口\nN/A ≠ 误差为零',ha='center',va='center',transform=axes[1].transAxes,color='#B32930')
        axes[1].set_title('共同时间窗水平绝对误差'); axes[1].set_xlabel('bag偏移 / s'); axes[1].set_ylabel('m')
        attempts = p['attempts']
        axes[2].plot([r['stamp']-origin for r in attempts],[r['processing_ms'] for r in attempts],lw=.9,color='#8055A4')
        axes[2].axhline(1000,color='#B32930',ls='--',label='1Hz周期 1000ms'); axes[2].legend()
        axes[2].set_title('VPS计算耗时：900ms为软预算'); axes[2].set_xlabel('bag偏移 / s'); axes[2].set_ylabel('ms')
        fig.suptitle(f'V0.3 · {name}｜{s["height_m"]}m / {s["nominal_speed_m_s"]}m/s｜融合{"生效" if s["fusion_effective"] else "未生效"}')
        finish(fig,f'{name}_轨迹误差与耗时')

    for group,label,names in [('高度组','固定标称2m/s，比较40／60／80m',['40_2','60_2','80_2']),
                             ('速度组','固定标称60m，比较2／3／4m/s',['60_2','60_3','60_4'])]:
        fig,axes = plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
        x = np.arange(len(names)); width = .34
        for ax,metric,title in [(axes[0],'absolute','水平绝对误差 RMSE'),(axes[1],'1.0','1s相对位移误差 RMSE'),(axes[2],'10.0','10s相对位移误差 RMSE')]:
            for j,(key,caption) in enumerate([('vio','VINS'),('fused','UKF融合')]):
                values = []
                for name in names:
                    m = by[name].get('accuracy')
                    value = None if m is None else (m.get(key) if metric=='absolute' else m['relative_displacement_errors'].get(metric,{}).get(key))
                    values.append(value['rmse_m'] if value else np.nan)
                bars = ax.bar(x+(j-.5)*width,values,width,color=colors[key],label=caption)
                for bar,value in zip(bars,values):
                    if np.isfinite(value):
                        ax.annotate(f'{value:.2f}',(bar.get_x()+bar.get_width()/2,value),ha='center',va='bottom',fontsize=9)
            for i,name in enumerate(names):
                if by[name].get('accuracy') is None:
                    ax.text(i,.04,'N/A\n未融合',ha='center',transform=ax.get_xaxis_transform(),color='#B32930')
            ax.set_xticks(x,names); ax.set_title(title); ax.set_ylabel('m'); ax.legend()
            ax.margins(y=.2)
        fig.suptitle(f'{group}｜{label}｜同航次VINS对照；不同航次不是纯变量因果消融')
        finish(fig,group+'_精度对照')

    names = list(SEQUENCES); x = np.arange(len(names)); width = .25
    fig,axes = plt.subplots(1,3,figsize=(18,5.3),constrained_layout=True)
    for j,(key,label,color) in enumerate([('ground','VPS地表确认','#7196CD'),('vps','补偿后位置','#51A693')]):
        axes[0].bar(x+(j-1)*width,[by[n].get('trajectory_rows',{}).get(key,0) for n in names],width,label=label,color=color)
    axes[0].bar(x+width,[by[n].get('vps_updates_accepted',0) for n in names],width,label='UKF接受更新（不含初始化）',color=colors['fused'])
    axes[0].set_title('融合链路：确认不等于融合更新'); axes[0].set_ylabel('次数'); axes[0].legend(fontsize=8)
    values = [by[n].get('lock_latency_from_cruise_start_s') for n in names]
    axes[1].bar(x,[v if v is not None else np.nan for v in values],color='#8055A4')
    for i,v in enumerate(values):
        axes[1].text(i,v+1 if v is not None else .05,f'{v:.1f}s' if v is not None else '未锁定',ha='center',color='#B32930' if v is None else '#202C35')
    axes[1].set_title('巡航窗口开始至坐标对齐锁定'); axes[1].set_ylabel('s')
    values = [100*by[n]['accuracy']['reference_epoch_coverage'] if by[n].get('accuracy') else np.nan for n in names]
    axes[2].bar(x,values,color='#51A693'); axes[2].set_ylim(0,110)
    for i,v in enumerate(values):
        axes[2].text(i,v+2 if np.isfinite(v) else 3,f'{v:.1f}%' if np.isfinite(v) else 'N/A',ha='center')
    axes[2].set_title('可评分共同窗口覆盖率'); axes[2].set_ylabel('巡航参考时刻百分比')
    for ax in axes:
        ax.set_xticks(x,names)
    finish(fig,'融合链路与覆盖率')

    fig,axes = plt.subplots(1,3,figsize=(18,5.2),constrained_layout=True)
    axes[0].bar(x,[by[n].get('timing',{}).get('effective_clock_rate',np.nan) for n in names],color='#51A693')
    axes[0].axhline(1,color='#202C35',ls='--'); axes[0].set_ylim(0,1.12); axes[0].set_title('实际播放时钟倍率'); axes[0].set_ylabel('×')
    for j,key in enumerate(('p50','p95','maximum')):
        values = [by[n].get('timing',{}).get('vps_processing_ms',{}).get(key,np.nan) for n in names]
        axes[1].bar(x+(j-1)*width,values,width,label=key,color=['#A1B8DB','#647EBD','#8055A4'][j])
    axes[1].axhline(1000,color='#B32930',ls='--'); axes[1].set_title('VPS计算耗时分布'); axes[1].set_ylabel('ms'); axes[1].legend()
    for j,(key,label) in enumerate([('raw','VINS'),('ground','VPS'),('fused','UKF融合')]):
        values = []
        for name in names:
            a = by[name].get('timing',{}).get('output_age_s',{}).get(key)
            values.append(a['p95'] if a else np.nan)
        axes[2].bar(x+(j-1)*width,values,width,label=label,color=['#3477B9','#8055A4','#DF7726'][j])
    axes[2].set_title('输出采集年龄P95（含默认UKF 1s等待）'); axes[2].set_ylabel('s'); axes[2].legend()
    for ax in axes:
        ax.set_xticks(x,names)
    finish(fig,'实时性与输出延迟')

    fig,axes = plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
    for j,(key,label,color) in enumerate([('vps_updates_accepted','接受','#51A693'),('vps_innovation_rejected','创新拒绝','#DF7726'),('vps_late_rejected','迟到拒绝','#B32930')]):
        axes[0].bar(x+(j-1)*width,[by[n].get(key,0) for n in names],width,label=label,color=color)
    axes[0].set_title('UKF实际VPS更新与拒绝'); axes[0].set_ylabel('次数'); axes[0].legend()
    axes[1].bar(x,[by[n].get('timing',{}).get('process_tree_peak_rss_mib',np.nan) for n in names],color='#8055A4')
    axes[1].set_title('进程树RSS峰值：共享页可能重复计数'); axes[1].set_ylabel('MiB，不等于独占显存')
    for ax in axes:
        ax.set_xticks(x,names)
    finish(fig,'更新门控与内存')

    fig,axes = plt.subplots(5,1,figsize=(16,12),sharex=False,constrained_layout=True)
    for ax,name in zip(axes,SEQUENCES):
        p = payloads[name]; s = by[name]
        if p is None:
            ax.text(.5,.5,'运行失败，保留证据',ha='center',transform=ax.transAxes); continue
        origin = p['origin']
        attempts = p['attempts']
        ax.scatter([r['stamp']-origin for r in attempts],[.8]*len(attempts),s=3,c='#AEB8C9',label='尝试')
        for key,y,color,label in [('accepted_ground_point',1.,'#3477B9','VPS确认')]:
            values = [r['stamp']-origin for r in attempts if r['result']==key]
            ax.scatter(values,[y]*len(values),s=11,c=color,label=label)
        for result,y,color,label in [('accepted',1.2,'#51A693','UKF接受VPS'),('innovation_rejected',1.4,'#DF7726','创新拒绝'),('late_rejected',1.6,'#B32930','迟到拒绝')]:
            values = [r['stamp']-origin for r in p['diagnostics'] if r['source']=='ukf' and r.get('measurement_type')==2 and r['result']==result]
            ax.scatter(values,[y]*len(values),s=15,c=color,label=label)
        if s.get('lock_bag_s') is not None:
            ax.axvline(s['lock_bag_s'],ls='--',c='#8055A4',label='对齐锁定')
        ax.set_xlim(s['cruise_start_s'],s['cruise_end_s']); ax.set_ylim(.65,1.8); ax.set_yticks([])
        ax.set_title(name+'｜巡航 '+str(s['cruise_start_s'])+'–'+str(s['cruise_end_s'])+'s',loc='left')
        ax.legend(loc='upper right',ncol=6,fontsize=8); ax.set_xlabel('bag偏移 / s')
    finish(fig,'五序列确认与融合时间线')
    return plots


def number(value,decimals=3):
    return 'N/A' if value is None else f'{value:.{decimals}f}'


def report(directory):
    import csv
    protocol = json.loads((directory/'study_protocol.json').read_text())
    anchors = json.loads(ANCHORS.read_text())['sequences']
    out = directory/'analysis'; out.mkdir(exist_ok=False)
    summaries = []; payloads = {}
    for name in SEQUENCES:
        s,p = analyze(directory/'runs'/name,protocol['sequences'][name],anchors[name])
        summaries.append(s); payloads[name] = p
        save(out/(name+'_metrics.json'),s)
    groups = {key:dict(sequences=names,accuracy=pooled_accuracy([s for s in summaries if s['sequence'] in names]))
              for key,names in protocol['groups'].items()}
    good = [s for s in summaries if s.get('accuracy')]
    conclusion = dict(runtime_completed=sum(s['runtime_completed'] for s in summaries),
        fusion_effective=sum(s['fusion_effective'] for s in summaries),
        absolute_rmse_improved=sum(s['accuracy']['rmse_change_percent'] is not None and s['accuracy']['rmse_change_percent']<0 for s in good),
        scorable_sequences=len(good),soft_1x_fusion_supported=sum(s.get('soft_1x_fusion_supported') is True for s in summaries))
    save(out/'metrics.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),summary=conclusion,sequences=summaries,groups=groups,
        pooled_successful_only=pooled_accuracy(summaries),repetitions_per_sequence=1))
    fields = ['sequence','runtime_completed','fusion_effective','height_m','speed_m_s','cruise_start_s','cruise_end_s','lock_bag_s',
        'vps_attempts','vps_confirmed','corrected_vps','ukf_vps_updates','innovation_rejected','late_rejected',
        'common_samples','coverage_percent','vio_rmse_m','fused_rmse_m','rmse_change_percent',
        'vio_rpe1_m','fused_rpe1_m','vio_rpe10_m','fused_rpe10_m','clock_rate','vps_compute_p95_ms',
        'vps_over_1000ms','vins_age_p95_s','fused_age_p95_s','rss_peak_mib']
    with (out/'五序列融合指标.csv').open('x',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for s in summaries:
            a = s.get('accuracy'); t = s.get('timing',{}); ages = t.get('output_age_s',{}); rpe = a['relative_displacement_errors'] if a else {}
            writer.writerow(dict(sequence=s['sequence'],runtime_completed=s['runtime_completed'],fusion_effective=s['fusion_effective'],
                height_m=s.get('height_m'),speed_m_s=s.get('nominal_speed_m_s'),cruise_start_s=s.get('cruise_start_s'),cruise_end_s=s.get('cruise_end_s'),
                lock_bag_s=s.get('lock_bag_s'),vps_attempts=s.get('vps_attempts'),vps_confirmed=s.get('trajectory_rows',{}).get('ground'),
                corrected_vps=s.get('trajectory_rows',{}).get('vps'),ukf_vps_updates=s.get('vps_updates_accepted'),innovation_rejected=s.get('vps_innovation_rejected'),
                late_rejected=s.get('vps_late_rejected'),common_samples=a['samples'] if a else None,
                coverage_percent=a['reference_epoch_coverage']*100 if a else None,vio_rmse_m=a['vio']['rmse_m'] if a else None,
                fused_rmse_m=a['fused']['rmse_m'] if a else None,rmse_change_percent=a['rmse_change_percent'] if a else None,
                vio_rpe1_m=rpe.get('1.0',{}).get('vio',{}).get('rmse_m'),fused_rpe1_m=rpe.get('1.0',{}).get('fused',{}).get('rmse_m'),
                vio_rpe10_m=rpe.get('10.0',{}).get('vio',{}).get('rmse_m'),fused_rpe10_m=rpe.get('10.0',{}).get('fused',{}).get('rmse_m'),
                clock_rate=t.get('effective_clock_rate'),vps_compute_p95_ms=t.get('vps_processing_ms',{}).get('p95'),
                vps_over_1000ms=t.get('vps_over_1000ms'),vins_age_p95_s=(ages.get('raw') or {}).get('p95'),
                fused_age_p95_s=(ages.get('fused') or {}).get('p95'),rss_peak_mib=t.get('process_tree_peak_rss_mib')))
    plots = graphics(out,summaries,payloads)
    text = ['# V0.3：FGI五序列深度VPS／VINS／UKF融合分析报告','',
        '## 结论',f'- 完整运行 **{conclusion["runtime_completed"]}/5**；实际融合生效 **{conclusion["fusion_effective"]}/5**；有共同评分窗口 **{conclusion["scorable_sequences"]}/5**。',
        f'- 在可评分序列中，水平绝对误差RMSE降低 **{conclusion["absolute_rmse_improved"]}/{conclusion["scorable_sequences"]}**；其余可能持平或变差，不能概称全部改善。',
        f'- 达到本文“基本1×融合”观测口径 **{conclusion["soft_1x_fusion_supported"]}/5**；这不是硬实时认证或飞控可用性保证。','',
        '## 1. 固定实验设置与公平性',
        '- 所有五条已下载FGI均重新完整回放一次，串行执行；不拿旧60_2成功结果填充本批次。',
        '- VINS：1.0×、关闭RViz2／GUI、原OpenCV CUDA单目＋IMU、关闭闭环与扑翼预积分／无结构初始化改进，原标定与16Hz后端不变。',
        '- VPS：SuperPoint＋LightGlue / ONNX Runtime CUDA，唯一朝向／尺度／精确缓存策略；默认900ms软预算、3假设、20独立内点、30%内点率、连续两次曝光确认。',
        '- UKF：20Hz、1s重排等待、3s超时、VIO只融合速度，VPS融合水平位置，保持默认创新门控与协方差。',
        '- 唯一序列适配是bag／时间原点、此前固定巡航窗口、40／60／80m标称高度先验；不是根据结果调整高度或门槛。标称高度不是在线AGL估计。',
        '- 运行时仅回放左图与IMU，不发布GNSS。所有运行节点退出后才做真值离线评估；坐标对齐只使用VINS／VPS运动，不以真值救活对齐。',
        '- 对照是同次并发运行中没有UKF反馈的VINS轨迹；不是单独VINS运行的独占算力基准，也不是旧策略／新策略公平消融。','',
        '## 2. 五序列融合链路',
        '|序列|标称高度／速度|巡航窗口s|锁定时刻s|VPS确认／补偿后|UKF接受VPS更新|创新／迟到拒绝|实际融合|',
        '|---|---|---|---:|---:|---:|---:|---|']
    for s in summaries:
        spec = protocol['sequences'][s['sequence']]
        text.append(f'|{s["sequence"]}|{spec["height_m"]}m／{spec["nominal_speed_m_s"]}m/s|{spec["start_s"]}–{spec["end_s"]}|{number(s.get("lock_bag_s"))}|'
            f'{s.get("trajectory_rows",{}).get("ground","N/A")}／{s.get("trajectory_rows",{}).get("vps","N/A")}|{s.get("vps_updates_accepted","N/A")}|'
            f'{s.get("vps_innovation_rejected","N/A")}／{s.get("vps_late_rejected","N/A")}|{"生效" if s["fusion_effective"] else "未生效"}|')
    text += ['', '融合生效要求：运行对齐锁定＋UKF输出＋接受后续VPS位置更新＋接受VIO速度；只有VPS确认或初始化不算持续融合。',
        '', '## 3. 同次VINS对照的水平轨迹指标',
        '官方相对ENU真值按此前独立GNSS单点锚定投影，固定尺度和坐标轴；不对VINS／融合分别拟合真值，不用Sim(3)校正尺度。只在双方共同且可插值的参考时刻评分，最大插值间隙0.25s。',
        '', '|序列|共同窗口s／点数|参考时刻覆盖率|VINS RMSE m|融合 RMSE m|变化|VINS／融合P95 m|',
        '|---|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        a = s.get('accuracy'); origin = protocol['sequences'][s['sequence']]['origin_ns']/1e9
        if a:
            text.append(f'|{s["sequence"]}|{a["start_unix_s"]-origin:.2f}–{a["end_unix_s"]-origin:.2f}／{a["samples"]}|{100*a["reference_epoch_coverage"]:.1f}%|'
                f'{a["vio"]["rmse_m"]:.3f}|{a["fused"]["rmse_m"]:.3f}|{number(a["rmse_change_percent"],2)}%|{a["vio"]["p95_m"]:.3f}／{a["fused"]["p95_m"]:.3f}|')
        else:
            text.append(f'|{s["sequence"]}|N/A|N/A|N/A|N/A|未产生可评分共同融合窗口|N/A|')
    text += ['', '负变化表示绝对RMSE降低。覆盖率按本序列巡航段官方参考时刻计，不是整bag比例；未融合序列的缺失不是零误差。',
        '', '|序列|1s相对位移RMSE：VINS／融合 m|10s相对位移RMSE：VINS／融合 m|', '|---|---:|---:|']
    for s in summaries:
        rpe = s['accuracy']['relative_displacement_errors'] if s.get('accuracy') else {}
        values = []
        for dt in ('1.0','10.0'):
            r = rpe.get(dt)
            values.append(f'{r["vio"]["rmse_m"]:.3f}／{r["fused"]["rmse_m"]:.3f}' if r else 'N/A')
        text.append('|'+s['sequence']+'|'+'|'.join(values)+'|')
    text += ['', '绝对误差改善与短时相对运动改善是不同命题：VPS校正可能减少全局漂移，同时引入局部修正跳变；表中保留两种指标，不能只选有利者。',
        '', '## 4. 分组对照分析']
    for key,caption in [('height_at_2m_s','高度组：2m/s下40／60／80m'),('speed_at_60m','速度组：60m下2／3／4m/s')]:
        g = groups[key]; included = [s for s in summaries if s['sequence'] in g['sequences']]
        text += ['', '### '+caption]
        for s in included:
            a = s.get('accuracy')
            if a:
                delta = a['rmse_change_percent']
                trend = '降低' if delta is not None and delta<0 else '升高或持平'
                text.append(f'- **{s["sequence"]}**：融合{"生效" if s["fusion_effective"] else "未生效"}，绝对RMSE{trend}，变化{number(delta,2)}%；共同参考覆盖{100*a["reference_epoch_coverage"]:.1f}%。')
            else:
                text.append(f'- **{s["sequence"]}**：没有可评分融合轨迹；对齐锁定={s.get("locked",False)}，VPS确认={s.get("trajectory_rows",{}).get("ground",0)}，不以VINS形状ATE替代融合效果。')
        pooled = g['accuracy']
        if pooled:
            text.append(f'- 仅成功评分序列的按参考点数汇总RMSE：VINS {pooled["vio_pooled_rmse_m"]:.3f}m，融合 {pooled["fused_pooled_rmse_m"]:.3f}m，变化{number(pooled["pooled_rmse_change_percent"],2)}%；纳入{pooled["included_sequences"]}条，排除{pooled["excluded_sequences"]}条。')
        text.append('- 各条件只有一次不同航次，还混有场景、航线、光照、对齐等待与可评分覆盖差异；不能把差异全部归因于高度或速度，也不能将成功子集汇总当作全部序列的系统收益。')
    text += ['', '## 5. 实时性与资源',
        '本文“基本1×管线”观测口径：实际时钟倍率≥0.98、巡航VINS输出年龄P95≤0.5s、VPS计算P95≤1000ms；“基本1×融合”还要求融合实际生效且融合输出年龄P95≤1.5s。这是工程观察标签，不是硬截止或控制闭环认证。',
        '', '|序列|实际倍率|VPS P50／P95／最大ms|超过1s次数|VINS／融合输出年龄P95 s|基本1×融合|',
        '|---|---:|---:|---:|---:|---|']
    for s in summaries:
        t = s.get('timing')
        if not t:
            text.append(f'|{s["sequence"]}|N/A|N/A|N/A|N/A|运行失败|'); continue
        c = t['vps_processing_ms']; ages = t['output_age_s']
        label = '支持本次观测' if s.get('soft_1x_fusion_supported') else ('N/A：未融合' if s.get('soft_1x_fusion_supported') is None else '未达到本文口径')
        text.append(f'|{s["sequence"]}|{t["effective_clock_rate"]:.4f}×|{c["p50"]:.1f}／{c["p95"]:.1f}／{c["maximum"]:.1f}|{t["vps_over_1000ms"]}/{s["vps_attempts"]}|'
            f'{number((ages.get("raw") or {}).get("p95"))}／{number((ages.get("fused") or {}).get("p95"))}|{label}|')
    text += ['', '默认UKF有1秒重排等待，输出时间戳是估计采集时刻，不是接收／发布当前时刻。VPS计算耗时不含全部排队／传输年龄；实际墙钟尝试间隔、VPS输出年龄、资源见各序列JSON与CSV。',
        '', '|序列|CPU P95（一核=100%）|GPU占用P95|RSS峰值MiB|可用RAM最低MiB|', '|---|---:|---:|---:|---:|']
    for s in summaries:
        t = s.get('timing')
        if t:
            text.append(f'|{s["sequence"]}|{number((t["cpu_one_core_percent"] or {}).get("p95"),1)}%|{number((t["gpu_busy_percent"] or {}).get("p95"),1)}%|{t["process_tree_peak_rss_mib"]:.1f}|{t["available_ram_min_mib"]:.1f}|')
    text += ['', 'CPU／GPU分位来自实际播放阶段；RSS峰值包含启动／解压，进程树RSS相加可能重复统计共享页，不等同独占显存。独立最佳努力传感器监视计数不证明估计器内部逐帧处理。',
        '', '## 6. 边界与复现',
        '- 每条序列仅一次完整运行，无独立重复或置信区间；本报告是V0.3验证，不代表统计显著提升。',
        '- UKF只估计水平位置／速度；未对融合高度、姿态或3D ATE作改善声明。',
        '- 对齐锁定前没有地图坐标系VIO／融合输出；起降段不匹配，巡航窗口外不冒称有连续融合覆盖。',
        '- 不更改原主配置、相机／IMU标定、传感器值、采集／记录时间戳、原始vio.csv或历史实验；只允许本次新路径参考地图刷新。',
        '- 结果脚本、冻结协议、各序列运行配置、逐次VPS结果、UKF接受／拒绝、轨迹CSV、播放时钟与资源日志均保留。',
        '- 图表无卫星影像底图，可避免把地图授权有效期与离线轨迹数据混用；真值锚定来源和哈希见study_protocol.json及各序列metrics。',
        '', '## 7. 可视化索引']
    for name in plots:
        text += ['',f'### {name}',f'![{name}]({name}.png)',f'[矢量PDF]({name}.pdf)']
    (out/'中文V0.3多序列融合分析报告.md').write_text('\n'.join(text)+'\n')
    save(out/'artifact_checks.json',dict(sequences=len(summaries),png_pdf_sets=len(plots),
        no_missing_values_replaced_with_zero=True,ukf_vps_event_accounting_verified=True,
        paired_common_epochs=True,independent_truth_fitting_for_map_metrics=False))
    print(json.dumps(conclusion,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    args = parser.parse_args(); report(args.directory.resolve())
