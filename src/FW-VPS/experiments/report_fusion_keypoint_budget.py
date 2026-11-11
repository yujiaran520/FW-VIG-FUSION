#!/usr/bin/env python3
"""Chinese live-fusion study report: three budgets, two full replays, shared epochs."""
import csv
import json
from pathlib import Path

import numpy as np

from fusion_metrics import anchored_truth
from fusion_keypoint_metrics import body_vps_quality,common_accuracy,exposure_overlap,pool_runs
from report_fusion_multisequence import analyze,number
from run_fusion_keypoint_budget import ROOT,SEQUENCES,BUDGETS,REPETITIONS,configuration,digest,save,utc


COLORS={1024:'#365F99',768:'#359779',512:'#D47735'}
NAMES=('40_2','60_2','80_2','60_3','60_4')


def master_configuration():
    from fw_vig_fusion.configuration import load_config
    return load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')


def verify_run(run,master,spec,reference,budget,repetition):
    p=json.loads((run/'protocol.json').read_text());expected=configuration(master,spec,reference['path'],budget)
    if p['configuration']!=expected or p['map']!=reference:raise ValueError('Per-run frozen configuration or map changed')
    if p['study_arm']!=dict(sequence=spec['sequence'],budget=budget,repetition=repetition):raise ValueError('Run identity changed')
    if p['truth_used_by_runtime'] or p['network_in_worker'] or 'truth_path' in p['sequence']:
        raise ValueError('Runtime truth/network isolation violated')
    if not (run/'runtime_completion.json').exists():return
    completion=json.loads((run/'runtime_completion.json').read_text())
    if (completion['state']!='completed' or not completion['full_bag'] or completion['player_exit_code'] or
        completion['rviz'] or completion['gui'] or completion['gnss_replayed'] or completion['truth_used_by_runtime']):
        raise ValueError('Not a completed requested full original replay')
    command=json.loads((run/'playback_command.json').read_text())
    if command[command.index('--rate')+1]!='1.0' or command[command.index('--topics')+1:]!=[p['camera']['input_topic'],p['camera']['imu_topic']]:
        raise ValueError('Playback rate/topics changed')
    effective=json.loads((run/'effective_vps_parameters.json').read_text())
    onnx=expected['vps']['onnx']
    for k,v in onnx.items():
        if effective[k]!=v:raise ValueError('Effective ONNX options changed')
    from fw_vps.parameters import matcher_parameters
    common=matcher_parameters(expected['vps'])
    for k,v in common.items():
        if k not in ('hamming_backend','detector') and effective[k]!=v:raise ValueError('Effective VPS gates changed')
    if (effective['matching_backend']!='onnx' or effective['prediction_enabled'] or effective['onnx_tracking_enabled'] or
        'search_strategy' in effective):
        raise ValueError('Wrong matcher/prediction route')
    runtime=json.loads((run/'fusion_runtime.json').read_text())
    if runtime['config_copied_or_modified'] or runtime['vins_native_backend_frequency_hz']!=16:
        raise ValueError('Original VINS configuration/schedule changed')


def load(directory):
    study=json.loads((directory/'study_protocol.json').read_text());reference=json.loads((directory/'active_map.json').read_text())
    master=master_configuration();anchors=json.loads(Path(study['anchor_source']).read_text())['sequences']
    if digest(reference['path'])!=reference['sha256']:raise ValueError('Study map changed')
    summaries={};payloads={};comparisons={};overlap={}
    progress={(r['sequence'],r['budget'],r['repetition']):r for r in json.loads((directory/'progress.json').read_text())}
    for sequence in SEQUENCES:
        spec=study['sequences'][sequence];summaries[sequence]={};payloads[sequence]={};comparisons[sequence]={};overlap[sequence]={}
        for budget in BUDGETS:
            summaries[sequence][budget]=[];payloads[sequence][budget]=[]
            for rep in range(REPETITIONS):
                run=directory/'runs'/sequence/f'score{budget}_r{rep}'
                verify_run(run,master,spec,reference,budget,rep)
                record=progress[sequence,budget,rep]
                if record['exit_code'] or not record['runtime_completed']:
                    s=dict(sequence=sequence,budget=budget,repetition=rep,runtime_completed=False,fusion_effective=False,
                           accuracy=None,failure='Runtime failed; retained, not retried or replaced');p=None
                else:
                    s,p=analyze(run,spec,anchors[sequence]);s.update(budget=budget,repetition=rep)
                    if p is not None:s['body_vps_quality']=body_vps_quality(p)
                summaries[sequence][budget].append(s);payloads[sequence][budget].append(p)
        truth=anchored_truth(np.loadtxt(spec['truth_path']),anchors[sequence]['anchor'],reference)
        origin=spec['origin_ns']/1e9;start,end=origin+spec['start_s'],origin+spec['end_s']
        for rep in range(REPETITIONS):
            available={str(b):payloads[sequence][b][rep] if summaries[sequence][b][rep]['fusion_effective'] else None for b in BUDGETS}
            comparisons[sequence][str(rep)]={}
            for label,budgets in (('1024_vs_768',(1024,768)),('1024_vs_512',(1024,512)),('768_vs_512',(768,512)),('all_three',BUDGETS)):
                m,_=common_accuracy({str(b):available[str(b)] for b in budgets},start,end,truth)
                comparisons[sequence][str(rep)][label]=m
            overlap[sequence][str(rep)]=exposure_overlap({str(b):payloads[sequence][b][rep] for b in BUDGETS})
    pooled={str(b):pool_runs([s for n in SEQUENCES for s in summaries[n][b]],
                            [p for n in SEQUENCES for p in payloads[n][b]]) for b in BUDGETS}
    sequence_pooled={n:{str(b):pool_runs(summaries[n][b],payloads[n][b]) for b in BUDGETS} for n in SEQUENCES}
    return study,summaries,payloads,pooled,sequence_pooled,comparisons,overlap


def paired_pool(comparisons,sequence,label,budgets):
    rows=[comparisons[sequence][str(rep)][label] for rep in range(REPETITIONS)]
    good=[r for r in rows if r['arms'] is not None]
    if not good:return dict(included_repetitions=0,excluded_repetitions=REPETITIONS,samples=0,arms=None)
    count=sum(r['samples'] for r in good);arms={}
    for budget in budgets:
        a={}
        for key in ('vio','fused'):
            a[key+'_rmse_m']=float(np.sqrt(sum(r['arms'][str(budget)][key]['squared_error_sum_m2'] for r in good)/count))
        arms[str(budget)]=a
    return dict(included_repetitions=len(good),excluded_repetitions=REPETITIONS-len(good),samples=count,arms=arms)


def graphics(out,summaries,payloads,pooled,sequence_pooled,comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':10,
        'axes.unicode_minus':False,'axes.grid':True,'grid.alpha':.2})
    plots=[]
    def finish(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=190,bbox_inches='tight')
        plt.close(fig);plots.append(name)
    for name in NAMES:
        fig,axes=plt.subplots(3,3,figsize=(18,14),constrained_layout=True)
        for col,budget in enumerate(BUDGETS):
            has_truth=False
            for rep in range(REPETITIONS):
                p=payloads[name][budget][rep];s=summaries[name][budget][rep];style='-' if rep==0 else '--'
                if p is None:
                    axes[0,col].text(.05,.9-rep*.13,f'r{rep}运行失败，保留为负例',color='#B32930',transform=axes[0,col].transAxes);continue
                if not has_truth:
                    gt=p['local_truth'];use=(gt[:,0]>=p['start'])&(gt[:,0]<p['end'])
                    axes[0,col].plot(*gt[use,1:3].T,c='#26313A',lw=1.5,label='独立锚定官方参考');has_truth=True
                if s.get('locked'):
                    for key,label,color in (('vio','VINS','#3477B9'),('fused','UKF','#D7772C')):
                        a=p['arrays'][key];use=(a[:,0]>=p['start'])&(a[:,0]<p['end'])
                        if use.any():axes[0,col].plot(*a[use,1:3].T,style,c=color,lw=.9,label=f'{label} r{rep}')
                else:
                    shape=s.get('raw_vins_shape_ate');caption='N/A' if shape is None else f'{shape["rmse_m"]:.1f}m'
                    axes[0,col].text(.03,.9-rep*.13,f'r{rep}未锁定；原VINS形状RMSE {caption}\n（离线SE(2)，不是融合误差）',
                        transform=axes[0,col].transAxes,color='#B32930',fontsize=8)
                if p['series'] is not None:
                    series=p['series']
                    for key,label,color in (('vio','VINS','#3477B9'),('fused','UKF','#D7772C')):
                        error=np.linalg.norm(series[key]-series['gt'],axis=1)
                        axes[1,col].plot(series['t']-p['origin'],error,style,c=color,lw=.8,label=f'{label} r{rep}')
                attempts=p['attempts']
                axes[2,col].plot([r['stamp']-p['origin'] for r in attempts],[r['processing_ms'] for r in attempts],style,c=('#365F99' if rep==0 else '#9059A7'),lw=.8,label=f'r{rep}')
            axes[0,col].set_title(f'{budget}点score FP32：运行时地图轨迹');axes[0,col].set_aspect('equal',adjustable='datalim')
            axes[0,col].set_xlabel('东向 / m');axes[0,col].set_ylabel('北向 / m')
            axes[1,col].set_title('同次VINS／融合共同窗口水平误差');axes[1,col].set_yscale('symlog',linthresh=1.)
            axes[1,col].set_ylabel('m（1m内线性，其外对数）');axes[1,col].set_xlabel('bag偏移 / s')
            axes[2,col].axhline(1000,ls=':',c='#B32930',label='1Hz周期');axes[2,col].set_title('VPS实际计算耗时（含冷启动）')
            axes[2,col].set_ylabel('ms');axes[2,col].set_xlabel('bag偏移 / s')
            for row in range(3):
                handles,_=axes[row,col].get_legend_handles_labels()
                if handles:axes[row,col].legend(fontsize=7)
        fig.suptitle(f'{name}：两个完整1x回放，VINS与UKF均为同次运行；N/A不补零、不以真值救活对齐')
        finish(fig,f'轨迹_{name}_点数与重复对照')
    matrix=np.array([[sequence_pooled[n][str(b)]['fusion_effective'] for b in BUDGETS] for n in NAMES])
    fig,ax=plt.subplots(figsize=(9,6),constrained_layout=True);image=ax.imshow(matrix,vmin=0,vmax=2,cmap='RdYlGn',aspect='auto')
    for i,n in enumerate(NAMES):
        for j,b in enumerate(BUDGETS):
            cell=sequence_pooled[n][str(b)];ax.text(j,i,f'{cell["fusion_effective"]}/2融合\n{cell["runtime_completed"]}/2运行完成',ha='center',va='center')
    ax.set_xticks(range(3),[str(b)+'点' for b in BUDGETS]);ax.set_yticks(range(5),NAMES);ax.set_title('融合生效矩阵：对齐锁定＋UKF输出＋实际VPS／VIO更新')
    ax.grid(False)
    with plt.rc_context({'axes.grid':False}):fig.colorbar(image,ax=ax,label='生效重复次数')
    finish(fig,'01_融合生效矩阵')
    fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True);x=np.arange(5)
    for ax,label,target in ((axes[0],'1024_vs_768',768),(axes[1],'1024_vs_512',512)):
        values=[paired_pool(comparisons,n,label,(1024,target)) for n in NAMES]
        for j,b in enumerate((1024,target)):
            vals=[v['arms'][str(b)]['fused_rmse_m'] if v['arms'] else np.nan for v in values]
            valid=np.isfinite(vals)
            ax.bar(x[valid]+(j-.5)*.32,np.asarray(vals)[valid],.32,label=f'{b}点UKF',color=COLORS[b])
        for i,v in enumerate(values):
            ax.text(i,.02,f'可评{v["included_repetitions"]}/2',ha='center',transform=ax.get_xaxis_transform(),fontsize=8)
        ax.set_xticks(x,NAMES);ax.set_ylabel('水平RMSE / m');ax.set_title(f'严格共同参考时刻：1024 vs {target}');ax.legend()
    fig.suptitle('各点数用同一参考时刻比较，不混入锁定窗口差异；任一未融合则该次N/A')
    finish(fig,'02_共同时间窗融合精度')
    def mean_range(values):
        values=[v for v in values if v is not None and np.isfinite(v)]
        if not values:return np.nan,0.,0.
        mean=float(np.mean(values));return mean,mean-min(values),max(values)-mean
    def grouped(ax,getter,title,ylabel):
        for j,b in enumerate(BUDGETS):
            values=[mean_range([getter(s) for s in summaries[n][b] if s['runtime_completed']]) for n in NAMES]
            valid=np.isfinite([v[0] for v in values]);selected=[v for v,keep in zip(values,valid) if keep]
            if selected:
                ax.bar(x[valid]+(j-1)*.24,[v[0] for v in selected],.24,color=COLORS[b],label=f'{b}点',
                       yerr=np.array([[v[1] for v in selected],[v[2] for v in selected]]),capsize=2)
            else:ax.plot([],[],color=COLORS[b],label=f'{b}点')
            for i,keep in enumerate(valid):
                if not keep:ax.text(x[i]+(j-1)*.24,.02,'N/A',ha='center',rotation=90,fontsize=6,transform=ax.get_xaxis_transform())
        ax.set_xticks(x,NAMES);ax.set_title(title);ax.set_ylabel(ylabel);ax.legend(fontsize=7)
    fig,axes=plt.subplots(2,3,figsize=(19,10),constrained_layout=True)
    panels=[(lambda s:s['timing']['vps_processing_ms']['mean'],'VPS平均计算','ms'),
            (lambda s:s['timing']['vps_processing_ms']['p95'],'VPS计算P95','ms'),
            (lambda s:s['timing']['effective_clock_rate'],'实际播放时钟倍率','×'),
            (lambda s:(s['timing']['output_age_s']['raw'] or {}).get('p95'),'原VINS输出年龄P95','s'),
            (lambda s:(s['timing']['output_age_s']['vps'] or {}).get('p95'),'补偿后VPS输出年龄P95','s'),
            (lambda s:(s['timing']['output_age_s']['fused'] or {}).get('p95'),'UKF输出年龄P95（含默认1s等待）','s')]
    for ax,(getter,title,ylabel) in zip(axes.flat,panels):grouped(ax,getter,title,ylabel)
    axes[0,1].axhline(1000,ls=':',c='#B32930');axes[0,2].axhline(1.,ls=':',c='#B32930')
    fig.suptitle('两次运行指标的均值；误差线为两次范围，不是置信区间或合并后的P95')
    finish(fig,'03_实时性计算与输出年龄')
    fig,axes=plt.subplots(2,2,figsize=(15,10),constrained_layout=True)
    panels=[(lambda s:s['trajectory_rows']['ground'],'VPS地表确认','次数'),
            (lambda s:s['trajectory_rows']['vps'],'姿态补偿后的VPS位置','次数'),
            (lambda s:s['vps_updates_accepted'],'UKF实际接受VPS更新（不含初始化）','次数'),
            (lambda s:s['vps_innovation_rejected']+s['vps_late_rejected'],'UKF创新／迟到拒绝总数','次数')]
    for ax,(getter,title,ylabel) in zip(axes.flat,panels):grouped(ax,getter,title,ylabel)
    fig.suptitle('确认、可用位置与UKF更新是不同阶段；每栏为两次计数均值，范围见误差线')
    finish(fig,'04_VPS到UKF链路与拒绝')
    fig,axes=plt.subplots(1,3,figsize=(18,6),constrained_layout=True)
    for j,b in enumerate(BUDGETS):
        precision=[];coverage=[];confirmation=[]
        for n in NAMES:
            q=sequence_pooled[n][str(b)]['body_vps_thresholds_m']['10']
            precision.append(np.nan if q['position_consistency_precision'] is None else q['position_consistency_precision']*100)
            coverage.append(np.nan if q['corrected_output_coverage_per_attempt'] is None else q['corrected_output_coverage_per_attempt']*100)
            ss=[s['body_vps_quality'] for s in summaries[n][b] if s.get('body_vps_quality')]
            attempts=sum(s['attempts'] for s in ss);confirmation.append(100*sum(s['confirmations'] for s in ss)/attempts if attempts else np.nan)
        for ax,values in zip(axes,(precision,coverage,confirmation)):
            ax.bar(x+(j-1)*.24,values,.24,color=COLORS[b],label=f'{b}点')
            for i,v in enumerate(values):
                if not np.isfinite(v):ax.text(x[i]+(j-1)*.24,2,'N/A',ha='center',rotation=90,fontsize=7)
    for ax,title in zip(axes,('补偿后VPS：10m位置一致精准率','10m一致输出／可评实际尝试','地表确认／实际尝试（不是精准率）')):
        ax.set_xticks(x,NAMES);ax.set_ylim(0,110);ax.set_ylabel('%');ax.set_title(title);ax.legend(fontsize=8)
    fig.suptitle('实时回放尝试时刻可不同；无地图对齐输出时精准率N/A，不记作零误差')
    finish(fig,'05_实时VPS位置一致性与覆盖')
    fig,axes=plt.subplots(2,2,figsize=(15,10),constrained_layout=True)
    panels=[(lambda s:(s['timing']['cpu_one_core_percent'] or {}).get('p95'),'进程树CPU占用P95（单核=100%）','%'),
            (lambda s:(s['timing']['gpu_busy_percent'] or {}).get('p95'),'整机GPU占用P95','%'),
            (lambda s:s['timing']['process_tree_peak_rss_mib'],'进程树RSS峰值（共享页可重复）','MiB'),
            (lambda s:(s.get('raw_vins_shape_ate') or {}).get('rmse_m'),'原VINS离线SE(2)形状误差，非融合误差','m')]
    for ax,(getter,title,ylabel) in zip(axes.flat,panels):grouped(ax,getter,title,ylabel)
    axes[1,1].set_yscale('symlog',linthresh=1.)
    fig.suptitle('资源竞争与VINS自身变化：同一bag重复并发运行不保证同一VINS轨迹')
    finish(fig,'06_资源与原VINS形状诊断')
    fig,axes=plt.subplots(5,1,figsize=(17,14),constrained_layout=True)
    for ax,n in zip(axes,NAMES):
        for j,b in enumerate(BUDGETS):
            for rep in range(REPETITIONS):
                p=payloads[n][b][rep];s=summaries[n][b][rep]
                if p is None:continue
                y=3-j+(rep-.5)*.18;origin=p['origin'];attempts=p['attempts']
                ax.scatter([r['stamp']-origin for r in attempts],[y]*len(attempts),s=2,c='#BBC2CD')
                confirmed=[r['stamp']-origin for r in attempts if r['result']=='accepted_ground_point']
                accepted=[r['stamp']-origin for r in p['diagnostics'] if r['source']=='ukf' and r.get('measurement_type')==2 and r['result']=='accepted']
                ax.scatter(confirmed,[y]*len(confirmed),s=7,c=COLORS[b],label=f'{b}点确认' if rep==0 else None)
                ax.scatter(accepted,[y+.025]*len(accepted),s=25,c='#202C35',marker='|',label='UKF接受' if j==0 and rep==0 else None)
                if s.get('lock_bag_s') is not None:ax.axvline(s['lock_bag_s'],color=COLORS[b],ls='-' if rep==0 else '--',alpha=.35)
        ax.set_yticks([3,2,1],[str(b)+'点' for b in BUDGETS]);ax.set_ylim(.7,3.3);ax.set_title(n+'：每点数上下两行分别r0／r1；竖线为对齐锁定',loc='left')
        ax.set_xlabel('bag偏移 / s');handles,_=ax.get_legend_handles_labels()
        if handles:ax.legend(fontsize=7,ncol=4)
    finish(fig,'07_全序列确认与融合时间线')
    return plots


def report(directory):
    study,summaries,payloads,pooled,sequence_pooled,comparisons,overlap=load(directory)
    out=directory/'analysis';out.mkdir(exist_ok=False)
    save(out/'metrics.json',dict(created_utc=utc(),pooled=pooled,sequences=summaries,sequence_pooled=sequence_pooled,
        common_epoch_comparisons=comparisons,attempted_exposure_overlap=overlap,repetitions=REPETITIONS,
        independent_flights=5,planned_full_replays=30,hard_realtime_certified=False))
    fields=('sequence','budget','repetition','runtime_completed','fusion_effective','locked','lock_latency_s',
        'attempts','ground_confirmed','corrected_vps','ukf_vps_updates','innovation_rejected','late_rejected',
        'common_samples','coverage_percent','vins_rmse_m','fused_rmse_m','rmse_change_percent',
        'vins_rpe1_m','fused_rpe1_m','vins_rpe10_m','fused_rpe10_m','clock_rate','vps_mean_ms','vps_p50_ms','vps_p95_ms',
        'vps_over_1000ms','vins_age_p95_s','fused_age_p95_s','body_vps_precision_10m','body_vps_correct_coverage_10m',
        'cpu_p95_percent','gpu_p95_percent','peak_rss_mib')
    with (out/'三点数五序列完整回放指标.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for n in SEQUENCES:
            for b in BUDGETS:
                for s in summaries[n][b]:
                    a=s.get('accuracy');t=s.get('timing',{});ages=t.get('output_age_s',{});q=s.get('body_vps_quality',{}).get('thresholds_m',{}).get('10',{})
                    rpe=a['relative_displacement_errors'] if a else {}
                    row=dict(sequence=n,budget=b,repetition=s['repetition'],runtime_completed=s['runtime_completed'],fusion_effective=s['fusion_effective'],locked=s.get('locked'),
                        lock_latency_s=s.get('lock_latency_from_cruise_start_s'),attempts=s.get('vps_attempts'),ground_confirmed=s.get('trajectory_rows',{}).get('ground'),
                        corrected_vps=s.get('trajectory_rows',{}).get('vps'),ukf_vps_updates=s.get('vps_updates_accepted'),innovation_rejected=s.get('vps_innovation_rejected'),late_rejected=s.get('vps_late_rejected'),
                        common_samples=a['samples'] if a else None,coverage_percent=100*a['reference_epoch_coverage'] if a else None,
                        vins_rmse_m=a['vio']['rmse_m'] if a else None,fused_rmse_m=a['fused']['rmse_m'] if a else None,rmse_change_percent=a['rmse_change_percent'] if a else None,
                        clock_rate=t.get('effective_clock_rate'),vps_mean_ms=t.get('vps_processing_ms',{}).get('mean'),vps_p50_ms=t.get('vps_processing_ms',{}).get('p50'),vps_p95_ms=t.get('vps_processing_ms',{}).get('p95'),
                        vps_over_1000ms=t.get('vps_over_1000ms'),vins_age_p95_s=(ages.get('raw') or {}).get('p95'),fused_age_p95_s=(ages.get('fused') or {}).get('p95'),
                        body_vps_precision_10m=q.get('position_consistency_precision'),body_vps_correct_coverage_10m=q.get('corrected_output_coverage_per_attempt'),
                        cpu_p95_percent=(t.get('cpu_one_core_percent') or {}).get('p95'),gpu_p95_percent=(t.get('gpu_busy_percent') or {}).get('p95'),peak_rss_mib=t.get('process_tree_peak_rss_mib'))
                    for dt,label in (('1.0','1'),('10.0','10')):
                        for key,caption in (('vio','vins'),('fused','fused')):row[caption+'_rpe'+label+'_m']=rpe.get(dt,{}).get(key,{}).get('rmse_m')
                    writer.writerow(row)
    with (out/'共同参考时刻点数对照.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=('sequence','repetition','comparison','state','samples','coverage_percent','budget','vins_rmse_m','fused_rmse_m','own_vins_rmse_change_percent'));writer.writeheader()
        for n in SEQUENCES:
            for rep in range(REPETITIONS):
                for label,m in comparisons[n][str(rep)].items():
                    for b,a in (m['arms'] or {'N/A':None}).items():
                        writer.writerow(dict(sequence=n,repetition=rep,comparison=label,state=m['state'],samples=m['samples'],
                            coverage_percent=100*m['reference_epoch_coverage'] if m['reference_epoch_coverage'] is not None else None,budget=b,
                            vins_rmse_m=a['vio']['rmse_m'] if a else None,fused_rmse_m=a['fused']['rmse_m'] if a else None,
                            own_vins_rmse_change_percent=a['rmse_change_vs_own_vins_percent'] if a else None))
    with (out/'全部VPS与UKF状态计数.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=('sequence','budget','repetition','source','measurement_type','result','count'));writer.writeheader()
        for n in SEQUENCES:
            for b in BUDGETS:
                for rep,s in enumerate(summaries[n][b]):
                    for result,count in s.get('vps_results',{}).items():writer.writerow(dict(sequence=n,budget=b,repetition=rep,source='vps_attempt',measurement_type='',result=result,count=count))
                    for event in s.get('ukf_events',[]):writer.writerow(dict(sequence=n,budget=b,repetition=rep,source='ukf',**event))
    plots=graphics(out,summaries,payloads,pooled,sequence_pooled,comparisons)
    percent=lambda v:'N/A' if v is None else f'{100*v:.1f}%'
    lines=['# V0.3：FGI全序列VINS／VPS／UKF融合点数深入对照','','## 结论与总体结果',
        '- 全部5条已下载FGI；1024／768／512点score＋FP32，2次反序完整1.0×回放，共30个独立运行会话。重复使用相同5条航次，不当作30条独立飞行。',
        '- 逐次验证对齐锁定、姿态补偿后位置、UKF初始化与后续位置／速度更新；有VPS确认或仅UKF初始化不等于持续融合。失败、未锁定和误差增加均保留。','',
        '|点数|运行完成／10|实际融合／10|可评轨迹／10|VPS均值／P95 ms（合并实际尝试）|超过1s次数|UKF接受VPS更新|', '|---|---:|---:|---:|---:|---:|---:|']
    for b in BUDGETS:
        p=pooled[str(b)];t=p['vps_processing_ms'] or {}
        lines.append(f'|{b}|{p["runtime_completed"]}|{p["fusion_effective"]}|{p["scorable_runs"]}|{number(t.get("mean"),1)}／{number(t.get("p95"),1)}|{p["vps_over_1000ms"]}|{p["ukf_vps_updates"]}|')
    base=pooled['1024']['vps_processing_ms']
    for b in (768,512):
        t=pooled[str(b)]['vps_processing_ms'];change=None if not t or not base else 100*(t['mean']/base['mean']-1)
        lines.append(f'- {b}点相对本轮1024点，实际尝试的平均VPS计算耗时变化 **{number(change,2)}%**。不同方案尝试时刻／次数可能不同，这不是固定曝光微基准，也不是整机CPU／GPU算量同比变化。')
    lines+=['','## 1. 固定设置与公平性',
        '- VINS：完整原bag，1.0×，关闭RViz2与图像GUI；原OpenCV CUDA单目＋IMU；闭环、扑翼预积分、无结构初始化关闭；原标定、噪声和16Hz后端不变。',
        '- VPS：原SuperPoint＋LightGlue FP32模型，唯一朝向／尺度／精确缓存策略，1024／768／512点score；原900ms软预算、3候选、20独立内点／30%内点率、双曝光确认与全部几何门槛不动。grid、MNN轻量匹配、FP16、VINS引导VPS均关闭。',
        '- UKF与VINS→地图自动运动对齐完全沿用V0.3默认：20Hz输出、1s重排等待、3s超时、VIO只融合速度、VPS融合水平位置、原创新门控和协方差。只作既有序列bag／时间原点／巡航窗口／标称高度适配。',
        '- 点数按序列旋转顺序，第二次反序，所有进程串行独占研究会话。各组共用本轮新路径、同一区域、相同哈希的有效地图。原主配置、传感器、像素、时间、标定、原始VINS结果和历史实验不覆盖。',
        '- 同一bag只回放原左图与IMU，不发布GNSS；真值在全部运行节点退出后离线读取。共享GPU和异步调度可能改变VINS轨迹及VPS选择的最新曝光，不能假定三组逐帧匹配输入或VINS输出完全相同。',
        '- 同次VINS作为无UKF反馈的轨迹对照，另外按三点数／成对共同参考时刻评分；不对VINS或UKF分别拟合真值，不用Sim(3)救尺度。原VINS离线SE(2)形状指标仅诊断，不冒充地图融合精度。','','## 2. 全序列逐次融合链路与轨迹指标',
        '|序列／点数／重复|运行／融合|巡航后锁定等待s|VPS确认／补偿后／UKF更新|共同轨迹覆盖|同次VINS／UKF RMSE m|变化|', '|---|---|---:|---:|---:|---:|---:|']
    for n in NAMES:
        for b in BUDGETS:
            for rep,s in enumerate(summaries[n][b]):
                a=s.get('accuracy');r=s.get('trajectory_rows',{})
                lines.append(f'|{n}／{b}／r{rep}|{"完成" if s["runtime_completed"] else "失败"}／{"生效" if s["fusion_effective"] else "未生效"}|'
                    f'{number(s.get("lock_latency_from_cruise_start_s"),1)}|{r.get("ground",0)}／{r.get("vps",0)}／{s.get("vps_updates_accepted",0)}|'
                    f'{percent(a["reference_epoch_coverage"] if a else None)}|{number(a["vio"]["rmse_m"] if a else None)}／{number(a["fused"]["rmse_m"] if a else None)}|'
                    f'{number(a["rmse_change_percent"] if a else None,2)}%|')
    lines+=['','负变化表示同次UKF相对VINS误差降低；这张表的各次可评窗口可能不同，不能直接把不同点数的RMSE大小当作严格公平排名。未融合或无共同窗口时N/A，不补0。',
        '','## 3. 不同点数的严格共同参考时刻对照',
        '每次重复对1024 vs 768、1024 vs 512、768 vs 512及三组全交集分别构造可插值掩码。所有纳入的VINS与UKF在相同官方参考时刻评分，1s／10s相对位移终点也要求所有组共同有效；最大轨迹插值间隙0.25s。任一方案未融合时，该次比较保留N/A，不暗中排除该方案后声称全组成功。',
        '', '|序列／比较|纳入重复／2|共同参考点数|基准UKF／目标UKF RMSE m|目标相对基准变化|', '|---|---:|---:|---:|---:|']
    for n in NAMES:
        for target in (768,512):
            p=paired_pool(comparisons,n,f'1024_vs_{target}',(1024,target));a=p['arms']
            left=a['1024']['fused_rmse_m'] if a else None;right=a[str(target)]['fused_rmse_m'] if a else None
            delta=100*(right/left-1) if left else None
            lines.append(f'|{n}／1024 vs {target}|{p["included_repetitions"]}|{p["samples"]}|{number(left)}／{number(right)}|{number(delta,2)}%|')
    lines+=['','这里只对相同参考时刻比较，不声称已经消除了VINS运行随机性、温度／负载变化和不同对齐估计的影响。共同掩码过短或某组失败本身也是覆盖风险，不能只看成功子集RMSE。所有逐次1s／10s相对位移指标在CSV／metrics中保留。',
        '','## 4. 实时性、延迟与资源',
        '“基本1×管线”沿用此前工程观察口径：时钟倍率≥0.98、原VINS输出年龄P95≤0.5s、VPS计算P95≤1000ms；“基本1×融合”另外要求融合实际生效且UKF输出年龄P95≤1.5s。这不是硬实时或飞控可用性认证。',
        '', '|序列／点数／重复|时钟倍率|VPS均值／P95 ms|VINS／UKF年龄P95 s|创新／迟到拒绝|基本1×融合|', '|---|---:|---:|---:|---:|---|']
    for n in NAMES:
        for b in BUDGETS:
            for rep,s in enumerate(summaries[n][b]):
                t=s.get('timing',{});ages=t.get('output_age_s',{});c=t.get('vps_processing_ms',{})
                label='达到本次观测口径' if s.get('soft_1x_fusion_supported') else 'N/A：未融合' if not s['fusion_effective'] else '未达到'
                lines.append(f'|{n}／{b}／r{rep}|{number(t.get("effective_clock_rate"),4)}|{number(c.get("mean"),1)}／{number(c.get("p95"),1)}|'
                    f'{number((ages.get("raw") or {}).get("p95"))}／{number((ages.get("fused") or {}).get("p95"))}|'
                    f'{s.get("vps_innovation_rejected",0)}／{s.get("vps_late_rejected",0)}|{label}|')
    lines+=['','UKF默认1s等待没有隐藏或减小。实际VPS输出年龄包含提取、匹配、队列／传输等影响，不与纯匹配计时混为一谈。资源日志包含CPU时间、RSS、可用RAM、GPU负载与可用的频率／温度；RSS相加可重复计共享页，不等于独占显存。冷启动尝试不剔除。',
        '','## 5. VPS位置一致性与到UKF的有效输入',
        '这里评估的是经过姿态／高度补偿的VPS机体水平位置与独立锚定官方位置的一致性，不是地面点直接对机体位置，也不是逐像素匹配真值。精准率分母为可评补偿后位置，覆盖分母为可评实际VPS尝试；另保留尝试频率与固定1Hz窗口长度，避免低尝试率掩盖输出不足。',
        '', '|点数|5m精准率／一致输出覆盖|10m精准率／一致输出覆盖|20m精准率／一致输出覆盖|UKF创新／迟到拒绝总数|', '|---|---:|---:|---:|---:|']
    for b in BUDGETS:
        p=pooled[str(b)];values=[]
        for threshold in ('5','10','20'):
            q=p['body_vps_thresholds_m'][threshold];values.append(percent(q['position_consistency_precision'])+'／'+percent(q['corrected_output_coverage_per_attempt']))
        lines.append('|'+str(b)+'|'+'|'.join(values)+f'|{p["ukf_innovation_rejected"]}／{p["ukf_late_rejected"]}|')
    lines+=['','1024／768／512的实际尝试时刻重叠和相同stamp的图像像素哈希比较在`attempted_exposure_overlap`中记录。同输入消息不等于相同实时取帧；本轮不把离线固定曝光测试的加速比例直接套到并发融合。',
        '','## 6. 高度／速度分组与建议边界']
    for title,names in (('高度组：标称2m/s下40／60／80m',('40_2','60_2','80_2')),('速度组：标称60m下2／3／4m/s',('60_2','60_3','60_4'))):
        lines+=['','### '+title]
        for n in names:
            lines.append('- '+n+'：'+'；'.join(f'{b}点融合{sequence_pooled[n][str(b)]["fusion_effective"]}/2，可评{sequence_pooled[n][str(b)]["scorable_runs"]}/2' for b in BUDGETS)+'。')
        lines.append('- 各条件为不同航次，混有场景／光照／航线／VINS稳定性差异，不能将变化全部归因于高度或速度；未融合序列不纳入误差均值，但必须计入融合失败比例。')
    lines+=['','- 点数推荐应同时看融合成功重复数、严格共同窗口RMSE／相对位移、覆盖、VINS输出年龄和UKF迟到拒绝，不能只选耗时最低或确认最多的方案。研究结束不自动修改主配置。',
        '- 原V0.3历史结果只作背景，不替代本轮任何点数／序列／重复的真实运行；新地图不与旧轮绝对数字作无控制因果对比。',
        '- 原始相机／IMU、采集／记录时间、标定、VINS代码、UKF代码、模型和历史结果均作哈希保护；无新数据集下载、无SUPERVINS改动、无关机。',
        '- 仅评估水平位置／速度，不声称改善高度、姿态或3D ATE。协议、每会话配置、VPS诊断、UKF状态、轨迹、时钟、资源和失败证据均保留。',
        '','## 7. 图表']
    for p in plots:lines+=['',f'### {p}',f'![{p}]({p}.png)',f'[矢量PDF]({p}.pdf)']
    (out/'中文V0.3融合点数深入对照报告.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(pooled,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True)
    args=p.parse_args();report(args.directory.resolve())
