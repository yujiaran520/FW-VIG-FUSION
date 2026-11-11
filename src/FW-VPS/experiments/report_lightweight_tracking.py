#!/usr/bin/env python3
"""Step-2 on/off report: only actual guarded use counts as tracking savings."""
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from report_strategy_revision import reference,summarize,num
from run_lightweight_tracking import ARMS,FIXED_INDICES
from run_strategy_revision import INPUTS,SEQUENCES,save,digest,utc


LABELS={'lg1024':'1024纯LG','hybrid1024':'1024轻量＋恢复','lg512':'512纯LG','hybrid512':'512轻量＋恢复'}
COLORS={'lg1024':'#365F99','hybrid1024':'#359779','lg512':'#DAAE67','hybrid512':'#D36C30'}


def distribution(values):
    a=np.asarray(values,dtype=float)
    return None if not len(a) else dict(samples=len(a),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.percentile(a,95)))


def summary(rows):
    m=summarize(rows);decisions=[r['lightweight_tracking'] for r in rows]
    m.update(result_counts=dict(Counter(r['result'] for r in rows)),
        lightweight=dict(eligible=sum(d['eligible'] for d in decisions),attempted=sum(d['attempted'] for d in decisions),
            used=sum(d['used'] for d in decisions),fallback=sum(d['fallback'] for d in decisions),
            confirmed_outputs=sum(r['result']=='accepted_ground_point' and r['lightweight_tracking']['used'] for r in rows),
            outer_rejections=sum(r['result'] not in ('accepted_ground_point','awaiting_confirmation') and
                                 r['lightweight_tracking']['used'] for r in rows),
            trial_ms=distribution([d['ms'] for d in decisions if d['attempted']]),
            reasons=dict(Counter(d['reason'] for d in decisions))))
    return m


def load(directory):
    protocol=json.loads((directory/'protocol.json').read_text());settings=protocol['matcher_parameters']
    expected_map=json.loads((directory/'active_map.json').read_text())
    evidence={};metrics={};fixed_rows={}
    transform=expected_map['transform'];camera=protocol['camera']['camera_matrix']
    sampling=math.sqrt(abs(transform[1]*transform[5]-transform[2]*transform[4]))
    for sequence in SEQUENCES:
        frames=json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text())
        if any(digest(INPUTS/f['file'])!=f['sha256'] for f in frames):raise ValueError('Exposure changed')
        truth=reference(directory,sequence,frames)
        source=directory/'runs'/sequence/'onnx/lg1024_r0/diagnostics.jsonl'
        manifest=json.loads((directory/(sequence+'_fixed_hypotheses.json')).read_text())
        if digest(source)!=manifest['source_sha256']:raise ValueError('Fixed baseline source changed')
        baseline=[json.loads(line) for line in source.read_text().splitlines()];hypotheses=manifest['hypotheses']
        if [h['fixed_index'] for h in hypotheses]!=list(FIXED_INDICES):raise ValueError('Fixed sampling changed')
        for h in hypotheses:
            first=baseline[h['fixed_index']]['alignment_attempts'][0]
            if h!=dict(fixed_index=h['fixed_index'],centre=first['actual_centre'],angle_deg=first['angle_deg'],size_px=first['size_px']):
                raise ValueError('Fixed hypothesis not the first baseline candidate')
        evidence[sequence]={};metrics[sequence]={};fixed_rows[sequence]={}
        for arm,override in ARMS.items():
            rows=[];micro=[];expected_onnx=dict(protocol['onnx_parameters'],**override)
            for repetition in (0,1):
                path=directory/'runs'/sequence/'onnx'/f'{arm}_r{repetition}'
                session=json.loads((path/'session.json').read_text());complete=json.loads((path/'completion.json').read_text())
                if json.loads((path/'onnx_settings.json').read_text())!=expected_onnx:raise ValueError('ONNX controls changed')
                if session['map']!=expected_map or any(session[k] for k in ('runtime_truth','vins_started','ukf_started','gui')):
                    raise ValueError('Map/runtime isolation changed')
                for k,v in session['matcher'].items():
                    if k!='expected_scale' and k in settings and settings[k]!=v:raise ValueError('Matcher gate changed')
                expected_scale=protocol['sequences'][sequence]['height_m']/math.sqrt(camera[0]*camera[4])/sampling
                if session['matcher']['expected_scale']!=expected_scale:raise ValueError('Scale changed')
                for group,prefix in (('kernel',''),('alignment','alignment_')):
                    if any(settings[prefix+k]!=v for k,v in session[group].items()):raise ValueError('Shared controls changed')
                raw=[json.loads(line) for line in (path/'diagnostics.jsonl').read_text().splitlines()]
                if (complete['state']!='completed' or complete['frames']!=60 or
                        [r['stamp_ns'] for r in raw]!=[f['stamp_ns'] for f in frames] or
                        [r['record_ns'] for r in raw]!=[f['record_ns'] for f in frames]):raise ValueError('Unequal/incomplete exposures')
                previous={k:0 for k in ('reference_cache_hits','reference_cache_misses','query_cache_hits','query_cache_misses')}
                for row in raw:
                    d=row['lightweight_tracking']
                    if d['enabled']!=override['onnx_tracking_enabled'] or row.get('vins_prediction_applied',False):
                        raise ValueError('Tracking/prediction switch changed')
                    if d['attempted']!=(d['used'] or d['fallback']) or d['used'] and d['fallback']:
                        raise ValueError('Invalid tracking accounting')
                    if not override['onnx_tracking_enabled'] and d['attempted']:raise ValueError('Baseline uses lightweight matcher')
                    if d['attempted'] and row['stages'].get('lightweight_matcher',{}).get('calls')!=1:
                        raise ValueError('Missing actual lightweight call')
                    if d['used'] and row['stages'].get('lightglue',{}).get('calls',0):raise ValueError('Lightweight-only path calls LG')
                    if d['fallback'] and not row['stages'].get('lightglue',{}).get('calls',0):raise ValueError('Failed trial did not restore LG')
                    row.update(repetition=repetition,reference_valid=truth[row['stamp_ns']]['valid'])
                    if row['result']=='accepted_ground_point' and row['reference_valid']:
                        row['reference_error_m']=float(np.linalg.norm(np.asarray(row['local_xy_m'])-truth[row['stamp_ns']]['xy']))
                    for key,label in (('reference_cache_hits','_reference_hit_delta'),('reference_cache_misses','_reference_miss_delta'),
                                      ('query_cache_hits','_query_hit_delta'),('query_cache_misses','_query_miss_delta')):
                        row[label]=row[key]-previous[key];previous[key]=row[key]
                rows.extend(raw)
                path=directory/'fixed_hypothesis'/sequence/f'{arm}_r{repetition}'
                complete=json.loads((path/'completion.json').read_text());fixed=[json.loads(line) for line in (path/'diagnostics.jsonl').read_text().splitlines()]
                if complete['state']!='completed' or complete['onnx']!=expected_onnx or complete['pairs']!=10 or len(fixed)!=10:
                    raise ValueError('Incomplete fixed session')
                for row,h in zip(fixed,hypotheses):
                    if (row['hypothesis']!=h or row['fixed_index']!=h['fixed_index'] or row['arm']!=arm or
                            row['repetition']!=repetition or row['stamp_ns']!=frames[h['fixed_index']]['stamp_ns']):
                        raise ValueError('Unequal fixed hypotheses')
                micro.extend(fixed)
            evidence[sequence][arm]=rows;metrics[sequence][arm]=summary(rows)
            metrics[sequence][arm]['per_repetition']=[summary([r for r in rows if r['repetition']==i]) for i in (0,1)]
            fixed_rows[sequence][arm]=micro
    pooled={arm:summary([r for n in SEQUENCES for r in evidence[n][arm]]) for arm in ARMS};micro={}
    for budget in (1024,512):
        arms=(f'lg{budget}',f'hybrid{budget}');mappings={a:{(n,r['repetition'],r['fixed_index']):r for n in SEQUENCES
            for r in fixed_rows[n][a]} for a in arms}
        stages={arms[0]:'lightglue',arms[1]:'lightweight_matcher'}
        common=set.intersection(*(set(k for k,r in v.items() if r['stages'].get(stages[a],{}).get('calls')==1)
                                  for a,v in mappings.items()))
        for a,values in mappings.items():
            micro[a]=dict(evaluations=len(values),actual_calls=sum(r['stages'].get(stages[a],{}).get('calls',0) for r in values.values()),
                common_pairs=len(common),matcher_ms=distribution([values[k]['stages'][stages[a]]['ms'] for k in sorted(common)]),
                hypothesis_ms=distribution([values[k]['processing_ms'] for k in sorted(common)]),
                result_counts=dict(Counter(r['result'] for r in values.values())))
    return evidence,metrics,pooled,micro,protocol


def graphics(out,metrics,pooled,micro):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
        'axes.unicode_minus':False,'font.size':10,'axes.grid':True,'grid.alpha':.2})
    names=('40_2','60_2','80_2','60_3','60_4');x=np.arange(5);plots=[]
    def finish(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=190,bbox_inches='tight')
        plt.close(fig);plots.append(name)
    fig,axes=plt.subplots(2,2,figsize=(15,10),constrained_layout=True)
    for i,budget in enumerate((1024,512)):
        for j,key in enumerate(('mean','p95')):
            ax=axes[i,j]
            for k,a in enumerate((f'lg{budget}',f'hybrid{budget}')):
                ax.bar(x+(k-.5)*.32,[metrics[n][a]['processing_ms'][key] for n in names],.32,color=COLORS[a],label=LABELS[a])
            ax.set_xticks(x,names);ax.set_ylabel('ms／曝光');ax.set_title(f'{budget}点：完整搜索{key}');ax.legend()
    fig.suptitle('同点数开关对照：轻量尝试与LightGlue恢复均计入总耗时；不混入FP16或VINS')
    finish(fig,'01_完整搜索平均与尾部耗时')
    fig,axes=plt.subplots(2,2,figsize=(15,10),constrained_layout=True)
    for i,budget in enumerate((1024,512)):
        for j,(key,title) in enumerate((('position_consistency_precision','10m位置一致精准率'),('correct_output_coverage','10m一致输出覆盖率'))):
            ax=axes[i,j]
            for k,a in enumerate((f'lg{budget}',f'hybrid{budget}')):
                vals=[metrics[n][a]['thresholds_m']['10'][key] for n in names]
                ax.bar(x+(k-.5)*.32,[100*v if v is not None else np.nan for v in vals],.32,color=COLORS[a],label=LABELS[a])
                for idx,v in enumerate(vals):
                    if v is None:ax.text(x[idx]+(k-.5)*.32,2,'N/A',ha='center')
            ax.set_ylim(0,110);ax.set_xticks(x,names);ax.set_ylabel('%');ax.set_title(f'{budget}点：{title}');ax.legend()
    fig.suptitle('独立锚定姿态＋标称地平面，仅离线位置一致性；无输出精准率N/A')
    finish(fig,'02_位置一致精准率与覆盖率')
    fig,axes=plt.subplots(1,2,figsize=(16,6),constrained_layout=True)
    for ax,budget in zip(axes,(1024,512)):
        arm=f'hybrid{budget}'
        for k,(key,label) in enumerate((('attempted','实际轻量尝试'),('used','通过强门槛'),('fallback','同曝光LG恢复'),('confirmed_outputs','轻量最终确认'))):
            ax.bar(x+(k-1.5)*.18,[metrics[n][arm]['lightweight'][key] for n in names],.18,label=label)
        ax.set_xticks(x,names);ax.set_ylabel('次数／120次处理');ax.set_title(f'{budget}点：触发与恢复，未触发不冒充轻量成功');ax.legend(fontsize=8)
    finish(fig,'03_轻量触发与恢复计数')
    arms=list(ARMS);xx=np.arange(len(arms));fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
    for j,key in enumerate(('mean','p50','p95')):
        axes[0].bar(xx+(j-1)*.24,[(micro[a]['matcher_ms'] or {}).get(key,np.nan) for a in arms],.24,label=key)
        axes[1].bar(xx+(j-1)*.24,[(micro[a]['hypothesis_ms'] or {}).get(key,np.nan) for a in arms],.24,label=key)
    for ax,title in zip(axes,('固定同模板的单次匹配原语','固定同模板的完整几何候选')):
        ax.set_xticks(xx,[LABELS[a] for a in arms],rotation=10);ax.set_ylabel('ms');ax.set_title(title);ax.legend()
    fig.suptitle('强制MNN反事实微基准：只比较两组均实际调用的共同配对，不代表可发布定位成功率')
    finish(fig,'04_固定候选单次匹配成本')
    fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True);bottom=np.zeros(len(arms))
    for key,label,color in (('query_extract','查询特征','#76AC99'),('reference_extract','参考特征','#547CAC'),
                            ('lightglue','LightGlue','#A179B3'),('lightweight_matcher','轻量MNN','#DC9E4F'),('map_warp','地图重采样','#B0B970')):
        vals=np.array([pooled[a]['stages'].get(key,{}).get('ms_per_exposure',0.) for a in arms])
        axes[0].bar(xx,vals,bottom=bottom,label=label,color=color);bottom+=vals
    rest=np.maximum([pooled[a]['processing_ms']['mean'] for a in arms]-bottom,0)
    axes[0].bar(xx,rest,bottom=bottom,label='其他几何／确认／调度',color='#B3BBC4')
    axes[0].set_ylabel('平均ms／曝光');axes[0].set_title('完整路径成本，未重复叠加嵌套计时');axes[0].legend(fontsize=8)
    axes[1].bar(xx,[pooled[a]['stages'].get('lightglue',{}).get('calls_per_exposure',0) for a in arms],color=[COLORS[a] for a in arms])
    axes[1].set_ylabel('实际调用／曝光');axes[1].set_title('LightGlue调用频率（不是定位覆盖率）')
    for ax in axes:ax.set_xticks(xx,[LABELS[a] for a in arms],rotation=10)
    finish(fig,'05_阶段开销与LightGlue调用频率')
    return plots


def report(directory):
    evidence,metrics,pooled,micro,protocol=load(directory)
    out=directory/'analysis';out.mkdir(exist_ok=False)
    save(out/'metrics.json',dict(created_utc=utc(),sequences=metrics,pooled=pooled,micro=micro,
        independent_exposures=300,repetitions=2,arms=ARMS,fp32=True))
    fields=('sequence','arm','exposures','confirmations','mean_ms','p50_ms','p95_ms','precision_5m','precision_10m','precision_20m',
        'coverage_10m','lightweight_attempted','lightweight_used','lightweight_fallback','lightweight_confirmed',
        'lightglue_calls_per_exposure','cost_per_consistent_10m_ms')
    with (out/'五序列轻量跟踪指标.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for n in SEQUENCES:
            for a,m in metrics[n].items():
                writer.writerow(dict(sequence=n,arm=a,exposures=m['exposures'],confirmations=m['confirmations'],
                    mean_ms=m['processing_ms']['mean'],p50_ms=m['processing_ms']['p50'],p95_ms=m['processing_ms']['p95'],
                    **{'precision_'+k+'m':m['thresholds_m'][k]['position_consistency_precision'] for k in ('5','10','20')},
                    coverage_10m=m['thresholds_m']['10']['correct_output_coverage'],
                    **{'lightweight_'+k:m['lightweight'][k] for k in ('attempted','used','fallback')},
                    lightweight_confirmed=m['lightweight']['confirmed_outputs'],
                    lightglue_calls_per_exposure=m['stages'].get('lightglue',{}).get('calls_per_exposure',0),
                    cost_per_consistent_10m_ms=m['compute_ms_per_consistent_output_10m']))
    with (out/'全部失败与输出状态.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=('sequence','arm','repetition','result','count'));writer.writeheader()
        for n in SEQUENCES:
            for a in ARMS:
                for rep in (0,1):
                    counts=Counter(r['result'] for r in evidence[n][a] if r['repetition']==rep)
                    writer.writerows(dict(sequence=n,arm=a,repetition=rep,result=k,count=v) for k,v in sorted(counts.items()))
    plots=graphics(out,metrics,pooled,micro);percent=lambda v:'N/A' if v is None else f'{100*v:.1f}%'
    lines=['# 第二步：轻量跟踪匹配＋LightGlue恢复对照报告','','## 结论与汇总',
        '- 五序列相同60个原始CUDA曝光×四方案×两次反序处理：40个完整会话、2400次处理，对应300个原始曝光。另有400个固定候选反事实评估。',
        '- 1024点开关对照是主比较，512点开关对照独立回答当前用户点数配置下的收益；不把跨点数差异归因于轻量跟踪。FP32、模型、曝光、地图和全部原质量门槛不变，VINS辅助关闭。',
        '- 新开关默认false，用户当前512点score和传统后端选择保持不变。固定微基准更快不等于完整路径更快，不自动提升为部署默认。','',
        '|方案|完整均值／P95 ms|同点数耗时变化|10m位置一致精准率|10m一致覆盖|确认输出|实际轻量尝试／使用／恢复|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a,m in pooled.items():
        baseline=pooled['lg'+str(ARMS[a]['onnx_max_keypoints'])];d=m['lightweight']
        lines.append(f'|{LABELS[a]}|{m["processing_ms"]["mean"]:.1f}／{m["processing_ms"]["p95"]:.1f}|'
            f'{100*(m["processing_ms"]["total"]/baseline["processing_ms"]["total"]-1):+.2f}%|'
            f'{percent(m["thresholds_m"]["10"]["position_consistency_precision"])}|{percent(m["thresholds_m"]["10"]["correct_output_coverage"])}|'
            f'{m["confirmations"]}|{d["attempted"]}／{d["used"]}／{d["fallback"]}|')
    for budget in (1024,512):
        b,h=(pooled[p+str(budget)] for p in ('lg','hybrid'));d=h['lightweight']
        lines+=['',f'- **{budget}点**：轻量实际尝试{d["attempted"]}次，{d["used"]}次通过强门槛，{d["fallback"]}次同曝光回LightGlue；'
            f'最终确认的轻量输出{d["confirmed_outputs"]}次，外部确认拒绝{d["outer_rejections"]}次。10m一致输出由'
            f'{b["thresholds_m"]["10"]["correct"]}变为{h["thresholds_m"]["10"]["correct"]}。'
            '未触发样本不当作轻量匹配成功；原始曝光重复处理不构成独立航次。']
    lines+=['','## 1. 机制与恢复边界',
        '- 轻量路径不是光流积分，也不是旋转复用旧描述子。仍提取当前查询SuperPoint特征，与当前真实旋转／缩放地图模板的SuperPoint特征作单位化L2双向最近邻；要求最近／次近比<0.8、余弦相似度≥0.7。零向量和重复歧义不能充当对应。',
        '- 只在已确认锚点、无失败、至少原有3次连续确认、锚点新鲜、未到周期审计且近期有已确认LightGlue结果时尝试首候选。禁止真值、GNSS或VINS参与开关和选点。',
        '- 轻量结果执行同一MAGSAC、查询／模板和原地图双坐标几何、尺度、旋转历史检查；还必须满足原有更严格的30内点／50%内点率／15%覆盖／2px残差等强跟踪门槛，外部双曝光确认与跳变检查不取消。',
        '- 对应不足、几何失败或强门槛不足时，在同曝光同模板上重跑LightGlue；失败的轻量模型不能进入候选排名或提交锚点。精确缓存允许提取结果复用，全部轻量试探和恢复成本都计时。',
        '- 若外部连续确认最终拒绝轻量候选，清除轻量资格，下一曝光必须用LightGlue；本实现不在外部确认拒绝后对同曝光再次确认或累计两份证据。',
        '- 距上次**已确认LightGlue**达到3秒强制刷新；轻量结果不能续期。原5秒多候选审计保持不变，冷启动、失锁和审计使用原完整搜索。900ms仍是软预算，已经启动的恢复不可抢占。',
        '- 上述0.8／0.7／3秒是结果产生前预声明的工程值；本轮不根据真值调优，不降低LightGlue阈值0.5或任何原质量门槛。','','## 2. 五序列完整搜索结果',
        '|序列／方案|均值／P50／P95 ms|10m精准率|10m一致覆盖|确认输出／120|轻量尝试／通过／恢复|',
        '|---|---:|---:|---:|---:|---:|']
    for n in ('40_2','60_2','80_2','60_3','60_4'):
        for a,m in metrics[n].items():
            t=m['processing_ms'];d=m['lightweight']
            lines.append(f'|{n}／{LABELS[a]}|{t["mean"]:.1f}／{t["p50"]:.1f}／{t["p95"]:.1f}|'
                f'{percent(m["thresholds_m"]["10"]["position_consistency_precision"])}|{percent(m["thresholds_m"]["10"]["correct_output_coverage"])}|'
                f'{m["confirmations"]}|{d["attempted"]}／{d["used"]}／{d["fallback"]}|')
    lines+=['','## 3. 固定候选反事实：隔离匹配计算，不冒充连续定位',
        '- 每序列10个预声明曝光，冻结1024点纯LG首候选的真实中心／角度／大小，不筛成功、不看真值；对同一候选强制MNN或LightGlue，不启用连续状态机／恢复／确认。',
        '- 匹配原语只比较同点数两组均实际调用一次的共同配对；缺调用不记作0ms。单候选几何通过数不是位置精准率。',
        '|方案|评估／实际调用／共同配对|匹配原语均值／P50／P95 ms|完整候选均值ms|', '|---|---:|---:|---:|']
    for a,m in micro.items():
        t=m['matcher_ms'];value='N/A' if t is None else f'{t["mean"]:.2f}／{t["p50"]:.2f}／{t["p95"]:.2f}'
        lines.append(f'|{LABELS[a]}|{m["evaluations"]}／{m["actual_calls"]}／{m["common_pairs"]}|{value}|{num((m["hypothesis_ms"] or {}).get("mean"))}|')
    lines+=['','## 4. 阈值敏感性、有效输出成本与失败',
        '|方案|5m精准率／覆盖|10m精准率／覆盖|20m精准率／覆盖|每10m一致输出计算成本ms|', '|---|---:|---:|---:|---:|']
    for a,m in pooled.items():
        values=[percent(m['thresholds_m'][k]['position_consistency_precision'])+'／'+percent(m['thresholds_m'][k]['correct_output_coverage']) for k in ('5','10','20')]
        lines.append('|'+LABELS[a]+'|'+'|'.join(values)+'|'+num(m['compute_ms_per_consistent_output_10m'])+'|')
    lines+=['','全部输出／失败状态见`全部失败与输出状态.csv`，包括匹配不足、内点不足、几何拒绝、等待确认和跳变拒绝；没有输出时精准率N/A。',
        '同序列两次反序处理的指标保存在`metrics.json`的`per_repetition`；轻量未触发原因与同曝光恢复计数均保留，不把无触发解释为轻量成功。',
        '','## 5. 配置与证据边界',
        '- 在`fgi_vig_fusion.yaml`的第三部分`vps.onnx`新增`onnx_tracking_enabled: false`、`onnx_tracking_refresh_s: 3.0`、`onnx_tracking_ratio: 0.8`、`onnx_tracking_min_similarity: 0.7`；原点数512 score及后端选择未改。用户若启用需重启节点，传统后端不使用该开关。',
        '- 本轮只共用此前仍在有效期内的同区域地图，不下载新地图／数据集，不改写原图像、像素、采集与记录时间、标定、真值或历史结果，不操作SUPERVINS，不关机。模型与桥接库保持FP32原样。',
        '- 精准率仍是官方姿态＋独立单点锚定＋标称地平面射线的离线位置一致性，不是逐像素对应真值或测绘认证。以有参考确认输出为精准率分母，以全部有参考输入为覆盖分母；相同曝光重复处理不增加独立样本量。',
        '- 真值仅在所有匹配退出后读取。计时包括轻量试探、恢复、几何、确认和调度，不含模型预热、磁盘读取、地图校验、ROS传输和VINS并发，不认证全航程实时性。LightGlue与MNN的置信度语义分别记录，不能将余弦相似度冒充LightGlue概率。',
        '- `protocol.json`、前后源码快照、每会话ONNX与共享配置、原始诊断、资源记录和SHA-256均保留。研究失败不覆盖重跑，不进行事后阈值筛选。','','## 6. 图表']
    for p in plots:lines+=['',f'### {p}',f'![{p}]({p}.png)',f'[矢量PDF]({p}.pdf)']
    (out/'中文轻量跟踪与LightGlue恢复对照报告.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({a:dict(mean_ms=m['processing_ms']['mean'],correct_10m=m['thresholds_m']['10']['correct'],
                           lightweight=m['lightweight']) for a,m in pooled.items()},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();report(args.directory.resolve())
