#!/usr/bin/env python3
"""Chinese report and figures for the sequential classical/ONNX VPS study."""
from collections import Counter
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


LABELS={'classical_before':'传统原搜索','classical_after':'传统＋朝向尺度缓存',
        'onnx_before':'深度原搜索','onnx_after':'深度＋朝向尺度缓存',
        'classical_after_cap1024':'传统改进／1024点上限',
        'classical_after_uncached':'传统改进／无缓存'}
ORDER=list(LABELS)[:4]


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def percentile(values,q):
    a=np.asarray([v for v in values if v is not None and np.isfinite(v)],dtype=float)
    return float(np.percentile(a,q)) if len(a) else None


def number(value,digits=1):
    return '—' if value is None else f'{value:.{digits}f}'


def summary(data,origin,windows=((40,350),)):
    confirmed=[r for r in data if r['result']=='accepted_ground_point']
    times=[r['stamp']-origin for r in confirmed]
    successful_bins={int(t) for t in times if any(start<=t<end for start,end in windows)}
    longest=run=0
    gaps=[]
    for start,end in windows:
        run=0
        for second in range(start,end):
            run=run+1 if second in successful_bins else 0
            longest=max(longest,run)
        gaps.extend(np.diff([float(start),*[t for t in times if start<=t<=end],float(end)]))
    estimated=[1000*r['image_age_at_start_s']+r['processing_ms'] for r in data if 'image_age_at_start_s' in r]
    return dict(attempts=len(data),unique_exposures=len({r['stamp'] for r in data}),
        single_frame_candidates=sum(r.get('single_frame_result')=='accepted_ground_point' for r in data),
        confirmed=len(confirmed),confirmed_fraction=len(confirmed)/max(1,len(data)),
        confirmed_bins=len(successful_bins),confirmed_output_hz=len(confirmed)/sum(end-start for start,end in windows),
        longest_confirmed_bin_run=longest,max_confirmation_gap_s=float(max(gaps)),
        first_confirmation_offset_s=min(times) if times else None,
        compute_p50_ms=percentile([r['processing_ms'] for r in data],50),
        compute_p95_ms=percentile([r['processing_ms'] for r in data],95),
        estimated_end_to_end_p95_ms=percentile(estimated,95),
        negative_start_age_frames=sum(r.get('image_age_at_start_s',0)<0 for r in data),
        over_1s=sum(r['processing_ms']>1000 for r in data),
        kernel_attempts=sum(len(r.get('cold_attempts',[])) for r in data),
        budget_overrun_frames=sum(r.get('budget_overrun',False) for r in data),
        observed_ambiguous_frames=sum(r.get('observed_spatial_ambiguity',False) for r in data),
        query_features_p50=percentile([r.get('query_features') for r in data],50),
        reference_features_p50=percentile([r.get('reference_features') for r in data],50),
        reference_cache_hits=max((r.get('reference_cache_hits',0) for r in data),default=0),
        query_cache_hits=max((r.get('query_cache_hits',0) for r in data),default=0),
        result_counts=dict(Counter(r['result'] for r in data)))


def contingency(a,b):
    aa={r['stamp_ns']:r['result']=='accepted_ground_point' for r in a}
    bb={r['stamp_ns']:r['result']=='accepted_ground_point' for r in b}
    if set(aa)!=set(bb):raise ValueError('Paired samples differ')
    counts=Counter((aa[k],bb[k]) for k in aa)
    return dict(both=counts[True,True],only_a=counts[True,False],only_b=counts[False,True],neither=counts[False,False])


def report(directory):
    directory=Path(directory)
    conditions=json.loads((directory/'conditions.json').read_text())
    origin=conditions['settings']['experiment']['bag_start_unix_s']
    live={label:rows(directory/label/'diagnostics.jsonl') for label in ORDER}
    paired={label:rows(directory/'paired'/(label+'.jsonl')) for label in LABELS}
    expected=[r['stamp_ns'] for r in conditions['fixed_frames']]
    for frame in conditions['fixed_frames']:
        path=Path(conditions['fixed_inputs'])/frame['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=frame['sha256']:
            raise ValueError('Fixed camera input changed after protocol freeze')
    for data in paired.values():
        if [r['stamp_ns'] for r in data]!=expected:raise ValueError('Incomplete paired evidence')
    for label in ORDER:
        completion=json.loads((directory/label/'completion.json').read_text())
        session=json.loads((directory/label/'session.json').read_text())
        if completion['state']!='auto_closed_after_playback' or not completion['playback_finished_utc']:
            raise ValueError('A full-sequence run was interrupted')
        if (session['min_inliers']!=20 or session['min_inlier_ratio']!=.3 or not session['study_confirmation'] or
                any(session[key] for key in ('vins_started','ukf_started','rviz_started','gnss_replayed'))):
            raise ValueError('Live study gates/isolation differ')
        if len({r['stamp'] for r in live[label]})!=len(live[label]):raise ValueError('Repeated live exposure')
        if completion['published_count']!=sum(r['result']=='accepted_ground_point' for r in live[label]):
            raise ValueError('Published counter differs from diagnostics')
    live_stats={k:summary(v,origin) for k,v in live.items()}
    paired_stats={k:summary(v,origin,((120,150),(280,310))) for k,v in paired.items()}
    resources={k:rows(directory/(k+'_resources.jsonl')) for k in ORDER}
    for k in ORDER:
        live_stats[k].update(sampled_peak_tree_rss_mib=percentile([r['rss_mib'] for r in resources[k]],100),
            mean_tree_cpu_one_core_percent=float(np.mean([r['cpu_one_core_percent'] for r in resources[k]])))
    common=set.intersection(*[{r['stamp'] for r in live[k]} for k in ORDER])
    common_stats={k:summary([r for r in live[k] if r['stamp'] in common],origin) for k in ORDER}
    timings=json.loads((directory/'live_timings.json').read_text())
    transitions=[]
    for i,timing in enumerate(timings):
        completion=timing['completion']
        finished=datetime.fromisoformat(completion['playback_finished_utc'])
        closed=datetime.fromisoformat(completion['closed_utc'])
        next_start=datetime.fromisoformat(timings[i+1]['started_utc']) if i+1<len(timings) else None
        transitions.append(dict(label=timing['label'],finish_to_exit_s=(closed-finished).total_seconds(),
            finish_to_next_start_s=(next_start-finished).total_seconds() if next_start else None))
    pairs={f'{a}_vs_{b}':contingency(paired[a],paired[b]) for a,b in
        [('classical_before','classical_after'),('onnx_before','onnx_after'),
         ('classical_after','onnx_after'),('classical_after_cap1024','onnx_after'),
         ('classical_after_uncached','classical_after')]}
    analysis=directory/'analysis';analysis.mkdir(exist_ok=False)
    results=dict(live=live_stats,paired=paired_stats,common_live_exposures=len(common),
        common_live=common_stats,paired_contingencies=pairs,auto_close_transitions=transitions,
        caveat='Candidate/confirmation counts, not geographic accuracy/recall/ATE. One sequence, fixed order, no randomized thermal control.')
    (analysis/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for name,data in [('实时主对照',live_stats),('固定曝光对照',paired_stats)]:
        fields=['label','attempts','single_frame_candidates','confirmed','confirmed_fraction','compute_p50_ms',
                'compute_p95_ms','estimated_end_to_end_p95_ms','over_1s','query_features_p50','reference_features_p50']
        with (analysis/(name+'.csv')).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for label,value in data.items():writer.writerow(dict(label=label,**{k:value[k] for k in fields[1:]}))
    plot(analysis,live,paired,live_stats,paired_stats,resources,origin)
    lines=['# 传统与深度FW-VPS：朝向／尺度／缓存改进对照', '',
        '## 结论摘要', '']
    a,b=live_stats['classical_before'],live_stats['classical_after']
    c,d=live_stats['onnx_before'],live_stats['onnx_after']
    lines += [f'- 传统搜索改进前→后：实时确认输出 **{a["confirmed"]}→{b["confirmed"]}帧**，计算P95 **{number(a["compute_p95_ms"])}→{number(b["compute_p95_ms"])}ms**。',
        f'- 深度搜索改进前→后：实时确认输出 **{c["confirmed"]}→{d["confirmed"]}帧**，计算P95 **{number(c["compute_p95_ms"])}→{number(d["compute_p95_ms"])}ms**。',
        f'- 改进后传统与深度：确认帧分别为 **{b["confirmed"]}／{d["confirmed"]}**；计算P95分别为 **{number(b["compute_p95_ms"])}／{number(d["compute_p95_ms"])}ms**。',
        '- **确认数量不是正确定位数，不是地理召回率／准确率／ATE。**这里只比较现有模型、参数与单一FGI序列的候选可用性、计算和资源成本。', '',
        '## 1. 方法与公平性', '',
        '- 四组顺序运行：传统原搜索、传统改进、深度原搜索、深度改进。每组从0秒以1.0倍回放完整约422.47秒，仅40–350秒巡航段匹配。',
        '- 相同Mapbox底图、原始header／标定、共享CUDA去畸变、1Hz调度、20独立内点／30%及局部／原图几何门控；不启动VINS、UKF、回环、RViz，不重放GNSS，不录像。',
        '- 四组统一采用连续曝光＋位置＋朝向确认。原搜索基线仅统一确认门控，保留原全图／跟踪子集／粗筛流程；因此不是简单重抄旧实验发布数。',
        '- 改进方案同为8朝向优先、按需240／300／375像素尺度、最多3假设、900ms软准入预算，确认后局部跟踪。未确认候选只作搜索提示。',
        '- 传统为CPU AKAZE＋CUDA Hamming，深度为SuperPoint＋LightGlue／ORT CUDA；传统部署上限16000点，深度1024点。原搜索查询缩放0.5，局部核1.0；传统核Lowe阈值0.75、原流程0.8，深度LG分数0.5。',
        '- **主对照是部署流程比较，不是只替换算子的严格因果试验。**补充传统1024点上限控制、传统无缓存控制及相同60曝光对照；不把Lowe margin和LG分数直接当同一置信概率。',
        f'- 地图SHA-256：`{conditions["map_sha256"]}`。未下载新地图，所有组使用同一有效本机缓存；不直接把新图结果与旧地图实验归因比较。',
        '- 固定曝光补充使用先前已研究的120–149、280–309秒共60帧，原header不变，固定CPU去畸变；**不是新的留出集，也不声称CPU／CUDA像素等价**。两个窗口各自冷启动。',
        '- 顺序固定、未随机化热状态，只有一次完整运行／组；不报告统计显著性或跨航次泛化。', '',
        '## 2. 完整序列实时可视化主对照', '',
        '|策略|尝试帧|单帧候选|确认帧|确认／尝试|确认覆盖秒格／310|计算P50 ms|计算P95 ms|估计端到端P95 ms|>1秒帧|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,s in live_stats.items():
        lines.append(f'|{LABELS[k]}|{s["attempts"]}|{s["single_frame_candidates"]}|{s["confirmed"]}|{s["confirmed_fraction"]:.1%}|'
            f'{s["confirmed_bins"]}|{number(s["compute_p50_ms"])}|{number(s["compute_p95_ms"])}|{number(s["estimated_end_to_end_p95_ms"])}|{s["over_1s"]}|')
    lines += ['', '“单帧候选”是时序确认前已通过匹配／几何／本次搜索歧义检查的候选；确认按帧计，不是独立重定位次数。',
        '端到端为`image_age_at_start_s×1000 + processing_ms`的估计，仿真/clock在同步匹配期间可能陈旧，',
        '不是独立接收端测得的发布时延，也不包括完整屏幕呈现。负起始图像年龄未裁剪，计数见metrics.json。', '',
        '![实时覆盖与时延](01_实时覆盖与时延.png)', '',
        '## 3. 连续性、实际曝光重叠与资源', '',
        '|策略|首次确认偏移s|最大确认间隔s（含巡航边界）|最长连续确认秒格|有效输出Hz|采样峰值进程树RSS MiB|平均CPU（100%=1核）|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k,s in live_stats.items():
        lines.append(f'|{LABELS[k]}|{number(s["first_confirmation_offset_s"])}|{number(s["max_confirmation_gap_s"])}|{s["longest_confirmed_bin_run"]}|'
            f'{number(s["confirmed_output_hz"],3)}|{number(s["sampled_peak_tree_rss_mib"])}|{number(s["mean_tree_cpu_one_core_percent"])}|')
    lines += ['', f'四组共同诊断采集时间戳：**{len(common)}个**。实时1Hz定时器与计算成本不同，实际处理曝光并不保证逐帧相同；',
        '共同曝光统计见metrics.json，不用不同实时采样集合宣称严格算子因果收益。固定曝光对照另列。',
        '资源每0.5秒采样整个viewer／播放器／CUDA去畸变进程树；RSS求和可能重复共享页，不是独占内存，更不是GPU显存。',
        'CPU均值含完整回放中的起降预览、匹配和绘图；并非纯算子计时。不新增传感器时间审计。', '',
        '![连续性](02_确认时序.png)', '', '![资源与特征](03_资源与特征预算.png)', '',
        '## 4. 相同60曝光补充对照', '',
        '|策略|单帧候选／60|确认帧／60|计算P50 ms|计算P95 ms|核假设总数|参考缓存命中|查询缓存命中|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,s in paired_stats.items():
        lines.append(f'|{LABELS[k]}|{s["single_frame_candidates"]}|{s["confirmed"]}|{number(s["compute_p50_ms"])}|{number(s["compute_p95_ms"])}|'
            f'{s["kernel_attempts"]}|{s["reference_cache_hits"]}|{s["query_cache_hits"]}|')
    pa,pb=paired_stats['classical_before'],paired_stats['classical_after']
    pd=paired_stats['onnx_after'];pc=paired_stats['classical_after_cap1024'];pu=paired_stats['classical_after_uncached']
    lines += ['', f'- 固定曝光中传统原搜索→改进：确认 **{pa["confirmed"]}→{pb["confirmed"]}／60**；计算P95 **{number(pa["compute_p95_ms"])}→{number(pb["compute_p95_ms"])}ms**。',
        f'- 相同1024点上限的传统改进与深度改进：确认 **{pc["confirmed"]}／{pd["confirmed"]}**，计算P95 **{number(pc["compute_p95_ms"])}／{number(pd["compute_p95_ms"])}ms**。相同点数上限不等于相同实际点数或完全相同算子计算工作量。',
        f'- 传统改进无缓存→有缓存：确认 **{pu["confirmed"]}→{pb["confirmed"]}**，计算P95 **{number(pu["compute_p95_ms"])}→{number(pb["compute_p95_ms"])}ms**。',
        '- 缓存仅复用同曝光／精确像素／预处理的特征。模板键另含地图来源、中心、朝向、尺度、分辨率及提取设置；不旋转描述子冒充重新提取。CUDA参考匹配器仍按模板构建，不缓存伪造对应。',
        '- 时间预算导致尝试序列及后续锚点可能不同，所以无缓存／有缓存比较仍不是固定假设路径的纯缓存因果估计。固定曝光减少了输入差异，但不消除状态反馈差异。',
        '- 固定曝光计算时间不含GUI绘制、PNG解码与有效期校验；地图特征准备时间另存`paired/*_setup.json`，不含全部ORT会话初始化。', '',
        '![固定曝光与预算](04_固定曝光对照.png)', '',
        '## 5. 配对差异（仅帧级描述统计）', '',
        '|A 对 B|两者确认|仅A确认|仅B确认|均未确认|', '|---|---:|---:|---:|---:|']
    for key,s in pairs.items():
        a_label,b_label=key.split('_vs_')
        lines.append(f'|{LABELS[a_label]} 对 {LABELS[b_label]}|{s["both"]}|{s["only_a"]}|{s["only_b"]}|{s["neither"]}|')
    lines += ['', '邻接曝光高度相关，不能把这60帧当成60次独立试验；不据此做独立伯努利显著性检验。', '',
        '![输出点分布](05_地表点分布_非真值.png)', '',
        '## 6. 失败、软预算与自动切换', '',
        '|策略|预算超出帧|观察到歧义帧|播放结束→退出s|播放结束→下一组启动s|',
        '|---|---:|---:|---:|---:|']
    for t in transitions:
        s=live_stats[t['label']]
        lines.append(f'|{LABELS[t["label"]]}|{s["budget_overrun_frames"]}|{s["observed_ambiguous_frames"]}|'
            f'{number(t["finish_to_exit_s"],3)}|{number(t["finish_to_next_start_s"],3)}|')
    coverage_winner='传统改进' if b['confirmed']>d['confirmed'] else '深度改进' if d['confirmed']>b['confirmed'] else '两者相同'
    speed_winner='传统改进' if b['compute_p95_ms']<d['compute_p95_ms'] else '深度改进' if d['compute_p95_ms']<b['compute_p95_ms'] else '两者相同'
    lines += ['', '每组完成后3秒触发关闭窗口，并停止本组子进程再启动下一组；实际间隔如表。',
        '900ms是停止追加假设的软预算，单次CUDA／AKAZE调用不能抢占；观察到0歧义不证明全图唯一。',
        '各类失败逐帧保留在JSONL，汇总见metrics.json；未降低内点或几何门槛，未将传统位置冒充深度观测。', '',
        '## 7. 能回答与不能回答的问题', '',
        f'- 本轮实时确认帧数量占优者：**{coverage_winner}**；计算P95较低者：**{speed_winner}**。这两个指标不替代定位精度。',
        f'- 传统改进的实时确认帧变化：**{b["confirmed"]-a["confirmed"]:+d}**，固定60曝光确认帧变化：**{pb["confirmed"]-pa["confirmed"]:+d}**。若两者方向不一致，不能称为稳定覆盖改进。',
        '- 可以回答：这套搜索／缓存在本FGI部署条件下是否改善传统流程的确认输出、连续性及成本，以及和深度流程相比各指标的取舍。',
        '- 不能回答：哪种算子地理精度更高、错误确认率更低、跨航次／跨场景更强。没有真值验收，确认更多可能包含更多一致性错误。',
        '- 如果传统组更快但确认更少，应表述为速度优势与覆盖损失，不能概括成“传统全面优于深度”；反之亦然。',
        '- 默认经典配置、原标定／轨迹／模型均保持；研究脚本不改写主配置，不收集或保存Mapbox凭据。下一步应在独立航次加入事后真值评估，再决定默认方案。', '',
        '## 证据索引', '',
        '- `conditions.json`：运行前冻结的参数、地图／输入／代码与保护哈希。',
        '- 四个实时组：session、playback_command、diagnostics、status、completion及控制台日志。',
        '- `*_resources.jsonl`：资源采样；`live_timings.json`：组间切换证据。',
        '- `paired/`：同曝光六组JSONL及准备配置；本目录PNG／PDF、CSV和metrics.json供复核。',
        '- `final_status.json`或`failure.json`：批次终态。中断失败不覆盖、不自动重跑。', '']
    (analysis/'中文对比报告.md').write_text('\n'.join(lines))
    (directory/'README.md').write_text('# 传统／深度VPS改进对照\n\n完整结果：[中文对比报告](analysis/中文对比报告.md)。\n\n'
        '四组全序列GUI回放＋六组固定60曝光对照；确认数量不是定位正确率。全部原始结果与负结果保留。\n')
    print('REPORT:',analysis/'中文对比报告.md',flush=True)


def plot(path,live,paired,live_stats,paired_stats,resources,origin):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    labels=[LABELS[k].replace('＋','\n＋') for k in ORDER]
    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(path/(name+'.png'),dpi=160)
        fig.savefig(path/(name+'.pdf'))
        plt.close(fig)
    x=np.arange(4)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    axes[0].bar(x-.18,[live_stats[k]['single_frame_candidates'] for k in ORDER],.36,label='单帧候选')
    axes[0].bar(x+.18,[live_stats[k]['confirmed'] for k in ORDER],.36,label='确认输出（非真值）')
    axes[0].legend();axes[0].set_ylabel('帧数')
    axes[1].bar(x-.18,[live_stats[k]['compute_p50_ms'] for k in ORDER],.36,label='计算P50')
    axes[1].bar(x+.18,[live_stats[k]['compute_p95_ms'] for k in ORDER],.36,label='计算P95')
    axes[1].axhline(1000,color='r',linestyle='--');axes[1].legend();axes[1].set_ylabel('毫秒')
    axes[2].bar(x,[live_stats[k]['estimated_end_to_end_p95_ms'] for k in ORDER])
    axes[2].set_ylabel('估计端到端P95毫秒（非接收端测量）')
    for axis in axes:axis.set_xticks(x,labels,rotation=10)
    fig.suptitle('FGI完整序列／统一20内点与30%门控／仅VPS')
    finish(fig,'01_实时覆盖与时延')
    fig,axes=plt.subplots(4,1,figsize=(15,8),sharex=True)
    colors={'accepted_ground_point':'#2b9348','awaiting_confirmation':'#f9c74f'}
    for axis,key in zip(axes,ORDER):
        data=live[key]
        axis.scatter([r['stamp']-origin for r in data],[1]*len(data),c=[colors.get(r['result'],'#d65a4a') for r in data],s=18)
        axis.set_yticks([1],[LABELS[key]]);axis.set_ylim(.5,1.5);axis.set_xlim(40,350)
    axes[-1].set_xlabel('原始采集时刻相对bag起点（秒）')
    fig.suptitle('绿：确认输出；黄：等待确认；红：未通过（未采样处不补造数据）')
    finish(fig,'02_确认时序')
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    axes[0].bar(x,[live_stats[k]['sampled_peak_tree_rss_mib'] for k in ORDER]);axes[0].set_ylabel('进程树RSS采样峰值 MiB（非GPU显存）')
    axes[1].bar(x,[live_stats[k]['mean_tree_cpu_one_core_percent'] for k in ORDER]);axes[1].set_ylabel('平均CPU百分比（100%=1核）')
    axes[2].bar(x-.18,[live_stats[k]['query_features_p50'] or 0 for k in ORDER],.36,label='查询点中位数')
    axes[2].bar(x+.18,[live_stats[k]['reference_features_p50'] or 0 for k in ORDER],.36,label='参考点中位数');axes[2].legend()
    for axis in axes:axis.set_xticks(x,labels,rotation=10)
    finish(fig,'03_资源与特征预算')
    keys=list(LABELS);xx=np.arange(len(keys));names=[LABELS[k].replace('＋','\n＋').replace('／','\n／') for k in keys]
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    axes[0].bar(xx-.18,[paired_stats[k]['single_frame_candidates'] for k in keys],.36,label='单帧候选')
    axes[0].bar(xx+.18,[paired_stats[k]['confirmed'] for k in keys],.36,label='确认帧');axes[0].set_ylim(0,60);axes[0].legend()
    axes[1].bar(xx,[paired_stats[k]['compute_p95_ms'] for k in keys]);axes[1].set_ylabel('计算P95毫秒（不含绘图）')
    for axis in axes:axis.set_xticks(xx,names,rotation=15)
    fig.suptitle('同一60曝光补充：固定CPU去畸变；不是新留出集或实时CUDA像素等价')
    finish(fig,'04_固定曝光对照')
    fig,axes=plt.subplots(2,2,figsize=(12,10))
    all_points=np.asarray([r['ref_centre'] for data in live.values() for r in data if r['result']=='accepted_ground_point']).reshape(-1,2)
    bounds=None
    if len(all_points):
        lower=all_points.min(axis=0)-20;upper=all_points.max(axis=0)+20
        bounds=lower,upper
    for axis,key in zip(axes.flat,ORDER):
        points=np.asarray([r['ref_centre'] for r in live[key] if r['result']=='accepted_ground_point']).reshape(-1,2)
        if len(points):axis.scatter(points[:,0],points[:,1],s=12)
        axis.set_title(LABELS[key]);axis.set_xlabel('原地图列像素');axis.set_ylabel('原地图行像素')
        if bounds is not None:
            lower,upper=bounds;axis.set_xlim(lower[0],upper[0]);axis.set_ylim(upper[1],lower[1])
        axis.set_aspect('equal',adjustable='box')
    fig.suptitle('确认地表点分布：统一像素坐标范围，不是地理真值或轨迹精度比较')
    finish(fig,'05_地表点分布_非真值')
