#!/usr/bin/env python3
"""Step-1 FP32 budget/selection report: accuracy plus isolated LightGlue latency."""
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np

from report_strategy_revision import reference,summarize,num
from run_keypoint_budget import ARMS,FIXED_INDICES
from run_strategy_revision import INPUTS,SEQUENCES,save,digest,utc


LABELS={'score1024':'高分1024','score768':'高分768','grid768':'均匀768','score512':'高分512','grid512':'均匀512'}
COLORS={'score1024':'#365F99','score768':'#77A8CD','grid768':'#369A78','score512':'#E3B773','grid512':'#D77535'}


def distribution(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return None
    return dict(samples=len(a),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.percentile(a,95)))


def load(directory):
    evidence={};metrics={};micro={};micro_rows={}
    protocol=json.loads((directory/'protocol.json').read_text())
    for sequence in SEQUENCES:
        frames=json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text())
        expected=[f['stamp_ns'] for f in frames];truth=reference(directory,sequence,frames)
        for frame in frames:
            if digest(INPUTS/frame['file'])!=frame['sha256']:raise ValueError('Protected image changed')
        evidence[sequence]={};metrics[sequence]={};micro_rows[sequence]={}
        fixed_manifest=json.loads((directory/(sequence+'_fixed_hypotheses.json')).read_text())
        source=directory/'runs'/sequence/'onnx/score1024_r0/diagnostics.jsonl'
        if digest(source)!=fixed_manifest['source_sha256']:raise ValueError('Fixed baseline source changed')
        baseline=[json.loads(line) for line in source.read_text().splitlines()]
        fixed=fixed_manifest['hypotheses']
        if [h['fixed_index'] for h in fixed]!=list(FIXED_INDICES):raise ValueError('Fixed hypothesis sampling changed')
        for h in fixed:
            first=baseline[h['fixed_index']]['alignment_attempts'][0]
            if (h['centre']!=first['actual_centre'] or h['angle_deg']!=first['angle_deg'] or
                    h['size_px']!=first['size_px']):raise ValueError('Fixed sampling no longer uses the first baseline candidate')
        fixed_by_index={h['fixed_index']:h for h in fixed}
        for arm,override in ARMS.items():
            rows=[];fixed_rows=[]
            for repetition in (0,1):
                run=directory/'runs'/sequence/'onnx'/f'{arm}_r{repetition}'
                session=json.loads((run/'session.json').read_text())
                onnx=json.loads((run/'onnx_settings.json').read_text())
                if any(onnx[k]!=v for k,v in override.items()):raise ValueError('Point budget/selection changed')
                if (onnx['onnx_match_threshold']!=.5 or onnx['onnx_selection_pool_size']!=1024 or
                        onnx['onnx_grid_rows']!=6 or onnx['onnx_grid_cols']!=8):raise ValueError('Frozen selection controls changed')
                if session['matcher']['min_inliers']!=20 or session['matcher']['min_inlier_ratio']!=.3:
                    raise ValueError('Quality gates changed')
                raw=[json.loads(line) for line in (run/'diagnostics.jsonl').read_text().splitlines()]
                if [r['stamp_ns'] for r in raw]!=expected:raise ValueError('Unequal fixed exposures')
                completed=json.loads((run/'completion.json').read_text())
                if completed['state']!='completed' or completed['frames']!=60:raise ValueError('Incomplete main session')
                previous={k:0 for k in ('reference_cache_hits','reference_cache_misses','query_cache_hits','query_cache_misses')}
                for row in raw:
                    row['repetition']=repetition;row['reference_valid']=truth[row['stamp_ns']]['valid']
                    if row['result']=='accepted_ground_point' and row['reference_valid']:
                        row['reference_error_m']=float(np.linalg.norm(np.asarray(row['local_xy_m'])-truth[row['stamp_ns']]['xy']))
                    for key,label in [('reference_cache_hits','_reference_hit_delta'),('reference_cache_misses','_reference_miss_delta'),
                            ('query_cache_hits','_query_hit_delta'),('query_cache_misses','_query_miss_delta')]:
                        row[label]=row[key]-previous[key];previous[key]=row[key]
                rows.extend(raw)
                path=directory/'fixed_hypothesis'/sequence/f'{arm}_r{repetition}'
                fixed_raw=[json.loads(line) for line in (path/'diagnostics.jsonl').read_text().splitlines()]
                if [r['fixed_index'] for r in fixed_raw]!=list(FIXED_INDICES):raise ValueError('Unequal microbenchmark inputs')
                if json.loads((path/'completion.json').read_text())['state']!='completed':raise ValueError('Incomplete micro session')
                for row in fixed_raw:
                    if row['hypothesis']!=fixed_by_index[row['fixed_index']]:raise ValueError('Hypotheses differ by arm')
                    if max(row['query_feature_count'],row['reference_feature_count'])>override['onnx_max_keypoints']:
                        raise ValueError('Selected point count exceeds limit')
                fixed_rows.extend(fixed_raw)
            evidence[sequence][arm]=rows;metrics[sequence][arm]=summarize(rows)
            metrics[sequence][arm]['per_repetition']=[summarize([r for r in rows if r['repetition']==i]) for i in (0,1)]
            micro_rows[sequence][arm]=fixed_rows
    pooled={arm:summarize([r for n in SEQUENCES for r in evidence[n][arm]]) for arm in ARMS}
    mappings={arm:{(n,r['repetition'],r['fixed_index']):r for n in SEQUENCES for r in micro_rows[n][arm]} for arm in ARMS}
    common=set.intersection(*(set(k for k,r in values.items() if r['stages'].get('lightglue',{}).get('calls')==1)
                              for values in mappings.values()))
    for arm,values in mappings.items():
        shared=[values[k] for k in sorted(common)]
        actual=[r for r in values.values() if r['stages'].get('lightglue',{}).get('calls')==1]
        micro[arm]=dict(evaluations=len(values),actual_lightglue_calls=len(actual),common_pairs=len(shared),
            common_single_call_ms=distribution([r['stages']['lightglue']['ms'] for r in shared]),
            all_single_call_ms=distribution([r['stages']['lightglue']['ms'] for r in actual]),
            common_full_hypothesis_ms=distribution([r['processing_ms'] for r in shared]),
            query_points=distribution([r['query_feature_count'] for r in shared]),
            reference_points=distribution([r['reference_feature_count'] for r in shared]),
            query_occupied_cells=distribution([r['query_occupied_grid_cells'] for r in shared]),
            reference_occupied_cells=distribution([r['reference_occupied_grid_cells'] for r in shared]),
            query_effective_cells=distribution([r['query_effective_cells'] for r in shared]),
            reference_effective_cells=distribution([r['reference_effective_cells'] for r in shared]),
            result_counts=dict(Counter(r['result'] for r in values.values())))
    return evidence,metrics,pooled,micro,micro_rows,protocol


def graphics(out,metrics,pooled,micro,micro_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
        'axes.unicode_minus':False,'font.size':10,'axes.grid':True,'grid.alpha':.2})
    names=['40_2','60_2','80_2','60_3','60_4'];arms=list(ARMS);x=np.arange(5);width=.15;plots=[]
    def finish(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=190,bbox_inches='tight')
        plt.close(fig);plots.append(name)
    fig,axes=plt.subplots(1,3,figsize=(20,6),constrained_layout=True)
    for ax,key,title in zip(axes,('mean','p50','p95'),('平均耗时','中位耗时P50','尾部耗时P95')):
        for j,arm in enumerate(arms):
            ax.bar(x+(j-2)*width,[metrics[n][arm]['processing_ms'][key] for n in names],width,color=COLORS[arm],label=LABELS[arm])
        ax.set_xticks(x,names);ax.set_ylabel('ms／曝光');ax.set_title(title);ax.legend(fontsize=8)
    fig.suptitle('五序列FP32完整状态搜索：相同曝光／地图／门控，VINS辅助关闭')
    finish(fig,'01_完整搜索耗时')
    fig,axes=plt.subplots(1,3,figsize=(20,6),constrained_layout=True)
    for ax,key,title in zip(axes,('precision','coverage','confirmation'),('10m位置一致精准率','10m一致输出覆盖率','确认输出率（不是精准率）')):
        for j,arm in enumerate(arms):
            values=[]
            for n in names:
                m=metrics[n][arm];v=(m['thresholds_m']['10']['position_consistency_precision'] if key=='precision' else
                    m['thresholds_m']['10']['correct_output_coverage'] if key=='coverage' else m['confirmation_fraction'])
                values.append(100*v if v is not None else np.nan)
            ax.bar(x+(j-2)*width,values,width,color=COLORS[arm],label=LABELS[arm])
            for i,v in enumerate(values):
                if not np.isfinite(v):ax.text(x[i]+(j-2)*width,2,'N/A',ha='center',rotation=90,fontsize=7)
        ax.set_ylim(0,110);ax.set_xticks(x,names);ax.set_ylabel('%');ax.set_title(title);ax.legend(fontsize=8)
    fig.suptitle('独立锚定姿态＋标称地平面参考，不是逐像素对应真值；无输出精准率N/A')
    finish(fig,'02_精准率覆盖率与确认率')
    fig,axes=plt.subplots(1,3,figsize=(19,6),constrained_layout=True)
    xx=np.arange(5)
    for j,key in enumerate(('mean','p50','p95')):
        values=[micro[a]['common_single_call_ms'][key] if micro[a]['common_single_call_ms'] else np.nan for a in arms]
        axes[0].bar(xx+(j-1)*.25,values,.25,label=key)
    axes[0].set_title('相同固定候选：单次LightGlue');axes[0].set_ylabel('ms');axes[0].legend()
    for j,(key,label) in enumerate((('query_points','查询点'),('reference_points','参考点'))):
        axes[1].bar(xx+(j-.5)*.35,[micro[a][key]['mean'] if micro[a][key] else np.nan for a in arms],.35,label=label)
    axes[1].set_title('共同调用中的实际点数');axes[1].legend()
    for j,(key,label) in enumerate((('query_effective_cells','查询'),('reference_effective_cells','参考'))):
        axes[2].bar(xx+(j-.5)*.35,[micro[a][key]['mean'] if micro[a][key] else np.nan for a in arms],.35,label=label)
    axes[2].set_ylim(0,50);axes[2].set_title('空间熵对应的有效网格数（最多48格）');axes[2].legend()
    for ax in axes:ax.set_xticks(xx,[LABELS[a] for a in arms],rotation=15)
    fig.suptitle('固定候选微基准只纳入五组均实际调用LightGlue的共同配对；不让少调用伪装成单次加速')
    finish(fig,'03_固定候选单次推理与空间覆盖')
    fig,axes=plt.subplots(1,5,figsize=(21,5),constrained_layout=True)
    for ax,arm in zip(axes,arms):
        sample=next((r for r in micro_rows['60_2'][arm] if 'query_points' in r),None)
        if sample is not None:
            points=np.asarray(sample['query_points']);h,w=sample['query_shape']
            if len(points):ax.scatter(points[:,0],points[:,1],s=3,c=COLORS[arm],alpha=.65)
            for v in np.linspace(0,w,9):ax.axvline(v,lw=.4,c='#BBBBBB')
            for v in np.linspace(0,h,7):ax.axhline(v,lw=.4,c='#BBBBBB')
            ax.set_xlim(0,w);ax.set_ylim(h,0);ax.set_aspect('equal');ax.set_title(LABELS[arm]+f'\n实际{len(points)}点')
        ax.set_xlabel('图像x / px');ax.set_ylabel('图像y / px')
    fig.suptitle('同一预声明60_2查询曝光的真实选点；仅坐标散点，无地图影像底图')
    finish(fig,'04_相同曝光选点空间分布')
    fig,axes=plt.subplots(1,2,figsize=(16,6),constrained_layout=True)
    bottom=np.zeros(5)
    for key,label,color in (('query_extract','查询提特征（含选择）','#76AC99'),
            ('reference_extract','参考提特征（含选择）','#547CAC'),('lightglue','LightGlue','#A179B3'),('map_warp','地图重采样','#E3B773')):
        vals=np.array([pooled[a]['stages'].get(key,{}).get('ms_per_exposure',0.) for a in arms])
        axes[0].bar(xx,vals,bottom=bottom,label=label,color=color);bottom+=vals
    rest=np.maximum(np.array([pooled[a]['processing_ms']['mean'] for a in arms])-bottom,0)
    axes[0].bar(xx,rest,bottom=bottom,label='其他几何／确认／调度',color='#B3BBC4')
    axes[0].set_ylabel('平均ms／曝光');axes[0].set_title('完整搜索阶段成本');axes[0].legend(fontsize=8)
    axes[1].bar(xx,[pooled[a]['hypotheses_per_exposure'] for a in arms],color=[COLORS[a] for a in arms])
    axes[1].set_ylim(0,3.3);axes[1].set_title('每曝光搜索候选数：更快可能触发预算回填')
    for ax in axes:ax.set_xticks(xx,[LABELS[a] for a in arms])
    fig.suptitle('网格选择嵌套于提特征阶段，不重复叠加；完整搜索与固定单次推理分别解释')
    finish(fig,'05_阶段开销与候选数')
    return plots


def report(directory):
    out=directory/'analysis';out.mkdir(exist_ok=False)
    evidence,metrics,pooled,micro,micro_rows,protocol=load(directory)
    save(out/'metrics.json',dict(created_utc=utc(),sequences=metrics,pooled=pooled,micro=micro,
        arms=ARMS,independent_exposures=300,repetitions=2,fp32=True))
    fields=('sequence','arm','exposures','confirmations','mean_ms','p50_ms','p95_ms','precision_5m','precision_10m',
        'precision_20m','coverage_10m','hypotheses_per_exposure','lightglue_ms_per_exposure','lightglue_calls_per_exposure','cost_per_consistent_10m_ms')
    with (out/'五序列点数与选点指标.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for n in SEQUENCES:
            for a in ARMS:
                m=metrics[n][a];lg=m['stages'].get('lightglue',{})
                writer.writerow(dict(sequence=n,arm=a,exposures=m['exposures'],confirmations=m['confirmations'],
                    mean_ms=m['processing_ms']['mean'],p50_ms=m['processing_ms']['p50'],p95_ms=m['processing_ms']['p95'],
                    **{'precision_'+k+'m':m['thresholds_m'][k]['position_consistency_precision'] for k in ('5','10','20')},
                    coverage_10m=m['thresholds_m']['10']['correct_output_coverage'],hypotheses_per_exposure=m['hypotheses_per_exposure'],
                    lightglue_ms_per_exposure=lg.get('ms_per_exposure'),lightglue_calls_per_exposure=lg.get('calls_per_exposure'),
                    cost_per_consistent_10m_ms=m['compute_ms_per_consistent_output_10m']))
    save(out/'固定候选微基准.json',micro)
    plots=graphics(out,metrics,pooled,micro,micro_rows)
    percent=lambda v:'N/A' if v is None else f'{100*v:.1f}%'
    base=pooled['score1024']
    lines=['# LightGlue第一步：768／512点与均匀选点对照', '', '## 结论与汇总',
        '- 仅做FP32点数／空间选择验证，不加入FP16、轻量匹配、VINS辅助或质量门槛调整；默认部署仍保持1024点score。',
        '- 五序列相同60个原始CUDA曝光×5方案×两次反序处理＝50个完整状态搜索会话、3000次处理，对应300个原始独立曝光。另有500个固定候选评估，不当作500次独立定位。', '',
        '|方案|完整搜索均值ms|相对1024变化|完整P95 ms|10m位置一致精准率|10m一致覆盖率|确认输出|共同固定候选单次LG均值ms|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,m in pooled.items():
        lines.append(f'|{LABELS[a]}|{m["processing_ms"]["mean"]:.1f}|{100*(m["processing_ms"]["total"]/base["processing_ms"]["total"]-1):+.2f}%|'
            f'{m["processing_ms"]["p95"]:.1f}|{percent(m["thresholds_m"]["10"]["position_consistency_precision"])}|'
            f'{percent(m["thresholds_m"]["10"]["correct_output_coverage"])}|{m["confirmations"]}|{num((micro[a]["common_single_call_ms"] or {}).get("mean"))}|')
    lines+=['',f'每方案{base["exposures"]}次处理、{base["evaluable_inputs"]}次可评参考输入；精准率分母是实际可评确认输出，未替换缺失值。',
        '', '## 1. 选点规则及公平性',
        '- score1024是现有高分截断基线。score768／score512分离“只减点数”的影响，grid768／grid512评估相同点数的空间均衡。',
        '- grid从固定原生高分1024候选池中，以6行×8列非空格逐轮取最高分真实点；最后不足一轮时按分数和原索引择优，不按左上格顺序偏置。稀疏格耗尽后其余格补足，空格不造点。返回原候选索引顺序，点／描述子不错位。',
        '- 不重新运行SuperPoint来扩大候选池，不训练／替换权重，不使用真值决定点分布。score768／512与同一1024排序池的前768／512在选择意义上等价，但原生拷回描述子的数量较少，因此提取传输开销不完全相同。',
        '- 各组点数上限固定，不在失败时偷偷回升到1024。空间统计同时记录非空格数与exp(Shannon熵)对应的有效格数，避免“每格只剩一个点”被误判为分布已经均衡；这些不是正确匹配率。',
        '- 缓存键包含选择方式、预算、候选池和网格，避免改变设置后误复用特征。特征缓存仍精确、有界，不近似旋转描述子。',
        '- 所有组同图、同FP32模型、LightGlue阈值0.5、最少20内点／30%内点率、原几何门控和双曝光确认；不通过少输出、失败时少计算或放宽门槛来宣称无损加速。',
        '- 搜索仍受900ms软预算和3候选上限约束，单次推理更快可能导致完整搜索执行更多候选。因此额外冻结预声明曝光的基线首候选，无论成功／失败都保留，区分单次计算与搜索调度收益。',
        '- 固定微基准的单次LG比较仅使用五组都实际调用一次LG的共同配对；无调用不记作0ms推理。固定候选没有连续曝光确认，不能以其几何通过数冒充定位精准率。', '',
        '## 2. 分序列完整搜索结果',
        '|序列／方案|均值／P50／P95 ms|确认输出 /120|10m精准率|10m一致覆盖率|', '|---|---:|---:|---:|---:|']
    for n in ('40_2','60_2','80_2','60_3','60_4'):
        for a in ARMS:
            m=metrics[n][a];t=m['processing_ms']
            lines.append(f'|{n}／{LABELS[a]}|{t["mean"]:.1f}／{t["p50"]:.1f}／{t["p95"]:.1f}|{m["confirmations"]}|'
                f'{percent(m["thresholds_m"]["10"]["position_consistency_precision"])}|{percent(m["thresholds_m"]["10"]["correct_output_coverage"])}|')
    lines+=['', '## 3. 同点数均匀选择是否有额外收益']
    for budget in (768,512):
        s,g=(pooled[p+str(budget)] for p in ('score','grid'))
        sp,gp=(v['thresholds_m']['10']['position_consistency_precision'] for v in (s,g))
        precision_delta='N/A' if sp is None or gp is None else f'{100*(gp-sp):+.2f}个百分点'
        lines.append(f'- {budget}点：grid相对score完整计算时间变化{100*(g["processing_ms"]["total"]/s["processing_ms"]["total"]-1):+.2f}%，10m精准率变化{precision_delta}，一致覆盖变化{100*(g["thresholds_m"]["10"]["correct_output_coverage"]-s["thresholds_m"]["10"]["correct_output_coverage"]):+.2f}个百分点。')
    lines+=['', '## 4. 单次LightGlue与实际点数',
        '|方案|固定评估数／实际LG调用|五组共同调用配对数|LG均值／P50／P95 ms|单次LG相对1024变化|平均查询／参考点数|', '|---|---:|---:|---:|---:|---:|']
    for a,m in micro.items():
        t=m['common_single_call_ms'];value='N/A' if t is None else f'{t["mean"]:.1f}／{t["p50"]:.1f}／{t["p95"]:.1f}'
        baseline_mean=(micro['score1024']['common_single_call_ms'] or {}).get('mean')
        change='N/A' if t is None or not baseline_mean else f'{100*(t["mean"]/baseline_mean-1):+.2f}%'
        lines.append(f'|{LABELS[a]}|{m["evaluations"]}／{m["actual_lightglue_calls"]}|{m["common_pairs"]}|{value}|{change}|'
            f'{num((m["query_points"] or {}).get("mean"))}／{num((m["reference_points"] or {}).get("mean"))}|')
    lines+=['', '## 5. 精度阈值敏感性与有效输出成本',
        '|方案|5m精准率／覆盖|10m精准率／覆盖|20m精准率／覆盖|每个10m一致输出的总计算成本ms|', '|---|---:|---:|---:|---:|']
    for a,m in pooled.items():
        values=[percent(m['thresholds_m'][k]['position_consistency_precision'])+'／'+percent(m['thresholds_m'][k]['correct_output_coverage']) for k in ('5','10','20')]
        lines.append('|'+LABELS[a]+'|'+'|'.join(values)+'|'+num(m['compute_ms_per_consistent_output_10m'])+'|')
    lines+=['', '## 6. 边界、配置与复现',
        '- “精准率”是偏差不超过阈值的确认输出／有参考的确认输出；覆盖率以全部可评参考输入为分母。参考为官方位置／姿态＋此前独立GNSS单点锚定＋标称地平面，不是逐像素对应真值或测绘认证精度。没有输出时精准率N/A，不是0误差。',
        '- 真值仅在匹配全部退出后离线读取；不向搜索、特征选择或任何VINS／UKF运行节点投递。两次处理同一曝光不构成两次独立航次，也不足以给出统计显著性。',
        '- 完整计时包含空间选点、提特征、匹配、几何、确认；模型预热、文件读取、地图完整性校验、ROS传输和VINS并发不包含，不宣称全航程1Hz实时。空间选择计时嵌套在提特征中，统计时不重复相加。',
        '- 同一地图本轮授权刷新，所有方案共用；不与旧地图轮次的绝对耗时或确认数作因果比较。无新数据集下载、无关机操作，原始图像和历史实验不覆盖。',
        '- FGI配置仍为`vps.onnx.onnx_max_keypoints: 1024`、`onnx_keypoint_selection: score`；新可选grid、pool=1024、grid_rows=6、grid_cols=8均在深度学习参数段。完成验证不等于自动采用某个较快设置。',
        '- 选点预算不是原始检测点总数；SuperPoint网络仍计算原图，LightGlue输入也至少按已有256点规则填充，填充点从不作为证据。', '', '## 7. 图表']
    for plot in plots:lines+=['','### '+plot,f'![{plot}]({plot}.png)',f'[矢量PDF]({plot}.pdf)']
    (out/'中文LightGlue点数与均匀选点对照报告.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({a:dict(mean_ms=m['processing_ms']['mean'],confirmations=m['confirmations'],
        correct_10m=m['thresholds_m']['10']['correct'],single_lg_mean_ms=(micro[a]['common_single_call_ms'] or {}).get('mean'))
        for a,m in pooled.items()},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();report(args.directory.resolve())
