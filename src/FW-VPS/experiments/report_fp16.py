#!/usr/bin/env python3
"""Step-3 precision report: full stateful quality, fixed kernels, identical descriptors."""
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from report_strategy_revision import reference,summarize,num
from run_fp16 import ARMS,FIXED_INDICES,overrides
from run_strategy_revision import INPUTS,SEQUENCES,save,digest,utc


LABELS={'fp32':'原FP32','lg16':'仅LG半精度','sp16':'仅SP半精度','both16':'SP＋LG半精度'}
COLORS={'fp32':'#365F99','lg16':'#359779','sp16':'#DBAB65','both16':'#CF6936'}


def distribution(values):
    a=np.asarray(values,dtype=float)
    return None if not len(a) else dict(samples=len(a),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.percentile(a,95)))


def agreement(a,b):
    left={tuple(p):s for p,s in zip(a['pairs'],a['scores'])};right={tuple(p):s for p,s in zip(b['pairs'],b['scores'])}
    common=set(left)&set(right);union=set(left)|set(right)
    return dict(left_matches=len(left),right_matches=len(right),common=len(common),union=len(union),
        jaccard=None if not union else len(common)/len(union),
        common_score_rmse=None if not common else float(np.sqrt(np.mean([(left[k]-right[k])**2 for k in common]))))


def summary(rows):
    m=summarize(rows);m['result_counts']=dict(Counter(r['result'] for r in rows));return m


def load(directory):
    protocol=json.loads((directory/'protocol.json').read_text());settings=protocol['matcher_parameters']
    map_info=json.loads((directory/'active_map.json').read_text());camera=protocol['camera']['camera_matrix'];t=map_info['transform']
    sampling=math.sqrt(abs(t[1]*t[5]-t[2]*t[4]));evidence={};metrics={};fixed_rows={};descriptor_rows={a:{} for a in ('fp32','lg16')}
    for sequence in SEQUENCES:
        frames=json.loads((INPUTS/'inputs'/sequence/'frames.json').read_text())
        if any(digest(INPUTS/f['file'])!=f['sha256'] for f in frames):raise ValueError('Original exposure changed')
        truth=reference(directory,sequence,frames);source=directory/'runs'/sequence/'onnx/fp32_r0/diagnostics.jsonl'
        manifest=json.loads((directory/(sequence+'_fixed_hypotheses.json')).read_text());fixed=manifest['hypotheses']
        if digest(source)!=manifest['source_sha256']:raise ValueError('Baseline fixed source changed')
        baseline=[json.loads(line) for line in source.read_text().splitlines()]
        if [h['fixed_index'] for h in fixed]!=list(FIXED_INDICES):raise ValueError('Fixed sampling changed')
        for h in fixed:
            first=baseline[h['fixed_index']]['alignment_attempts'][0]
            if h!=dict(fixed_index=h['fixed_index'],centre=first['actual_centre'],angle_deg=first['angle_deg'],size_px=first['size_px']):
                raise ValueError('Not the first baseline hypothesis')
        evidence[sequence]={};metrics[sequence]={};fixed_rows[sequence]={}
        for arm in ARMS:
            rows=[];micro=[];expected_onnx=dict(protocol['onnx_parameters'],**overrides(directory,arm))
            for repetition in (0,1):
                path=directory/'runs'/sequence/'onnx'/f'{arm}_r{repetition}'
                session=json.loads((path/'session.json').read_text());complete=json.loads((path/'completion.json').read_text())
                if json.loads((path/'onnx_settings.json').read_text())!=expected_onnx:raise ValueError('ONNX settings changed')
                if session['map']!=map_info or any(session[k] for k in ('runtime_truth','vins_started','ukf_started','gui')):
                    raise ValueError('Map/runtime isolation changed')
                if any(v!=settings[k] for k,v in session['matcher'].items() if k!='expected_scale' and k in settings):
                    raise ValueError('Quality controls changed')
                scale=protocol['sequences'][sequence]['height_m']/math.sqrt(camera[0]*camera[4])/sampling
                if session['matcher']['expected_scale']!=scale:raise ValueError('Declared scale changed')
                for group,prefix in (('kernel',''),('alignment','alignment_')):
                    if any(settings[prefix+k]!=v for k,v in session[group].items()):raise ValueError('Search controls changed')
                raw=[json.loads(line) for line in (path/'diagnostics.jsonl').read_text().splitlines()]
                if (complete['state']!='completed' or complete['frames']!=60 or
                    [r['stamp_ns'] for r in raw]!=[f['stamp_ns'] for f in frames] or
                    [r['record_ns'] for r in raw]!=[f['record_ns'] for f in frames]):raise ValueError('Unequal/incomplete exposures')
                previous={k:0 for k in ('reference_cache_hits','reference_cache_misses','query_cache_hits','query_cache_misses')}
                for row in raw:
                    if (row.get('vins_prediction_applied',False) or row['lightweight_tracking']['enabled'] or
                        row['lightweight_tracking']['attempted']):raise ValueError('Tracking/VINS active')
                    row.update(repetition=repetition,reference_valid=truth[row['stamp_ns']]['valid'])
                    if row['result']=='accepted_ground_point' and row['reference_valid']:
                        row['reference_error_m']=float(np.linalg.norm(np.asarray(row['local_xy_m'])-truth[row['stamp_ns']]['xy']))
                    for key,label in (('reference_cache_hits','_reference_hit_delta'),('reference_cache_misses','_reference_miss_delta'),
                                      ('query_cache_hits','_query_hit_delta'),('query_cache_misses','_query_miss_delta')):
                        row[label]=row[key]-previous[key];previous[key]=row[key]
                rows.extend(raw)
                path=directory/'fixed_hypothesis'/sequence/f'{arm}_r{repetition}';complete=json.loads((path/'completion.json').read_text())
                data=[json.loads(line) for line in (path/'diagnostics.jsonl').read_text().splitlines()]
                if complete['state']!='completed' or complete['pairs']!=10 or complete['onnx']!=expected_onnx or len(data)!=10:
                    raise ValueError('Incomplete fixed session')
                for row,h in zip(data,fixed):
                    if (row['hypothesis']!=h or row['fixed_index']!=h['fixed_index'] or row['repetition']!=repetition or
                        row['arm']!=arm or row['stamp_ns']!=frames[h['fixed_index']]['stamp_ns']):raise ValueError('Unequal fixed hypotheses')
                    if max(row['query_features'],row['reference_features'])>512:raise ValueError('Point budget changed')
                micro.extend(data)
            evidence[sequence][arm]=rows;metrics[sequence][arm]=summary(rows)
            metrics[sequence][arm]['per_repetition']=[summary([r for r in rows if r['repetition']==i]) for i in (0,1)]
            fixed_rows[sequence][arm]=micro
        for arm in ('fp32','lg16'):
            for repetition in (0,1):
                path=directory/'same_descriptors'/sequence/f'{arm}_r{repetition}'
                complete=json.loads((path/'completion.json').read_text());data=[json.loads(line) for line in (path/'diagnostics.jsonl').read_text().splitlines()]
                if (complete['state']!='completed' or complete['pairs']!=10 or len(data)!=10 or
                    complete['onnx']!=dict(protocol['onnx_parameters'],**overrides(directory,arm))):raise ValueError('Incomplete descriptor session')
                for row,h in zip(data,fixed):
                    index=h['fixed_index'];meta=json.loads((directory/'fixed_descriptors'/sequence/(str(index)+'.json')).read_text())
                    if (meta['hypothesis']!=h or row['fixed_index']!=index or row['stamp_ns']!=frames[index]['stamp_ns'] or
                        row['arm']!=arm or row['repetition']!=repetition or row['descriptor_sha256']!=meta.get('sha256')):
                        raise ValueError('Frozen descriptor identity changed')
                    if meta['available']:
                        if digest(meta['path'])!=meta['sha256'] or row['actual_calls']!=1 or row['ms'] is None:raise ValueError('Missing descriptor call/hash')
                    elif row['actual_calls'] or row['ms'] is not None:raise ValueError('Missing call counted as zero inference')
                    pairs=np.asarray(row['pairs'],dtype=int).reshape(-1,2)
                    if (len(pairs)!=len(row['scores']) or len(set(map(tuple,pairs)))!=len(pairs) or
                        len(set(pairs[:,0]))!=len(pairs) or len(set(pairs[:,1]))!=len(pairs) or
                        not np.isfinite(row['scores']).all() or any(not .5<s<=1 for s in row['scores'])):
                        raise ValueError('Invalid independent descriptor matches')
                    if len(pairs) and (np.any(pairs<0) or np.any(pairs[:,0]>=meta['n0']) or np.any(pairs[:,1]>=meta['n1'])):
                        raise ValueError('Invalid descriptor match index')
                    descriptor_rows[arm][sequence,repetition,index]=row
    pooled={a:summary([r for n in SEQUENCES for r in evidence[n][a]]) for a in ARMS};micro={}
    mappings={a:{(n,r['repetition'],r['fixed_index']):r for n in SEQUENCES for r in fixed_rows[n][a]} for a in ARMS}
    common=set.intersection(*(set(k for k,r in v.items() if r['stages'].get('lightglue',{}).get('calls')==1) for v in mappings.values()))
    for a,values in mappings.items():
        micro[a]=dict(evaluations=len(values),actual_calls=sum(r['stages'].get('lightglue',{}).get('calls',0) for r in values.values()),
            common_pairs=len(common),lightglue_ms=distribution([values[k]['stages']['lightglue']['ms'] for k in sorted(common)]),
            hypothesis_ms=distribution([values[k]['processing_ms'] for k in sorted(common)]),
            query_features=distribution([values[k]['query_features'] for k in sorted(common)]),
            reference_features=distribution([values[k]['reference_features'] for k in sorted(common)]),
            result_counts=dict(Counter(r['result'] for r in values.values())))
    common_descriptors=set.intersection(*(set(k for k,r in v.items() if r['actual_calls']==1) for v in descriptor_rows.values()))
    same=dict(common_pairs=len(common_descriptors),arms={a:distribution([v[k]['ms'] for k in sorted(common_descriptors)]) for a,v in descriptor_rows.items()},
        agreement=[dict(sequence=k[0],repetition=k[1],fixed_index=k[2],**agreement(descriptor_rows['fp32'][k],descriptor_rows['lg16'][k])) for k in sorted(common_descriptors)])
    return evidence,metrics,pooled,micro,same,fixed_rows,protocol


def graphics(out,metrics,pooled,micro,same,fixed_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,
                        'font.size':10,'axes.grid':True,'grid.alpha':.2})
    names=('40_2','60_2','80_2','60_3','60_4');x=np.arange(5);plots=[]
    def finish(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=190,bbox_inches='tight')
        plt.close(fig);plots.append(name)
    fig,axes=plt.subplots(1,3,figsize=(19,6),constrained_layout=True)
    for ax,key in zip(axes,('mean','p50','p95')):
        for j,a in enumerate(ARMS):ax.bar(x+(j-1.5)*.19,[metrics[n][a]['processing_ms'][key] for n in names],.19,color=COLORS[a],label=LABELS[a])
        ax.set_xticks(x,names);ax.set_ylabel('ms／曝光');ax.set_title('完整搜索 '+key);ax.legend(fontsize=8)
    fig.suptitle('512点score精度对照：SP=SuperPoint，LG=LightGlue；轻量与VINS关闭')
    finish(fig,'01_完整搜索耗时')
    fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
    for ax,key,title in zip(axes,('position_consistency_precision','correct_output_coverage'),('10m位置一致精准率','10m一致输出覆盖率')):
        for j,a in enumerate(ARMS):
            vals=[metrics[n][a]['thresholds_m']['10'][key] for n in names]
            ax.bar(x+(j-1.5)*.19,[100*v if v is not None else np.nan for v in vals],.19,color=COLORS[a],label=LABELS[a])
            for i,v in enumerate(vals):
                if v is None:ax.text(x[i]+(j-1.5)*.19,2,'N/A',ha='center',rotation=90,fontsize=8)
        ax.set_ylim(0,110);ax.set_xticks(x,names);ax.set_title(title);ax.set_ylabel('%');ax.legend(fontsize=8)
    fig.suptitle('离线独立锚定＋标称地平面；不是逐像素对应真值；无输出精准率N/A')
    finish(fig,'02_位置一致精准率与覆盖率')
    fig,axes=plt.subplots(1,2,figsize=(14,6),constrained_layout=True)
    for j,key in enumerate(('mean','p50','p95')):
        axes[0].bar(np.arange(4)+(j-1)*.25,[(micro[a]['lightglue_ms'] or {}).get(key,np.nan) for a in ARMS],.25,label=key)
        axes[1].bar(np.arange(2)+(j-1)*.25,[(same['arms'][a] or {}).get(key,np.nan) for a in ('fp32','lg16')],.25,label=key)
    axes[0].set_xticks(np.arange(4),[LABELS[a] for a in ARMS],rotation=10);axes[0].set_title('相同像素候选，特征可随SP精度改变')
    axes[1].set_xticks(np.arange(2),['FP32 LG','混合FP16 LG']);axes[1].set_title('完全相同FP32描述子，隔离LG精度')
    for ax in axes:ax.set_ylabel('单次LightGlue ms');ax.legend()
    fig.suptitle('只计双方／各组均实际调用的共同配对，不用缺调用补0ms')
    finish(fig,'03_固定候选与固定描述子单次推理')
    fig,axes=plt.subplots(1,2,figsize=(14,6),constrained_layout=True);bottom=np.zeros(4);xx=np.arange(4)
    for key,label,color in (('query_extract','查询SuperPoint','#76AC99'),('reference_extract','参考SuperPoint','#547CAC'),
                            ('lightglue','LightGlue','#A179B3'),('map_warp','地图重采样','#DBAB65')):
        vals=np.array([pooled[a]['stages'].get(key,{}).get('ms_per_exposure',0) for a in ARMS])
        axes[0].bar(xx,vals,bottom=bottom,label=label,color=color);bottom+=vals
    axes[0].bar(xx,np.maximum(np.array([pooled[a]['processing_ms']['mean'] for a in ARMS])-bottom,0),bottom=bottom,label='其他几何／确认／调度',color='#B3BBC4')
    axes[0].set_ylabel('平均ms／曝光');axes[0].set_title('完整搜索阶段成本');axes[0].legend(fontsize=8)
    axes[1].bar(xx,[pooled[a]['hypotheses_per_exposure'] for a in ARMS],color=[COLORS[a] for a in ARMS])
    axes[1].set_title('每曝光候选数（软预算可能回填）');axes[1].set_ylim(0,3.3)
    for ax in axes:ax.set_xticks(xx,[LABELS[a] for a in ARMS],rotation=10)
    finish(fig,'04_阶段成本与候选数')
    fig,axes=plt.subplots(1,4,figsize=(18,5),constrained_layout=True)
    for ax,a in zip(axes,ARMS):
        row=next((r for r in fixed_rows['60_2'][a] if 'query_points' in r),None)
        if row:
            points=np.asarray(row['query_points']);h,w=row['query_shape']
            if len(points):ax.scatter(points[:,0],points[:,1],s=4,c=COLORS[a],alpha=.7)
            ax.set_xlim(0,w);ax.set_ylim(h,0);ax.set_aspect('equal');ax.set_title(f'{LABELS[a]}：{len(points)}点')
        ax.set_xlabel('图像x / px');ax.set_ylabel('图像y / px')
    fig.suptitle('同一预声明查询曝光的真实选点，FP16可能改变SP点集；仅散点，无地图底图')
    finish(fig,'05_同曝光SuperPoint选点')
    return plots


def report(directory):
    evidence,metrics,pooled,micro,same,fixed_rows,protocol=load(directory);out=directory/'analysis';out.mkdir(exist_ok=False)
    save(out/'metrics.json',dict(created_utc=utc(),sequences=metrics,pooled=pooled,micro=micro,same_descriptors=same,
        independent_exposures=300,repetitions=2,point_budget=512,mixed_fp16=True))
    fields=('sequence','arm','exposures','confirmations','mean_ms','p50_ms','p95_ms','precision_5m','precision_10m','precision_20m',
            'coverage_10m','hypotheses_per_exposure','lightglue_ms_per_exposure','cost_per_consistent_10m_ms')
    with (out/'五序列FP16指标.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for n in SEQUENCES:
            for a,m in metrics[n].items():
                writer.writerow(dict(sequence=n,arm=a,exposures=m['exposures'],confirmations=m['confirmations'],
                    mean_ms=m['processing_ms']['mean'],p50_ms=m['processing_ms']['p50'],p95_ms=m['processing_ms']['p95'],
                    **{'precision_'+k+'m':m['thresholds_m'][k]['position_consistency_precision'] for k in ('5','10','20')},
                    coverage_10m=m['thresholds_m']['10']['correct_output_coverage'],hypotheses_per_exposure=m['hypotheses_per_exposure'],
                    lightglue_ms_per_exposure=m['stages'].get('lightglue',{}).get('ms_per_exposure',0),cost_per_consistent_10m_ms=m['compute_ms_per_consistent_output_10m']))
    with (out/'全部失败与输出状态.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=('sequence','arm','repetition','result','count'));writer.writeheader()
        for n in SEQUENCES:
            for a in ARMS:
                for rep in (0,1):writer.writerows(dict(sequence=n,arm=a,repetition=rep,result=k,count=v) for k,v in sorted(Counter(r['result'] for r in evidence[n][a] if r['repetition']==rep).items()))
    save(out/'固定描述子对应一致性.json',same)
    plots=graphics(out,metrics,pooled,micro,same,fixed_rows);percent=lambda v:'N/A' if v is None else f'{100*v:.1f}%';base=pooled['fp32']
    lines=['# 第三步：FP16混合精度对照报告','','## 结论与汇总',
        '- 全部512点score，轻量匹配与VINS辅助关闭；40个状态会话、2400次处理、400次固定像素候选评估，另200次完全相同FP32描述子评估。对应300个原始曝光，重复处理不是独立航次。',
        '- 原FP32权重、生产桥接库和FGI配置完全不改。半精度是内部混合精度：外部FLOAT32接口不变，归一化／打分等敏感算子仍FLOAT32，不是纯FP16、TensorRT或重新训练。','',
        '|方案|完整均值／P95 ms|完整耗时变化|10m位置一致精准率|10m一致覆盖|确认输出|', '|---|---:|---:|---:|---:|---:|']
    for a,m in pooled.items():
        lines.append(f'|{LABELS[a]}|{m["processing_ms"]["mean"]:.1f}／{m["processing_ms"]["p95"]:.1f}|{100*(m["processing_ms"]["total"]/base["processing_ms"]["total"]-1):+.2f}%|'
            f'{percent(m["thresholds_m"]["10"]["position_consistency_precision"])}|{percent(m["thresholds_m"]["10"]["correct_output_coverage"])}|{m["confirmations"]}|')
    lines+=['','## 1. 转换、真实CUDA和保护边界',
        '- 从工作区独立原模型派生新文件，不读取／修改SUPERVINS，不覆盖原始权重。固定转换规则在真实研究前声明：保留FP32 I/O、显式原Cast、常量、归一化和最终打分等敏感操作，其余支持的卷积／矩阵乘法／注意力使用FP16。无数据校准、阈值调优或重新训练。',
        '- 转换器为隔离目录中的onnx 1.17.0、onnxconverter-common 1.16.0；不安装系统ORT或改变系统numpy。转换清单保留源／派生SHA-256、算子阻止列表、张量类型计数和工具版本。',
        '- 独立C++探针与生产采用相同的工作区CUDA ORT、优化级别及512MiB会话arena。profile确认SP半精度卷积和LG半精度MatMul／MultiHeadAttention实际在CUDA执行；形状控制算子可在CPU，不能据此声称全模型纯GPU。探针profiling不计入实际研究耗时。',
        '- 初期自动转换的Cast类型不一致版本被CUDA加载拒绝，第二次按算子名阻止Cast导致工具递归插入而超时；两次预检产物与记录保留。最终只保留原图已有Cast节点，避免递归，并通过CUDA加载和执行。没有使用位置真值选择转换规则或丢弃质量差的研究结果。',
        '- 所有组同原始曝光、有效地图、模型来源、512点score、LightGlue阈值0.5、20内点／30%内点率、双坐标几何和连续确认。无失败后自动回FP32，不扩大点数，不加入第二步轻量匹配或FP16以外优化。','','## 2. 五序列完整搜索结果',
        '|序列／方案|均值／P50／P95 ms|10m精准率|10m一致覆盖|确认输出／120|', '|---|---:|---:|---:|---:|']
    for n in ('40_2','60_2','80_2','60_3','60_4'):
        for a,m in metrics[n].items():
            t=m['processing_ms'];lines.append(f'|{n}／{LABELS[a]}|{t["mean"]:.1f}／{t["p50"]:.1f}／{t["p95"]:.1f}|{percent(m["thresholds_m"]["10"]["position_consistency_precision"])}|'
                f'{percent(m["thresholds_m"]["10"]["correct_output_coverage"])}|{m["confirmations"]}|')
    lines+=['','## 3. 单次推理：固定像素假设与完全固定描述子分开',
        '- 固定像素候选来自每序列10个预声明曝光的基线首候选，不筛成功／内点／真值。SP精度可改变特征位置和分数，因此单独提供完全相同FP32特征的LG精度对照。无调用不记作0ms，单候选无连续确认，不能当作定位精准率。',
        '|方案|固定候选评估／实际LG调用／共同配对|单次LG均值／P50／P95 ms|完整候选均值ms|', '|---|---:|---:|---:|']
    for a,m in micro.items():
        t=m['lightglue_ms'];value='N/A' if t is None else f'{t["mean"]:.2f}／{t["p50"]:.2f}／{t["p95"]:.2f}'
        lines.append(f'|{LABELS[a]}|{m["evaluations"]}／{m["actual_calls"]}／{m["common_pairs"]}|{value}|{num((m["hypothesis_ms"] or {}).get("mean"))}|')
    lines+=['',f'**完全相同FP32描述子**共同配对{same["common_pairs"]}组：FP32 LG均值{num((same["arms"]["fp32"] or {}).get("mean"),2)}ms；混合FP16 LG均值{num((same["arms"]["lg16"] or {}).get("mean"),2)}ms。']
    jaccards=[r['jaccard'] for r in same['agreement'] if r['jaccard'] is not None]
    lines+=[f'阈值后对应集合Jaccard均值{num(float(np.mean(jaccards)) if jaccards else None,4)}；双方均无对应时记N/A，不冒充完全正确。逐配对数量、共有对应和分数RMSE见`固定描述子对应一致性.json`。对应一致性不是匹配真值精准率。',
        '','## 4. 5／10／20m阈值与有效输出成本',
        '|方案|5m精准率／覆盖|10m精准率／覆盖|20m精准率／覆盖|每10m一致输出计算成本ms|', '|---|---:|---:|---:|---:|']
    for a,m in pooled.items():
        values=[percent(m['thresholds_m'][k]['position_consistency_precision'])+'／'+percent(m['thresholds_m'][k]['correct_output_coverage']) for k in ('5','10','20')]
        lines.append('|'+LABELS[a]+'|'+'|'.join(values)+'|'+num(m['compute_ms_per_consistent_output_10m'])+'|')
    lines+=['','## 5. 配置、局限与复现',
        '- 当前`fgi_vig_fusion.yaml`不改：用户512点score、轻量false、原FP32模型路径与后端选择保持。精度不是通过`onnx_max_keypoints`设置；若以后获准采用，需在`vps.onnx`替换相应模型路径，并重启节点。不能把废弃预检模型路径当作可用版本。',
        '- 全部状态与失败见CSV；无输出精准率N/A，失败／少输出不能被解释为无损加速。两次反序结果在metrics的`per_repetition`，不构成统计显著性或独立航次证明。',
        '- 地理参考是官方姿态＋独立单点锚定＋标称地平面，只有离线位置一致性含义，不是逐像素对应真值或测绘认证。真值只在全部匹配退出后读取。',
        '- 完整耗时包含提取、匹配、几何、确认和调度，不含模型预热、磁盘读取、地图校验、ROS传输和VINS并发。900ms为软预算，单次更快可能回填更多候选，不能用微基准等比例推算完整实时性。',
        '- 使用现有有效地图，无新地图／数据集下载；不改变原始像素、时间戳、标定、真值和历史证据，不操作SUPERVINS，不关机。FP16舍入可能改变SP选点和阈值附近LG对应，所以必须以完整质量对照而非模型大小决定是否采用。','','## 6. 图表']
    for p in plots:lines+=['',f'### {p}',f'![{p}]({p}.png)',f'[矢量PDF]({p}.pdf)']
    (out/'中文FP16混合精度对照报告.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({a:dict(mean_ms=m['processing_ms']['mean'],confirmations=m['confirmations'],correct_10m=m['thresholds_m']['10']['correct']) for a,m in pooled.items()},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);args=p.parse_args();report(args.directory.resolve())
