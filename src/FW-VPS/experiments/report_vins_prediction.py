#!/usr/bin/env python3
"""Causal replay OFF/ON report; never uses offline reference to steer matching."""
from bisect import bisect_right
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from report_strategy_revision import LABELS, figures, load, num, summarize
from run_strategy_revision import SEQUENCES, digest, save, utc


def extras(rows):
    feed = np.array([r['compute_with_vins_feed_ms'] for r in rows])
    return dict(prediction_valid_fraction=sum(r['vins_prediction']['valid'] for r in rows)/len(rows),
        prediction_applied_fraction=sum(r['vins_prediction_applied'] for r in rows)/len(rows),
        prediction_fast_fraction=sum(r['vins_prediction_fast_used'] for r in rows)/len(rows),
        prediction_reasons=dict(Counter(r['vins_prediction']['reason'] for r in rows)),
        feed_mean_ms=float(np.mean([r['prediction_feed_ms'] for r in rows])),
        with_feed_mean_ms=float(feed.mean()), with_feed_p95_ms=float(np.percentile(feed,95)),
        with_feed_total_ms=float(feed.sum()))


def verify_causal(directory, evidence):
    protocol = json.loads((directory/'protocol.json').read_text())
    for sequence in SEQUENCES:
        source = protocol['vins_sources'][sequence]
        if digest(source['path']) != source['sha256']:
            raise ValueError('Recorded real VINS trace changed')
        with Path(source['path']).open() as stream:
            source_rows = list(csv.DictReader(stream))
        availability = sorted(max(float(r['receipt_ros_s']),int(r['stamp_ns'])/1e9) for r in source_rows)
        for backend in LABELS:
            for variant in ('before','after'):
                for row in evidence[sequence][backend][variant]:
                    if row['causal_vins_rows_delivered'] != bisect_right(availability,row['stamp_ns']/1e9):
                        raise ValueError('Future or missing VINS delivery in paired replay')
                    if variant == 'before' and row['vins_prediction_applied']:
                        raise ValueError('Disabled arm changed search using VINS')
                    if not source_rows and row['vins_prediction']['valid']:
                        raise ValueError('Missing VINS was replaced with a synthetic valid prior')
                for repetition in range(2):
                    session = json.loads((directory/'runs'/sequence/backend/f'{variant}_r{repetition}'/'prediction_session.json').read_text())
                    if session['enabled'] != (variant == 'after') or session['source_sha256'] != source['sha256']:
                        raise ValueError('Prediction switch/source contract changed')


def availability_figure(out, metrics):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(16,10),constrained_layout=True)
    names = ['40_2','60_2','80_2','60_3','60_4']; x=np.arange(5); width=.25
    for row,backend in enumerate(LABELS):
        for j,(key,label,color) in enumerate((('prediction_valid_fraction','先验有效','#547CAC'),
                ('prediction_applied_fraction','实际约束搜索','#76AC99'),
                ('prediction_fast_fraction','辅助单候选结束','#E08B39'))):
            values=[100*metrics[n][backend]['after'][key] for n in names]
            axes[row,0].bar(x+(j-1)*width,values,width,label=label,color=color)
        axes[row,0].set_ylim(0,105);axes[row,0].set_ylabel('%／全部曝光');axes[row,0].set_xticks(x,names)
        axes[row,0].set_title(LABELS[backend]+'｜辅助实际生效比例');axes[row,0].legend(fontsize=9)
        for j,(variant,label,color) in enumerate((('before','关闭','#547CAC'),('after','开启','#E08B39'))):
            values=[metrics[n][backend][variant]['with_feed_mean_ms'] for n in names]
            axes[row,1].bar(x+(j-.5)*.35,values,.35,label=label,color=color)
        axes[row,1].set_xticks(x,names);axes[row,1].set_ylabel('ms／曝光');axes[row,1].legend()
        axes[row,1].set_title('计算＋因果输入处理（含窗口跳跃时历史补发开销）')
    fig.suptitle('开关因果回放：无可用VINS不得冒充有效辅助，不是并发端到端实时验收')
    for ext in ('png','pdf'):
        fig.savefig(out/('07_辅助可用性与含输入处理耗时.'+ext),dpi=190,bbox_inches='tight')
    plt.close(fig)


def report(directory):
    out=directory/'analysis';out.mkdir(exist_ok=False)
    evidence,metrics,common=load(directory)
    verify_causal(directory,evidence)
    pooled={}
    for backend in LABELS:
        pooled[backend]={}
        for variant in ('before','after'):
            rows=[r for n in SEQUENCES for r in evidence[n][backend][variant]]
            pooled[backend][variant]=dict(summarize(rows),**extras(rows))
        for sequence in SEQUENCES:
            for variant in ('before','after'):
                metrics[sequence][backend][variant].update(extras(evidence[sequence][backend][variant]))
            a={ (r['repetition'],r['stamp_ns']):r for r in evidence[sequence][backend]['before'] }
            eligible=[r for r in evidence[sequence][backend]['after'] if r['vins_prediction']['valid']]
            metrics[sequence][backend]['healthy_prior_subset']=dict(samples=len(eligible),
                off_mean_ms=float(np.mean([a[(r['repetition'],r['stamp_ns'])]['processing_ms'] for r in eligible])) if eligible else None,
                on_mean_ms=float(np.mean([r['processing_ms'] for r in eligible])) if eligible else None,
                interpretation='ON-dependent eligible subset; descriptive only, not unbiased all-exposure benefit')
    save(out/'metrics.json',dict(created_utc=utc(),sequences=metrics,pooled=pooled,common_output_accuracy=common,
        causal_delivery_verified=True,variants=dict(before='OFF',after='ON')))
    fields=('sequence','backend','switch','mean_ms','p50_ms','p95_ms','with_feed_mean_ms','confirmations',
        'precision_10m','coverage_10m','prediction_valid_fraction','prediction_applied_fraction','prediction_fast_fraction')
    with (out/'五序列VINS辅助开关指标.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for n in SEQUENCES:
            for b in LABELS:
                for v in ('before','after'):
                    m=metrics[n][b][v]
                    writer.writerow(dict(sequence=n,backend=b,switch='OFF' if v=='before' else 'ON',
                        mean_ms=m['processing_ms']['mean'],p50_ms=m['processing_ms']['p50'],p95_ms=m['processing_ms']['p95'],
                        with_feed_mean_ms=m['with_feed_mean_ms'],confirmations=m['confirmations'],
                        precision_10m=m['thresholds_m']['10']['position_consistency_precision'],
                        coverage_10m=m['thresholds_m']['10']['correct_output_coverage'],
                        **{k:m[k] for k in ('prediction_valid_fraction','prediction_applied_fraction','prediction_fast_fraction')}))
    plots=figures(out,metrics,evidence,variant_labels=('辅助关闭','辅助开启'),short_labels=('关','开'))
    availability_figure(out,metrics)
    plots.append('07_辅助可用性与含输入处理耗时')
    percent=lambda v:'N/A' if v is None else f'{100*v:.1f}%'
    lines=['# VINS预测辅助搜索：传统／深度VPS开关对照', '', '## 结论',
        '- 5序列×传统／深度×关闭／开启×两次反序重复，共40会话、2400次处理；原始独立曝光300个。',
        '- 所有结果保留；无输入、过期、未对齐、健康检查失败时退回原策略，不用真值或GNSS补充先验。', '',
        '|后端|平均计算ms：关→开|总计算变化|P50 ms：关→开|10m位置一致精准率：关→开|10m一致覆盖率：关→开|',
        '|---|---:|---:|---:|---:|---:|']
    for b in LABELS:
        a,z=(pooled[b][v] for v in ('before','after'))
        lines.append(f'|{LABELS[b]}|{a["processing_ms"]["mean"]:.1f}→{z["processing_ms"]["mean"]:.1f}|'
            f'{100*(z["processing_ms"]["total"]/a["processing_ms"]["total"]-1):+.2f}%|'
            f'{a["processing_ms"]["p50"]:.1f}→{z["processing_ms"]["p50"]:.1f}|'
            f'{percent(a["thresholds_m"]["10"]["position_consistency_precision"])}→{percent(z["thresholds_m"]["10"]["position_consistency_precision"])}|'
            f'{percent(a["thresholds_m"]["10"]["correct_output_coverage"])}→{percent(z["thresholds_m"]["10"]["correct_output_coverage"])}|')
    lines+=['', '## 1. 开关和安全边界',
        'FGI配置：`src/fw_vig_fusion/config/fgi_vig_fusion.yaml`，通用辅助选项默认关闭：', '',
        '```yaml','vps:','  common:','    prediction:','      enabled: false  # 改为true开启；关闭时不订阅VINS，也不改变搜索调度',
        '      topic: /odometry/vio  # 已完成地图坐标对齐的VINS，不是原始/odometry',
        '      frame_id: map','      max_age_s: 0.35','      max_anchor_age_s: 3.0',
        '      min_radius_m: 5.0','      max_radius_m: 25.0',
        '      max_speed_m_s: 15.0','      max_acceleration_m_s2: 10.0','      cooldown_s: 2.0','```','',
        '- 启用后用VINS相对位移和相对转角，将最近VPS确认的图像落点推进到当前曝光。绝对位置偏置不直接作为搜索中心；补偿相机杆臂和近下视地面落点偏移。',
        '- 必须已有同地图坐标系VINS输入与最近VPS锚点；冷启动不借助未对齐原始VINS猜地图位置。VINS位置／速度／姿态、时间、协方差、跳变与近下视射线均检查。超龄／高不确定度／异常输入不使用，异常后冷却。',
        '- 当前曝光之后的采集样本不能参与预测；最多0.35s速度外推。搜索半径为有界工程不确定性规则，不是经认证的概率置信区间。',
        '- 优先使用预测中心／转角与覆盖足迹的局部模板；原内点、比例、覆盖、几何和双曝光确认门槛不变。连续至少2次确认、先验一致且不处于审计时，可单候选结束。',
        '- 预测候选失败或偏离先验，继续普通参考区域搜索；保留原900ms软预算、最多3候选和每5s普通多候选歧义审计。不向VINS／UKF写回预测值，不把预测直接发布为定位。', '',
        '## 2. 对照协议与限制',
        '- 关闭／开启使用同一份新增代码、同一地图、相同曝光和相同真实VINS输出，仅enabled开关不同。前一版分阶段／固定模板优化保留，传统／深度各自默认特征预算不变。',
        '- VINS来自此前完整融合运行保存的`trajectories/vio.csv`，不是新跑的VINS；按max(接收ROS时间,采集时间)≤当前曝光时间投递，逐曝光验证投递数量。VINS曾用历史VPS完成地图对齐，不是独立真值；此依赖在两臂共用。只使用相对运动，不依赖新旧地图原点一致。',
        '- 匹配计时包含预测求值、提特征、匹配、几何、确认；历史输入回放／健康检查单独计时，并额外报告含该成本的平均值。段间跳跃补发历史产生突发开销，不冒称真实每帧回调耗时。地图有效期／哈希校验仍独立执行。',
        '- 每序列仍是巡航首／末各30帧，模型预热后串行测两次；无VINS并发算力争用、无当前闭环，也不是全航程实时验收。输入缺失的80_2、60_4不人为生成VINS。',
        '- 地理一致性参考仅在全部匹配退出后读取：官方姿态＋此前独立GNSS单点锚定＋标称高度地平面。10m精准率不是像素对应真值精准率，也不是经测绘认证的落点精度；同时报告覆盖率，N/A不替换为零。', '',
        '## 3. 分序列精度与效率',
        '|后端／序列|平均ms：关→开|P50 ms：关→开|确认数：关→开 /120|10m精准率：关→开|10m覆盖：关→开|有效先验／实际使用／辅助快路径|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for b in LABELS:
        for n in ('40_2','60_2','80_2','60_3','60_4'):
            a,z=(metrics[n][b][v] for v in ('before','after'))
            lines.append(f'|{LABELS[b]}／{n}|{a["processing_ms"]["mean"]:.1f}→{z["processing_ms"]["mean"]:.1f}|'
                f'{a["processing_ms"]["p50"]:.1f}→{z["processing_ms"]["p50"]:.1f}|{a["confirmations"]}→{z["confirmations"]}|'
                f'{percent(a["thresholds_m"]["10"]["position_consistency_precision"])}→{percent(z["thresholds_m"]["10"]["position_consistency_precision"])}|'
                f'{percent(a["thresholds_m"]["10"]["correct_output_coverage"])}→{percent(z["thresholds_m"]["10"]["correct_output_coverage"])}|'
                f'{percent(z["prediction_valid_fraction"])}／{percent(z["prediction_applied_fraction"])}／{percent(z["prediction_fast_fraction"])}|')
    lines+=['', '## 4. 机制、退回原因与共同输出误差']
    for b in LABELS:
        a,z=(pooled[b][v] for v in ('before','after'))
        lines+=['', '### '+LABELS[b],
            f'- 候选数／曝光{a["hypotheses_per_exposure"]:.3f}→{z["hypotheses_per_exposure"]:.3f}；有效先验{percent(z["prediction_valid_fraction"])}，实际辅助搜索{percent(z["prediction_applied_fraction"])}，辅助快路径{percent(z["prediction_fast_fraction"])}。',
            f'- 包含输入回放处理后，平均{a["with_feed_mean_ms"]:.1f}→{z["with_feed_mean_ms"]:.1f}ms；全部处理成本变化{100*(z["with_feed_total_ms"]/a["with_feed_total_ms"]-1):+.2f}%。',
            f'- 开启组先验诊断：`{json.dumps(z["prediction_reasons"],ensure_ascii=False)}`。',
            f'- 可评分参考输入{z["evaluable_inputs"]}/{z["exposures"]}；确认输出{a["confirmations"]}→{z["confirmations"]}，可评分输出{a["evaluable_outputs"]}→{z["evaluable_outputs"]}。']
        for n in SEQUENCES:
            c=common[n][b]
            value='N/A' if not c['samples'] else f'{c["before"]["rmse_m"]:.3f}→{c["after"]["rmse_m"]:.3f}m'
            subset=metrics[n][b]['healthy_prior_subset']
            lines.append(f'- {n}共同输出{c["samples"]}次，固定参考RMSE {value}；开启组有有效先验的描述性子集{ subset["samples"]}次，匹配平均{num(subset["off_mean_ms"])}→{num(subset["on_mean_ms"])}ms。该子集依赖开启组状态，不当成全部曝光的无偏收益。')
    lines+=['', '## 5. 结论边界与保存',
        '- 两次重复不足以证明统计显著性；按全部曝光给出收益，保留无VINS／未锁定／精度变差情况，不按结果调整半径、健康检查或质量门槛。',
        '- 若开启后平均降低但P50／P95或精准率退化，应分别解读，不以单一均值替代安全性和尾延迟。',
        '- 现有地图仍按真实有效期验证，未刷新或改写授权凭据。原始图像、时间戳、VINS源轨迹、标定与历史结果受哈希保护；主配置仅增加默认关闭的选项。',
        '- 需要进一步全航程并发测试才能判断实际系统实时性；VINS失锁时不能依赖辅助模式维持地图定位。', '', '## 6. 图表']
    for plot in plots:
        lines+=['','### '+plot,f'![{plot}]({plot}.png)',f'[矢量PDF]({plot}.pdf)']
    (out/'中文VINS预测辅助搜索开关对照报告.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({b:dict(off_mean_ms=pooled[b]['before']['processing_ms']['mean'],
        on_mean_ms=pooled[b]['after']['processing_ms']['mean'],
        applied_fraction=pooled[b]['after']['prediction_applied_fraction']) for b in LABELS},indent=2),flush=True)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True,type=Path)
    args=parser.parse_args();report(args.directory.resolve())
