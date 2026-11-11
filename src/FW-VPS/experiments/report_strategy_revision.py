#!/usr/bin/env python3
"""Offline-only precision/coverage/efficiency report for frozen before/after VPS."""
import csv
import json
from pathlib import Path

import numpy as np

from fusion_metrics import anchored_truth, error_stats, interpolate
from run_strategy_revision import INPUTS, ROOT, SEQUENCES, digest, save, utc


LABELS = {'classical': '传统AKAZE＋CUDA Hamming', 'onnx': '深度SuperPoint＋LightGlue'}


def reference(directory, sequence, frames):
    """Official pose + independent anchor + declared flat-ground ray, OFFLINE only."""
    import cv2
    from fw_vig_fusion.geometry import footprint_offset
    protocol = json.loads((directory/'protocol.json').read_text())
    spec = protocol['sequences'][sequence]
    source = json.loads((ROOT/'results/FGI_Masala/vps_multisequence/20261023_map_overlays_v1/manifest.json').read_text())['sequences'][sequence]
    path = Path(spec['truth_path'])
    if digest(path) != source['sources']['truth']['sha256']:
        raise ValueError('Official offline reference changed')
    truth = np.loadtxt(path)
    ground = truth.copy()
    camera = protocol['camera']
    image = cv2.imread(str(INPUTS/frames[0]['file']), cv2.IMREAD_GRAYSCALE)
    valid = np.ones(len(truth), dtype=bool)
    for index, row in enumerate(truth):
        try:
            offset, _ = footprint_offset(row[4:8], np.array(camera['camera_matrix']).reshape(3, 3),
                np.array(camera['body_T_cam']).reshape(4, 4), [image.shape[1]/2., image.shape[0]/2.],
                spec['height_m'], 25.)
        except ValueError:
            valid[index] = False
            continue
        ground[index, 1:3] += offset
    # Retain original anchor row; do not subtract an offset camera point as the anchor.
    projected = anchored_truth(np.vstack([truth, ground]), source['anchor'],
        json.loads((directory/'active_map.json').read_text()))[len(truth):]
    times = np.array([f['stamp_ns']/1e9 for f in frames])
    xy, ok = interpolate(projected, times, max_gap=.5)
    indices = np.searchsorted(truth[:, 0], times, side='left')
    left = np.clip(indices-1, 0, len(truth)-1); right = np.clip(indices, 0, len(truth)-1)
    ok &= valid[left] & valid[right]
    return {f['stamp_ns']: dict(xy=point.tolist(), valid=bool(good)) for f, point, good in zip(frames, xy, ok)}


def summarize(rows):
    confirmed = [r for r in rows if r['result'] == 'accepted_ground_point']
    scored = [r for r in confirmed if r['reference_valid']]
    errors = np.array([r['reference_error_m'] for r in scored])
    durations = np.array([r['processing_ms'] for r in rows])
    stages = {}
    for r in rows:
        for key, value in r['stages'].items():
            entry = stages.setdefault(key, {'calls': 0, 'ms': 0.})
            entry['calls'] += value['calls']; entry['ms'] += value['ms']
    for value in stages.values():
        value['calls_per_exposure'] = value['calls']/len(rows)
        value['ms_per_exposure'] = value['ms']/len(rows)
    thresholds = {}
    valid_inputs = sum(r['reference_valid'] for r in rows)
    for threshold in (5., 10., 20.):
        good = int(np.sum(errors <= threshold))
        thresholds[str(int(threshold))] = dict(correct=good, evaluable_outputs=len(scored),
            position_consistency_precision=good/len(scored) if scored else None,
            correct_output_coverage=good/valid_inputs if valid_inputs else None)
    rh = sum(r['_reference_hit_delta'] for r in rows)
    rm = sum(r['_reference_miss_delta'] for r in rows)
    qh = sum(r['_query_hit_delta'] for r in rows)
    qm = sum(r['_query_miss_delta'] for r in rows)
    return dict(exposures=len(rows), confirmations=len(confirmed), confirmation_fraction=len(confirmed)/len(rows),
        evaluable_outputs=len(scored), evaluable_inputs=valid_inputs,
        processing_ms=dict(mean=float(durations.mean()), p50=float(np.median(durations)),
            p95=float(np.percentile(durations, 95)), maximum=float(durations.max()), total=float(durations.sum())),
        reference_error_m=None if not len(errors) else dict(rmse=float(np.sqrt(np.mean(errors**2))),
            p50=float(np.median(errors)), p95=float(np.percentile(errors, 95)), maximum=float(errors.max())),
        thresholds_m=thresholds, hypotheses_per_exposure=sum(len(r['alignment_attempts']) for r in rows)/len(rows),
        fast_path_fraction=sum(r.get('fast_tracking_used', False) for r in rows)/len(rows),
        audit_fraction=sum(r.get('ambiguity_audit_performed', len(r['alignment_attempts']) >= 2) for r in rows)/len(rows),
        reference_cache=dict(hits=rh, misses=rm, hit_fraction=rh/(rh+rm) if rh+rm else None),
        query_cache=dict(hits=qh, misses=qm, hit_fraction=qh/(qh+qm) if qh+qm else None),
        compute_ms_per_consistent_output_10m=float(durations.sum()/thresholds['10']['correct']) if thresholds['10']['correct'] else None,
        stages=stages, over_1000ms=int(np.sum(durations > 1000)))


def load(directory):
    evidence = {}; metrics = {}; common = {}
    for name in SEQUENCES:
        frames = json.loads((INPUTS/'inputs'/name/'frames.json').read_text())
        expected = [f['stamp_ns'] for f in frames]
        ref = reference(directory, name, frames)
        evidence[name] = {}; metrics[name] = {}; common[name] = {}
        for backend in LABELS:
            evidence[name][backend] = {}; metrics[name][backend] = {}
            for variant in ('before', 'after'):
                all_rows = []
                for repetition in range(2):
                    run = directory/'runs'/name/backend/f'{variant}_r{repetition}'
                    completion = json.loads((run/'completion.json').read_text())
                    session = json.loads((run/'session.json').read_text())
                    rows = [json.loads(line) for line in (run/'diagnostics.jsonl').read_text().splitlines()]
                    if completion['state'] != 'completed' or [r['stamp_ns'] for r in rows] != expected:
                        raise ValueError('Incomplete or unequal paired exposures')
                    if session['matcher']['min_inliers'] != 20 or session['matcher']['min_inlier_ratio'] != .3:
                        raise ValueError('Default matching gates changed')
                    previous = {k: 0 for k in ('reference_cache_hits', 'reference_cache_misses', 'query_cache_hits', 'query_cache_misses')}
                    for row in rows:
                        row['repetition'] = repetition
                        row['reference_valid'] = ref[row['stamp_ns']]['valid']
                        if row['result'] == 'accepted_ground_point' and row['reference_valid']:
                            row['reference_error_m'] = float(np.linalg.norm(np.array(row['local_xy_m'])-ref[row['stamp_ns']]['xy']))
                        for key, label in [('reference_cache_hits', '_reference_hit_delta'),
                            ('reference_cache_misses', '_reference_miss_delta'),
                            ('query_cache_hits', '_query_hit_delta'), ('query_cache_misses', '_query_miss_delta')]:
                            row[label] = row[key]-previous[key]; previous[key] = row[key]
                    all_rows.extend(rows)
                evidence[name][backend][variant] = all_rows
                metrics[name][backend][variant] = summarize(all_rows)
                metrics[name][backend][variant]['per_repetition'] = [summarize([r for r in all_rows if r['repetition'] == i]) for i in range(2)]
            maps = [{(r['repetition'], r['stamp_ns']): r for r in evidence[name][backend][v]
                     if r['result'] == 'accepted_ground_point' and r['reference_valid']} for v in ('before', 'after')]
            keys = sorted(set(maps[0]) & set(maps[1]))
            common[name][backend] = dict(samples=len(keys))
            for variant, values in zip(('before', 'after'), maps):
                reference_xy = np.array([ref[k[1]]['xy'] for k in keys]).reshape(-1, 2)
                points = np.array([values[k]['local_xy_m'] for k in keys]).reshape(-1, 2)
                common[name][backend][variant] = error_stats(points, reference_xy)
    return evidence, metrics, common


def num(value, digits=1):
    return 'N/A' if value is None else f'{value:.{digits}f}'


def figures(out, metrics, evidence, variant_labels=('改进前', '改进后'), short_labels=('前', '后')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
        'axes.unicode_minus': False, 'font.size': 10, 'axes.grid': True, 'grid.alpha': .2})
    names = ['40_2', '60_2', '80_2', '60_3', '60_4']; x = np.arange(5); width = .35
    colors = {'before': '#547CAC', 'after': '#E08B39'}
    plots = []
    def finish(fig, name):
        for ext in ('png', 'pdf'):
            fig.savefig(out/(name+'.'+ext), dpi=190, bbox_inches='tight')
        plt.close(fig); plots.append(name)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    for row, backend in enumerate(LABELS):
        for col, key in enumerate(('p50', 'p95')):
            ax = axes[row, col]
            for j, variant in enumerate(('before', 'after')):
                values = [metrics[n][backend][variant]['processing_ms'][key] for n in names]
                bars = ax.bar(x+(j-.5)*width, values, width, color=colors[variant], label=variant_labels[j])
                ax.bar_label(bars, fmt='%.0f', fontsize=9, padding=2)
            ax.set_xticks(x, names); ax.set_ylabel('ms'); ax.set_title(LABELS[backend]+'｜'+key.upper())
            ax.margins(y=.15); ax.legend()
    fig.suptitle('相同曝光、地图与质量门控：模型预热后的计算耗时（非端到端延迟）')
    finish(fig, '01_传统与深度匹配耗时')
    fig, axes = plt.subplots(2, 3, figsize=(19, 10), constrained_layout=True)
    for row, backend in enumerate(LABELS):
        for col, metric in enumerate(('precision', 'coverage', 'confirmation')):
            ax = axes[row, col]
            for j, variant in enumerate(('before', 'after')):
                values = []
                for n in names:
                    m = metrics[n][backend][variant]
                    v = (m['thresholds_m']['10']['position_consistency_precision'] if metric == 'precision' else
                         m['thresholds_m']['10']['correct_output_coverage'] if metric == 'coverage' else m['confirmation_fraction'])
                    values.append(100*v if v is not None else np.nan)
                ax.bar(x+(j-.5)*width, values, width, color=colors[variant], label=variant_labels[j])
                for i, v in enumerate(values):
                    if not np.isfinite(v):
                        ax.text(x[i]+(j-.5)*width, 3, 'N/A', ha='center', fontsize=8, rotation=90)
            ax.set_ylim(0, 110); ax.set_xticks(x, names); ax.set_ylabel('%'); ax.legend()
            ax.set_title(LABELS[backend]+'\n'+{'precision': '10m位置一致精准率（有输出才评分）',
                'coverage': '10m一致输出覆盖率（全部有效输入）', 'confirmation': '确认输出率（不是精准率）'}[metric])
    fig.suptitle('独立锚定官方姿态＋标称地平面参考：不是逐像素对应真值或厘米级认证')
    finish(fig, '02_位置一致精准率与覆盖率')
    fig, axes = plt.subplots(2, 3, figsize=(19, 10), constrained_layout=True)
    for row, backend in enumerate(LABELS):
        for col, kind in enumerate(('hypotheses', 'cache', 'fast')):
            ax = axes[row, col]
            for j, variant in enumerate(('before', 'after')):
                values = [metrics[n][backend][variant]['hypotheses_per_exposure'] if kind == 'hypotheses' else
                    100*(metrics[n][backend][variant]['reference_cache']['hit_fraction'] or 0.) if kind == 'cache' else
                    100*metrics[n][backend][variant]['fast_path_fraction'] for n in names]
                ax.bar(x+(j-.5)*width, values, width, color=colors[variant], label=variant_labels[j])
            ax.set_xticks(x, names); ax.legend(); ax.set_title(LABELS[backend]+'\n'+{
                'hypotheses': '每曝光候选数', 'cache': '参考特征缓存命中率 %', 'fast': '单候选快路径使用率 %'}[kind])
    finish(fig, '03_候选数缓存与快路径')
    stage_names = ('reference_extract', 'query_extract', 'lightglue', 'reference_index', 'map_warp')
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    for ax, backend in zip(axes, LABELS):
        labels = []; bottoms = np.zeros(10)
        for n in names:
            labels.extend([n+'\n'+short_labels[0], n+'\n'+short_labels[1]])
        for stage, caption, color in zip(stage_names,
                ('参考提特征', '查询提特征', 'LightGlue', '传统索引构建', '地图重采样'),
                ('#547CAC', '#76AC99', '#A179B3', '#CFB568', '#E08B39')):
            values = [metrics[n][backend][v]['stages'].get(stage, {}).get('ms_per_exposure', 0.)
                      for n in names for v in ('before', 'after')]
            ax.bar(np.arange(10), values, bottom=bottoms, color=color, label=caption)
            bottoms += values
        remainder = [metrics[n][backend][v]['processing_ms']['mean'] for n in names for v in ('before', 'after')]-bottoms
        ax.bar(np.arange(10), np.maximum(remainder, 0), bottom=bottoms, color='#B3BBC4', label='其余匹配／几何／确认')
        ax.set_xticks(np.arange(10), labels, fontsize=8); ax.set_ylabel('平均ms／曝光'); ax.set_title(LABELS[backend]); ax.legend(fontsize=8)
    fig.suptitle('阶段计时：堆叠项互不重叠；RANSAC嵌套计时另存JSON，不重复相加')
    finish(fig, '04_计算阶段拆分')
    for backend in LABELS:
        fig, axes = plt.subplots(5, 1, figsize=(16, 14), constrained_layout=True)
        for ax, n in zip(axes, names):
            for variant in ('before', 'after'):
                rows = [r for r in evidence[n][backend][variant] if r['repetition'] == 0]
                ax.plot(np.arange(60), [r['processing_ms'] for r in rows], marker='.', ms=3,
                    color=colors[variant], label=variant_labels[0] if variant == 'before' else variant_labels[1])
            ax.axvline(29.5, ls='--', color='#999999'); ax.set_title(n+'｜两段各30个曝光；分界处重置状态', loc='left')
            ax.set_xlabel('固定曝光编号'); ax.set_ylabel('ms'); ax.legend()
        finish(fig, '05_'+backend+'_逐曝光耗时')
    return plots


def report(directory):
    out = directory/'analysis'; out.mkdir(exist_ok=False)
    evidence, metrics, common = load(directory)
    pooled = {b: {v: summarize([r for n in SEQUENCES for r in evidence[n][b][v]])
                  for v in ('before', 'after')} for b in LABELS}
    save(out/'metrics.json', dict(created_utc=utc(), sequences=metrics, pooled=pooled, common_output_accuracy=common))
    fields = ('sequence', 'backend', 'variant', 'exposures', 'confirmations', 'p50_ms', 'p95_ms',
        'precision_10m', 'correct_coverage_10m', 'rmse_m', 'hypotheses_per_exposure', 'reference_cache_hit', 'fast_path_fraction')
    with (out/'五序列策略对照.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for n in SEQUENCES:
            for b in LABELS:
                for v in ('before', 'after'):
                    m = metrics[n][b][v]
                    writer.writerow(dict(sequence=n, backend=b, variant=v, exposures=m['exposures'], confirmations=m['confirmations'],
                        p50_ms=m['processing_ms']['p50'], p95_ms=m['processing_ms']['p95'],
                        precision_10m=m['thresholds_m']['10']['position_consistency_precision'],
                        correct_coverage_10m=m['thresholds_m']['10']['correct_output_coverage'],
                        rmse_m=(m['reference_error_m'] or {}).get('rmse'), hypotheses_per_exposure=m['hypotheses_per_exposure'],
                        reference_cache_hit=m['reference_cache']['hit_fraction'], fast_path_fraction=m['fast_path_fraction']))
    plots = figures(out, metrics, evidence)
    lines = ['# VPS分阶段搜索与固定模板改进：传统／深度对照报告', '', '## 1. 实现与VINS预测搜索核查',
        '- 改进前源码完整冻结于`provenance/before/fw_vps`；改进后冻结于`provenance/after/fw_vps`。基线只由实验子进程导入，不恢复旧运行开关。',
        '- 冷启动／稳定跟踪／恢复显式区分；稳定跟踪连续至少3次确认后，首候选还需≥30内点、≥50%内点率、≥15%覆盖、≤2px重投影RMS、位置变化≤核宽15%、朝向变化≤5°，才可单候选结束。所有原几何门控和双曝光确认仍生效。',
        '- 每5s要求多候选审计；弱候选、失败和恢复继续搜索。预算不足时不能假称已完成审计。审计只涉及已搜索假设，不证明全图唯一。',
        '- 跟踪模板使用核宽1/8的固定空间网格、5°朝向格点、原有多尺度层级；对真实选中模板重采样和提特征，再按精确像素／模型键复用。不旋转、插值或冒用其他模板的描述子；边界处退回原请求姿态。',
        '- 本地`reference-code/ngps_flight/ap_vo2/src/ap_vo2/map_match_node.py:215–239`是上一次VPS位置周围滑窗，并非VINS预测；该节点只订阅相机，没有VINS里程计订阅。',
        '- 当前`fw_vps_node.py`也只订阅图像，不接收VINS预测位置。`vio_adapter.py`负责VINS→地图对齐，不把运动反馈给VPS。历史退役的recovery运动引导不等于当前运行功能。',
        '- 本轮不新增VINS反馈变量，不更改VINS／UKF／原配置／标定／数据。', '',
        '## 2. 冻结实验与“精准率”口径',
        '- 五序列×传统／深度×改进前／后×2次隔离重复＝40会话、2400次曝光处理；原始独立曝光共300个，不把重复处理当成2400个独立采样。',
        '- 复用此前受保护的CUDA去畸变图像，每序列巡航开始30帧＋结束30帧；各段冷启动，段间重置状态，精确LRU缓存保留。不是全航程或长时稳定跟踪验收。',
        '- 全组共用本次授权刷新地图，模型、传统／深度各自点数上限和匹配门控不变；交替前后及后端顺序，第二次反序。传统与深度部署预算不同，主要看各自前后对照，不宣称仅描述子差异的因果消融。',
        '- 模型预热后测提特征＋匹配＋几何＋确认；每帧地图有效期／完整性校验单独计时。无ROS回放、传输、VINS并发或UKF，不能由此宣布端到端1Hz实时。',
        '- 真实图像没有逐像素匹配对应真值，因此不能把内点率／确认率称为像素匹配精准率。主指标定义为：**10m位置一致精准率＝偏差≤10m的确认输出／有参考的确认输出**；同时报告5m、20m敏感性和一致输出覆盖率，防止靠少输出虚增精准率。',
        '- 离线参考为官方位置／姿态＋此前独立GNSS单点锚定＋原相机外参／内参＋标称高度地平面射线交点；不作旋转／尺度拟合，不参与运行搜索。这是带地平面／高度／锚定误差的地理一致性参考，不是经测绘认证的影像落点真值。',
        '- 无输出的精准率及位置RMSE记N/A；有效输入上的一致输出覆盖率可以为0。', '', '## 3. 各序列前后对照',
        '每行合并两次相同曝光处理（120次）；精准率分母为实际可评确认输出。P50变化负值表示更快。', '',
        '|后端／序列|P50前→后 ms|变化|P95前→后 ms|确认输出前→后 /120|10m精准率前→后|10m覆盖率前→后|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for b in LABELS:
        for n in ('40_2', '60_2', '80_2', '60_3', '60_4'):
            a, z = (metrics[n][b][v] for v in ('before', 'after'))
            percent = lambda v: 'N/A' if v is None else f'{100*v:.1f}%'
            lines.append(f'|{LABELS[b]}／{n}|{a["processing_ms"]["p50"]:.1f}→{z["processing_ms"]["p50"]:.1f}|'
                f'{100*(z["processing_ms"]["p50"]/a["processing_ms"]["p50"]-1):+.1f}%|'
                f'{a["processing_ms"]["p95"]:.1f}→{z["processing_ms"]["p95"]:.1f}|{a["confirmations"]}→{z["confirmations"]}|'
                f'{percent(a["thresholds_m"]["10"]["position_consistency_precision"])}→{percent(z["thresholds_m"]["10"]["position_consistency_precision"])}|'
                f'{percent(a["thresholds_m"]["10"]["correct_output_coverage"])}→{percent(z["thresholds_m"]["10"]["correct_output_coverage"])}|')
    lines += ['', '## 4. 汇总与精度退化检查']
    for b in LABELS:
        a, z = (pooled[b][v] for v in ('before', 'after'))
        lines += ['', '### '+LABELS[b],
            f'- 总计算时间变化 **{100*(z["processing_ms"]["total"]/a["processing_ms"]["total"]-1):+.2f}%**；每曝光候选数{a["hypotheses_per_exposure"]:.2f}→{z["hypotheses_per_exposure"]:.2f}；参考缓存命中{100*(a["reference_cache"]["hit_fraction"] or 0):.1f}%→{100*(z["reference_cache"]["hit_fraction"] or 0):.1f}%。',
            f'- 确认输出{a["confirmations"]}→{z["confirmations"]}，10m一致输出{a["thresholds_m"]["10"]["correct"]}→{z["thresholds_m"]["10"]["correct"]}；快路径使用率{100*z["fast_path_fraction"]:.1f}%。',
            f'- 每个10m一致输出的总计算成本：{num(a["compute_ms_per_consistent_output_10m"])}→{num(z["compute_ms_per_consistent_output_10m"])}ms（无一致输出为N/A）。']
        for n in SEQUENCES:
            c = common[n][b]
            values = 'N/A' if not c['samples'] else f'{c["before"]["rmse_m"]:.3f}→{c["after"]["rmse_m"]:.3f}m'
            lines.append(f'- {n}共同输出参考时刻{c["samples"]}个（含两次处理），固定坐标位置RMSE：{values}。')
    lines += ['', '### 阈值敏感性（5／10／20m）', '',
        '|后端／版本|5m精准率／覆盖率|10m精准率／覆盖率|20m精准率／覆盖率|', '|---|---:|---:|---:|']
    for b in LABELS:
        for v in ('before', 'after'):
            values = []
            for threshold in ('5', '10', '20'):
                m = pooled[b][v]['thresholds_m'][threshold]
                values.append(num(None if m['position_consistency_precision'] is None else 100*m['position_consistency_precision'])+'%／'+num(None if m['correct_output_coverage'] is None else 100*m['correct_output_coverage'])+'%')
            lines.append('|'+LABELS[b]+'／'+('前' if v == 'before' else '后')+'|'+'|'.join(values)+'|')
    lines += ['', '## 5. 边界与结论解释',
        '- 三项改动作为一个组合验证，不把收益精确归因到某一项；需要额外逐项消融才能分离贡献。阶段计时、逐曝光候选、快路径及缓存计数支持机制核查。',
        '- 快路径只在强且连续稳定的候选上触发，传统少内点／少确认时可能几乎没有收益；不能以此放宽传统质量门槛。',
        '- 固定网格模板会改变裁片像素和边缘覆盖，可能导致成功率或地理一致性变差；表中保留所有负结果，不按结果调参或删点。',
        '- 两次处理不足以作统计显著性声明，固定窗口也不代表整航程；热状态、系统调度和时间准入会影响搜索轨迹及尾延迟。',
        '- VINS运动预测若以后接入，必须独立验证采集时间同步、坐标系、漂移／发散检测和失效后的扩大搜索，不能把发散VINS当作可信地图位置，也不能引入GNSS／真值运行反馈。',
        '- 原始输入、标定、历史实验和主配置不改写；本轮只下载授权同区域地图、不下载数据集、不关机。', '', '## 6. 图表']
    for plot in plots:
        lines += ['', '### '+plot, f'![{plot}]({plot}.png)', f'[矢量PDF]({plot}.pdf)']
    (out/'中文VPS策略改进对照报告.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({b: dict(before_total_ms=pooled[b]['before']['processing_ms']['total'],
        after_total_ms=pooled[b]['after']['processing_ms']['total'],
        before_correct_10m=pooled[b]['before']['thresholds_m']['10']['correct'],
        after_correct_10m=pooled[b]['after']['thresholds_m']['10']['correct']) for b in LABELS}, indent=2), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args(); report(args.directory.resolve())
