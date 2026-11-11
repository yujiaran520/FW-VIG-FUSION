#!/usr/bin/env python3
"""Static Chinese figures/report for frozen current-VPS multi-sequence evidence."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SEQUENCES = ('60_2', '40_2', '80_2', '60_3', '60_4')
LABELS = {'classical': '传统AKAZE＋CUDA Hamming', 'onnx': '深度SuperPoint＋LightGlue',
          'classical_cap1024': '传统／1024点上限控制'}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def quantile(values, q):
    a = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.percentile(a, q)) if a else None


def number(value, digits=1):
    return '—' if value is None else f'{value:.{digits}f}'


def summarize(data, spec, resources, mode):
    accepted = [r for r in data if r['result'] == 'accepted_ground_point']
    origin = spec['origin_ns'] / 1e9
    windows = [(spec['start_s'], spec['end_s'])] if mode == 'live' else [
        (spec['start_s'], spec['start_s'] + 30), (spec['end_s'] - 30, spec['end_s'])]
    offsets = [r['stamp'] - origin for r in accepted]
    bins = {int(t) for t in offsets if any(start <= t < end for start, end in windows)}
    longest = run = 0
    gaps = []
    for start, end in windows:
        run = 0
        for t in range(start, end):
            run = run + 1 if t in bins else 0
            longest = max(longest, run)
        gaps.extend(np.diff([start, *[t for t in offsets if start <= t < end], end]).tolist())
    denominator = sum(b - a for a, b in windows)
    attempts = [a for r in data for a in r.get('alignment_attempts', [])]
    reasons = Counter(r['result'] for r in data)
    r_hits = max((r.get('reference_cache_hits', 0) for r in data), default=0)
    r_misses = max((r.get('reference_cache_misses', 0) for r in data), default=0)
    q_hits = max((r.get('query_cache_hits', 0) for r in data), default=0)
    q_misses = max((r.get('query_cache_misses', 0) for r in data), default=0)
    per_window_first = []
    for index, (start, end) in enumerate(windows):
        values = [t - start for t in offsets if start <= t < end]
        per_window_first.append(min(values) if values else None)
    power = [r['board_power_w'] for r in resources if r.get('board_power_w') is not None]
    energy_rows = [r for r in resources if r.get('board_power_w') is not None]
    energy = float(np.trapz([r['board_power_w'] for r in energy_rows],
                           [r['monotonic_s'] for r in energy_rows])) if len(energy_rows) >= 2 else None
    return dict(attempted_exposures=len(data), single_frame_candidates=sum(r.get('single_frame_result') == 'accepted_ground_point' for r in data),
        confirmed=len(accepted), confirmation_fraction=len(accepted) / len(data) if data else 0.,
        cruise_seconds=denominator, confirmed_second_bins=len(bins), confirmed_bin_fraction=len(bins) / denominator,
        output_hz=len(accepted) / denominator, first_confirmation_after_window_start_s=per_window_first,
        max_no_confirmation_gap_s=max(gaps) if gaps else denominator, longest_confirmed_bin_run=longest,
        compute_p50_ms=quantile([r['processing_ms'] for r in data], 50),
        compute_p95_ms=quantile([r['processing_ms'] for r in data], 95),
        compute_p99_ms=quantile([r['processing_ms'] for r in data], 99),
        receipt_callback_to_publish_p95_ms=quantile([r.get('receipt_callback_to_publish_ms') for r in data], 95),
        over_1s_frames=sum(r['processing_ms'] > 1000 for r in data),
        budget_overrun_frames=sum(r.get('budget_overrun', False) for r in data),
        observed_ambiguous_frames=sum(r.get('observed_spatial_ambiguity', False) for r in data),
        hypotheses=len(attempts), hypotheses_per_exposure=len(attempts) / max(1, len(data)),
        inliers_candidate_p50=quantile([r.get('inliers') for r in data if r.get('single_frame_result') == 'accepted_ground_point'], 50),
        inlier_ratio_candidate_p50=quantile([r.get('inlier_ratio') for r in data if r.get('single_frame_result') == 'accepted_ground_point'], 50),
        query_features_p50=quantile([r.get('query_features') for r in data], 50),
        reference_features_p50=quantile([r.get('reference_features') for r in data], 50),
        reference_cache_hits=r_hits, reference_cache_misses=r_misses,
        reference_cache_hit_fraction=r_hits / max(1, r_hits + r_misses),
        query_cache_hits=q_hits, query_cache_misses=q_misses,
        query_cache_hit_fraction=q_hits / max(1, q_hits + q_misses),
        sampled_peak_tree_rss_mib=quantile([r['rss_mib'] for r in resources], 100),
        median_tree_cpu_one_core_percent=quantile([r.get('cpu_one_core_percent') for r in resources], 50),
        gpu_busy_p50_percent=quantile([r.get('gpu_busy_percent') for r in resources], 50),
        gpu_busy_p95_percent=quantile([r.get('gpu_busy_percent') for r in resources], 95),
        board_power_mean_w=float(np.mean(power)) if power else None,
        board_power_peak_w=max(power) if power else None, sampled_board_energy_j=energy,
        result_counts=dict(reasons), hypothesis_result_counts=dict(Counter(a['result'] for a in attempts)))


def load_evidence(directory):
    directory = Path(directory)
    protocol = json.loads((directory / 'protocol.json').read_text())
    evidence, metrics = {}, {}
    for mode in ('live', 'paired'):
        evidence[mode], metrics[mode] = {}, {}
        labels = ('classical', 'onnx') if mode == 'live' else tuple(LABELS)
        for sequence in SEQUENCES:
            spec = protocol['sequences'][sequence]
            frames = json.loads((directory / 'inputs' / sequence / 'frames.json').read_text())
            expected = [f['stamp_ns'] for f in frames]
            if len(expected) != 60 or len(set(expected)) != 60:
                raise ValueError('Incomplete fixed exposure manifest')
            for item in frames:
                path = directory / item['file']
                if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                    raise ValueError('Fixed CUDA input changed')
            evidence[mode][sequence], metrics[mode][sequence] = {}, {}
            for label in labels:
                run = directory / mode / sequence / label
                completion = json.loads((run / 'completion.json').read_text())
                session = json.loads((run / 'session.json').read_text())
                data = rows(run / 'diagnostics.jsonl')
                fixes = rows(run / 'fixes.jsonl')
                if completion['state'] != 'completed' or len(data) != completion['rows'] or len(fixes) != completion['published']:
                    raise ValueError('Incomplete run evidence')
                stamps = [r['stamp_ns'] for r in data]
                if len(stamps) != len(set(stamps)) or stamps != sorted(stamps):
                    raise ValueError('Non-independent/non-monotonic exposures')
                if mode == 'paired' and stamps != expected:
                    raise ValueError('Paired exposures differ across backends')
                if mode == 'live' and not completion['full_playback']:
                    raise ValueError('Incomplete full playback')
                if [r['stamp_ns'] for r in data if r['result'] == 'accepted_ground_point'] != [f['stamp_ns'] for f in fixes]:
                    raise ValueError('Publications differ from confirmation evidence')
                params = session['parameters']
                if (params['min_inliers'] != 20 or params['min_inlier_ratio'] != .3 or params['confirmation_frames'] != 2 or
                        any(session[k] for k in ('gui', 'gnss_replayed', 'vins_started', 'ukf_started', 'cache_disabled')) or
                        any(r['search_strategy'] != 'orientation_scale_cache' for r in data)):
                    raise ValueError('Study gate/isolation contract changed')
                if params['ground_sample_distance_m'] <= 0:
                    raise ValueError('Missing explicit nominal-height geometry')
                resources = rows(directory / f'{mode}_{sequence}_{label}_resources.jsonl')
                evidence[mode][sequence][label] = data
                metrics[mode][sequence][label] = summarize(data, spec, resources, mode)
                metrics[mode][sequence][label].update(setup_s=completion['setup_s'], wall_s=completion['wall_s'],
                    map_sha256=session['map']['sha256'])
            if len({metrics[mode][sequence][label]['map_sha256'] for label in labels}) != 1:
                raise ValueError('Within-sequence backend maps differ')
    return protocol, evidence, metrics


def report(directory):
    directory = Path(directory)
    protocol, evidence, metrics = load_evidence(directory)
    analysis = directory / 'analysis'
    analysis.mkdir(exist_ok=False)
    paired_counts = {}
    for sequence in SEQUENCES:
        a, b = (evidence['paired'][sequence][label] for label in ('classical', 'onnx'))
        c = Counter((x['result'] == 'accepted_ground_point', y['result'] == 'accepted_ground_point') for x, y in zip(a, b))
        paired_counts[sequence] = dict(both=c[True, True], classical_only=c[True, False], onnx_only=c[False, True], neither=c[False, False])
    results = dict(metrics=metrics, paired_contingency=paired_counts,
        caveat='availability and deployment cost, NOT geographic accuracy/recall/ATE; single flight per condition; no causal isolation of altitude/speed')
    (analysis / 'metrics.json').write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    fields = ['sequence', 'backend', 'mode', 'height_m', 'nominal_speed_m_s', 'attempted_exposures', 'single_frame_candidates',
        'confirmed', 'confirmation_fraction', 'confirmed_bin_fraction', 'output_hz', 'compute_p50_ms', 'compute_p95_ms',
        'compute_p99_ms', 'receipt_callback_to_publish_p95_ms', 'max_no_confirmation_gap_s', 'over_1s_frames',
        'budget_overrun_frames', 'reference_cache_hit_fraction', 'query_cache_hit_fraction', 'sampled_peak_tree_rss_mib',
        'gpu_busy_p50_percent', 'gpu_busy_p95_percent', 'board_power_mean_w', 'board_power_peak_w', 'sampled_board_energy_j']
    with (analysis / '多序列指标.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for mode, sequences in metrics.items():
            for sequence, backends in sequences.items():
                for label, stats in backends.items():
                    spec = protocol['sequences'][sequence]
                    writer.writerow(dict(sequence=sequence, backend=label, mode=mode,
                        height_m=spec['height_m'], nominal_speed_m_s=spec['nominal_speed_m_s'],
                        **{key: stats[key] for key in fields[5:]}))
    plot(analysis, protocol, evidence, metrics)
    lines = ['# FGI多序列：当前传统／深度VPS无界面对照报告', '',
        '## 结论摘要', '',
        '- 本轮完成五序列、两后端的10次完整无界面回放，以及15组相同CUDA曝光对照（含传统1024点控制），不使用旧搜索策略。',
        '- **确认率是门控输出可用性，不是正确定位率、地理召回率或ATE。**无可靠地理锚点，未用真值拟合定位坐标、朝向或搜索中心。', '']
    for sequence in SEQUENCES:
        a, b = (metrics['live'][sequence][label] for label in ('classical', 'onnx'))
        lines.append(f'- `{sequence}`：传统／深度确认 **{a["confirmed"]}/{a["attempted_exposures"]}** 与 **{b["confirmed"]}/{b["attempted_exposures"]}**；计算P95 **{number(a["compute_p95_ms"])}/{number(b["compute_p95_ms"])}ms**。')
    lines += ['', '## 1. 试验协议与数据依据', '',
        '- 以60_2（标称60m、2m/s）为基准：40_2／60_2／80_2比较标称高度，60_2／60_3／60_4比较标称速度。每种条件只有一个航次，季节、纹理、轨迹、光照及飞行日期可能不同，不能把所有变化因果归于高度或速度。',
        '- 60_2沿用40–350s窗口。其他序列在推理前按相对z的P90−12m宽平台范围、首尾各缩5s冻结窗口；不按匹配输出挑选好片段。窗口保留巡航中的转弯／低速，不是仅挑恒速直线。',
        '- **真值z是相对起点高程，不是AGL高度。**各序列相对z的平台存在明显偏差，不能据此改写标称飞行高度。匹配只使用显式标称40／60／80m的尺度先验，未用真值高度逐帧调参。',
        '- 真值仅供离线巡航分段及速度／相对高程图表；运行进程只重放原左图，未重放GNSS、IMU、右图，不启动VINS、UKF、回环、RViz、录像或GUI。',
        '- 两后端共享原标定、C++ CUDA去畸变、采集header、1Hz调度、20独立内点／30%内点率、局部及原图几何、位置／旋转及双曝光确认。8粗朝向后按需1.0／0.8／1.25尺度，最多3假设、900ms软准入预算，缓存始终启用。',
        '- 主传统部署上限16000点，深度1024点；Lowe=0.75，LightGlue=0.5，不把二者阈值解释为相同置信概率。补充传统1024点控制仍使用相同算法和缓存。',
        '- 每序列交替先运行传统或深度（60_2传统先）；没有独立重复或随机热状态控制，不报告显著性。每组独立进程／缓存，首次启动与模型加载另计。', '',
        '|序列|标称高度m|标称速度m/s|巡航bag偏移s|相对z P10/P50/P90 m（非AGL）|水平速度 P10/P50/P90 m/s（离线）|',
        '|---|---:|---:|---|---|---|']
    for sequence in SEQUENCES:
        s = protocol['sequences'][sequence]
        lines.append(f'|{sequence}|{s["height_m"]}|{s["nominal_speed_m_s"]}|{s["start_s"]}–{s["end_s"]}|' +
            '/'.join(number(x, 2) for x in s['relative_z_p10_p50_p90_m']) + '|' +
            '/'.join(number(x, 2) for x in s['horizontal_speed_p10_p50_p90_m_s']) + '|')
    lines += ['', '![离线飞行条件](01_离线高度与速度.png)', '', '## 2. 完整序列无界面回放', '',
        '|序列|后端|尝试曝光|单帧候选|确认|确认/尝试|确认秒格覆盖|输出Hz|P50/P95/P99 ms|>1s帧|',
        '|---|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for sequence in SEQUENCES:
        for label in ('classical', 'onnx'):
            s = metrics['live'][sequence][label]
            lines.append(f'|{sequence}|{LABELS[label]}|{s["attempted_exposures"]}|{s["single_frame_candidates"]}|{s["confirmed"]}|{s["confirmation_fraction"]:.1%}|{s["confirmed_bin_fraction"]:.1%}|{s["output_hz"]:.3f}|' + '/'.join(number(s[k]) for k in ('compute_p50_ms', 'compute_p95_ms', 'compute_p99_ms')) + f'|{s["over_1s_frames"]}|')
    lines += ['', '确认秒格覆盖的分母是冻结巡航时长，确认/尝试的分母是实际处理曝光；不同序列窗口长度不同，不直接用确认总数比较优劣。',
        '计算耗时含节点匹配回调中的地图验证、搜索和门控，不含模型构造。回调接收→发布时延仅对确认输出统计，不是从相机采集到独立接收端的全链路时延；未新增传感器时序审计。', '',
        '![高度对照](02_不同高度效果与成本.png)', '', '![速度对照](03_不同速度效果与成本.png)', '',
        '## 3. 相同60曝光配对对照及点数控制', '',
        '- 每序列巡航前30秒、后30秒各按原bag记录时间选首个左图曝光，原header不改。由实际C++ CUDA去畸变器一次性生成并冻结PNG及像素SHA-256，三个算子组逐帧读同一份像素。',
        '- 两窗口之间重置搜索／确认状态，保留精确特征缓存；各组起始进程缓存为空。此项脱离实时播放，测量固定输入下的算法路径，不代表实时吞吐或完整航迹覆盖。',
        '- 软预算和状态反馈仍可能使后端搜索假设不同；点数上限相同不代表实际点数、算力或特征质量相同。没有恢复旧策略或无缓存分支。', '',
        '|序列|后端|候选/60|确认/60|计算P95 ms|参考/查询缓存命中率|假设数|', '|---|---|---:|---:|---:|---|---:|']
    for sequence in SEQUENCES:
        for label in LABELS:
            s = metrics['paired'][sequence][label]
            lines.append(f'|{sequence}|{LABELS[label]}|{s["single_frame_candidates"]}|{s["confirmed"]}|{number(s["compute_p95_ms"])}|{s["reference_cache_hit_fraction"]:.1%}/{s["query_cache_hit_fraction"]:.1%}|{s["hypotheses"]}|')
    lines += ['', '![固定曝光对照](04_相同曝光与点数控制.png)', '',
        '|序列|均确认|仅传统|仅深度|均未确认|', '|---|---:|---:|---:|---:|']
    for sequence, s in paired_counts.items():
        lines.append(f'|{sequence}|{s["both"]}|{s["classical_only"]}|{s["onnx_only"]}|{s["neither"]}|')
    lines += ['', '相邻曝光并非独立统计样本；以上只是描述性配对计数，不是独立重复实验或准确率混淆矩阵。', '',
        '## 4. 连续性、资源与失败机制', '',
        '|序列|后端|首次确认延迟s|最长无确认间隔s（含边界）|最长连续确认秒格|采样峰值树RSS MiB|CPU中位数%（100%=1核）|回调接收→发布P95 ms|超软预算帧|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for sequence in SEQUENCES:
        for label in ('classical', 'onnx'):
            s = metrics['live'][sequence][label]
            lines.append(f'|{sequence}|{LABELS[label]}|{number(s["first_confirmation_after_window_start_s"][0])}|{number(s["max_no_confirmation_gap_s"])}|{s["longest_confirmed_bin_run"]}|{number(s["sampled_peak_tree_rss_mib"])}|{number(s["median_tree_cpu_one_core_percent"])}|{number(s["receipt_callback_to_publish_p95_ms"])}|{s["budget_overrun_frames"]}|')
    lines += ['', '资源由父进程每0.5s采样整个工作进程树（含播放器和去畸变器），包含完整回放的起降等待段。RSS求和可能重复共享页；Orin使用统一内存，不将RSS冒称独立GPU显存。CPU为采样中位数，100%代表一个逻辑核。',
        'GPU忙碌率取Jetson nvgpu sysfs负载（原单位千分比）；板级功耗取INA3221的VDD_IN电压×电流。二者是整机／整GPU共享负载，不是VPS独占成本。能量为0.5s功耗样本梯形积分，含其他系统任务，不等同单次推理能耗；缺失值不填零。来源见hardware.json。',
        '失败类别与每个假设结果完整保留于JSONL／metrics.json，含特征不足、内点不足、几何、朝向、歧义及等待确认。900ms为软预算，单次算子不能抢占。', '',
        '![确认时间线](05_确认时间线.png)', '', '![资源与失败](06_资源与失败组成.png)', '',
        '|序列|后端|GPU忙碌P50/P95 %|板级平均/采样峰值 W|采样板级能量 J|', '|---|---|---|---|---:|']
    for sequence in SEQUENCES:
        for label in ('classical', 'onnx'):
            s = metrics['live'][sequence][label]
            lines.append(f'|{sequence}|{LABELS[label]}|{number(s["gpu_busy_p50_percent"])}/{number(s["gpu_busy_p95_percent"])}|{number(s["board_power_mean_w"], 2)}/{number(s["board_power_peak_w"], 2)}|{number(s["sampled_board_energy_j"])}|')
    lines += ['',
        '## 5. 相对60_2基准的变化', '',
        '|序列|后端|确认秒格覆盖变化（百分点）|计算P95变化ms|P95相对倍数|', '|---|---|---:|---:|---:|']
    for sequence in SEQUENCES[1:]:
        for label in ('classical', 'onnx'):
            s, base = metrics['live'][sequence][label], metrics['live']['60_2'][label]
            lines.append(f'|{sequence}|{LABELS[label]}|{100*(s["confirmed_bin_fraction"]-base["confirmed_bin_fraction"]):+.1f}|{s["compute_p95_ms"]-base["compute_p95_ms"]:+.1f}|{s["compute_p95_ms"]/base["compute_p95_ms"]:.2f}|')
    lines += ['', '## 6. 可复核性与结论边界', '',
        '- 可回答当前部署在这五个FGI航次的候选／确认可用性、连续性、冷启动、成本和失效类型，以及固定相同输入时的后端差异。',
        '- 不能据此宣称地理准确率、绝对位置误差、跨场景泛化，或把高度／速度当作唯一因果变量。未对齐真值到地图、未以GNSS验证／修正每个定位点。多序列同一地区仍不是跨地区泛化验证。',
        '- 固定地图范围未用GNSS证明逐帧完整覆盖所有航线；底图边界、拍摄季节差异与算子失配尚未完全解耦。未通过门控不等同于算子必然错误，通过门控也不保证地理正确。',
        '- 没有确认的组也作为有效负结果保留；不降低门槛、延长窗口挑结果或静默重跑。',
        '- 地图来自本机授权获取的Mapbox及影像提供商，固定原范围与0.3m分辨率；不绕过缓存有效期。每组地图哈希／有效期见session.json，若组间底图哈希不同则不能把全部差异归于算法。',
        '- 原始数据、header、标定、主配置、VINS调度、UKF与既有结果均未改写；protocol.json保存保护摘要，不保存凭据。',
        '- 原始证据：live/、paired/、inputs/；机器可读指标：analysis/metrics.json与多序列指标.csv；图表同时为PNG／PDF。verification.json通过后保存completed.json，再sync，最后才请求1分钟后自动关机。失败保持开机。', '']
    lines += ['数据来源：FGI Masala Stereo-Visual-Inertial Dataset 2021，CC BY 4.0；'
              'https://doi.org/10.23729/f4c5d2d0-eddb-40a1-89ce-601c252dab35 。'
              '参考论文：George等，Visual-Inertial Odometry Using High Flying Altitude Drone Datasets，Drones 2023, 7(1), 36。', '']
    maps = sorted({stats['map_sha256'] for mode in metrics.values() for seq in mode.values() for stats in seq.values()})
    lines += ['本批使用的地图SHA-256：', *[f'- `{value}`' for value in maps], '']
    (analysis / '中文多序列对照报告.md').write_text('\n'.join(lines))
    (directory / 'README.md').write_text('# 当前VPS五序列无界面对照\n\n[中文报告](analysis/中文多序列对照报告.md)\n\n确认率不是定位正确率。最终保存校验见verification.json；成功终态见completed.json。\n')


def plot(path, protocol, evidence, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(path / (name + '.png'), dpi=160)
        fig.savefig(path / (name + '.pdf'))
        plt.close(fig)
    fig, axes = plt.subplots(5, 2, figsize=(15, 14))
    for i, sequence in enumerate(SEQUENCES):
        s = protocol['sequences'][sequence]
        data = np.loadtxt(s['truth_path'])
        t = data[:, 0] - s['origin_ns'] / 1e9
        v = np.linalg.norm(np.diff(data[:, 1:3], axis=0), axis=1) / np.diff(data[:, 0])
        axes[i, 0].plot(t, data[:, 3], lw=1)
        axes[i, 0].set_ylabel(sequence + '\n相对z m（非AGL）')
        axes[i, 1].plot((t[:-1]+t[1:])/2, v, lw=1)
        axes[i, 1].axhline(s['nominal_speed_m_s'], ls='--', color='gray')
        axes[i, 1].set_ylabel('水平速度 m/s')
        for ax in axes[i]:
            ax.axvspan(s['start_s'], s['end_s'], color='green', alpha=.1)
    axes[-1, 0].set_xlabel('原bag偏移 秒')
    axes[-1, 1].set_xlabel('原bag偏移 秒；绿底为冻结巡航窗口')
    finish(fig, '01_离线高度与速度')
    for name, seqs, labels in [('02_不同高度效果与成本', ('40_2', '60_2', '80_2'), ('40m', '60m基准', '80m')),
                               ('03_不同速度效果与成本', ('60_2', '60_3', '60_4'), ('2m/s基准', '3m/s', '4m/s'))]:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        x = np.arange(3)
        for j, backend in enumerate(('classical', 'onnx')):
            stats = [metrics['live'][s][backend] for s in seqs]
            for ax, key, factor in zip(axes, ('confirmed_bin_fraction', 'compute_p95_ms', 'max_no_confirmation_gap_s'), (100, 1, 1)):
                ax.bar(x + (j-.5)*.36, [s[key]*factor for s in stats], .36, label=LABELS[backend])
        for ax, title in zip(axes, ('确认秒格覆盖 %（非准确率）', '计算P95 ms', '最长无确认间隔 s')):
            ax.set_xticks(x, labels)
            ax.set_title(title)
        axes[0].legend(fontsize=8)
        finish(fig, name)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    x = np.arange(5)
    for j, backend in enumerate(LABELS):
        stats = [metrics['paired'][s][backend] for s in SEQUENCES]
        axes[0].bar(x+(j-1)*.25, [s['confirmed'] for s in stats], .25, label=LABELS[backend])
        axes[1].bar(x+(j-1)*.25, [s['compute_p95_ms'] for s in stats], .25, label=LABELS[backend])
    axes[0].set_title('同一60原始曝光：确认数（非准确率）')
    axes[0].set_ylim(0, 60)
    axes[1].set_title('同一60曝光：计算P95 ms')
    for ax in axes:
        ax.set_xticks(x, SEQUENCES)
        ax.legend(fontsize=8)
    finish(fig, '04_相同曝光与点数控制')
    fig, axes = plt.subplots(5, 1, figsize=(16, 12))
    colors = {'accepted_ground_point': '#2b9348', 'awaiting_confirmation': '#f4b942'}
    for ax, sequence in zip(axes, SEQUENCES):
        s = protocol['sequences'][sequence]
        for j, backend in enumerate(('classical', 'onnx')):
            data = evidence['live'][sequence][backend]
            ax.scatter([r['stamp']-s['origin_ns']/1e9 for r in data], [j]*len(data),
                       c=[colors.get(r['result'], '#d65a4a') for r in data], s=8)
        ax.set_yticks([0, 1], ['传统', '深度'])
        ax.set_title(sequence + '；绿：确认，黄：等待确认，红：未通过')
        ax.set_xlim(s['start_s'], s['end_s'])
    axes[-1].set_xlabel('原bag偏移 秒（未采样处不补造输出）')
    finish(fig, '05_确认时间线')
    fig, grid = plt.subplots(2, 3, figsize=(20, 12))
    axes = list(grid.flat)
    keys = [(s, b) for s in SEQUENCES for b in ('classical', 'onnx')]
    stats = [metrics['live'][s][b] for s, b in keys]
    x = np.arange(len(keys))
    axes[0].bar(x, [s['sampled_peak_tree_rss_mib'] or 0 for s in stats])
    axes[0].set_title('0.5s采样进程树峰值RSS MiB（非独立显存）')
    axes[1].bar(x, [s['median_tree_cpu_one_core_percent'] or 0 for s in stats])
    axes[1].set_title('CPU采样中位数 %（100%=1核）')
    axes[3].bar(x, [s['gpu_busy_p95_percent'] if s['gpu_busy_p95_percent'] is not None else np.nan for s in stats])
    axes[3].set_title('整GPU忙碌率P95 %（非VPS独占）')
    axes[4].bar(x, [s['board_power_mean_w'] if s['board_power_mean_w'] is not None else np.nan for s in stats])
    axes[4].set_title('板级平均功耗 W（非VPS独占）')
    axes[5].bar(x, [s['sampled_board_energy_j'] if s['sampled_board_energy_j'] is not None else np.nan for s in stats])
    axes[5].set_title('完整工作进程期间采样板级能量 J')
    categories = Counter(r for s in stats for r in s['result_counts'])
    bottom = np.zeros(len(keys))
    for reason in categories:
        values = np.array([s['result_counts'].get(reason, 0)/s['attempted_exposures']*100 for s in stats])
        axes[2].bar(x, values, bottom=bottom, label=reason)
        bottom += values
    axes[2].set_title('最终结果组成 %')
    axes[2].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1, 1))
    for ax in axes:
        ax.set_xticks(x, [s+'\n'+('传统' if b == 'classical' else '深度') for s, b in keys], rotation=45)
    finish(fig, '06_资源与失败组成')


def verify(directory):
    directory = Path(directory)
    _, evidence, metrics = load_evidence(directory)
    analysis = directory / 'analysis'
    required = [analysis / '中文多序列对照报告.md', analysis / 'metrics.json', analysis / '多序列指标.csv']
    pngs = sorted(analysis.glob('*.png'))
    pdfs = sorted(analysis.glob('*.pdf'))
    if len(pngs) != 6 or len(pdfs) != 6:
        raise ValueError('Missing static figures')
    for path in required + pngs + pdfs:
        if not path.is_file() or path.stat().st_size < 50:
            raise ValueError('Missing/empty report artifact')
    recomputed = json.loads((analysis / 'metrics.json').read_text())
    if recomputed['metrics'] != metrics:
        raise ValueError('Saved metrics differ from recomputed evidence')
    import cv2
    for path in pngs:
        if cv2.imread(str(path)) is None:
            raise ValueError('Unreadable PNG')
    for path in pdfs:
        if not path.read_bytes().startswith(b'%PDF'):
            raise ValueError('Unreadable PDF')
    return dict(state='verified', full_replays=10, paired_runs=15,
        live_exposures=sum(len(data) for seq in evidence['live'].values() for data in seq.values()),
        paired_exposures=sum(len(data) for seq in evidence['paired'].values() for data in seq.values()),
        report_artifact_sha256={str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest() for p in required + pngs + pdfs})
