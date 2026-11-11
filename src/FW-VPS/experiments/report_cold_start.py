#!/usr/bin/env python3
"""Summarize completed cold-start evidence without opening imagery or credentials."""
import argparse
import json
from pathlib import Path

import numpy as np


NAMES = {'global': '全图基线', 'fixed_zero': '固定0°核', 'orientation': '预算朝向',
         'multiscale_uncached': '朝向→尺度／无缓存', 'multiscale_cached': '朝向→尺度／缓存'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory.resolve()
    metrics = json.loads((directory/'metrics.json').read_text())
    conditions = json.loads((directory/'conditions.json').read_text())
    self_check = json.loads((directory/'self_check.json').read_text())
    refresh = json.loads((directory/'map_refresh.json').read_text())
    cache_check = json.loads((directory/'cache_equivalence.json').read_text())
    analysis = directory/'analysis'
    analysis.mkdir(exist_ok=False)
    lines = ['# FW-VPS：有预算冷启动朝向／尺度与缓存对照', '',
             '## 范围与冻结条件', '',
             '- 预先固定120–149秒、280–309秒两个连续窗口，共60个独立原始左图曝光；每秒取一帧。',
             '- 五策略×两档质量门控，共600帧级案例。窗口各自冷启动；不把相邻飞行帧当成独立航次泛化。',
             '- 原header／标定保留，固定CPU去畸变，不宣称与实时CUDA像素逐点等价。没有VINS、UKF、GNSS、ROS位置发布或飞行回放。',
             '- LG阈值0.5、1024点、1024长边、512MiB／会话不变。10内点／20%与20内点／30%分别比较；其他局部及原图几何检查不变。',
             '- 全图沿用内部0.5查询缩放，所有局部核均为1.0；因而朝向收益主要看“固定0°核→预算朝向”，不能把全图／局部差异仅归因于旋转。',
             '- 冷启动8朝向先覆盖，才增加240／375像素尺度；每曝光最多3假设、900ms软预算。单次CUDA调用不能抢占，允许并记录超时。',
             '- 仅同帧已搜索的通过候选间检查30像素歧义；连续双曝光、图内范围及位置／朝向一致性后才提交锚点。未确认提示不作为位置输出。',
             '- **最终单帧候选及双帧确认均不等同正确定位、真值召回率或ATE；未搜索区域的歧义未知。**确认统计按帧计，不是独立重定位次数。',
             f'- 本轮地图SHA-256：`{refresh["file_sha256"]}`。所有组共用新图，不跨图归因。',
             '', '## CUDA已知变换检查', '', '|样例|分数>0.5对应|符合已知变换（≤3px）|', '|---|---:|---:|']
    for row in self_check['results']:
        lines.append(f'|{row["case"]}|{row["matches"]}|{row["known_transform_correct_3px"]}|')
    lines += ['', '已知逆旋转是oracle控制，不是搜索算法估计出了朝向；该部分不使用卫星图。', '',
              '## 连续曝光对照', '',
              '|门控|策略|最终单帧候选／60|确认候选／60|计算P50 ms|计算P95 ms|>1秒曝光|',
              '|---|---|---:|---:|---:|---:|---:|']
    for s in metrics['summaries']:
        g = s['gate']
        lines.append(f'|{g["min_inliers"]}／{g["min_inlier_ratio"]:.0%}|{NAMES[s["variant"]]}|'
                     f'{s["geometry_passes"]}|{s["confirmed_candidates"]}|{s["wall_p50_ms"]:.1f}|'
                     f'{s["wall_p95_ms"]:.1f}|{s["over_1s"]}|')
    lines += ['', '计算时间含特征／模板处理、匹配、几何与确认；不含逐帧地图有效期／哈希验证、',
              '首次会话／全图准备、PNG解码、日志、显示或ROS排队，因此不是完整端到端时延，也不是实时1Hz验收。',
              '', '## 尝试预算、歧义与缓存', '',
              '|门控|策略|实际核假设|900ms预算超出帧|观察到空间歧义|参考缓存命中／未中|查询缓存命中／未中|',
              '|---|---|---:|---:|---:|---:|---:|']
    for s in metrics['summaries']:
        g = s['gate']
        label = f'{s["variant"]}_{g["min_inliers"]}_{int(g["min_inlier_ratio"]*100)}'
        rows = [json.loads(line) for line in (directory/(label+'.jsonl')).read_text().splitlines()]
        calls = sum(len(r.get('cold_attempts', [])) for r in rows) if 'cold' in rows[0].get('search_strategy', '') else '—'
        lines.append(f'|{g["min_inliers"]}／{g["min_inlier_ratio"]:.0%}|{NAMES[s["variant"]]}|{calls}|'
                     f'{sum(r.get("budget_overrun", False) for r in rows)}|'
                     f'{sum(r.get("observed_spatial_ambiguity", False) for r in rows)}|'
                     f'{s["reference_cache_hits"]}／{s["reference_cache_misses"]}|'
                     f'{s["query_cache_hits"]}／{s["query_cache_misses"]}|')
    lines += ['', '缓存有精确像素／预处理／曝光键，模板键还含地图、模型、中心、朝向、尺度和分辨率；容量与内存有界。',
              f'额外固定假设CUDA配对检查：{cache_check["pairs"]}对，结果／匹配数／内点／内点率／候选中心全部一致：**{cache_check["all_equal"]}**；'
              f'参考缓存命中{cache_check["reference_hits"]}、查询缓存命中{cache_check["query_hits"]}。',
              '无缓存与缓存均按时间准入，实际尝试序列可能不同；结果不能当作同假设严格配对的缓存因果收益。',
              '各组固定顺序运行，热状态未随机化。0个已观察歧义也不能证明全图唯一。', '', '## 结论与下一步', '']
    for gate in conditions['gates']:
        group = {s['variant']: s for s in metrics['summaries'] if s['gate'] == gate}
        zero, rotation, cached = [group[k] for k in ('fixed_zero', 'orientation', 'multiscale_cached')]
        lines.append(f'- {gate["min_inliers"]}／{gate["min_inlier_ratio"]:.0%}：固定0°→预算朝向→朝向尺度缓存，'
                     f'最终单帧候选为{zero["geometry_passes"]}→{rotation["geometry_passes"]}→{cached["geometry_passes"]}；'
                     f'确认候选为{zero["confirmed_candidates"]}→{rotation["confirmed_candidates"]}→{cached["confirmed_candidates"]}。')
    lines += ['- 严格门控下，按需尺度／缓存组合恢复更多确认帧；但宽松门控下确认数56→54→52，存在回退，不能宣布所有组合稳定优于纯朝向。',
              '- 有候选恢复不代表足以接入定位。保持经典默认、分数0.5不变；不恢复128假设穷举。',
              '- 本轮没有实现传统提议或分块层次检索；0.2／0.3阈值、跨航次验证与实时主循环接入仍待独立验收。',
              '- 若双曝光无法确认，先诊断失效帧、候选尺度／朝向与空间歧义，不按点数选择更低门槛。',
              '', '## 执行与保护记录', '',
              '- 首次刷新被120秒shell时限中断，没有提交地图；保留`map_refresh_timeout.json`。用户另行授权后取消自动重试，最多新增63请求，并以4个有界网络工作线程执行。',
              f'- 成功重试实际请求：{refresh["retry_request_count"]}；记录见`map_retry_requests.jsonl`。没有将凭据复制到研究目录。',
              '- 回归：181通过、1项发布配置凭据检查单独排除（用户本机已填写凭据）。该检查保留且失败提示已脱敏。FW-VPS构建通过，包级colcon记录87项测试、零失败；日志另存。',
              f'- 原模型／标定／受保护轨迹哈希未变：**{metrics["protection_unchanged"]}**。实验代码及设置在`conditions.json`冻结。',
              '- 原始帧、逐曝光／逐假设JSONL、各组摘要、地图授权／中断／重试证据、自匹配结果全部保留。没有覆盖旧研究。', '',
              '![候选与计算成本](comparison.png)', '']
    (analysis/'中文测试报告.md').write_text('\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    names = ['global', 'zero', 'orientation', 'scale', 'scale+cache']
    for i, gate in enumerate(conditions['gates']):
        group = [s for s in metrics['summaries'] if s['gate'] == gate]
        x = np.arange(len(group))
        axes[i, 0].bar(x-.18, [s['geometry_passes'] for s in group], .36, label='single-frame candidate')
        axes[i, 0].bar(x+.18, [s['confirmed_candidates'] for s in group], .36, label='confirmed candidate (NOT truth)')
        axes[i, 0].set_ylim(0, 60)
        axes[i, 0].legend(fontsize=8)
        axes[i, 0].set_title(f'{gate["min_inliers"]} inliers / {gate["min_inlier_ratio"]:.0%}')
        axes[i, 1].bar(x, [s['wall_p95_ms'] for s in group])
        axes[i, 1].axhline(1000, color='r', linestyle='--', label='1s (not end-to-end)')
        axes[i, 1].set_ylabel('compute P95 ms')
        axes[i, 1].legend(fontsize=8)
        for axis in axes[i]:
            axis.set_xticks(x, names, rotation=15)
    fig.suptitle('FW-VPS bounded cold start: 60 held-out same-flight exposures, offline only')
    fig.tight_layout()
    fig.savefig(analysis/'comparison.png', dpi=150)
    fig.savefig(analysis/'comparison.pdf')
    plt.close(fig)
    print(analysis/'中文测试报告.md')


if __name__ == '__main__':
    main()
