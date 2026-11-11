#!/usr/bin/env python3
"""Plot existing VPS confirmations and independently GNSS-anchored official truth.

Read-only bags, no replay/inference/configuration access or VPS-to-truth fitting.
Requires a valid same-device source map; refuses output-directory overwrite.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_gnss(spec):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import NavSatFix
    from fw_vig_fusion.bag_storage import readable_sqlite, storage_identity
    rows = []
    for item in spec['bag_files']:
        path = Path(item['path'])
        if storage_identity(path) != (item['bytes'], item['mtime_ns']):
            raise ValueError('Original bag changed since experiment')
        with readable_sqlite(path) as db:
            topic = db.execute('SELECT id,type FROM topics WHERE name=?', ('/imu/gnss',)).fetchone()
            if topic is None or topic[1] != 'sensor_msgs/msg/NavSatFix':
                raise ValueError('Missing geodetic GNSS reference')
            for payload, in db.execute('SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp', (topic[0],)):
                msg = deserialize_message(payload, NavSatFix)
                row = [msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                       msg.longitude, msg.latitude, msg.altitude]
                if msg.status.status >= 0 and np.isfinite(row).all():
                    rows.append(row)
    g = np.asarray(rows, dtype=float)
    if g.ndim != 2 or len(g) < 2:
        raise ValueError('Insufficient valid GNSS fixes')
    g = g[np.argsort(g[:, 0], kind='stable')]
    if np.any(np.diff(g[:, 0]) <= 0):
        raise ValueError('Ambiguous GNSS reference timestamps')
    return g


def enu_basis(longitude, latitude):
    lon, lat = np.deg2rad([longitude, latitude])
    return np.array([[-np.sin(lon), -np.sin(lat) * np.cos(lon), np.cos(lat) * np.cos(lon)],
                     [np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat) * np.sin(lon)],
                     [0., np.cos(lat), np.sin(lat)]])


def anchor_truth(truth, gnss, target_crs):
    """One overlapping official pose fixes the origin; axes/scale never fitted."""
    overlap = np.flatnonzero((truth[:, 0] >= gnss[0, 0]) & (truth[:, 0] <= gnss[-1, 0]))
    if len(overlap) < 2:
        raise ValueError('No overlapping geodetic reference')
    index = int(overlap[0])
    epoch = truth[index, 0]
    lla = np.array([np.interp(epoch, gnss[:, 0], gnss[:, i]) for i in (1, 2, 3)])
    to_ecef = Transformer.from_crs(4979, 4978, always_xy=True)
    to_geodetic = Transformer.from_crs(4978, 4979, always_xy=True)
    to_projected = Transformer.from_crs(4979, target_crs, always_xy=True)
    origin = np.array(to_ecef.transform(*lla))
    basis = enu_basis(*lla[:2])
    ecef = origin + (truth[:, 1:4] - truth[index, 1:4]) @ basis.T
    lon, lat, height = to_geodetic.transform(*ecef.T)
    east, north, _ = to_projected.transform(lon, lat, height)
    projected = np.column_stack([east, north])
    # Independent consistency check only; never use it to optimize a transform.
    times = truth[overlap, 0]
    interpolated = np.column_stack([np.interp(times, gnss[:, 0], gnss[:, i]) for i in (1, 2, 3)])
    gnss_ecef = np.array(to_ecef.transform(*interpolated.T)).T
    gnss_enu = (gnss_ecef - origin) @ basis
    residual = (truth[overlap, 1:3] - truth[index, 1:3]) - gnss_enu[:, :2]
    rmse = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    if rmse > 5.:
        raise ValueError('ENU interpretation not supported by independent GNSS; do not fabricate alignment')
    return projected, dict(method='single GNSS anchor + fixed WGS84 ENU->ECEF->projected CRS; no fitted rotation/scale',
        anchor_truth_row=index, anchor_epoch=float(epoch), anchor_truth_xyz_m=truth[index, 1:4].tolist(),
        anchor_lon_lat_alt=lla.tolist(), truth_vs_relative_gnss_horizontal_rmse_m=rmse,
        residual_interpretation='coordinate consistency diagnostic, NOT VPS position error or certified absolute truth accuracy')


def pixel_coordinates(points, transform):
    gt = transform
    affine = np.array([[gt[1], gt[2]], [gt[4], gt[5]]])
    return (np.asarray(points).reshape(-1, 2) - [gt[0], gt[3]]) @ np.linalg.inv(affine).T - .5


def generate(study, output):
    from fw_map.georeference import ProjectedMap
    from fw_map.map_provider import validate_local_map
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as effects
    from matplotlib import font_manager
    study, output = study.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite existing visualization')
    protocol = json.loads((study / 'protocol.json').read_text())
    previous = json.loads((study / 'verification.json').read_text())
    protected = {str(study / name): sha for name, sha in previous['report_artifact_sha256'].items()}
    for name, sha in protected.items():
        if digest(name) != sha:
            raise ValueError('Original experiment artifact changed')
    map_info = json.loads((study / 'active_map.json').read_text())
    validate_local_map(map_info['path'])
    if digest(map_info['path']) != map_info['sha256']:
        raise ValueError('Experiment reference map changed')
    reference = ProjectedMap(map_info['path'])
    image = reference.read_bgr()[:, :, ::-1].copy()
    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    output.mkdir(parents=True, exist_ok=False)
    manifests, datasets = {}, {}
    def draw(ax, sequence, local=False, overview=False):
        data = datasets[sequence]
        ax.imshow(image, origin='upper')
        t, a, b = (data[k] for k in ('truth_px', 'classical_px', 'onnx_px'))
        ax.plot(t[:, 0], t[:, 1], color='#ffd92f', lw=1.3 if overview else 1.9,
                path_effects=[effects.Stroke(linewidth=3, foreground='#222222'), effects.Normal()], zorder=3)
        ax.scatter(t[:, 0], t[:, 1], s=3 if overview else 7, c='#ffd92f',
                   label=f'真值参考点（单GNSS锚定） {len(t)}', zorder=4)
        ax.scatter(b[:, 0], b[:, 1], s=17 if overview else 37, c='#00e5ff', marker='o',
                   edgecolors='#003b46', linewidths=.6, label=f'深度VPS确认点 {len(b)}', zorder=5)
        ax.scatter(a[:, 0], a[:, 1], s=28 if overview else 65, c='#ff38b8', marker='^',
                   edgecolors='white', linewidths=.7, label=f'传统VPS确认点 {len(a)}', zorder=6)
        if local:
            points = np.concatenate([t, a, b])
            lower, upper = points.min(axis=0), points.max(axis=0)
            margin = max(40., .12 * max(upper - lower))
            ax.set_xlim(max(-.5, lower[0] - margin), min(reference.width - .5, upper[0] + margin))
            ax.set_ylim(min(reference.height - .5, upper[1] + margin), max(-.5, lower[1] - margin))
        else:
            ax.set_xlim(-.5, reference.width - .5)
            ax.set_ylim(reference.height - .5, -.5)
        s = protocol['sequences'][sequence]
        ax.set_title(f'{sequence}｜标称{s["height_m"]}m / {s["nominal_speed_m_s"]}m/s｜巡航{s["start_s"]}–{s["end_s"]}s', fontsize=10 if overview else 14)
        ax.set_xlabel('原底图列像素（坐标不拟合、不移动检测点）', fontsize=8 if overview else 10)
        ax.set_ylabel('原底图行像素', fontsize=8 if overview else 10)
        ax.legend(loc='upper left', fontsize=6 if overview else 9, framealpha=.9)
        ax.set_aspect('equal')
        ax.text(.99, .01, '© Mapbox / imagery providers\nmapbox.com/about/maps/ · 本地研究，不对外分发',
                transform=ax.transAxes, ha='right', va='bottom', color='white', fontsize=5 if overview else 7,
                bbox=dict(facecolor='black', alpha=.65, edgecolor='none'))
    for sequence, spec in protocol['sequences'].items():
        if digest(spec['truth_path']) != spec['truth_sha256']:
            raise ValueError('Official truth changed')
        truth = np.loadtxt(spec['truth_path'])
        gnss = read_gnss(spec)
        projected, anchor = anchor_truth(truth, gnss, reference.crs_wkt)
        origin = spec['origin_ns'] / 1e9
        selected = (truth[:, 0] >= origin + spec['start_s']) & (truth[:, 0] < origin + spec['end_s'])
        truth_points = projected[selected]
        data = dict(truth_px=pixel_coordinates(truth_points, reference.transform))
        sources = dict(truth=dict(path=spec['truth_path'], sha256=spec['truth_sha256']))
        csv_points = [('truth_anchored', int(round(t * 1e9)), *xy) for t, xy in zip(truth[selected, 0], truth_points)]
        for backend in ('classical', 'onnx'):
            run = study / 'live' / sequence / backend
            fixes = read_rows(run / 'fixes.jsonl')
            diagnostics = read_rows(run / 'diagnostics.jsonl')
            accepted = [r for r in diagnostics if r['result'] == 'accepted_ground_point']
            if [r['stamp_ns'] for r in accepted] != [r['stamp_ns'] for r in fixes]:
                raise ValueError('Published fixes differ from confirmed diagnostics')
            session = json.loads((run / 'session.json').read_text())
            if session['map']['sha256'] != map_info['sha256'] or session['parameters']['origin_override']:
                raise ValueError('Unexpected experiment map or origin')
            points = np.asarray([[r['x_m'], r['y_m']] for r in fixes]).reshape(-1, 2) + np.asarray(reference.origin)
            pixels = pixel_coordinates(points, reference.transform)
            for row, pixel in zip(accepted, pixels):
                if not np.allclose(pixel, row['ref_centre'], atol=1e-6, rtol=0):
                    raise ValueError('Pixel-centre/map coordinate convention mismatch')
            data[backend + '_px'] = pixels
            csv_points += [(backend, row['stamp_ns'], *point) for row, point in zip(fixes, points)]
            sources[backend] = dict(path=str(run / 'fixes.jsonl'), sha256=digest(run / 'fixes.jsonl'))
        datasets[sequence] = data
        all_points = np.concatenate(list(data.values()))
        if np.any(all_points < 0) or np.any(all_points[:, 0] >= reference.width) or np.any(all_points[:, 1] >= reference.height):
            raise ValueError('A reference/output point lies outside map; refuse silent clipping')
        with (output / (sequence + '_投影坐标.csv')).open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['source', 'stamp_ns', 'easting_m', 'northing_m'])
            writer.writerows(csv_points)
        manifests[sequence] = dict(anchor=anchor, counts={k: len(v) for k, v in data.items()}, sources=sources)
        for local, label in [(False, '全图'), (True, '局部放大')]:
            validate_local_map(map_info['path'])
            fig, ax = plt.subplots(figsize=(12, 11))
            draw(ax, sequence, local=local)
            fig.text(.5, .015, '确认≠地理正确；VPS为视线地表点，真值为机体/GNSS参考位置；无VPS→真值拟合，未连接稀疏检测点。', ha='center', fontsize=9)
            fig.tight_layout(rect=(0, .035, 1, 1))
            for suffix in ('png', 'pdf'):
                fig.savefig(output / f'{sequence}_{label}.{suffix}', dpi=180)
            plt.close(fig)
    validate_local_map(map_info['path'])
    fig, axes = plt.subplots(2, 3, figsize=(23, 15))
    for ax, sequence in zip(axes.flat, protocol['sequences']):
        draw(ax, sequence, overview=True)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(.02, .95, '五序列原实验确认点 / 真值参考\n\n黄色：官方真值，独立GNSS单点锚定\n青色圆点：深度VPS确认输出\n品红三角：传统VPS确认输出\n\n零确认组不补造点；不连线填补定位空窗。\n真值与VPS地表点不完全同点，图间距非认证误差。\n\n同一底图、相同全图视域；局部放大另存。\n仅离线绘图，不重跑或修改定位。\n\n© Mapbox / imagery providers\n本地研究，不对外分发。', va='top', fontsize=14)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(output / ('五序列地图叠加总览.' + suffix), dpi=160)
    plt.close(fig)
    validate_local_map(map_info['path'])
    if any(digest(path) != sha for path, sha in protected.items()):
        raise ValueError('Existing experiment artifact modified')
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), study=str(study), map=map_info,
        sequences=manifests, localization_replayed=False, fitted_to_vps=False, old_artifacts_unchanged=True,
        caveats=['single GNSS anchor is an approximate geographic reference, not a certified ground-truth georeference',
                 'VPS is optical ground point, truth/GNSS is vehicle/antenna; no lever-arm/attitude correction',
                 'figures generated while source map valid; derived images do not waive map cache/license restrictions'],
        outputs={p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    lines = ['# 五序列VPS确认点与真值参考地图叠加', '',
        '![五序列总览](五序列地图叠加总览.png)', '',
        '每个序列均有全图、局部放大PNG／PDF及投影坐标CSV。黄色为官方真值点，青色为深度确认点，品红三角为传统确认点。零确认组不补造点。', '',
        '## 坐标与局限', '',
        '- 原VPS确认点从实验地图局部米坐标按原点直接还原，逐点检查与诊断中的原图像素坐标一致，不平移或拟合。',
        '- 官方真值是相对ENU。选择首个与有效GNSS重叠的原始真值姿态，以该时刻原GNSS经纬高插值确定单点地理锚。保持真值原东／北／天轴和单位尺度，经WGS84 ECEF再转到底图CRS；不以VPS拟合任何变换。',
        '- 单点GNSS锚定属于独立近似地理参考，并非数据方认证的地理原点。表中RMSE只是原真值相对位移与GNSS的坐标一致性诊断，不是VPS误差。',
        '- 真值／GNSS表示机体或天线位置，VPS表示视线地表点；未做杆臂和逐帧姿态投影补偿，不能把图上间距直接解释为定位误差。',
        '- 真值仅绘制与原实验一致的巡航窗口；不连接稀疏VPS输出点，不补造定位空窗，不重跑定位，不改写既有报告。',
        '- © Mapbox and imagery providers，https://www.mapbox.com/about/maps/ 。本机有效缓存内生成，仅本地研究，不对外分发；派生图不能绕过底图许可／缓存限制。', '',
        '|序列|传统确认点|深度确认点|真值参考点|真值/GNSS相对水平一致性RMSE m（非VPS误差）|', '|---|---:|---:|---:|---:|']
    for seq, info in manifests.items():
        c = info['counts']
        lines.append(f'|{seq}|{c["classical_px"]}|{c["onnx_px"]}|{c["truth_px"]}|{info["anchor"]["truth_vs_relative_gnss_horizontal_rmse_m"]:.3f}|')
    for seq in manifests:
        lines += ['', f'## {seq}', f'![{seq}局部放大]({seq}_局部放大.png)']
    (output / '中文说明.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(output=str(output), figures=22, sequences={k:v['counts'] for k,v in manifests.items()}, old_artifacts_unchanged=True), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.study, args.output)
