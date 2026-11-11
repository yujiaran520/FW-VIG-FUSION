"""Offline-only FGI fusion metrics; fixed scale, common epochs, explicit missing data."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def jsonlines(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def stats(values):
    a = np.asarray(values,dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return None
    return dict(count=len(a),mean=float(a.mean()),p50=float(np.percentile(a,50)),
        p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),maximum=float(a.max()),minimum=float(a.min()))


def trajectory(path):
    data = rows(path)
    if not data:
        return np.empty((0,3)),data
    a = np.array([[int(r['stamp_ns'])/1e9,float(r['x']),float(r['y'])] for r in data])
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite recorded trajectory')
    a = a[np.argsort(a[:,0],kind='stable')]
    return a[np.r_[np.diff(a[:,0])>0,True]],data


def interpolate(a,t,max_gap=.25):
    t = np.asarray(t)
    if len(a)<2:
        return np.full((len(t),2),np.nan),np.zeros(len(t),dtype=bool)
    if np.any(np.diff(a[:,0])<=0):
        raise ValueError('Interpolation requires unique increasing epochs')
    idx = np.searchsorted(a[:,0],t,side='left')
    right = np.clip(idx,0,len(a)-1); left = np.clip(idx-1,0,len(a)-1)
    exact = np.abs(a[right,0]-t)<1e-6
    valid = exact | ((idx>0)&(idx<len(a))&((a[right,0]-a[left,0])<=max_gap))
    xy = np.column_stack([np.interp(t,a[:,0],a[:,i]) for i in (1,2)])
    return xy,valid


def error_stats(estimate,truth):
    if not len(estimate):
        return None
    error = np.linalg.norm(estimate-truth,axis=1)
    return dict(samples=len(error),squared_error_sum_m2=float(error@error),
        rmse_m=float(np.sqrt(np.mean(error**2))),median_m=float(np.median(error)),
        p95_m=float(np.percentile(error,95)),maximum_m=float(error.max()))


def rigid_shape(raw,truth,start,end):
    use = (truth[:,0]>=start)&(truth[:,0]<end)
    xy,valid = interpolate(raw,truth[:,0]); use &= valid
    if np.count_nonzero(use)<10:
        return None,None
    x,y = xy[use],truth[use,1:3]
    mx,my = x.mean(axis=0),y.mean(axis=0)
    u,_,vt = np.linalg.svd((x-mx).T@(y-my))
    d = np.eye(2); d[1,1] = np.linalg.det(vt.T@u.T)
    rotation = vt.T@d@u.T
    fitted = (x-mx)@rotation.T+my
    result = dict(**error_stats(fitted,y),alignment='offline SE(2), fixed scale=1; raw VINS shape only',
        rotation=rotation.tolist(),translation=(my-rotation@mx).tolist())
    return result,(truth[use,0],y,fitted)


def accuracy(vio,fused,truth,start,end):
    t = truth[:,0]
    v,vok = interpolate(vio,t); f,fok = interpolate(fused,t)
    expected = (t>=start)&(t<end)
    mask = expected&vok&fok
    if np.count_nonzero(mask)<10:
        return None,None
    t = t[mask]; gt = truth[mask,1:3]; v = v[mask]; f = f[mask]
    vm,fm = error_stats(v,gt),error_stats(f,gt)
    relative = {}
    for dt in (1.,10.):
        gt_end,gok = interpolate(truth,t+dt,max_gap=.5)
        ve,vvalid = interpolate(vio,t+dt); fe,fvalid = interpolate(fused,t+dt)
        good = gok&vvalid&fvalid&((t+dt)<end)
        if good.any():
            relative[str(dt)] = dict(vio=error_stats(ve[good]-v[good],gt_end[good]-gt[good]),
                fused=error_stats(fe[good]-f[good],gt_end[good]-gt[good]))
    return dict(start_unix_s=float(t[0]),end_unix_s=float(t[-1]),samples=len(t),
        expected_reference_epochs=int(expected.sum()),reference_epoch_coverage=float(mask.sum()/expected.sum()),
        vio=vm,fused=fm,rmse_change_percent=float((fm['rmse_m']/vm['rmse_m']-1)*100) if vm['rmse_m']>0 else None,
        relative_displacement_errors=relative,independent_truth_fitting=False),dict(t=t,gt=gt,vio=v,fused=f)


def anchored_truth(truth,anchor,map_info):
    from pyproj import Transformer
    longitude,latitude,altitude = anchor['anchor_lon_lat_alt']
    lon,lat = np.deg2rad([longitude,latitude])
    basis = np.array([[-np.sin(lon),-np.sin(lat)*np.cos(lon),np.cos(lat)*np.cos(lon)],
        [np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)*np.sin(lon)],
        [0.,np.cos(lat),np.sin(lat)]])
    base = np.array(Transformer.from_crs(4979,4978,always_xy=True).transform(longitude,latitude,altitude))
    ecef = base+(truth[:,1:4]-truth[anchor['anchor_truth_row'],1:4])@basis.T
    lon,lat,height = Transformer.from_crs(4978,4979,always_xy=True).transform(*ecef.T)
    east,north,_ = Transformer.from_crs(4979,map_info['crs_wkt'],always_xy=True).transform(lon,lat,height)
    return np.column_stack([truth[:,0],np.asarray(east)-map_info['origin'][0],np.asarray(north)-map_info['origin'][1]])


def timing(run,origin,start,end,attempts,arrays,records):
    clock = np.array([[float(r['monotonic_s']),float(r['clock_s'])] for r in rows(run/'clock.csv')])
    clock = clock[clock[:,1]>origin-2]
    elapsed = float(clock[-1,0]-clock[0,0]); span = float(clock[-1,1]-clock[0,1])
    out = dict(playback_clock_span_s=span,playback_wall_span_s=elapsed,effective_clock_rate=span/elapsed,
        vps_processing_ms=stats([r['processing_ms'] for r in attempts]),
        vps_over_1000ms=sum(r['processing_ms']>1000 for r in attempts),
        vps_budget_overruns=sum(bool(r.get('budget_overrun')) for r in attempts),
        vps_attempt_interval_s=stats(np.diff([r['observed_monotonic_s'] for r in attempts])),output_age_s={})
    for name in ('raw','ground','vps','fused'):
        all_rows = records[name]
        active = [r for r in all_rows if start<=int(r['stamp_ns'])/1e9<end]
        out['output_age_s'][name] = stats([float(r['receipt_ros_s'])-int(r['stamp_ns'])/1e9 for r in active])
        a = arrays[name]
        out[name+'_unique_epoch_rate_hz'] = float((len(a)-1)/(a[-1,0]-a[0,0])) if len(a)>1 else None
        out[name+'_epoch_gaps_over_250ms'] = int(np.sum(np.diff(a[:,0])>.25)) if len(a)>1 else None
    resources = jsonlines(run/'resources.jsonl')
    active_resources = [r for r in resources if clock[0,0]<=r['monotonic_s']<=clock[-1,0]]
    seen = {}; previous = None; rates = []
    for sample in active_resources:
        increment = 0.
        for p in sample['processes']:
            if p['pid'] in seen:
                increment += max(0.,p['cpu_s']-seen[p['pid']])
            seen[p['pid']] = p['cpu_s']
        if previous is not None:
            rates.append(100*increment/(sample['monotonic_s']-previous))
        previous = sample['monotonic_s']
    out.update(cpu_one_core_percent=stats(rates),gpu_busy_percent=stats([r['gpu_busy_percent'] for r in active_resources if 'gpu_busy_percent' in r]),
        process_tree_peak_rss_mib=max(sum(p['rss_bytes'] for p in r['processes']) for r in resources)/1024**2,
        available_ram_min_mib=min(r['memory_available_bytes'] for r in resources)/1024**2,
        swap_used_max_mib=max(r['swap_used_bytes'] for r in resources)/1024**2)
    if (run/'sensor_delivery.json').exists():
        out['sensor_delivery'] = json.loads((run/'sensor_delivery.json').read_text())
    return out


def fusion_counts(diagnostics,alignment,arrays):
    counts = Counter((r.get('measurement_type'),r.get('result')) for r in diagnostics if r['source']=='ukf')
    locks = [r for r in alignment if r.get('state')=='locked']
    return dict(locked=bool(locks),lock=locks[0] if locks else None,
        geometry=dict(Counter(r.get('result') for r in diagnostics if r['source']=='geometry')),
        ukf_events=[dict(measurement_type=k[0],result=k[1],count=n) for k,n in sorted(counts.items(),key=str)],
        vps_bootstrap=counts[(2,'bootstrap')],vps_updates_accepted=counts[(2,'accepted')],
        vps_late_rejected=counts[(2,'late_rejected')],vps_innovation_rejected=counts[(2,'innovation_rejected')],
        vio_velocity_updates_accepted=counts[(3,'accepted')],
        fusion_effective=bool(locks and len(arrays['fused'])>0 and counts[(2,'accepted')]>0 and counts[(3,'accepted')]>0))


def pooled_accuracy(summaries):
    good = [s['accuracy'] for s in summaries if s.get('accuracy') is not None]
    if not good:
        return None
    out = {'included_sequences':len(good),'excluded_sequences':len(summaries)-len(good),
        'samples':sum(x['samples'] for x in good)}
    for name in ('vio','fused'):
        out[name+'_pooled_rmse_m'] = float(np.sqrt(sum(x[name]['squared_error_sum_m2'] for x in good)/out['samples']))
    out['pooled_rmse_change_percent'] = ((out['fused_pooled_rmse_m']/out['vio_pooled_rmse_m']-1)*100
        if out['vio_pooled_rmse_m']>0 else None)
    return out
