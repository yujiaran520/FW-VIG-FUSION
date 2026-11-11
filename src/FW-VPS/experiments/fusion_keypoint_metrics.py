"""Offline live-budget comparisons: common epochs, body VPS quality, explicit N/A."""
from collections import Counter
import math

import numpy as np

from fusion_metrics import error_stats,interpolate,stats


def body_vps_quality(payload):
    """Score compensated body-position outputs, NOT ground pixels or match truth."""
    truth=payload['local_truth'];start,end=payload['start'],payload['end']
    attempts=[r for r in payload['attempts'] if start<=r['stamp']<end]
    epochs=np.array([r['stamp'] for r in attempts]);_,valid_attempts=interpolate(truth,epochs,max_gap=.5)
    vps=payload['arrays']['vps'];vps=vps[(vps[:,0]>=start)&(vps[:,0]<end)]
    gt,valid=interpolate(truth,vps[:,0],max_gap=.5)
    errors=np.linalg.norm(vps[valid,1:3]-gt[valid],axis=1)
    denominator=int(valid_attempts.sum());thresholds={}
    for threshold in (5,10,20):
        correct=int(np.sum(errors<=threshold))
        thresholds[str(threshold)]=dict(correct=correct,evaluable_outputs=len(errors),
            position_consistency_precision=correct/len(errors) if len(errors) else None,
            corrected_output_coverage_per_attempt=correct/denominator if denominator else None)
    stages={}
    for r in attempts:
        for key,value in r.get('stages',{}).items():
            entry=stages.setdefault(key,dict(calls=0,ms=0.));entry['calls']+=value['calls'];entry['ms']+=value['ms']
    for entry in stages.values():
        entry['calls_per_attempt']=entry['calls']/len(attempts) if attempts else None
        entry['ms_per_attempt']=entry['ms']/len(attempts) if attempts else None
    # Check which compensated VPS measurements UKF actually accepted (not bootstrap).
    accepted=[r['stamp'] for r in payload['diagnostics'] if r['source']=='ukf' and
              r.get('measurement_type')==2 and r['result']=='accepted']
    selected=[];unmatched=0
    for epoch in accepted:
        if len(vps):
            index=int(np.argmin(np.abs(vps[:,0]-epoch)))
            if abs(vps[index,0]-epoch)<.001:
                selected.append(vps[index]);continue
        unmatched+=1
    selected=np.asarray(selected).reshape(-1,3)
    accepted_gt,ok=interpolate(truth,selected[:,0],max_gap=.5)
    accepted_errors=np.linalg.norm(selected[ok,1:3]-accepted_gt[ok],axis=1)
    return dict(attempts=len(attempts),evaluable_attempts=denominator,corrected_unique_outputs=len(vps),
        expected_1hz_slots=math.ceil(end-start),attempts_per_cruise_second=len(attempts)/(end-start),
        confirmations=sum(r['result']=='accepted_ground_point' for r in attempts),
        confirmation_fraction=sum(r['result']=='accepted_ground_point' for r in attempts)/len(attempts) if attempts else None,
        result_counts=dict(Counter(r['result'] for r in attempts)),thresholds_m=thresholds,
        corrected_error_m=stats(errors),ukf_accepted_vps_error_m=stats(accepted_errors),
        accepted_event_unmatched=unmatched,stages=stages,
        cache=dict(reference_hit=max((r.get('reference_cache_hits',0) for r in attempts),default=0),
                   reference_miss=max((r.get('reference_cache_misses',0) for r in attempts),default=0)))


def common_accuracy(payloads,start,end,truth):
    """All named VIO/fused trajectories must cover each scored reference epoch.

    No alignment fitting; RPE endpoints also require a common availability mask.
    Missing entire arms remain N/A rather than silently dropping the failed arm.
    """
    t=truth[:,0];expected=(t>=start)&(t<end);mask=expected.copy();values={}
    if not payloads or any(p is None for p in payloads.values()):
        return dict(state='some_arms_unavailable',samples=0,expected_reference_epochs=int(expected.sum()),
                    reference_epoch_coverage=0.,arms=None),None
    for name,p in payloads.items():
        if p['local_truth'].shape!=truth.shape or not np.allclose(p['local_truth'],truth,rtol=0,atol=1e-7):
            raise ValueError('Cross-budget independent references differ')
        values[name]={}
        for key in ('vio','fused'):
            xy,valid=interpolate(p['arrays'][key],t)
            mask &= valid;values[name][key]=xy
    if np.count_nonzero(mask)<10:
        return dict(state='insufficient_common_epochs',samples=int(mask.sum()),expected_reference_epochs=int(expected.sum()),
                    reference_epoch_coverage=float(mask.sum()/expected.sum()) if expected.any() else None,arms=None),None
    epochs=t[mask];gt=truth[mask,1:3];arms={};series={}
    for name,value in values.items():
        v,f=value['vio'][mask],value['fused'][mask];vm,fm=error_stats(v,gt),error_stats(f,gt)
        arms[name]=dict(vio=vm,fused=fm,rmse_change_vs_own_vins_percent=100*(fm['rmse_m']/vm['rmse_m']-1) if vm['rmse_m'] else None,
                        relative_displacement_errors={})
        series[name]=dict(vio=v,fused=f)
    for dt in (1.,10.):
        endpoint_truth,gok=interpolate(truth,epochs+dt,max_gap=.5);good=gok&((epochs+dt)<end);endpoints={}
        for name,p in payloads.items():
            endpoints[name]={}
            for key in ('vio','fused'):
                xy,valid=interpolate(p['arrays'][key],epochs+dt);good &= valid;endpoints[name][key]=xy
        if good.any():
            for name in arms:
                arms[name]['relative_displacement_errors'][str(dt)]={key:error_stats(endpoints[name][key][good]-series[name][key][good],
                    endpoint_truth[good]-gt[good]) for key in ('vio','fused')}
    return dict(state='evaluable_common_epochs',samples=len(epochs),expected_reference_epochs=int(expected.sum()),
                reference_epoch_coverage=float(mask.sum()/expected.sum()),arms=arms),dict(t=epochs,gt=gt,arms=series)


def exposure_overlap(payloads):
    """Live 1Hz callbacks need not choose the same exposure across GPU budgets."""
    maps={name:{int(round(r['stamp']*1e6)):r.get('query_pixels_sha256') for r in p['attempts']}
          for name,p in payloads.items() if p is not None}
    if len(maps)!=len(payloads) or not maps:return dict(common_attempted_exposures=0,all_arms_present=False,pixel_hash_mismatches=None)
    common=set.intersection(*(set(v) for v in maps.values()))
    mismatches=sum(len({v[k] for v in maps.values()})!=1 for k in common)
    return dict(common_attempted_exposures=len(common),all_arms_present=True,pixel_hash_mismatches=mismatches,
                attempts_by_arm={name:len(v) for name,v in maps.items()},
                note='Common epochs keyed to microseconds; same input bag does not imply the same attempted exposure schedule')


def pool_runs(summaries,payloads):
    """Descriptive repeated-run pool, with failure/success denominators retained."""
    active=[s for s in summaries if s['runtime_completed']]
    scored=[s['accuracy'] for s in summaries if s.get('accuracy')]
    attempts=[r for p in payloads if p is not None for r in p['attempts']]
    out=dict(planned_runs=len(summaries),runtime_completed=len(active),locked=sum(s.get('locked',False) for s in summaries),
        fusion_effective=sum(s['fusion_effective'] for s in summaries),scorable_runs=len(scored),
        attempts=len(attempts),vps_processing_ms=stats([r['processing_ms'] for r in attempts]),
        vps_over_1000ms=sum(r['processing_ms']>1000 for r in attempts),
        vps_confirmed=sum(s.get('trajectory_rows',{}).get('ground',0) for s in active),
        corrected_vps=sum(s.get('trajectory_rows',{}).get('vps',0) for s in active),
        ukf_vps_updates=sum(s.get('vps_updates_accepted',0) for s in active),
        ukf_late_rejected=sum(s.get('vps_late_rejected',0) for s in active),
        ukf_innovation_rejected=sum(s.get('vps_innovation_rejected',0) for s in active),
        soft_1x_pipeline_supported=sum(s.get('soft_1x_pipeline_supported',False) for s in active),
        soft_1x_fusion_supported=sum(s.get('soft_1x_fusion_supported') is True for s in active),
        accuracy_successful_only=None)
    if scored:
        count=sum(m['samples'] for m in scored)
        v=math.sqrt(sum(m['vio']['squared_error_sum_m2'] for m in scored)/count)
        f=math.sqrt(sum(m['fused']['squared_error_sum_m2'] for m in scored)/count)
        out['accuracy_successful_only']=dict(samples=count,vio_rmse_m=v,fused_rmse_m=f,rmse_change_percent=100*(f/v-1) if v else None)
    quality=[s['body_vps_quality'] for s in active if s.get('body_vps_quality')]
    thresholds={}
    for threshold in ('5','10','20'):
        correct=sum(q['thresholds_m'][threshold]['correct'] for q in quality)
        outputs=sum(q['thresholds_m'][threshold]['evaluable_outputs'] for q in quality)
        inputs=sum(q['evaluable_attempts'] for q in quality)
        thresholds[threshold]=dict(correct=correct,evaluable_outputs=outputs,evaluable_attempts=inputs,
            position_consistency_precision=correct/outputs if outputs else None,
            corrected_output_coverage_per_attempt=correct/inputs if inputs else None)
    out['body_vps_thresholds_m']=thresholds
    out['lock_latency_s']=stats([s['lock_latency_from_cruise_start_s'] for s in active if s.get('lock_latency_from_cruise_start_s') is not None])
    return out
