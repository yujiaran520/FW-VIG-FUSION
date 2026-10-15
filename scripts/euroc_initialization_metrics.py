"""EuRoC position/orientation metrics; no scale correction or optimized time offset."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

GT_GAP=.02
TRACE_GAP=.25

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n');temporary.replace(path)

def rows(path):
    if not Path(path).exists():return []
    with Path(path).open() as stream:return list(csv.DictReader(stream))

def numbers(data,key):return [float(r[key]) for r in data if r.get(key) not in (None,'')]

def stats(values):
    v=np.asarray(values,dtype=float);v=v[np.isfinite(v)]
    if not len(v):return {}
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(v.max()))

def config_values(path):
    fs=cv2.FileStorage(str(path),cv2.FILE_STORAGE_READ)
    if not fs.isOpened():raise ValueError('unreadable config '+str(path))
    def value(n):
        if n.isString():return n.string()
        if n.isInt() or n.isReal():return n.real()
        if n.isSeq():return [value(n.at(i)) for i in range(n.size())]
        if n.isMap():return {k:value(n.getNode(k)) for k in n.keys()}
        return None
    result={k:value(fs.getNode(k)) for k in fs.root().keys()};fs.release();return result

def load_trace(path,velocity=False):
    """First finite monotonic prefix, quaternion converted wxyz -> xyzw. Never skip bad rows."""
    if not Path(path).exists():return None,dict(issue='missing',n=0)
    data=[];issue='';bad=None;count=0;columns=11 if velocity else 8
    with Path(path).open() as stream:
        for row in csv.reader(stream):
            if not row:continue
            count+=1
            if issue:continue
            try:v=np.asarray([float(x) for x in row[:columns]])
            except ValueError:v=np.asarray([])
            if len(v)!=columns or not np.isfinite(v).all():issue='nonfinite/malformed';bad=count;continue
            if abs(np.linalg.norm(v[4:8])-1.)>1e-3:issue='nonunit quaternion';bad=count;continue
            if data and v[0]<=data[-1][0]:issue='nonmonotonic/restart';bad=count;continue
            v[4:8]=v[[5,6,7,4]];data.append(v)
    return (np.asarray(data) if len(data)>=2 else None),dict(issue=issue,total_rows=count,n=len(data),first_bad_row=bad)

def ground_truth(path):
    data=np.loadtxt(path,ndmin=2)
    if data.shape[1]!=8 or not np.isfinite(data).all() or np.any(np.diff(data[:,0])<=0):raise ValueError('invalid EuRoC TUM GT')
    if np.max(np.abs(np.linalg.norm(data[:,4:8],axis=1)-1.))>1e-3:raise ValueError('GT quaternion not unit')
    return data

def interpolate(data,times,max_gap,orientation=False):
    times=np.asarray(times);pos=np.zeros((len(times),3));valid=np.zeros(len(times),bool)
    q=np.tile([0.,0.,0.,1.],(len(times),1))
    if data is None or len(data)<2:return (pos,q,valid) if orientation else (pos,valid)
    hi=np.clip(np.searchsorted(data[:,0],times,'left'),1,len(data)-1);lo=hi-1
    dt=data[hi,0]-data[lo,0];alpha=(times-data[lo,0])/dt
    exact_hi=np.abs(times-data[hi,0])<1e-7;exact_lo=np.abs(times-data[lo,0])<1e-7
    valid=(times>=data[0,0]-1e-7)&(times<=data[-1,0]+1e-7)&((dt<=max_gap)|exact_hi|exact_lo)
    pos=data[lo,1:4]+alpha[:,None]*(data[hi,1:4]-data[lo,1:4])
    if orientation and valid.any():
        # Shift the epoch to avoid cancellation in scipy's interpolation implementation.
        first=int(lo[valid].min());last=int(hi[valid].max())+1
        subset=data[first:last];origin=subset[0,0];rotation=Rotation.from_quat(subset[:,4:8])
        q[valid]=Slerp(subset[:,0]-origin,rotation)(np.clip(times[valid],subset[0,0],subset[-1,0])-origin).as_quat()
    return (pos,q,valid) if orientation else (pos,valid)

def posyaw(est,ref):
    x=est-est.mean(axis=0);y=ref-ref.mean(axis=0)
    dot=np.sum(x[:,0]*y[:,0]+x[:,1]*y[:,1]);cross=np.sum(x[:,0]*y[:,1]-x[:,1]*y[:,0])
    yaw=float(np.arctan2(cross,dot));rotation=Rotation.from_euler('z',yaw)
    translation=ref.mean(axis=0)-rotation.apply(est.mean(axis=0))
    return rotation.apply(est)+translation,rotation,dict(yaw_rad=yaw,translation_m=translation,
        yaw_position_fit_strength=float(np.hypot(dot,cross)),reference_xy_span_m=float(np.linalg.norm(np.ptp(ref[:,:2],axis=0))),
        weak_yaw_fit=bool(np.hypot(dot,cross)<1e-8 or np.linalg.norm(np.ptp(ref[:,:2],axis=0))<.05))

def gravity_rotation(gravity):
    """Deterministic gravity-only active rotation; never use GT for roll/pitch."""
    g=np.asarray(gravity,dtype=float)
    if g.shape!=(3,) or not np.isfinite(g).all() or np.linalg.norm(g)<=0:raise ValueError('invalid candidate gravity')
    g=g/np.linalg.norm(g);z=np.array([0.,0.,1.]);axis=np.cross(g,z);s=np.linalg.norm(axis);c=np.clip(g@z,-1.,1.)
    if s<1e-12:return Rotation.identity() if c>0 else Rotation.from_rotvec([np.pi,0.,0.])
    return Rotation.from_rotvec(axis/s*np.arctan2(s,c))

def metric(est,ref,qest=None,qref=None):
    aligned,r,diagnostic=posyaw(est,ref)
    residual=np.linalg.norm(aligned-ref,axis=1)
    result=dict(n=len(est),ate_posyaw_rmse_m=float(np.sqrt(np.mean(residual**2))),ate_posyaw_p95_m=float(np.percentile(residual,95)),alignment=diagnostic)
    # SE(3) diagnostic: never use it to replace the gravity-preserving main metric.
    x=est-est.mean(axis=0);y=ref-ref.mean(axis=0);u,_,vt=np.linalg.svd(x.T@y)
    rot=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    p=x@rot+ref.mean(axis=0)
    result['ate_se3_diagnostic_m']=float(np.sqrt(np.mean(np.sum((p-ref)**2,axis=1))))
    if qest is not None:
        angle=(Rotation.from_quat(qref).inv()*(r*Rotation.from_quat(qest))).magnitude()*180/np.pi
        result['rotation_posyaw_rmse_deg']=float(np.sqrt(np.mean(angle**2)))
    return result,aligned,residual

def coverage(trace,start,end):
    if trace is None or end<=start:return dict(n=0,continuous_fraction=0.,finite10=False)
    selected=trace[(trace[:,0]>=start)&(trace[:,0]<=end)];dt=np.diff(selected[:,0])
    fraction=float(dt[dt<=TRACE_GAP].sum()/(end-start))
    return dict(n=len(selected),continuous_fraction=fraction,gaps=int((dt>TRACE_GAP).sum()),
        finite10=bool(fraction>=.95 and not np.any(dt>TRACE_GAP)))

def common_score(gt,traces,start,end):
    if any(t is None for t in traces) or end<=start:return None
    # Fixed 20Hz reference grid and intersection; identical timestamps for all traces.
    lo=max(start,gt[0,0]);hi=min(end,gt[-1,0])
    if hi-lo<2:return None
    times=lo+np.arange(int((hi-lo)*20)+1)/20.
    ref,qref,valid=interpolate(gt,times,GT_GAP,True)
    sampled=[interpolate(t,times,TRACE_GAP,True) for t in traces]
    valid &=np.logical_and.reduce([v[2] for v in sampled]);times=times[valid]
    if len(times)<20 or np.ptp(times)<2:return None
    ref=ref[valid];qref=qref[valid];scores=[];aligned=[];residuals=[]
    for trace,(pos,q,_) in zip(traces,sampled):
        score,p,error=metric(pos[valid],ref,q[valid],qref)
        score.update(span_s=float(np.ptp(times)),requested_span_s=end-start,reference_samples_fraction=float(len(times)/(int((hi-lo)*20)+1)))
        for delay in (1.,5.):
            future=times+delay
            rf,rv=interpolate(gt,future,GT_GAP)
            ef=[interpolate(t,future,TRACE_GAP) for t in traces]
            good=rv&(future<=end)&np.logical_and.reduce([x[1] for x in ef])
            for t in [gt,*traces]:
                limit=GT_GAP if t is gt else TRACE_GAP
                a=np.clip(np.searchsorted(t[:,0],times,'right')-1,0,len(t)-1);b=np.clip(np.searchsorted(t[:,0],future,'left'),0,len(t)-1)
                gaps=np.r_[0,np.cumsum(np.diff(t[:,0])>limit)];good &=gaps[b]==gaps[a]
            own=interpolate(trace,future,TRACE_GAP)
            rotation=Rotation.from_euler('z',score['alignment']['yaw_rad'])
            delta=rotation.apply(own[0][good]-pos[valid][good])-(rf[good]-ref[good])
            score[f'rpe_{int(delay)}s_n']=int(good.sum())
            score[f'rpe_{int(delay)}s_rmse_m']=float(np.sqrt(np.mean(np.sum(delta**2,axis=1)))) if good.any() else None
        scores.append(score);aligned.append(p);residuals.append(error)
    return dict(times=times,reference=ref,scores=scores,aligned=aligned,residuals=residuals)

def initialization_score(states,event,gt):
    window=[r for r in states if r['event']=='initializer' and r['attempt']==event['attempt'] and r['segment']==event['segment']]
    if not window:return None
    times=np.asarray(numbers(window,'image_time'));p=np.asarray([[float(r[k]) for k in ('px','py','pz')] for r in window])
    q=np.asarray([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in window])
    # Replays now retain RAW local-IMU candidates even when engineering gates
    # reject them. Historical aligned CSVs carry +Z gravity; runtime diagnostics
    # have no g columns. Preserve both formats without changing old results.
    if all(all(k in row for k in ('gx','gy','gz')) for row in window):
        g=np.asarray([[float(r[k]) for k in ('gx','gy','gz')] for r in window])
        if np.max(np.linalg.norm(g-g[0],axis=1))>1e-9:raise ValueError('inconsistent candidate gravity')
        tilt=gravity_rotation(g[0]);p=tilt.apply(p);q=(tilt*Rotation.from_quat(q)).as_quat()
    ref,qref,valid=interpolate(gt,times,GT_GAP,True)
    if valid.sum()<4 or np.ptp(times[valid])<.3:return None
    score,_,_=metric(p[valid],ref[valid],q[valid],qref[valid]);score.update(span_s=float(np.ptp(times[valid])),total_window_states=len(window),
        gt_covered_fraction=float(valid.mean()),velocity_metric='not scored: local TUM GT contains no native velocity',
        initialization_window_times=times.tolist(),exhaustive_paper_metric=False)
    return score

def first_input_match(directories):
    result={}
    for filename,label in (('initialization_first_features.csv','features'),('initialization_first_imu.csv','imu')):
        paths=[Path(d)/filename for d in directories]
        if not all(p.exists() for p in paths):result[label+'_equal']=None;continue
        arrays=[np.atleast_2d(np.genfromtxt(p,delimiter=',',skip_header=1)) for p in paths]
        same=arrays[0].shape==arrays[1].shape
        maximum=float(np.max(np.abs(arrays[0]-arrays[1]))) if same and arrays[0].size else None
        result[label+'_equal']=maximum is not None and np.isfinite(maximum) and maximum<=1e-8
        result[label+'_max_abs_difference']=maximum
    result['first_attempt_inputs_equal']=result.get('features_equal') is True and result.get('imu_equal') is True
    return result
