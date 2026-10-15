"""Shared raw-state scoring and native EuRoC truth checks (GT never enters solvers)."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from euroc_initialization_metrics import GT_GAP,ground_truth,interpolate,metric,rows,sha,stats,gravity_rotation

STATE_KEYS=('image_time','px','py','pz','qx','qy','qz','qw','vx','vy','vz','bax','bay','baz','bgx','bgy','bgz','gx','gy','gz')

def native_truth(path):
    a=np.loadtxt(path,delimiter=',',ndmin=2)
    if a.shape[1]!=17 or not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0):raise ValueError('invalid 17-column native truth')
    if np.max(np.abs(np.linalg.norm(a[:,4:8],axis=1)-1.))>1e-3:raise ValueError('native quaternion not unit')
    # Time, position, ACTIVE sensor->reference xyzw, world velocity, body ba, body bg.
    return np.column_stack((a[:,0]/1e9,a[:,1:4],a[:,[5,6,7,4]],a[:,8:11],a[:,14:17],a[:,11:14]))

def truth_audit(native_path,tum_path):
    n=native_truth(native_path);t=ground_truth(tum_path)
    if len(n)!=len(t):raise ValueError('native/TUM row count differs')
    time=np.max(np.abs(n[:,0]-t[:,0]));position=np.max(np.linalg.norm(n[:,1:4]-t[:,1:4],axis=1))
    angle=np.max(np.rad2deg((Rotation.from_quat(n[:,4:8]).inv()*Rotation.from_quat(t[:,4:8])).magnitude()))
    if time>1e-6 or position>1e-8 or angle>1e-6:raise ValueError('native/TUM truth is not the same trajectory')
    derivative=np.diff(n[:,1:4],axis=0)/np.diff(n[:,0])[:,None]
    velocity=.5*(n[:-1,8:11]+n[1:,8:11]);error=np.linalg.norm(derivative-velocity,axis=1)
    return dict(rows=len(n),native_sha256=sha(native_path),tum_sha256=sha(tum_path),timestamp_max_difference_s=float(time),
        position_max_difference_m=float(position),orientation_max_difference_deg=float(angle),
        velocity_origin='native v_RS_R; NOT position differentiation',velocity_derivative_consistency_mps=stats(error),
        quaternion_order_in_file='wxyz',scoring_order='xyzw',rotation_direction='R_RS: sensor/IMU -> reference/world',
        velocity_frame='reference/world',bias_frame='sensor/IMU',same_pose_as_historical_tum=True)

def sample_truth(gt,times):
    p,q,valid=interpolate(gt,times,GT_GAP,True)
    values=[p,q]
    for start in (8,11,14):
        a=np.column_stack((gt[:,0],gt[:,start:start+3]));v,ok=interpolate(a,times,GT_GAP);valid &=ok;values.append(v)
    return (*values,valid)

def score_states(path,gt):
    data=rows(path)
    if not data:return None
    a=np.array([[float(r[k]) for k in STATE_KEYS] for r in data])
    if not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0) or np.max(np.abs(np.linalg.norm(a[:,4:8],axis=1)-1.))>1e-6:raise ValueError('invalid complete candidate')
    if np.max(np.linalg.norm(a[:,17:20]-a[0,17:20],axis=1))>1e-9:raise ValueError('nonconstant gravity')
    ref,qref,vref,baref,bgref,valid=sample_truth(gt,a[:,0])
    # Score only FULL truth-covered windows; never silently drop endpoints.
    if not valid.all() or len(a)<4 or np.ptp(a[:,0])<.3:return None
    tilt=gravity_rotation(a[0,17:20]);p=tilt.apply(a[:,1:4]);q=(tilt*Rotation.from_quat(a[:,4:8])).as_quat();v=tilt.apply(a[:,8:11])
    score,_,_=metric(p,ref,q,qref);yaw=Rotation.from_euler('z',score['alignment']['yaw_rad'])
    qe=Rotation.from_quat(q);qr=Rotation.from_quat(qref)
    relative=(qr[0].inv()*qr).inv()*(qe[0].inv()*qe)
    adjacent_reference=qr[:-1].inv()*qr[1:];adjacent_estimate=qe[:-1].inv()*qe[1:]
    adjacent_deg=np.rad2deg((adjacent_reference.inv()*adjacent_estimate).magnitude())
    # Attitude-derived yaw is an explicitly separate diagnostic, not a replacement
    # for the paper's position-fitted posyaw alignment and never a solve input.
    delta=(qr*qe.inv()).as_matrix()
    attitude_yaw=np.arctan2(np.sum(delta[:,1,0]-delta[:,0,1]),np.sum(delta[:,0,0]+delta[:,1,1]))
    ry=Rotation.from_euler('z',attitude_yaw)
    relative_deg=np.rad2deg(relative.magnitude())
    tilt_error=np.rad2deg(np.arccos(np.clip(np.sum(qe.inv().apply(np.tile([0.,0.,1.],(len(a),1)))*qr.inv().apply(np.tile([0.,0.,1.],(len(a),1))),axis=1),-1,1)))
    def rmse(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))
    score.update(total_window_states=len(a),span_s=float(np.ptp(a[:,0])),gt_covered_fraction=1.,
        candidate_gravity_norm_mps2=float(np.linalg.norm(a[0,17:20])),
        candidate_imu_path_m=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),
        reference_imu_path_m=float(np.linalg.norm(np.diff(ref,axis=0),axis=1).sum()),
        velocity_norm_rmse_mps=rmse(np.linalg.norm(v,axis=1)-np.linalg.norm(vref,axis=1)),
        velocity_vector_posyaw_rmse_mps=rmse(np.linalg.norm(yaw.apply(v)-vref,axis=1)),
        accelerometer_bias_rmse_mps2=rmse(np.linalg.norm(a[:,11:14]-baref,axis=1)),
        gyro_bias_rmse_radps=rmse(np.linalg.norm(a[:,14:17]-bgref,axis=1)),
        rotation_relative_first_rmse_deg=rmse(relative_deg),gravity_direction_rmse_deg=rmse(tilt_error),
        rotation_adjacent_relative_rmse_deg=rmse(adjacent_deg),
        rotation_attitude_yaw_diagnostic_rmse_deg=rmse(np.rad2deg((qr.inv()*(ry*qe)).magnitude())),
        yaw_position_minus_attitude_deg=float(np.rad2deg(np.arctan2(np.sin(score['alignment']['yaw_rad']-attitude_yaw),np.cos(score['alignment']['yaw_rad']-attitude_yaw)))),
        fixed_scale=True,native_velocity=True,exhaustive_paper_equivalent=False)
    return score

def imu_coordinate_audit(feature_paths,gt):
    errors=[];inverse_errors=[];body_acc=[];world_acc=[];counts=0
    for feature in feature_paths:
        f=np.loadtxt(feature,delimiter=',',skiprows=1,ndmin=2);times={int(r[1]):r[2] for r in f}
        imu=Path(str(feature).replace('_features.csv','_imu.csv'));data=np.loadtxt(imu,delimiter=',',skiprows=1,ndmin=2)
        for k in sorted(set(data[:,0].astype(int))):
            a=data[data[:,0]==k];dt=a[1:,3];endpoints=times[k-1]+np.r_[0.,np.cumsum(dt)]
            if abs(endpoints[-1]-times[k])>1e-6:raise ValueError('frozen IMU interval does not match frames')
            mid=.5*(endpoints[:-1]+endpoints[1:]);p,q,v,ba,bg,valid=sample_truth(gt,mid)
            if not valid.all():continue
            _,qends,vends,_,_,ok=sample_truth(gt,np.array([times[k-1],times[k]]))
            if not ok.all():continue
            measured=.5*(a[:-1,7:10]+a[1:,7:10]);acc=.5*(a[:-1,4:7]+a[1:,4:7]);integrated=Rotation.identity()
            for w,t in zip(measured-bg,dt):integrated=integrated*Rotation.from_rotvec(w*t)
            qr=Rotation.from_quat(qends);reference=qr[0].inv()*qr[1]
            inverse=qr[0]*qr[1].inv()
            errors.append(float(np.rad2deg((reference.inv()*integrated).magnitude())))
            inverse_errors.append(float(np.rad2deg((inverse.inv()*integrated).magnitude())))
            # v' = R_RS*(a-ba) - [0,0,g]. Compare integrated velocity increments;
            # no fitted sensor extrinsic, yaw, gravity direction, or time offset.
            predicted=np.sum((Rotation.from_quat(q).apply(acc-ba)-[0.,0.,9.81007])*dt[:,None],axis=0)
            body_acc.append(float(np.linalg.norm(predicted-(vends[1]-vends[0]))))
            wrong=np.sum((Rotation.from_quat(q).inv().apply(acc-ba)-[0.,0.,9.81007])*dt[:,None],axis=0)
            world_acc.append(float(np.linalg.norm(wrong-(vends[1]-vends[0]))));counts+=1
    return dict(intervals=counts,correct_sensor_to_world_rotation_increment_deg=stats(errors),
        inverse_convention_negative_control_deg=stats(inverse_errors),world_velocity_increment_error_mps=stats(body_acc),
        inverse_rotation_negative_control_velocity_error_mps=stats(world_acc),
        no_calibration_fit=True,no_time_offset_fit=True,native_ground_truth_is_fused_estimate_not_independent_sensor_accuracy=True)

def bias_gravity_diagnostic(before,after):
    """Candidate-only compensating-change diagnostic; no GT or solved prior."""
    a=np.array([[float(r[k]) for k in STATE_KEYS] for r in rows(before)])
    b=np.array([[float(r[k]) for k in STATE_KEYS] for r in rows(after)])
    if a.shape!=b.shape or not np.allclose(a[:,0],b[:,0],rtol=0.,atol=1e-7):raise ValueError('diagnostic seed/refinement timestamps differ')
    qa=Rotation.from_quat(a[:,4:8]);qb=Rotation.from_quat(b[:,4:8])
    if (qa[0].inv()*qb[0]).magnitude()>1e-8:raise ValueError('diagnostic local-frame gauge changed')
    dg=b[0,17:20]-a[0,17:20];dba=np.mean(qb.apply(b[:,11:14])-qa.apply(a[:,11:14]),axis=0)
    return dict(gravity_change_mps2=float(np.linalg.norm(dg)),world_bias_change_mps2=float(np.linalg.norm(dba)),
        cancellation_ratio=float(np.linalg.norm(dg+dba)/max(1e-12,np.linalg.norm(dg)+np.linalg.norm(dba))),
        accelerometer_bias_norm_before_mps2=float(np.mean(np.linalg.norm(a[:,11:14],axis=1))),
        accelerometer_bias_norm_after_mps2=float(np.mean(np.linalg.norm(b[:,11:14],axis=1))),gt_used=False,
        not_a_nullspace_or_observability_proof=True)
