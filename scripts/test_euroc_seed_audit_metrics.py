import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from euroc_seed_audit_metrics import gravity_rotation,native_truth,score_states,bias_gravity_diagnostic
from euroc_initialization_metrics import rows,initialization_score

class SeedMetricsTests(unittest.TestCase):
    def test_gravity_rotation(self):
        for g in ([0,0,1],[0,0,-1],[1,2,3]):
            np.testing.assert_allclose(gravity_rotation(g).apply(np.array(g)/np.linalg.norm(g)),[0,0,1],atol=1e-12)

    def test_exact_gauge_and_native_velocity(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'states.csv';t=np.arange(11)*.1
            p=np.column_stack((t,t*t,.1*t));v=np.column_stack((np.ones(11),2*t,.1*np.ones(11)))
            qr=Rotation.from_euler('xyz',np.column_stack((.1*t,.2*t,.3*t)))
            gauge=Rotation.from_euler('xyz',[.3,-.2,.6]);g=gauge.inv().apply([0.,0.,9.81])
            pe=gauge.inv().apply(p-[2.,-3.,1.]);ve=gauge.inv().apply(v);qe=gauge.inv()*qr
            # World/sensor gauge affects p,q,v,g, NOT body biases.
            ba=np.tile([.1,.2,.3],(11,1));bg=np.tile([.01,.02,.03],(11,1))
            raw=np.column_stack((np.arange(11),t,pe,qe.as_quat()[:,[3,0,1,2]],ve,ba,bg,np.tile(g,(11,1))))
            np.savetxt(path,raw,delimiter=',',header='frame,image_time,px,py,pz,qw,qx,qy,qz,vx,vy,vz,bax,bay,baz,bgx,bgy,bgz,gx,gy,gz',comments='')
            gt=np.column_stack((t,p,qr.as_quat(),v,ba,bg));score=score_states(path,gt)
            for key in ('ate_posyaw_rmse_m','rotation_posyaw_rmse_deg','velocity_norm_rmse_mps','velocity_vector_posyaw_rmse_mps','gyro_bias_rmse_radps','accelerometer_bias_rmse_mps2'):
                self.assertLess(score[key],1e-10,key)
            self.assertIsNone(score_states(path,gt[1:]))
            self.assertLess(score['rotation_adjacent_relative_rmse_deg'],1e-10)
            states=rows(path)
            for state in states:state.update(event='initializer',attempt='1',segment='0')
            legacy=initialization_score(states,dict(attempt='1',segment='0'),gt[:,:8])
            self.assertLess(legacy['ate_posyaw_rmse_m'],1e-10)
            self.assertLess(legacy['rotation_posyaw_rmse_deg'],1e-10)
            after=Path(d)/'after.csv';changed=raw.copy();dg=np.array([.5,-.3,.1])
            changed[:,18:21]+=dg
            changed[:,12:15]-=qe.inv().apply(np.tile(dg,(11,1)))
            np.savetxt(after,changed,delimiter=',',header=path.read_text().splitlines()[0],comments='')
            diagnostic=bias_gravity_diagnostic(path,after)
            self.assertLess(diagnostic['cancellation_ratio'],1e-12)
            self.assertFalse(diagnostic['gt_used'])

    def test_native_column_order(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'gt.csv';q=Rotation.from_euler('xyz',[.2,.3,.4]).as_quat()
            a=np.tile(np.r_[1e9,1,2,3,q[[3,0,1,2]],4,5,6,.01,.02,.03,.1,.2,.3],(2,1));a[1,0]+=1e7
            np.savetxt(p,a,delimiter=',');n=native_truth(p)
            np.testing.assert_allclose(n[0,4:8],q);np.testing.assert_allclose(n[0,8:11],[4,5,6])
            np.testing.assert_allclose(n[0,11:14],[.1,.2,.3]);np.testing.assert_allclose(n[0,14:17],[.01,.02,.03])

if __name__=='__main__':unittest.main()
