"""Five-mode online schedule/config/scoring contracts. Never starts ROS or bags."""
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import run_euroc_initialization as base
from run_euroc_initialization_modes import MODES,make_jobs,environment,plan
from report_euroc_initialization_modes import evaluate,generate
from euroc_initialization_metrics import config_values,sha
from euroc_test_fixture import SyntheticEurocMixin

class FiveModeTests(SyntheticEurocMixin,unittest.TestCase):
    def test_plan_freezes_dependencies_without_private_workspace(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';source.mkdir()
            for name in ('vins','loop_fusion','config','scripts'):
                (source/name).symlink_to(base.SOURCE/name,target_is_directory=True)
            (source/'setup_vins.bash').symlink_to(base.SOURCE/'setup_vins.bash')
            (source/'support_files').mkdir()
            for name in ('brief_k10L6.bin','brief_pattern.yml'):
                (source/'support_files'/name).write_text('fixture only; never loaded by a node')
            binary=root/'mock_node';binary.write_text('fixture only; never executed')
            native=root/'native';native.mkdir()
            for path in (base.DATA/'GT').glob('*.tum'):
                truth=np.loadtxt(path)
                values=np.column_stack((truth[:,0]*1e9,truth[:,1:4],truth[:,[7,4,5,6]],
                                        np.zeros((len(truth),9))))
                np.savetxt(native/(path.stem+'.csv'),values,delimiter=',')
            output=root/'batch'
            with patch.object(base,'SOURCE',source):
                protocol=plan(output,binary,binary,native)
            self.assertEqual(len(protocol['jobs']),25)
            self.assertFalse((output/'state').exists())
            for name,digest in json.loads((output/'provenance/sha256.json').read_text()).items():
                self.assertEqual(sha(output/'provenance'/name),digest)
            for name in ('euroc_test_fixture.py','validate_exhaustive_initialization.py',
                         'record_loop_benchmark.py','environment_setup.bash'):
                self.assertTrue((output/'provenance'/name).is_file())

    def test_25_unique_full_passes_balanced_order(self):
        jobs=make_jobs();self.assertEqual(len(jobs),25);self.assertEqual(len({j['key'] for j in jobs}),25)
        for sequence in {j['sequence'] for j in jobs}:
            group=[j for j in jobs if j['sequence']==sequence]
            self.assertEqual(Counter(j['variant'] for j in group),Counter({k:1 for k in MODES}))
            for key in ('bag','gt','duration_s','bag_start','image_count','imu_count'):
                self.assertEqual(len({j[key] for j in group}),1)
        for position in range(5):self.assertEqual({jobs[i*5+position]['variant'] for i in range(5)},set(MODES))

    def test_five_configs_differ_only_in_predeclared_initializer_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp);p=output/'provenance';p.mkdir()
            shutil.copytree(base.SOURCE/'config/euroc',p/'config')
            (p/'runtime_profile.json').write_text(json.dumps(dict(initialization_options=base.INITIAL_OPTIONS,modes=MODES)))
            directory=output/'fixed_run';directory.mkdir();values={}
            for mode,settings in MODES.items():
                base.setup_config(output,mode,directory);v=config_values(directory/'effective_config.yaml');values[mode]=v
                self.assertEqual(v['structureless_initialization'],settings['enabled'])
                self.assertEqual(v['structureless_init_drt_mode'],settings['drt_mode'])
                self.assertEqual(v['structureless_init_refine'],settings['refine'])
                self.assertEqual(v['flapping_preintegration_enabled'],0)
                self.assertEqual(v['loop_closure_enabled'],1)
            ignored={'structureless_initialization','structureless_init_drt_mode','structureless_init_refine'}
            common=lambda v:{k:value for k,value in v.items() if k not in ignored}
            for v in values.values():self.assertEqual(common(v),common(values['sfm']))

    def test_no_exhaustive_capture_in_environment(self):
        env=environment(dict(conditions=dict(domain_id=174)))
        self.assertEqual(env['VINS_INITIALIZATION_CAPTURE_WINDOWS'],'0')
        self.assertNotIn('VINS_CONFIG_OVERRIDE',env)

    def fixture(self):
        t=np.arange(0.,12.001,.005);p=np.column_stack((t,np.sin(t),.2*np.cos(t)))
        v=np.column_stack((np.ones_like(t),np.cos(t),-.2*np.sin(t)))
        q=Rotation.from_euler('z',.07*t).as_quat()
        gt=np.column_stack((t,p,q,v,np.zeros((len(t),6))))
        rot=Rotation.from_euler('z',.8)
        trace=np.column_stack((t,rot.apply(p)+[3,-2,1],(rot*Rotation.from_quat(q)).as_quat(),rot.apply(v)))
        return gt,trace[::10]

    def test_same_posyaw_rotation_for_pose_orientation_velocity(self):
        gt,trace=self.fixture();score=evaluate(gt,[trace],0.,12.,True)['scores'][0]
        for key in ('ate_posyaw_rmse_m','rotation_posyaw_rmse_deg','velocity_norm_rmse_mps','velocity_vector_posyaw_rmse_mps','rpe_1s_rmse_m','rpe_5s_rmse_m'):
            self.assertLess(score[key],1e-10)

    def test_scale_error_is_not_fitted_away(self):
        gt,trace=self.fixture();trace[:,1:4]*=2.;trace[:,8:11]*=2.
        score=evaluate(gt,[trace],0.,12.,True)['scores'][0]
        self.assertGreater(score['ate_posyaw_rmse_m'],1.)
        self.assertGreater(score['velocity_norm_rmse_mps'],.5)

    def test_missing_output_remains_missing_not_zero(self):
        gt,trace=self.fixture();self.assertIsNone(evaluate(gt,[trace,None],0.,12.,True))

    def test_pending_full_batch_report_keeps_all_25_failures_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp);p=output/'provenance';(p/'native_truth').mkdir(parents=True)
            jobs=make_jobs();gt,_=self.fixture()
            native=np.column_stack((gt[:,0]*1e9,gt[:,1:4],gt[:,[7,4,5,6]],gt[:,8:11],np.zeros((len(gt),6))))
            for sequence in {j['sequence'] for j in jobs}:np.savetxt(p/'native_truth'/(sequence+'.csv'),native,delimiter=',')
            protocol=dict(modes=MODES,jobs=jobs,conditions={})
            (output/'plan.json').write_text(json.dumps(protocol))
            for name in ('sha256.json','input_sha256.json'):(p/name).write_text('{}')
            (p/'euroc_initialization_modes_protocol.md').write_text('test protocol')
            (p/'vins/docs').mkdir(parents=True);(p/'vins/docs/structureless_initialization.md').write_text('test implementation')
            result=generate(output)
            self.assertFalse(result['complete']);self.assertEqual(len(result['unfinished']),25)
            metrics=json.loads((output/'metrics.json').read_text())
            self.assertEqual(len(metrics['records']),25)
            self.assertTrue(all(r['full_local_individual'] is None for r in metrics['records']))
            self.assertEqual(result['report_errors'],[])

if __name__=='__main__':unittest.main()
