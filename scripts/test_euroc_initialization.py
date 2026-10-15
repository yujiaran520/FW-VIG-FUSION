import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from euroc_initialization_metrics import (metric,common_score,load_trace,coverage,first_input_match,config_values)
from run_euroc_initialization import (ROOT,SOURCE,make_jobs,setup_config,effective_text,cleanup_cache,stage_bag,INITIAL_OPTIONS,LOOP_OPTIONS,controls)
from report_euroc_initialization import generate
from euroc_test_fixture import SyntheticEurocMixin

class EurocInitializationTests(SyntheticEurocMixin,unittest.TestCase):
    def fixture(self,root):
        (root/'provenance').mkdir();shutil.copytree(SOURCE/'config/euroc',root/'provenance/config')
        (root/'provenance/support_files').mkdir()
        (root/'provenance/runtime_profile.json').write_text(json.dumps(dict(name='default',initialization_options=INITIAL_OPTIONS)))
        (root/'provenance/vins/docs').mkdir(parents=True)
        shutil.copy2(SOURCE/'vins/docs/structureless_initialization.md',root/'provenance/vins/docs/structureless_initialization.md')
        for name in ('brief_k10L6.bin','brief_pattern.yml'):(root/'provenance/support_files'/name).write_text('test')

    def test_five_full_machine_hall_pairs_without_repeat(self):
        jobs=make_jobs();self.assertEqual(len(jobs),10);self.assertTrue(all(j['available'] for j in jobs))
        self.assertEqual(len({j['key'] for j in jobs}),10)
        for a,b in zip(jobs[::2],jobs[1::2]):
            self.assertEqual(a['sequence'],b['sequence']);self.assertNotEqual(a['variant'],b['variant'])

    def test_only_initializer_switch_changes_preserve_all_calibration_and_noise(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.fixture(root);values=[]
            original=config_values(root/'provenance/config/euroc_mono_imu_config.yaml')
            for variant in ('off','on'):
                directory=root/variant;directory.mkdir();setup_config(root,variant,directory)
                values.append(config_values(directory/'effective_config.yaml'))
                self.assertEqual(values[-1]['loop_closure_enabled'],1.)
                self.assertEqual(values[-1]['loop_vins_topic_prefix'],'')
                self.assertEqual(values[-1]['imu_clipping_limits'],[0.]*6)
                for key in ('body_T_cam0','acc_n','gyr_n','acc_w','gyr_w','td','freq','keyframe_parallax','cam0_calib','max_solver_time'):
                    self.assertEqual(values[-1][key],original[key])
                self.assertEqual((directory/'cam0_mei.yaml').read_bytes(),(root/'provenance/config/cam0_mei.yaml').read_bytes())
                self.assertEqual(values[-1]['structureless_init_min_condition_ratio'],1e-6)
            ignore={'output_path','pose_graph_save_path','structureless_initialization'}
            self.assertEqual({k:v for k,v in values[0].items() if k not in ignore},{k:v for k,v in values[1].items() if k not in ignore})

    def test_posyaw_removes_yaw_translation_but_never_scale_or_tilt(self):
        t=np.arange(50)*.1;p=np.c_[np.sin(t),np.cos(t),t*.2];q=np.tile([0.,0.,0.,1.],(len(t),1))
        r=Rotation.from_euler('z',.8);ref=r.apply(p)+[3,4,5];qref=(r*Rotation.from_quat(q)).as_quat()
        score,_,_=metric(p,ref,q,qref)
        self.assertLess(score['ate_posyaw_rmse_m'],1e-10);self.assertLess(score['rotation_posyaw_rmse_deg'],1e-10)
        score,_,_=metric(2*p,ref,q,qref);self.assertGreater(score['ate_posyaw_rmse_m'],.5)
        tilt=Rotation.from_euler('x',.3);score,_,_=metric(p,tilt.apply(p),q,(tilt*Rotation.from_quat(q)).as_quat())
        self.assertGreater(score['rotation_posyaw_rmse_deg'],10);self.assertGreater(score['ate_posyaw_rmse_m'],score['ate_se3_diagnostic_m']+.01)

    def test_relinearized_profile_changes_budgets_not_quality_or_sensor_parameters(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.fixture(root)
            base=controls(root,'on')
            options={**INITIAL_OPTIONS,'iterations':80,'solver_time_s':.3,'relinearizations':2}
            (root/'provenance/runtime_profile.json').write_text(json.dumps(dict(initialization_options=options)))
            new=controls(root,'on');different={k for k in base if new[k]!=base[k]}
            self.assertEqual(different,{'structureless_init_'+k for k in ('iterations','solver_time_s','relinearizations')})
            self.assertEqual(new['structureless_init_max_gyr_bias_step'],.02)
            self.assertEqual(new['structureless_init_max_gyr_bias'],1.)

    def test_intersection_rpe_cannot_extend_past_window(self):
        t=np.arange(0,20.001,.005);p=np.c_[np.sin(t),np.cos(t),.1*t];q=np.tile([0.,0.,0.,1.],(len(t),1));gt=np.c_[t,p,q]
        trace=gt[::20];scored=common_score(gt,[trace,trace],2,12)
        self.assertIsNotNone(scored);self.assertLess(scored['scores'][0]['ate_posyaw_rmse_m'],.001)
        self.assertLessEqual(scored['scores'][0]['rpe_1s_n'],181);self.assertLessEqual(scored['scores'][0]['rpe_5s_n'],101)
        self.assertTrue(np.all(scored['times']>=2));self.assertTrue(np.all(scored['times']<=12))
        self.assertIsNone(common_score(gt,[trace,None],2,12))

    def test_orientation_interpolation_on_exact_epoch_timestamps(self):
        from euroc_initialization_metrics import interpolate
        times=1.40363658e9+np.arange(201)*.005
        q=Rotation.from_euler('z',np.arange(201)*.002).as_quat()
        gt=np.c_[times,np.zeros((201,3)),q]
        for queries in (times[:2],times[0:1],times[-1:],times[95:105]):
            _,sampled,valid=interpolate(gt,queries,.02,True)
            self.assertTrue(valid.all())
            expected=Rotation.from_quat(q[np.searchsorted(times,queries)])
            self.assertLess(np.max((expected.inv()*Rotation.from_quat(sampled)).magnitude()),1e-12)

    def test_no_gap_bridging_and_late_invalid_does_not_erase_valid_10s(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'vio.csv'
            with path.open('w') as stream:
                for t in np.arange(0,10.001,.1):stream.write(','.join(map(str,[t,t,0,0,1,0,0,0,0,0,0]))+',\n')
                stream.write('11,nan,0,0,1,0,0,0,0,0,0,\n12,0,0,0,1,0,0,0,0,0,0,\n')
            trace,audit=load_trace(path,True);self.assertEqual(audit['n'],101)
            self.assertTrue(coverage(trace,0,10)['finite10']);self.assertEqual(audit['first_bad_row'],102)
            self.assertFalse(coverage(trace[(trace[:,0]<4)|(trace[:,0]>5)],0,10)['finite10'])
            self.assertEqual(trace[0,7],1.)

    def test_generated_cache_cleanup_never_removes_original_zstd_or_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);job=make_jobs()[0];staged=stage_bag(job,root)
            source=next(staged.glob('*.zstd'));self.assertTrue(source.is_symlink())
            (staged/'generated.db3').write_text('generated test cache')
            cleanup_cache(root);self.assertFalse((staged/'generated.db3').exists())
            self.assertTrue(source.exists());self.assertTrue((staged/'metadata.yaml').exists())

    def test_first_features_and_imu_match_checks_values(self):
        with tempfile.TemporaryDirectory() as temp:
            paths=[Path(temp)/v for v in ('off','on')]
            for d in paths:
                d.mkdir()
                for name in ('initialization_first_features.csv','initialization_first_imu.csv'):(d/name).write_text('a,b\n1,2\n3,4\n')
            self.assertTrue(first_input_match(paths)['first_attempt_inputs_equal'])
            (paths[1]/'initialization_first_imu.csv').write_text('a,b\n1,2\n3,5\n')
            self.assertFalse(first_input_match(paths)['first_attempt_inputs_equal'])

    def test_complete_no_initialization_report_does_not_claim_paper_reproduction(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.fixture(root);jobs=make_jobs()[:2]
            plan=dict(jobs=jobs,expected_available=2,conditions={},scoring={},estimator_sha256='fixture',loop_sha256='fixture')
            (root/'plan.json').write_text(json.dumps(plan));(root/'provenance/sha256.json').write_text('{}');(root/'provenance/input_sha256.json').write_text('{}')
            (root/'provenance/planned_configs').mkdir();(root/'state').mkdir()
            (root/'provenance/euroc_initialization_protocol.md').write_text('test');(root/'provenance/paper.pdf').write_text('test')
            for job in jobs:
                d=root/'runs'/job['key'];d.mkdir(parents=True);setup_config(root,job['variant'],d)
                (root/'provenance/planned_configs'/(job['key']+'.yaml')).write_text(effective_text(root,job['variant'],d))
                info=dict(status='NO_INITIALIZATION',run_dir=str(d),conditions={},estimator_sha256='fixture',loop_sha256='fixture',loop_started=True,rviz_started=False)
                (d/'run_info.json').write_text(json.dumps(info));(root/'state'/(job['key']+'.json')).write_text(json.dumps(info))
            verification=generate(root);self.assertTrue(verification['complete']);self.assertFalse(verification['strict_paper_reproduction'])
            metrics=json.loads((root/'metrics.json').read_text());self.assertEqual(metrics['summary']['on']['handoff'],0)
            self.assertNotIn('full_fourway_scores',metrics['pairs'][0])

    def test_exhaustive_harness_counts_every_window_and_identical_sources(self):
        from validate_exhaustive_initialization import validate_exhaustive
        from euroc_initialization_metrics import ground_truth
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.fixture(root);jobs=make_jobs()[:1]
            (root/'plan.json').write_text(json.dumps(dict(jobs=jobs)))
            (root/'provenance/replay_initialization').write_text('mock executable')
            (root/'provenance/planned_configs').mkdir()
            (root/'provenance/planned_configs'/(jobs[0]['key']+'.yaml')).write_text('mock config')
            run=root/'runs'/jobs[0]['key'];source=run/'initialization_windows';source.mkdir(parents=True)
            for t in (1.,2.):
                (source/(str(t)+'_features.csv')).write_text('original features')
                (source/(str(t)+'_imu.csv')).write_text('original imu')
            (run/'backend_frame.csv').write_text('segment,accepted\n'+('0,1\n'*12))
            gt=ground_truth(ROOT/'data/ROS2/euroc'/jobs[0]['gt'])[100:601:100]
            calls=[]
            def solve(args,**kwargs):
                folder=Path(args[2]);prefix=Path(args[3]);calls.append((folder,args[4]))
                self.assertTrue((folder/'initialization_first_features.csv').is_symlink())
                Path(str(prefix)+'_result.csv').write_text('accepted,stage,reason,total_ms\n1,accepted,accepted,10\n')
                text='frame,image_time,px,py,pz,qw,qx,qy,qz\n'
                for i,row in enumerate(gt):text+=','.join(map(str,[i,*row[:4],row[7],*row[4:7]]))+'\n'
                Path(str(prefix)+'_states.csv').write_text(text)
                class Done:returncode=0
                return Done()
            with patch('validate_exhaustive_initialization.subprocess.run',side_effect=solve):
                result=validate_exhaustive(root)
            self.assertTrue(result['complete']);self.assertEqual(result['total_windows'],2)
            self.assertEqual(len(calls),4);self.assertEqual(calls[0][0],calls[1][0])
            self.assertFalse(result['gt_in_solver']);self.assertFalse(result['paper_equivalent'])
            self.assertEqual(result['sequences'][0]['paired_scored'],2)
            # Resume only reads completed summaries; never reruns finished windows.
            with patch('validate_exhaustive_initialization.subprocess.run',side_effect=AssertionError('unexpected rerun')):
                resumed=validate_exhaustive(root)
            self.assertEqual(resumed['total_windows'],2)

if __name__=='__main__':unittest.main()
