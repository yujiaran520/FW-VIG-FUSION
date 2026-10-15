"""Current four-mode production contract, no dataset/ROS/GT/solver calls."""
import hashlib
import json
from pathlib import Path
import unittest
from merge_runtime_config import merge_config_text
from test_structureless_config import load

ROOT=Path(__file__).resolve().parent.parent
VINS=ROOT/'vins'
class ThirdpartyVibaIntegrationTests(unittest.TestCase):
    def test_pinned_reference_sources_unchanged(self):
        vendor=VINS/'third_party/structureless_vi_ba'
        manifest=json.loads((vendor/'UPSTREAM.json').read_text())
        self.assertEqual(manifest['commit'],'1ef55a9310023e38d1c970d7302d16597ef4e3f0')
        for name,digest in manifest['files_sha256'].items():
            with self.subTest(file=name):self.assertEqual(hashlib.sha256((vendor/name).read_bytes()).hexdigest(),digest)
        self.assertIn('upstream/LICENSE',manifest['files_sha256'])

    def test_no_old_viba_or_runtime_backend_selector(self):
        for name in ('structureless_refinement.cpp','structureless_factors.h'):
            self.assertFalse((VINS/'src/initial'/name).exists())
            self.assertNotIn(name,(VINS/'CMakeLists.txt').read_text())
        code=(VINS/'src/initial/thirdparty_viba.cpp').read_text()
        for old in ('max_pairs_per_track','track_weight','epipolarSigma','bearingCovariance','HomogeneousVectorParameterization'):
            self.assertNotIn(old,code)
        self.assertIn('ceres::SPARSE_SCHUR',code);self.assertIn('ceres::DOGLEG',code)
        cmake=(VINS/'CMakeLists.txt').read_text()
        self.assertIn('${DRT_ROOT}/src/initMethod/drtTightlyCoupled.cpp',cmake)
        self.assertIn('thirdparty_viba.cpp',cmake)
        self.assertIn('install(DIRECTORY third_party/structureless_vi_ba/',cmake)

    def test_all_four_overlay_modes_preserve_calibration(self):
        path=ROOT/'config/FWAF-VID/d435i_imu_mono.yaml'
        text=path.read_text();before=load(text)
        for mode in (0,1):
            for refine in (0,1):
                updated=load(merge_config_text(text,f'structureless_initialization: 1\nstructureless_init_drt_mode: {mode}\nstructureless_init_refine: {refine}\n'))
                self.assertEqual(updated['structureless_init_drt_mode'],mode)
                self.assertEqual(updated['structureless_init_refine'],refine)
                self.assertEqual({k:v for k,v in updated.items() if not k.startswith('structureless_')},
                                 {k:v for k,v in before.items() if not k.startswith('structureless_')})

    def test_native_residual_mapping_and_live_noise_semantics(self):
        code=(VINS/'src/initial/thirdparty_viba_factors.h').read_text()
        self.assertIn('QuaternionToAngleAxis',code)
        self.assertIn('AngleAxisToQuaternion',code)
        self.assertIn('pre.covariance(index[i],index[j])',code)
        self.assertIn('const int index[15]={3,4,5,6,7,8,0,1,2,12,13,14,9,10,11}',code)
        self.assertNotIn('T(2)*error.vec()',code)
        bridge=(VINS/'src/initial/drt_seed_bridge.cpp').read_text()
        self.assertIn('input.tightly_coupled',bridge)
        self.assertIn('new DRT::drtTightlyCoupled',bridge)

if __name__=='__main__':unittest.main()
