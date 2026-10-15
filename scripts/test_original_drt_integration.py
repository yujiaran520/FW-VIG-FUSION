"""Current-source contract only: no ROS, dataset solve, GT or install changes."""
import hashlib
import json
from pathlib import Path
import unittest

from test_structureless_config import load
from run_euroc_initialization import INITIAL_OPTIONS

ROOT=Path(__file__).resolve().parent.parent
VINS=ROOT/'vins'

class OriginalDrtIntegrationTests(unittest.TestCase):
    def test_original_dependency_untouched(self):
        vendor=VINS/'third_party/drt_vio_init'
        manifest=json.loads((vendor/'UPSTREAM.json').read_text())
        self.assertEqual(manifest['commit'],'fb0ac8d3fc4d9f683888565882838b6f1c330435')
        for name,digest in manifest['files_sha256'].items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((vendor/name).read_bytes()).hexdigest(),digest)
        self.assertIn('LICENSE',manifest['files_sha256'])
        self.assertIn('thirdparty/Sophus/LICENSE.txt',manifest['files_sha256'])

    def test_only_original_seed_built(self):
        cmake=(VINS/'CMakeLists.txt').read_text()
        self.assertFalse((VINS/'src/initial/structureless_seed.cpp').exists())
        self.assertNotIn('structureless_seed.cpp',cmake)
        self.assertIn('src/initial/drt_seed.cpp',cmake)
        self.assertIn('target_link_libraries(vins_lib drt_seed_core',cmake)
        self.assertIn('initializer.process()', (VINS/'src/initial/drt_seed_bridge.cpp').read_text())

    def test_euroc_and_fwaf_parameter_consistency(self):
        paths=[ROOT/'config/euroc/euroc_mono_imu_config.yaml',*sorted((ROOT/'config/FWAF-VID').glob('*_imu*_*o.yaml'))]
        self.assertEqual(len(paths),7)
        expected={'structureless_initialization':0,**{'structureless_init_'+k:v for k,v in INITIAL_OPTIONS.items()}}
        self.assertEqual(len(expected),28)
        for path in paths:
            with self.subTest(config=path.name):
                actual={k:v for k,v in load(path.read_text()).items() if k.startswith('structureless_')}
                self.assertEqual(actual,expected)

if __name__=='__main__':unittest.main()
