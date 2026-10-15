"""Publication-only contracts; no network, ROS, data or solver calls."""
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

from test_structureless_config import load

ROOT = Path(__file__).resolve().parent.parent


class ReleaseContractTests(unittest.TestCase):
    def test_version_and_retained_classic_backend(self):
        self.assertEqual((ROOT / 'VERSION').read_text().strip(), 'v0.2')
        package = ET.parse(ROOT / 'vins/package.xml').getroot()
        self.assertEqual(package.findtext('version'), '0.2.0')
        cmake = (ROOT / 'vins/CMakeLists.txt').read_text()
        self.assertIn('src/initial/initial_sfm.cpp', cmake)
        self.assertIn('src/factor/projectionTwoFrameOneCamFactor.cpp', cmake)
        self.assertNotIn('equivariant', cmake.lower())

    def test_first_party_document_links_exist(self):
        paths = [ROOT / 'README.md', ROOT / 'CHANGELOG.md',
                 *sorted((ROOT / 'docs').glob('*.md')),
                 ROOT / 'scripts/README.md',
                 ROOT / 'config/FWAF-VID/README.md',
                 ROOT / 'vins/docs/structureless_initialization.md',
                 ROOT / 'vins/docs/flapping_preintegration.md',
                 ROOT / 'loop_fusion/docs/loop_configuration.md',
                 ROOT / 'vins/third_party/structureless_vi_ba/PORTING.md']
        for path in paths:
            for link in re.findall(r'\]\(([^)]+)\)', path.read_text()):
                if link.startswith(('https:', 'http:', '#', 'mailto:')):
                    continue
                with self.subTest(document=str(path.relative_to(ROOT)), link=link):
                    self.assertTrue((path.parent / link.split('#')[0]).exists())

    def test_seven_primary_configs_keep_improvements_disabled(self):
        paths = [ROOT / 'config/euroc/euroc_mono_imu_config.yaml',
                 *sorted((ROOT / 'config/FWAF-VID').glob('*_imu*_*o.yaml'))]
        self.assertEqual(len(paths), 7)
        for path in paths:
            values = load(path.read_text())
            with self.subTest(config=path.name):
                self.assertEqual(values['structureless_initialization'], 0)
                self.assertEqual(values.get('flapping_preintegration_enabled', 0), 0)


if __name__ == '__main__':
    unittest.main()
