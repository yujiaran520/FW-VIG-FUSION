#!/usr/bin/env python3
"""Configuration/override contract only; never starts ROS or replays a bag."""
from pathlib import Path
import hashlib
import json
import re
import unittest
import yaml

from merge_runtime_config import OPTION_KEYS, merge_config_text, UniqueKeyLoader

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / 'config/FWAF-VID'
BASELINE = json.loads((Path(__file__).parent / 'fixtures/fwaf_configuration_baseline.json').read_text())['sha256']

def baseline_digest(values):
    keep = {k:v for k,v in values.items() if not k.startswith(('loop_','structureless_'))}
    return hashlib.sha256(json.dumps(keep,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def load(text):
    text = re.sub(r'^%YAML:1\.0\s*\n', '', text)
    class Loader(UniqueKeyLoader):
        pass
    Loader.add_constructor('tag:yaml.org,2002:opencv-matrix', lambda loader, node: loader.construct_mapping(node, deep=True))
    return yaml.load(text, Loader=Loader)

class StructurelessConfigurationTests(unittest.TestCase):
    def test_improvement_parameter_blocks_are_separate(self):
        for path in sorted(CONFIG.glob('*_imu*_*o.yaml')):
            with self.subTest(config=path.name):
                text = path.read_text()
                _, flapping_block = text.split('# 改进一：扑翼预积分', 1)
                flapping_block, initialization_block = flapping_block.split('# 改进二：无结构初始化', 1)
                initialization_block, loop_block = initialization_block.split('# 回环模块：', 1)
                loop_block, common_block = loop_block.split('# 通用配置：', 1)
                keys = lambda block: set(re.findall(r'^([A-Za-z_][A-Za-z0-9_]*):', block, re.MULTILINE))
                initialization_keys = {name for name in OPTION_KEYS if name.startswith('structureless_')}
                self.assertEqual(keys(initialization_block), initialization_keys)
                self.assertEqual(keys(loop_block),{key for key in OPTION_KEYS if key.startswith('loop_')})
                self.assertEqual(keys(flapping_block), {
                    'flapping_preintegration_enabled', 'flapping_frequency_hz', 'flapping_observer_window_s',
                    'flapping_min_frequency_hz', 'flapping_max_frequency_hz', 'flapping_nuisance_fraction',
                    'flapping_shared_boundary_samples', 'imu_clipping_limits', 'imu_clipping_excess_prior_scale',
                    'ablation_force_oldest_marginalization', 'mechanism_diagnostics',
                })
                self.assertFalse(keys(common_block) & (keys(flapping_block) | initialization_keys))
                # Reordering/comments must not change any option or calibration value.
                self.assertEqual(baseline_digest(load(text)), BASELINE[path.name])

    def test_six_main_configs_explicit_defaults_and_preserved_calibration(self):
        names = {name for name in OPTION_KEYS if name.startswith('structureless_')}
        self.assertEqual(len(names), 28)
        configs = sorted(CONFIG.glob('*_imu*_*o.yaml'))
        self.assertEqual(len(configs), 6)
        for path in configs:
            with self.subTest(config=path.name):
                current = load(path.read_text())
                self.assertEqual(names, {key for key in current if key.startswith('structureless_')})
                self.assertEqual(current['structureless_initialization'], 0)
                self.assertEqual(current['structureless_init_refine'], 1)
                self.assertEqual(current['structureless_init_min_pair_tracks'], 15)
                self.assertEqual(current['structureless_init_drt_mode'],0)
                self.assertEqual(current['structureless_init_iterations'],1000)
                self.assertEqual(current['structureless_init_huber_sigma'],1.)
                for name in ('function','gradient','parameter'):
                    self.assertEqual(current['structureless_init_'+name+'_tolerance'],1e-20)
                self.assertEqual(current['structureless_init_solver_time_s'],.5)
                self.assertEqual(current['structureless_init_relinearizations'],3)
                self.assertEqual(baseline_digest(current), BASELINE[path.name])

    def test_all_initialization_options_override_without_rewriting_matrices(self):
        text = (CONFIG / 'd435i_imu_mono.yaml').read_text()
        for key in OPTION_KEYS:
            if not key.startswith('structureless_'):
                continue
            with self.subTest(key=key):
                before = load(text)
                after = load(merge_config_text(text, f'{key}: 1\n'))
                self.assertEqual(after[key], 1)
                self.assertEqual({k: v for k, v in after.items() if k != key}, {k: v for k, v in before.items() if k != key})
        for overlay in ('structureless_init_typo: 1\n', 'structureless_init_gyro_time_s: 1\n','structureless_init_gyro_iterations: 200\n','structureless_init_max_pairs_per_track: 4\n','structureless_initialization: [1]\n',
                        'structureless_initialization: 1\nstructureless_initialization: 0\n'):
            with self.assertRaises(ValueError):
                merge_config_text(text, overlay)

    def test_documentation_and_runtime_reader_cover_every_option(self):
        source = (ROOT / 'vins/src/initial/structureless_options.cpp').read_text()
        names = {key for key in OPTION_KEYS if key.startswith('structureless_')}
        self.assertTrue(all(f'"{key}"' in source for key in names))
        docs = (ROOT / 'vins/docs/structureless_initialization.md').read_text()
        self.assertTrue(all(key.removeprefix('structureless_init_') in docs for key in names))

if __name__ == '__main__':
    unittest.main()
