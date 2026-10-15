import re
import unittest
import subprocess
import sys
import tempfile
from pathlib import Path
from merge_runtime_config import merge_config_text, OPTION_KEYS

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config/FWAF-VID"

class RuntimeConfigTests(unittest.TestCase):
    def test_override_is_unique_and_preserves_matrices(self):
        base = "%YAML:1.0\n# camera calibration\nbody_T_cam0: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: d\n   data: [1.,0.,0.,0.]\nflapping_preintegration_enabled: 0\n"
        merged = merge_config_text(base, "flapping_preintegration_enabled: 1\n")
        self.assertEqual(merged.count("flapping_preintegration_enabled:"), 1)
        self.assertIn("flapping_preintegration_enabled: 1\n", merged)
        self.assertEqual(base.split("flapping_preintegration_enabled:")[0], merged.split("flapping_preintegration_enabled:")[0])

    def test_complete_configs_have_all_feature_options(self):
        profiles = list(CONFIG.glob("*_imu_*mono.yaml")) + list(CONFIG.glob("*_imu_*stereo.yaml"))
        self.assertEqual(len(profiles), 6)
        for path in profiles:
            text = path.read_text()
            for key in OPTION_KEYS - {"diagnostics"}:
                self.assertEqual(len(re.findall(rf"^{key}:", text, re.M)), 1, (path, key))
            self.assertRegex(text, r"(?m)^flapping_preintegration_enabled: 0$")
            self.assertNotRegex(text, r"(?m)^v\d+_")
            merged = merge_config_text(text, "flapping_preintegration_enabled: 1\n")
            self.assertRegex(merged, r"(?m)^flapping_preintegration_enabled: 1$")
            for key in OPTION_KEYS - {"flapping_preintegration_enabled"}:
                before = re.search(rf"^{key}:.*$", text, re.M)
                after = re.search(rf"^{key}:.*$", merged, re.M)
                self.assertEqual(before.group() if before else None, after.group() if after else None, (path, key))

    def test_configured_sensor_limits(self):
        for path in CONFIG.glob("*_imu_*.yaml"):
            text = path.read_text()
            expected = "[39.226600646972656,39.226600646972656,39.226600646972656,17.453292846679688,17.453292846679688,17.453292846679688]" if path.name.startswith("d435i") else "[0.,0.,0.,0.,0.,0.]"
            self.assertIn("imu_clipping_limits: " + expected, text)

    def test_switch_only_cli_and_explicit_override(self):
        original = (CONFIG / "d435i_imu_mono.yaml").read_text()
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text(original)
            command = [sys.executable, str(ROOT / "scripts/merge_runtime_config.py"), str(config), "--flapping-enabled", "1"]
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(config.read_text(), merge_config_text(original, "flapping_preintegration_enabled: 1\n"))
            override = Path(directory) / "custom.yaml"
            override.write_text("flapping_nuisance_fraction: 0\n")
            subprocess.run(command + [str(override)], check=True, capture_output=True)
            self.assertIn("flapping_nuisance_fraction: 0\n", config.read_text())
            original_limits = re.search(r"^imu_clipping_limits:.*$", original, re.M).group()
            self.assertIn(original_limits, config.read_text())

    def test_appends_missing_feature_option(self):
        self.assertEqual(merge_config_text("%YAML:1.0\nimu: 1", "flapping_frequency_hz: 18.\n"),
                          "%YAML:1.0\nimu: 1\nflapping_frequency_hz: 18.0\n")

    def test_loop_strings_preserve_empty_namespace_and_escape_paths(self):
        merged=merge_config_text("%YAML:1.0\nimu: 1\n", 'loop_vins_topic_prefix: ""\nloop_vocabulary_file: "/path with spaces/brief.bin"\nloop_gpu_matching: 1\n')
        self.assertIn('loop_vins_topic_prefix: ""',merged)
        self.assertIn('loop_vocabulary_file: "/path with spaces/brief.bin"',merged)
        for value in ('loop_vocabulary_file: 10','loop_vins_topic_prefix: []'):
            with self.assertRaises(ValueError):merge_config_text("imu: 1\n",value)

    def test_rejects_duplicate_overlay(self):
        with self.assertRaisesRegex(ValueError, "Duplicate overlay"):
            merge_config_text("imu: 1\n", "flapping_frequency_hz: 0\nflapping_frequency_hz: 18\n")

    def test_rejects_duplicate_base(self):
        with self.assertRaisesRegex(ValueError, "Duplicate base"):
            merge_config_text("imu: 1\nimu: 0\n", "flapping_frequency_hz: 18\n")

    def test_rejects_unknown_and_versioned_keys(self):
        for overlay in ("flapping_frequncy_hz: 18", "v02_enabled: 1"):
            with self.assertRaisesRegex(ValueError, "Unknown overlay"):
                merge_config_text("imu: 1\n", overlay)

    def test_rejects_invalid_types_and_limits_shape(self):
        for overlay in ("flapping_preintegration_enabled: true", "flapping_frequency_hz: .nan",
                        "imu_clipping_limits: 1", "imu_clipping_limits: [0,0,0]", "flapping_frequency_hz: [18]"):
            with self.assertRaises(ValueError):
                merge_config_text("imu: 1\n", overlay)

if __name__ == "__main__":
    unittest.main()
