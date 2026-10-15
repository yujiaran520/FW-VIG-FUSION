from pathlib import Path
import tempfile
import unittest
import cv2
from run_vins_with_loop import stage_config, ROOT
from merge_runtime_config import merge_config_text

CONFIG=ROOT/'config/FWAF-VID'

class LoopConfigTests(unittest.TestCase):
    def test_six_independent_sections_and_staged_paths(self):
        paths=list(CONFIG.glob('*_imu_*mono.yaml'))+list(CONFIG.glob('*_imu_*stereo.yaml'))
        self.assertEqual(len(paths),6)
        for path in paths:
            text=path.read_text()
            self.assertLess(text.index('structureless_initialization:'),text.index('loop_closure_enabled:'))
            self.assertLess(text.index('loop_graph_huber_delta:'),text.index('# 通用配置'))
            with tempfile.TemporaryDirectory() as directory:
                config,enabled=stage_config(path,Path(directory)/'run')
                self.assertFalse(enabled)
                fs=cv2.FileStorage(str(config),cv2.FILE_STORAGE_READ)
                for key in ('cam0_calib','loop_vocabulary_file','loop_brief_pattern_file'):
                    resource=Path(fs.getNode(key).string())
                    self.assertTrue(resource.is_absolute())
                    if key!='loop_vocabulary_file':self.assertTrue(resource.is_file())
                fs.release()
                import re
                matrix=r'(?ms)^T_cam_imu0: !!opencv-matrix\n.*?(?=^\S)'
                self.assertEqual(re.search(matrix,text).group(),re.search(matrix,config.read_text()).group())

    def test_override_last_and_no_output_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);overlay=root/'overlay.yaml'
            vocabulary=root/'fixture_vocabulary.bin';vocabulary.write_bytes(b'fixture only; no node loads it')
            overlay.write_text('loop_closure_enabled: 1\nloop_gpu_matching: 1\nloop_gpu_brief: 0\n'
                               f'loop_vocabulary_file: "{vocabulary}"\n')
            config,enabled=stage_config(CONFIG/'d435i_imu_mono.yaml',root/'run',overlay)
            self.assertTrue(enabled)
            self.assertIn('loop_gpu_matching: 1\n',config.read_text())
            with self.assertRaises(ValueError):stage_config(CONFIG/'d435i_imu_mono.yaml',root/'run')

    def test_strings_are_not_numeric_and_unknown_keys_rejected(self):
        for overlay in ('loop_vocabulary_file: 1','loop_gpu_matching: "1"','loop_gpu_matchng: 1'):
            with self.assertRaises(ValueError):merge_config_text('imu: 1\n',overlay)

if __name__=='__main__':unittest.main()
