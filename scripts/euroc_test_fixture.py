"""Tiny synthetic metadata/GT for harness tests; no ROS, playback or dataset."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import yaml


class SyntheticEurocMixin:
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        data = root / 'data/ROS2/euroc'
        (data / 'GT').mkdir(parents=True)
        manifest = ['sequence,bag,ground_truth']
        times = np.arange(0., 12.001, .005)
        truth = np.column_stack((times, np.sin(times), np.cos(times), times * .1,
                                 np.zeros((len(times), 3)), np.ones(len(times))))
        for sequence in ('MH_01_easy', 'MH_02_easy', 'MH_03_medium',
                         'MH_04_difficult', 'MH_05_difficult'):
            bag = data / sequence
            bag.mkdir()
            (bag / 'fixture.db3.zstd').write_bytes(b'not a bag; tests never play it')
            metadata = dict(duration=dict(nanoseconds=12000000000),
                            starting_time=dict(nanoseconds_since_epoch=0),
                            relative_file_paths=['fixture.db3.zstd'],
                            topics_with_message_count=[
                                dict(topic_metadata=dict(name='/cam0/image_raw'), message_count=241),
                                dict(topic_metadata=dict(name='/imu0'), message_count=2401)])
            (bag / 'metadata.yaml').write_text(yaml.safe_dump(
                dict(rosbag2_bagfile_information=metadata)))
            np.savetxt(data / 'GT' / (sequence + '.tum'), truth)
            manifest.append(f'{sequence},{sequence},GT/{sequence}.tum')
        (data / 'manifest.csv').write_text('\n'.join(manifest) + '\n')
        for target, value in [('run_euroc_initialization.DATA', data),
                              ('report_euroc_initialization.DATA', data),
                              ('validate_exhaustive_initialization.ROOT', root)]:
            context = patch(target, value)
            context.start()
            self.addCleanup(context.stop)
        # The older harness test loads GT through its imported ROOT constant.
        context = patch(self.__class__.__module__ + '.ROOT', root, create=True)
        context.start()
        self.addCleanup(context.stop)
