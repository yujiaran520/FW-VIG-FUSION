#!/usr/bin/env python3
"""Launch FW-VINS with exactly one original positional config argument.

The current VINS checks raw argc==2, so passing --ros-args is not supported.
Set its simulation clock via the standard parameter service after startup.
The original YAML determines the backend rate; UKF input throttling is separate.
"""
from pathlib import Path
import subprocess

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
from rcl_interfaces.srv import SetParameters
from fw_vig_fusion.runtime import stop


class FwVinsProcess(Node):
    def __init__(self):
        super().__init__('fw_vins_process')
        for name, default in [('binary', ''), ('config_file', ''), ('workspace_root', '.'),
                              ('child_use_sim_time', True), ('allow_result_overwrite', False)]:
            self.declare_parameter(name, default)
        binary, config = [self.get_parameter(k).value for k in ('binary', 'config_file')]
        for filename in (binary, config):
            if not Path(filename).is_file():
                raise FileNotFoundError(filename)
        if not self.get_parameter('allow_result_overwrite').value:
            import cv2
            storage = cv2.FileStorage(config, cv2.FILE_STORAGE_READ)
            try:
                output = storage.getNode('output_path').string()
            finally:
                storage.release()
            result = Path(output) / 'vio.csv'
            if not result.is_absolute():
                result = Path(self.get_parameter('workspace_root').value) / result
            if result.is_file() and result.stat().st_size:
                raise RuntimeError(f'Refusing to let VINS truncate existing {result}; '
                                   'select an appropriate existing VINS config, or explicitly set '
                                   'vins.allow_result_overwrite: true in the master file')
        self.child = subprocess.Popen([binary, config], start_new_session=True,
                                      cwd=self.get_parameter('workspace_root').value)
        self.client = self.create_client(SetParameters, '/fw_vins_estimator/set_parameters')
        self.future = None
        self.configured = False
        self.failed = False
        self.timer = self.create_timer(0.2, self.check)

    def check(self):
        code = self.child.poll()
        if code is not None:
            self.failed = True
            self.get_logger().error(f'VINS exited ({code})')
            rclpy.shutdown()
            return
        if self.future is not None and self.future.done():
            result = self.future.result()
            if not result or not all(r.successful for r in result.results):
                self.failed = True
                self.get_logger().error('Unable to configure VINS use_sim_time')
                rclpy.shutdown()
                return
            self.future = None
            self.configured = True
            self.get_logger().info('VINS clock configured; original YAML backend rate preserved. Bag playback may now start.')
        if not self.configured and self.future is None and self.client.service_is_ready():
            request = SetParameters.Request(parameters=[Parameter(
                name='use_sim_time', value=ParameterValue(type=ParameterType.PARAMETER_BOOL,
                    bool_value=self.get_parameter('child_use_sim_time').value))])
            self.future = self.client.call_async(request)

    def stop(self):
        stop(self.child)


def main():
    rclpy.init()
    node = FwVinsProcess()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return int(node.failed)


if __name__ == '__main__':
    raise SystemExit(main())
