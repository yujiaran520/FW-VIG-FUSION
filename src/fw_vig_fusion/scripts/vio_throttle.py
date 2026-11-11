#!/usr/bin/env python3
"""Only decimate aligned VIO on the UKF branch; forward the original message."""
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool

from fw_vig_fusion.rate_gate import StampRateGate


class VioThrottle(Node):
    def __init__(self, **kwargs):
        super().__init__('fw_vio_throttle', **kwargs)
        defaults=dict(input_topic='/odometry/vio',output_topic='/odometry/vio_ukf',
                      frequency_hz=0.,source_frequency_hz=0.)
        for name,value in defaults.items():
            self.declare_parameter(name,value,ParameterDescriptor(read_only=True))
        p={name:self.get_parameter(name).value for name in defaults}
        if not p['input_topic'] or not p['output_topic'] or self.resolve_topic_name(p['input_topic'])==self.resolve_topic_name(p['output_topic']):
            raise ValueError('VIO throttle input/output topics must differ')
        self.gate=StampRateGate(p['frequency_hz'],p['source_frequency_hz'])
        self.received=self.forwarded=0
        self.last_frame=None
        self.pub=self.create_publisher(Odometry,p['output_topic'],100)
        self.create_subscription(Odometry,p['input_topic'],self.on_odom,100)
        self.create_subscription(Bool,'/fw_vig_fusion/reset',self.on_reset,10)
        self.get_logger().info(f'UKF-only VIO selection {p["frequency_hz"]} Hz; passthrough={self.gate.passthrough}; original messages untouched')

    def on_reset(self,msg):
        if msg.data:self.gate.reset();self.last_frame=None

    def on_odom(self,msg):
        self.received+=1
        frame=(msg.header.frame_id,msg.child_frame_id)
        if self.last_frame is not None and frame!=self.last_frame:self.gate.reset()
        self.last_frame=frame
        stamp=msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
        if self.gate.accept(stamp):
            self.pub.publish(msg) # No reconstruction/deepcopy, no mutation of any field.
            self.forwarded+=1


def main():
    rclpy.init();node=VioThrottle()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
