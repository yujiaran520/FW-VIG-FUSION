#!/usr/bin/env python3
"""Independent read-only estimator/clock/diagnostic monitor for visualization."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

from fw_vps.trajectory_view import TrajectoryOverlay
from fw_map.georeference import ProjectedMap
from fw_map.map_provider import validate_local_map
from fw_vig_fusion.configuration import load_config


class ViewMonitor(Node):
    def __init__(self,cfg,directory,period):
        super().__init__('fw_view_monitor')
        validate_local_map(cfg['vps']['reference_image'])
        reference=ProjectedMap(cfg['vps']['reference_image'],cfg['vps']['origin_override'],cfg['vps']['origin_easting'],cfg['vps']['origin_northing'])
        e=cfg['experiment'];self.model=TrajectoryOverlay(e['bag_start_unix_s'],reference.origin,reference.transform)
        self.directory=directory;self.frame=cfg['vps']['frame_id'];self.raw_frame=None
        self.create_subscription(Clock,'/clock',lambda m:self.model.set_clock(m.clock.sec+m.clock.nanosec*1e-9),qos_profile_sensor_data)
        for key,topic in [('raw',cfg['vins']['odometry_topic']),('fused',cfg['ukf']['output_topic']),
                          ('ukf_input',cfg['vins']['ukf_input_topic']),('body',cfg['vps']['output_topic'])]:
            self.create_subscription(Odometry,topic,lambda m,k=key:self.odom(k,m),1000)
        self.create_subscription(String,'/fw_vig_fusion/alignment',self.alignment,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String,'/fw_vig_fusion/vps_diagnostics',self.diagnostic,100)
        self.create_timer(period,self.write)
        self.declare_parameter('ready',True);self.write()
        self.get_logger().info('只读可视化监视已就绪；不加载真值或发布定位输入')

    def alignment(self,msg):
        try:self.model.alignment_event(json.loads(msg.data))
        except (ValueError,TypeError):pass

    def diagnostic(self,msg):
        try:self.model.diagnostic(json.loads(msg.data),self.model.clock)
        except (ValueError,TypeError):pass

    def odom(self,key,msg):
        if key!='raw' and (msg.header.frame_id!=self.frame or msg.child_frame_id!=self.frame):return
        if key=='raw':
            if self.raw_frame is not None and msg.header.frame_id!=self.raw_frame:self.model.reset()
            self.raw_frame=msg.header.frame_id
        p=msg.pose.pose.position
        self.model.odom(key,msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,p.x,p.y,time.monotonic())

    def write(self):
        payload=self.model.snapshot(time.monotonic());payload['written_monotonic_s']=time.monotonic()
        target=self.directory/'view_overlay.json';temporary=self.directory/'view_overlay.tmp'
        temporary.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(target)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--period',type=float,required=True)
    a=p.parse_args()
    if not np.isfinite(a.period) or a.period<=0:raise ValueError('Invalid monitor period')
    cfg=load_config(a.config);rclpy.init(args=[]);node=ViewMonitor(cfg,a.directory,a.period)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.write();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
