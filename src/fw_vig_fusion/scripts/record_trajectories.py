#!/usr/bin/env python3
"""Record estimator outputs only; no GNSS subscription and no config/token copy."""
import csv
import json
from pathlib import Path
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String


class Recorder(Node):
    def __init__(self):
        super().__init__('fw_trajectory_recorder')
        defaults = {'directory': '', 'raw_topic': '/odometry', 'vio_topic': '/odometry/vio',
                    'ukf_vio_topic': '/odometry/vio_ukf',
                    'ground_topic': '/odometry/vps_ground', 'vps_topic': '/odometry/vps',
                    'fused_topic': '/fused/odometry'}
        for name, value in defaults.items(): self.declare_parameter(name, value)
        directory = Path(self.get_parameter('directory').value).expanduser().resolve()
        if not self.get_parameter('directory').value:
            raise ValueError('A recording directory must be specified')
        directory.mkdir(parents=True, exist_ok=True)
        self.handles = []
        self.writers = {}
        fields = ['stamp_ns', 'receipt_ros_s', 'receipt_wall_ns', 'frame', 'child_frame',
                  'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'cov_xx', 'cov_xy', 'cov_yy']
        for name in ('raw', 'vio', 'ukf_vio', 'ground', 'vps', 'fused'):
            stream = (directory / f'{name}.csv').open('x', newline='')
            self.handles.append(stream)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            self.writers[name] = writer
            self.create_subscription(Odometry, self.get_parameter(f'{name}_topic').value,
                lambda message, key=name: self.odom(key, message), 200)
        self.events = (directory / 'alignment.jsonl').open('x')
        self.handles.append(self.events)
        self.diagnostics = (directory / 'diagnostics.jsonl').open('x')
        self.handles.append(self.diagnostics)
        for source in ('vps', 'geometry', 'ukf'):
            self.create_subscription(String, f'/fw_vig_fusion/{source}_diagnostics',
                lambda message, label=source: self.diagnostic(label, message), 500)
        self.create_subscription(String, '/fw_vig_fusion/alignment', self.event,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.flush()
        self.create_timer(1.0, self.flush)
        self.declare_parameter('ready', True)
        self.get_logger().info(f'Trajectory recording ready: {directory}')

    def odom(self, name, msg):
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
        row = dict(zip(('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz'),
                       (p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z)))
        row.update(stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
                   receipt_ros_s=self.get_clock().now().nanoseconds/1e9,
                   receipt_wall_ns=time.time_ns(), frame=msg.header.frame_id,
                   child_frame=msg.child_frame_id, cov_xx=msg.pose.covariance[0],
                   cov_xy=msg.pose.covariance[1], cov_yy=msg.pose.covariance[7])
        self.writers[name].writerow(row)

    def event(self, msg):
        try: data = json.loads(msg.data)
        except ValueError: return
        # Only known diagnostic fields; never record an arbitrary master configuration.
        allowed = {'state', 'geometry_enabled', 'mode', 'height_hypothesis_m', 'stamp',
                   'yaw_deg', 'tx', 'ty', 'yaw_std_deg', 'inliers', 'pairs', 'rms_m', 'scale_ratio_diagnostic'}
        self.events.write(json.dumps({key: value for key, value in data.items() if key in allowed})+'\n')

    def flush(self):
        for stream in self.handles: stream.flush()

    def diagnostic(self, source, msg):
        try: data = json.loads(msg.data)
        except ValueError: return
        allowed = {'result', 'stamp', 'processing_ms', 'receipt_minus_image_s',
                   'matches', 'inliers', 'measurement_type', 'queue_size',
                    'query_features', 'reference_features', 'search_mode',
                    'inlier_ratio', 'jacobian_condition', 'native_pixel_scale',
                   'footprint_area_px', 'ref_centre', 'inlier_coverage', 'center_support_margin_px',
                   'reprojection_rms_px', 'image_age_at_start_s', 'confirmations', 'consecutive_failures'}
        allowed.update({'reprojection_mean_px','inlier_descriptor_margin_mean','search_strategy','kernel_used',
            'kernel_center','kernel_polygon','kernel_size_px','kernel_angle_deg',
            'kernel_footprint_fill','rotation_methods_deg','position_variance_m2','kernel_provisional'})
        allowed.update({'alignment_attempts','single_frame_result','searched_candidates','observed_spatial_ambiguity',
            'uniqueness_scope','anchor_committed_before_frame','search_cursor','budget_ms','budget_overrun',
            'reference_cache_hits','reference_cache_misses','query_cache_hits','query_cache_misses'})
        self.diagnostics.write(json.dumps({'source': source,
            **{key: value for key, value in data.items() if key in allowed}})+'\n')

    def close(self):
        for stream in self.handles: stream.close()


def main():
    rclpy.init()
    node = Recorder()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__': main()
