#!/usr/bin/env python3
"""Fit VIO-to-map SE(2) and convert VPS ground points to horizontal IMU fixes.

Research goal 2: compensate with VIO attitude at the image acquisition epoch.
This is ground-ray geometry; there is no image deblurring or online height state.
"""
import bisect
import copy
import json
import math
from collections import deque

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import Bool, String

from fw_vig_fusion.alignment import rotate_xy, rotate_covariance
from fw_vig_fusion.geometry import (footprint_offset, robust_alignment, rotation2,
                                      quaternion_matrix, slerp)


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class VioAdapter(Node):
    def __init__(self):
        super().__init__('fw_vio_adapter')
        defaults = {'raw_topic': '/odometry', 'vps_topic': '/odometry/vps',
                    'corrected_vps_topic': '/odometry/vps_corrected', 'output_topic': '/odometry/vio',
                    'map_frame': 'map', 'mode': 'fixed', 'yaw_deg': 0.0,
                    'max_sync_error_s': 0.15, 'history_seconds': 20.0,
                    'position_variance_m2': 25.0, 'velocity_variance_m2_s2': 0.25,
                    'geometry_enabled': False, 'height_mode': 'constant_cruise',
                    'height_m': 60.0, 'height_sigma_m': 10.0, 'attitude_sigma_deg': 1.0,
                    'max_off_nadir_deg': 25.0, 'cruise_start_unix_s': 0.0, 'cruise_end_unix_s': 1e20,
                    'camera_matrix': [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                    'body_T_cam': np.eye(4).reshape(-1).tolist(), 'probe_pixel': [0., 0.],
                    'min_pairs': 12, 'min_baseline_m': 20.0, 'inlier_threshold_m': 4.0,
                    'max_rms_m': 3.0, 'max_yaw_std_deg': 10.0, 'max_pairs': 80,
                    'max_calibration_seconds': 60.0, 'scale_ratio_min': 0.7, 'scale_ratio_max': 1.3}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.p = {key: self.get_parameter(key).value for key in defaults}
        for key in ('max_sync_error_s', 'history_seconds', 'position_variance_m2',
                    'velocity_variance_m2_s2', 'height_m', 'height_sigma_m', 'attitude_sigma_deg',
                    'min_baseline_m', 'inlier_threshold_m', 'max_rms_m', 'max_yaw_std_deg',
                    'max_calibration_seconds'):
            if not math.isfinite(self.p[key]) or self.p[key] <= 0:
                raise ValueError(f'{key} must be positive and finite')
        if (self.p['mode'] not in ('fixed', 'auto_motion') or not math.isfinite(self.p['yaw_deg']) or
                self.p['height_mode'] != 'constant_cruise' or
                not 0 < self.p['max_off_nadir_deg'] < 80 or
                not 2 <= self.p['min_pairs'] <= self.p['max_pairs'] <= 500 or
                not 0 < self.p['scale_ratio_min'] <= 1 <= self.p['scale_ratio_max']):
            raise ValueError('Invalid geometry/alignment parameters')
        self.K = np.array(self.p['camera_matrix']).reshape(3, 3)
        self.T = np.array(self.p['body_T_cam']).reshape(4, 4)
        if not np.isfinite(self.K).all() or not np.isfinite(self.T).all() or abs(np.linalg.det(self.K)) < 1e-9:
            raise ValueError('Invalid camera geometry')
        if self.p['geometry_enabled'] and self.p['vps_topic'] == self.p['corrected_vps_topic']:
            raise ValueError('Raw ground and corrected IMU position topics must differ')
        self.history = deque(maxlen=20000)
        self.pending = deque()  # At most 200 fixes waiting for a VIO pose.
        self.samples = deque(maxlen=self.p['max_pairs'])
        self.fit = None
        self.raw_frame = None
        self.last_ground_stamp = -1.0
        self.pub = self.create_publisher(Odometry, self.p['output_topic'], 50)
        self.vps_pub = self.create_publisher(Odometry, self.p['corrected_vps_topic'], 20) if self.p['geometry_enabled'] else None
        self.reset_pub = self.create_publisher(Bool, '/fw_vig_fusion/reset', 10)
        self.diagnostics_pub = self.create_publisher(String, '/fw_vig_fusion/geometry_diagnostics', 50)
        self.status_pub = self.create_publisher(String, '/fw_vig_fusion/alignment',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry, self.p['raw_topic'], self.on_vio, 100)
        self.create_subscription(Odometry, self.p['vps_topic'], self.on_vps, 20)
        self.create_subscription(Bool, '/fw_vins/restart', self.on_restart, 10)
        self.status('waiting', stamp=0.0)
        self.get_logger().info(f'Alignment {self.p["mode"]}; GNSS is not an input; no map observations before lock')

    def status(self, state, **fields):
        message = {'state': state, 'geometry_enabled': self.p['geometry_enabled'],
                   'mode': self.p['mode'], 'height_hypothesis_m': self.p['height_m']}
        message.update(fields)
        self.status_pub.publish(String(data=json.dumps(message)))

    def reset(self):
        self.history.clear()
        self.pending.clear()
        self.samples.clear()
        self.fit = self.raw_frame = None
        self.last_ground_stamp = -1.0
        self.reset_pub.publish(Bool(data=True))
        self.status('reset', stamp=0.0)

    def diagnose(self, result, stamp):
        self.diagnostics_pub.publish(String(data=json.dumps({'result': result, 'stamp': stamp})))

    def on_restart(self, msg):
        if msg.data:
            self.reset()

    def in_cruise(self, stamp):
        return not self.p['geometry_enabled'] or self.p['cruise_start_unix_s'] <= stamp <= self.p['cruise_end_unix_s']

    def pose_at(self, stamp):
        if not self.history:
            return None
        times = [item[0] for item in self.history]
        i = bisect.bisect_left(times, stamp)
        tolerance = self.p['max_sync_error_s']
        if i < len(times) and times[i] == stamp:
            msg = self.history[i][1]
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            return np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])
        if i == 0 or i == len(times):
            t, msg = self.history[0] if i == 0 else self.history[-1]
            if abs(t - stamp) > tolerance:
                return None
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            return np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])
        ta, a = self.history[i-1]
        tb, b = self.history[i]
        if tb - ta > 2*tolerance:
            return None
        weight = (stamp-ta)/(tb-ta)
        pa, pb = a.pose.pose.position, b.pose.pose.position
        qa, qb = a.pose.pose.orientation, b.pose.pose.orientation
        p = (1-weight)*np.array([pa.x, pa.y, pa.z]) + weight*np.array([pb.x, pb.y, pb.z])
        q = slerp([qa.x, qa.y, qa.z, qa.w], [qb.x, qb.y, qb.z, qb.w], weight)
        return p, q

    def on_vps(self, msg):
        stamp = stamp_seconds(msg.header.stamp)
        if msg.header.frame_id != self.p['map_frame'] or not self.in_cruise(stamp) or stamp <= self.last_ground_stamp:
            return
        covariance = np.array(msg.pose.covariance).reshape(6, 6)[:2, :2]
        if (not np.isfinite([msg.pose.pose.position.x, msg.pose.pose.position.y]).all() or
                not np.isfinite(covariance).all() or
                not np.allclose(covariance, covariance.T) or np.linalg.eigvalsh(covariance).min() <= 0):
            return
        if len(self.pending) >= 200:
            self.pending.popleft()
        self.pending.append(copy.deepcopy(msg))
        self.pending = deque(sorted(self.pending, key=lambda item: stamp_seconds(item.header.stamp)))
        self.drain()

    def drain(self):
        while self.pending and self.history:
            msg = self.pending[0]
            stamp = stamp_seconds(msg.header.stamp)
            if stamp > self.history[-1][0]:
                break  # Wait for a bracketing VIO pose; never substitute an arbitrary latest pose.
            self.pending.popleft()
            if stamp <= self.last_ground_stamp:
                continue
            pose = self.pose_at(stamp)
            if pose is None:
                self.diagnose('no_acquisition_pose', stamp)
                continue
            self.last_ground_stamp = stamp
            p, q = pose
            try:
                if self.p['geometry_enabled']:
                    offset, height_jacobian = footprint_offset(q, self.K, self.T, self.p['probe_pixel'],
                        self.p['height_m'], self.p['max_off_nadir_deg'])
                else:
                    offset, height_jacobian = np.zeros(2), np.zeros(2)
            except ValueError as error:
                self.diagnose('ray_geometry_rejected', stamp)
                self.get_logger().warn(str(error), throttle_duration_sec=3.0)
                continue
            ground = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
            if self.fit is None:
                # Before lock, compare VIO-predicted and matched ground points;
                # fitting body positions to image footprints would bias SE(2).
                self.samples.append((stamp, p[:2]+offset, ground))
                while self.samples and stamp-self.samples[0][0] > self.p['max_calibration_seconds']:
                    self.samples.popleft()
                if self.p['mode'] == 'fixed':
                    yaw = math.radians(self.p['yaw_deg'])
                    self.fit = {'yaw': yaw, 'offset': ground-rotation2(yaw)@(p[:2]+offset),
                                'yaw_std_rad': 0.0, 'inliers': 1, 'pairs': 1, 'rms_m': 0.0,
                                'scale_ratio_diagnostic': 1.0}
                else:
                    self.fit = robust_alignment([item[1] for item in self.samples], [item[2] for item in self.samples],
                        **{key: self.p[key] for key in ('min_pairs', 'min_baseline_m', 'inlier_threshold_m',
                           'max_rms_m', 'max_yaw_std_deg', 'scale_ratio_min', 'scale_ratio_max')})
                if self.fit is None:
                    self.diagnose('waiting_for_alignment', stamp)
                    self.status('calibrating', stamp=stamp, pairs=len(self.samples))
                    continue
                self.fit['lock_stamp'] = stamp
                self.status('locked', stamp=stamp, yaw_deg=math.degrees(self.fit['yaw']),
                    tx=float(self.fit['offset'][0]), ty=float(self.fit['offset'][1]),
                    yaw_std_deg=math.degrees(self.fit['yaw_std_rad']),
                    inliers=self.fit['inliers'], pairs=self.fit['pairs'], rms_m=self.fit['rms_m'],
                    scale_ratio_diagnostic=self.fit['scale_ratio_diagnostic'])
                self.get_logger().info(f'Frozen VIO/VPS alignment: yaw={math.degrees(self.fit["yaw"]):.2f} deg, '
                                       f'inliers={self.fit["inliers"]}; no GNSS used')
            if self.vps_pub is not None:
                # The fit and ground observations are in map axes; the ray
                # offset starts in VIO axes and must be rotated before subtraction.
                R = rotation2(self.fit['yaw'])
                correction = R @ offset
                out = copy.deepcopy(msg)
                out.pose.pose.position.x = float(ground[0]-correction[0])
                out.pose.pose.position.y = float(ground[1]-correction[1])
                out.pose.pose.position.z = 0.0
                out.header.frame_id = out.child_frame_id = self.p['map_frame']
                base = np.array(out.pose.covariance).reshape(6, 6)
                extra = np.outer(height_jacobian, height_jacobian)*self.p['height_sigma_m']**2
                attitude_error = self.p['height_m']*(1+height_jacobian@height_jacobian)*math.radians(self.p['attitude_sigma_deg'])
                extra += np.eye(2)*attitude_error**2
                yaw_jacobian = np.array([-correction[1], correction[0]])
                yaw_variance = max(self.fit['yaw_std_rad'], math.radians(1.0))**2
                base[:2, :2] += R @ extra @ R.T + np.outer(yaw_jacobian, yaw_jacobian)*yaw_variance
                out.pose.covariance = base.reshape(-1).tolist()
                self.vps_pub.publish(out)
                self.diagnose('accepted_body_position', stamp)

    def on_vio(self, msg):
        stamp = stamp_seconds(msg.header.stamp)
        p, v, q = msg.pose.pose.position, msg.twist.twist.linear, msg.pose.pose.orientation
        if not np.isfinite([p.x, p.y, p.z, v.x, v.y, v.z, q.x, q.y, q.z, q.w]).all():
            return
        try:
            quaternion_matrix([q.x, q.y, q.z, q.w])
        except ValueError:
            return
        if self.history and stamp < self.history[-1][0]:
            if self.history[-1][0]-stamp < 1.0:
                return
            self.reset()
        if self.raw_frame is not None and self.raw_frame != msg.header.frame_id:
            self.reset()
        self.raw_frame = msg.header.frame_id
        if msg.child_frame_id and msg.child_frame_id != msg.header.frame_id:
            self.get_logger().error('VIO twist must be in world axes', throttle_duration_sec=3.0)
            return
        if self.history and stamp == self.history[-1][0]:
            return
        self.history.append((stamp, copy.deepcopy(msg)))
        while self.history and stamp-self.history[0][0] > self.p['history_seconds']:
            self.history.popleft()
        self.drain()
        if self.fit is None or not self.in_cruise(stamp):
            return
        yaw = self.fit['yaw']
        out = copy.deepcopy(msg)
        xy = rotation2(yaw) @ [p.x, p.y] + self.fit['offset']
        out.pose.pose.position.x, out.pose.pose.position.y = map(float, xy)
        out.twist.twist.linear.x, out.twist.twist.linear.y = rotate_xy(v.x, v.y, yaw)
        out.twist.twist.angular.x, out.twist.twist.angular.y = rotate_xy(msg.twist.twist.angular.x, msg.twist.twist.angular.y, yaw)
        s, c = math.sin(yaw/2), math.cos(yaw/2)
        out.pose.pose.orientation.x, out.pose.pose.orientation.y = c*q.x-s*q.y, s*q.x+c*q.y
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = c*q.z+s*q.w, c*q.w-s*q.z
        for field, fallback in (('pose', self.p['position_variance_m2']), ('twist', self.p['velocity_variance_m2_s2'])):
            covariance = list(getattr(out, field).covariance)
            if not np.isfinite(covariance).all() or covariance[0] <= 0 or covariance[7] <= 0:
                covariance = [0.0]*36
                for index in (0, 7, 14): covariance[index] = fallback
                for index in (21, 28, 35): covariance[index] = 1e6
            getattr(out, field).covariance = rotate_covariance(covariance, yaw)
        out.header.frame_id = out.child_frame_id = self.p['map_frame']
        self.pub.publish(out)


def main():
    rclpy.init()
    node = VioAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
