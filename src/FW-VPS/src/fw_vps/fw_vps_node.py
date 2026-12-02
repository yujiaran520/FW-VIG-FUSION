#!/usr/bin/env python3
"""Shared VPS search/gates with classical or ONNX CUDA correspondences.

Research goal 2: publish a map ground point, retaining the image stamp for
downstream attitude/lever-arm compensation. Match gates do not screen blur.
Research goal 3: schedule the latest frame only; candidates share feature caches.
"""
import json
import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import String, Bool

from fw_map.georeference import ProjectedMap
from fw_vps.matching import ClassicalMatcher, Options
from fw_vps.kernel import KernelOptions
from fw_vps.alignment import (ALIGNMENT_METHOD,AlignmentOptions,AlignmentStrategy,
                              ExposureConfirmation,cache_matcher,validate_alignment_parameters)
from fw_map.map_provider import validate_local_map
from fw_vps.prediction import PredictionOptions, VinsPrediction


class FwVpsNode(Node):
    def __init__(self):
        super().__init__('fw_vps_node')
        defaults = dict(camera_topic='/camera/image_raw', camera_compressed=False,
            active_start_unix_s=0.0, active_end_unix_s=1e20, ref_tile_path='',
            match_interval_ms=1000.0, roi_size=0, origin_override=False,
            origin_easting=0.0, origin_northing=0.0, output_frame='map',
            position_covariance_xy=2.0,ground_sample_distance_m=0.0, confirmation_frames=2,
            max_confirmation_gap_s=3.0, max_ground_speed_m_s=15.0, position_jump_slack_m=10.0,
            opencv_threads=0,matching_backend='classical')
        from fw_vps.onnx_matching import OnnxOptions, OnnxMatcher
        defaults.update(asdict(OnnxOptions()))
        defaults.update({key: value for key, value in asdict(Options()).items() if key != 'expected_scale'})
        defaults.update(asdict(KernelOptions()))
        defaults.update({'alignment_'+key:value for key,value in asdict(AlignmentOptions()).items()})
        defaults.update({'prediction_'+key:value for key,value in asdict(PredictionOptions()).items()})
        defaults.update(prediction_camera_matrix=np.eye(3).reshape(-1).tolist(),
                        prediction_body_T_cam=np.eye(4).reshape(-1).tolist(),
                        prediction_probe_pixel=[0., 0.], prediction_height_m=60.)
        validate_alignment_parameters(self._parameter_overrides)
        for key, value in defaults.items(): self.declare_parameter(key, value)
        self.p = {key: self.get_parameter(key).value for key in defaults}
        if self.p['opencv_threads']<0:raise ValueError('opencv_threads must be >=0 (0 preserves library default)')
        if self.p['opencv_threads']>0:cv2.setNumThreads(self.p['opencv_threads'])
        numeric = [value for value in self.p.values() if isinstance(value, (int, float))]
        if (not all(math.isfinite(value) for value in numeric) or self.p['match_interval_ms'] <= 0 or
                self.p['roi_size'] != 0 and self.p['roi_size'] < 8 or
                self.p['position_covariance_xy'] <= 0 or self.p['ground_sample_distance_m'] < 0 or
                self.p['confirmation_frames'] < 2 or self.p['max_confirmation_gap_s'] <= 0 or
                self.p['max_ground_speed_m_s'] <= 0 or self.p['position_jump_slack_m'] < 0 or
                self.p['active_end_unix_s'] < self.p['active_start_unix_s'] or self.p['query_scale']!=1.):
            raise ValueError('Invalid VPS runtime parameters')
        validate_local_map(self.p['ref_tile_path'])
        self._map = ProjectedMap(self.p['ref_tile_path'], self.p['origin_override'],
                                  self.p['origin_easting'], self.p['origin_northing'])
        stat=Path(self.p['ref_tile_path']).stat()
        self._reference_version=(stat.st_size,stat.st_mtime_ns)
        gt = self._map.transform
        self.map_sampling_m = math.sqrt(abs(gt[1]*gt[5]-gt[2]*gt[4]))
        options = {key: self.p[key] for key in asdict(Options()) if key != 'expected_scale'}
        options['expected_scale'] = self.p['ground_sample_distance_m'] / self.map_sampling_m
        if self.p['matching_backend'] == 'classical':
            self.matcher = ClassicalMatcher(Options(**options))
            if self.p['hamming_backend']=='cuda':
                from fw_vps.acceleration import library
                library()  # Explicit dependency check; never replace requested CUDA with CPU.
        elif self.p['matching_backend'] == 'onnx':
            self.matcher = OnnxMatcher(Options(**options), OnnxOptions(**{
                key: self.p[key] for key in asdict(OnnxOptions())}))
        else: raise ValueError('matching_backend must be classical or onnx')
        gray=cv2.cvtColor(self._map.read_bgr(), cv2.COLOR_BGR2GRAY)
        paths=[self.p['ref_tile_path']]
        if self.p['matching_backend']=='onnx':
            paths.extend([self.p['onnx_superpoint_path'],self.p['onnx_lightglue_path']])
        identity=tuple(hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths)
        self._validate_reference()
        self.matcher=cache_matcher(self.matcher,identity)
        kernel_options=KernelOptions(**{key:self.p[key] for key in asdict(KernelOptions())})
        alignment_options=AlignmentOptions(**{key:self.p['alignment_'+key] for key in asdict(AlignmentOptions())})
        prediction_options=PredictionOptions(**{key:self.p['prediction_'+key] for key in asdict(PredictionOptions())})
        prediction_options.validate()
        if prediction_options.enabled and prediction_options.frame_id != self.p['output_frame']:
            raise ValueError('VINS prediction requires the VPS map frame')
        if (prediction_options.enabled and self.resolve_topic_name(prediction_options.topic) ==
                self.resolve_topic_name('~/fix/odometry')):
            raise ValueError('VINS prediction cannot subscribe to the VPS own output')
        self.prediction = None
        if prediction_options.enabled:
            self.prediction = VinsPrediction(prediction_options, [[gt[1], gt[2]], [gt[4], gt[5]]],
                self.p['prediction_camera_matrix'], self.p['prediction_body_T_cam'],
                self.p['prediction_probe_pixel'], self.p['prediction_height_m'])
        self.alignment=AlignmentStrategy(self.matcher,gray,kernel_options,alignment_options,self.prediction)
        if self.prediction is not None:
            self.create_subscription(Odometry,prediction_options.topic,self._prediction_cb,100)
        self.confirmation=ExposureConfirmation(gray.shape,self.map_sampling_m,self.p['confirmation_frames'],
            max_gap_s=self.p['max_confirmation_gap_s'],max_speed_m_s=self.p['max_ground_speed_m_s'],
            position_slack_m=self.p['position_jump_slack_m'],max_rotation_change_deg=self.p['kernel_max_rotation_change_deg'])
        self._bridge = CvBridge()
        self._latest_frame = self._latest_stamp = self._processed_stamp = None
        self.create_subscription(Bool,'/fw_vig_fusion/reset',self._reset_cb,10)
        self._measurement_variance=self.p['position_covariance_xy']
        self.match_observer = None  # Optional GUI hook; default headless path has no rendering cost.
        self._fix_pub = self.create_publisher(PointStamped, '~/fix/local_xy', 10)
        self._odom_pub = self.create_publisher(Odometry, '~/fix/odometry', 10)
        self._diagnostics = self.create_publisher(String, '/fw_vig_fusion/vps_diagnostics', 50)
        self._img_sub = self.create_subscription(CompressedImage if self.p['camera_compressed'] else Image,
            self.p['camera_topic'], self._image_cb, QoSPresetProfiles.SENSOR_DATA.value)
        self._timer = self.create_timer(self.p['match_interval_ms']/1000., self._match_cb)
        label = 'SuperPoint/LightGlue ONNX Runtime CUDA' if self.p['matching_backend']=='onnx' else f'CPU {self.p["detector"]}'
        self.get_logger().info(f'{label}: {ALIGNMENT_METHOD}, map {self._map.width}x{self._map.height}, '
            f'interval={self.p["match_interval_ms"]}ms; unconfirmed hypotheses are never published')

    def _validate_reference(self):
        validate_local_map(self.p['ref_tile_path'])
        stat=Path(self.p['ref_tile_path']).stat()
        if (stat.st_size,stat.st_mtime_ns)!=self._reference_version:
            raise ValueError('Reference map changed during VPS session; restart explicitly')

    def _prediction_cb(self, msg):
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
        self.prediction.add(msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,
            [p.x,p.y,p.z],[q.x,q.y,q.z,q.w],[v.x,v.y,v.z],msg.header.frame_id,msg.child_frame_id,
            velocity_variance=max(msg.twist.covariance[0],msg.twist.covariance[7]),
            position_variance=max(msg.pose.covariance[0],msg.pose.covariance[7]))

    def _reset_search(self):
        self.alignment.reset()
        self.confirmation.reset()
        if self.prediction is not None:
            self.prediction.reset()

    def _reset_cb(self, msg):
        if msg.data:
            # Do not pair a pre-reset exposure or anchor with the new VIO segment.
            self._reset_search()
            self._latest_frame = self._latest_stamp = None

    def _image_cb(self, msg):
        try:
            frame = (self._bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='mono8') if isinstance(msg, CompressedImage)
                     else self._bridge.imgmsg_to_cv2(msg, desired_encoding='mono8'))
            self._latest_frame, self._latest_stamp = frame, msg.header.stamp
        except Exception as error:
            self.get_logger().warn(f'Image decoding failed: {error}', throttle_duration_sec=5.0)

    def _match_cb(self):
        if self._latest_frame is None: return
        stamp = self._latest_stamp
        epoch = stamp.sec+stamp.nanosec*1e-9
        key = (stamp.sec, stamp.nanosec)
        if not self.p['active_start_unix_s'] <= epoch <= self.p['active_end_unix_s'] or key == self._processed_stamp: return
        if self._processed_stamp is not None and key < self._processed_stamp:
            self._reset_search()
        self._processed_stamp = key
        start = time.monotonic()
        image_age_at_start = self.get_clock().now().nanoseconds*1e-9-epoch
        frame = self._latest_frame
        h, w = frame.shape
        size = self.p['roi_size']
        if size:
            # Symmetric/clamped crop, including odd-size/smaller images; centre is explicit below.
            rw, rh = min(size,w), min(size,h)
            x0, y0 = (w-rw)//2, (h-rh)//2
            frame = frame[y0:y0+rh, x0:x0+rw]
        else: x0 = y0 = 0
        # For odd/clamped crops, the full-image centre may differ from the crop centre.
        probe = (w/2.-x0, h/2.-y0)
        self._validate_reference()
        try:
            details=self.alignment.match(frame,epoch,probe)
        except cv2.error:
            details = {'result': 'opencv_match_error'}
        details['single_frame_result']=details['result']
        details=self.confirmation.apply(details,epoch)
        if details['result'] == 'accepted_ground_point':
            col, row = details['ref_centre']
            try: x, y = self._map.local_xy(col, row)
            except ValueError:
                details['result'] = 'outside_reference';self.confirmation.reset()
            else:
                self._validate_reference()  # No publication after expiry or a changed cache.
                self._measurement_variance=self.p['position_covariance_xy']/max(.1,details['inlier_ratio'])
                self._publish(x, y, stamp)
                self.get_logger().info(f'Fix: {details["inliers"]} unique inliers; '
                    f'x={x:.2f} y={y:.2f}m; alignment={ALIGNMENT_METHOD}', throttle_duration_sec=1.0)
        self.alignment.observe_outcome(details,epoch)
        details.update(stamp=epoch, matching_backend=self.p['matching_backend'], processing_ms=(time.monotonic()-start)*1000,
             receipt_minus_image_s=image_age_at_start, image_age_at_start_s=image_age_at_start,
             search_strategy=ALIGNMENT_METHOD,confirmations=self.confirmation.count,consecutive_failures=self.alignment.failures,
             reference_cache_hits=self.matcher.reference_cache.hits,reference_cache_misses=self.matcher.reference_cache.misses,
             query_cache_hits=self.matcher.query_cache.hits,query_cache_misses=self.matcher.query_cache.misses)
        # Start-age and steady-clock compute cost are separate. ROS /clock can be stale during a long callback.
        self._diagnostics.publish(String(data=json.dumps(details)))
        if self.match_observer is not None:
            self.match_observer(frame, probe, details, self.matcher.last_debug)

    def _publish(self, x, y, stamp):
        frame = self.p['output_frame']
        variance = self._measurement_variance
        pt = PointStamped()
        pt.header.stamp, pt.header.frame_id = stamp, frame
        pt.point.x, pt.point.y = float(x), float(y)
        self._fix_pub.publish(pt)
        odom = Odometry()
        odom.header = pt.header
        odom.child_frame_id = frame
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(x), float(y)
        odom.pose.pose.orientation.w = 1.0
        odom.pose.covariance[0] = odom.pose.covariance[7] = variance
        for index in (14,21,28,35): odom.pose.covariance[index] = 9999.
        self._odom_pub.publish(odom)


def main(args=None):
    rclpy.init(args=args)
    node = FwVpsNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__': main()
