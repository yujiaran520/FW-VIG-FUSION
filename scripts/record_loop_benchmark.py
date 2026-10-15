#!/usr/bin/env python3
"""Same lightweight input/output/CPU recorder in both loop conditions; no relay."""
import argparse
import csv
import json
from pathlib import Path
import time

import psutil
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu


def stamp(message):
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


class Recorder(Node):
    def __init__(self, directory, imu_topic, node_name='loop_benchmark_recorder', image_topic='/camera/infra1/image_rect_raw'):
        super().__init__(node_name)
        self.directory = directory
        self.files = []
        self.counts = {}
        self.images = {}
        self.writers = {}
        for name, header in (
            ('arrivals', ('stream', 'image_time', 'monotonic_s', 'relative_input_arrival_ms')),
            ('resources', ('monotonic_s', 'phase', 'estimator_cpu_pct', 'loop_cpu_pct', 'total_cpu_pct',
                           'estimator_rss_mib', 'loop_rss_mib', 'total_rss_mib', 'recorder_cpu_pct', 'bag_cpu_pct')),
        ):
            handle = (directory / (name+'.csv')).open('w', buffering=1024*1024)
            self.files.append(handle)
            writer = csv.writer(handle); writer.writerow(header); self.writers[name] = writer
        for name in ('local_online', 'corrected_online', 'keyframe_online'):
            handle = (directory / (name+'.csv')).open('w', buffering=1024*1024)
            self.files.append(handle); self.writers[name] = csv.writer(handle)
        qos = QoSProfile(depth=2000)
        self.subscriptions_kept = [
            self.create_subscription(Image, image_topic, self.image, qos),
            self.create_subscription(Imu, imu_topic, lambda m: self.arrival('imu', m), qos),
        ]
        for topic, name in (('/odometry', 'local_online'), ('/odometry_rect', 'corrected_online'),
                            ('/keyframe_pose', 'keyframe_online')):
            self.subscriptions_kept.append(self.create_subscription(Odometry, topic, lambda m, n=name: self.odometry(n, m), qos))
        self.processes = {}
        self.create_timer(1., self.resources)
        (directory / 'recorder_ready').write_text('ready\n')

    def arrival(self, name, message):
        self.counts[name] = self.counts.get(name, 0)+1
        now = time.monotonic(); timestamp = stamp(message)
        self.writers['arrivals'].writerow((name, f'{timestamp:.9f}', f'{now:.9f}', ''))
        return timestamp, now

    def image(self, message):
        timestamp, now = self.arrival('image', message)
        self.images[round(timestamp, 6)] = now

    def odometry(self, name, message):
        timestamp = stamp(message); now = time.monotonic()
        self.counts[name] = self.counts.get(name, 0)+1
        pos = message.pose.pose.position; q = message.pose.pose.orientation
        self.writers[name].writerow((f'{timestamp:.9f}', pos.x, pos.y, pos.z, q.w, q.x, q.y, q.z))
        arrival = self.images.get(round(timestamp, 6))
        latency = (now-arrival)*1000. if arrival is not None else ''
        self.writers['arrivals'].writerow((name, f'{timestamp:.9f}', f'{now:.9f}', latency))

    def sample(self, name, pid):
        if not pid: return 0., 0.
        try:
            key = (name, pid)
            if key not in self.processes:
                self.processes[key] = psutil.Process(pid)
                self.processes[key].cpu_percent(None)
                return '', self.processes[key].memory_info().rss/(1024*1024)
            p = self.processes[key]
            return p.cpu_percent(None), p.memory_info().rss/(1024*1024)
        except psutil.Error:
            return '', ''

    def resources(self):
        path = self.directory / 'processes.json'
        if not path.exists(): return
        state = json.loads(path.read_text())
        pairs = [self.sample(name, state.get(name)) for name in ('estimator', 'loop', 'recorder', 'bag')]
        total = lambda column: sum(pairs[k][column] for k in (0, 1)) if all(isinstance(pairs[k][column], (float, int)) for k in (0, 1)) else ''
        self.writers['resources'].writerow((time.monotonic(), state['phase'], pairs[0][0], pairs[1][0], total(0),
            pairs[0][1], pairs[1][1], total(1), pairs[2][0], pairs[3][0]))
        for handle in self.files: handle.flush()
        (self.directory / 'recorder_counts.json').write_text(json.dumps(self.counts, indent=2)+'\n')

    def close(self):
        for handle in self.files: handle.close()
        (self.directory / 'recorder_counts.json').write_text(json.dumps(self.counts, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path); parser.add_argument('imu_topic')
    parser.add_argument('--node-name',default='loop_benchmark_recorder')
    parser.add_argument('--image-topic',default='/camera/infra1/image_rect_raw')
    args = parser.parse_args(); rclpy.init()
    recorder = Recorder(args.directory, args.imu_topic,args.node_name,args.image_topic)
    try:
        rclpy.spin(recorder)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        recorder.close(); recorder.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__':
    main()
