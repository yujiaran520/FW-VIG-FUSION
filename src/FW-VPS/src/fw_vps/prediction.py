"""Optional causal map-frame VINS displacement prior; never a localization fix.

No GNSS, truth, map fitting, or feedback to VINS/UKF. Unavailable/unhealthy input
returns a reason and the caller uses its ordinary VPS search unchanged.
"""
from collections import deque
from dataclasses import dataclass, asdict
import math

import numpy as np


@dataclass
class PredictionOptions:
    enabled: bool = False
    topic: str = '/odometry/vio'
    frame_id: str = 'map'
    max_age_s: float = .35
    max_anchor_age_s: float = 3.
    max_sync_gap_s: float = .2
    history_s: float = 10.
    min_samples: int = 6
    max_speed_m_s: float = 15.
    max_acceleration_m_s2: float = 10.
    max_yaw_rate_deg_s: float = 90.
    max_position_variance_m2: float = 100.
    min_radius_m: float = 5.
    max_radius_m: float = 25.
    drift_m_s: float = .5
    sigma_multiplier: float = 3.
    cooldown_s: float = 2.

    def validate(self):
        if type(self.enabled) is not bool or not all(isinstance(v, str) and v.strip()
                for v in (self.topic, self.frame_id)):
            raise ValueError('Invalid VINS prediction switch/topic/frame')
        if type(self.min_samples) is not int or self.min_samples < 2:
            raise ValueError('VINS prediction needs at least two samples')
        values = [v for k, v in asdict(self).items() if k not in ('enabled', 'topic', 'frame_id', 'min_samples')]
        if (not all(math.isfinite(v) and v > 0 for v in values) or
                self.history_s <= self.max_anchor_age_s+self.max_age_s or
                self.min_radius_m > self.max_radius_m):
            raise ValueError('Invalid VINS prediction freshness/health/radius limits')


def prediction_settings(vps):
    """Canonical common prediction section; accept old flat protocols, not both."""
    if 'common' in vps:
        if not isinstance(vps['common'], dict):
            raise ValueError('vps.common must be a mapping')
        if 'prediction' in vps:
            raise ValueError('Use only vps.common.prediction, not duplicate vps.prediction')
        values = vps['common'].get('prediction', {})
    else:
        values = vps.get('prediction', {})
    if not isinstance(values, dict):
        raise ValueError('VPS prediction must be a mapping')
    return values


def prediction_parameters(vps, camera, height_m):
    """Master YAML -> explicit ROS parameters, same for either matcher backend."""
    values = dict(prediction_settings(vps))
    unknown = set(values)-set(asdict(PredictionOptions()))
    if unknown:
        raise ValueError('Unknown VINS prediction options: '+', '.join(sorted(unknown)))
    options = PredictionOptions(**values)
    options.validate()
    if options.enabled and options.frame_id != vps['frame_id']:
        raise ValueError('VINS prediction must use the VPS map frame')
    return dict({'prediction_'+k: v for k, v in asdict(options).items()},
        prediction_camera_matrix=camera['camera_matrix'], prediction_body_T_cam=camera['body_T_cam'],
        prediction_probe_pixel=camera['probe_pixel'], prediction_height_m=float(height_m))


def quaternion_matrix(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(q).all() or not .5 <= norm <= 1.5:
        raise ValueError('Invalid VINS quaternion')
    x, y, z, w = q/norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class VinsPrediction:
    def __init__(self, options, map_linear, camera_matrix, body_T_cam, probe_pixel, height_m):
        options.validate()
        self.options = options
        self.linear = np.asarray(map_linear, dtype=float).reshape(2, 2)
        self.K = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
        self.T = np.asarray(body_T_cam, dtype=float).reshape(4, 4)
        self.probe = np.asarray(probe_pixel, dtype=float)
        self.height = float(height_m)
        if (not all(np.isfinite(a).all() for a in (self.linear, self.K, self.T, self.probe)) or
                abs(np.linalg.det(self.linear)) < 1e-12 or abs(np.linalg.det(self.K)) < 1e-12 or
                not math.isfinite(self.height) or self.height <= 0):
            raise ValueError('Invalid VINS prediction map/camera geometry')
        self.inverse = np.linalg.inv(self.linear)
        self.history = deque(maxlen=4000)
        self.reset()

    def reset(self):
        self.history.clear()
        self.cooldown_until = -math.inf
        self.last_reason = 'no_vins_input'

    def _reject(self, reason, stamp):
        self.history.clear()
        self.last_reason = reason
        if math.isfinite(stamp):
            self.cooldown_until = stamp+self.options.cooldown_s
        return reason

    def add(self, stamp, position, quaternion, velocity, frame_id, child_frame_id='',
            velocity_variance=.25, position_variance=25.):
        if not self.options.enabled:
            return 'disabled'
        if not math.isfinite(stamp):
            return self._reject('invalid_vins_stamp', stamp)
        if frame_id != self.options.frame_id or child_frame_id not in ('', frame_id):
            return self._reject('vins_frame_mismatch', stamp)
        p, v, q = (np.asarray(a, dtype=float) for a in (position, velocity, quaternion))
        if p.shape != (3,) or v.shape != (3,) or not np.isfinite(np.r_[p, v]).all():
            return self._reject('nonfinite_vins', stamp)
        try:
            R = quaternion_matrix(q)
        except ValueError:
            return self._reject('invalid_vins_attitude', stamp)
        if (not math.isfinite(velocity_variance) or velocity_variance < 0 or
                not math.isfinite(position_variance) or not 0 < position_variance <= self.options.max_position_variance_m2):
            return self._reject('vins_covariance_rejected', stamp)
        if np.linalg.norm(v) > self.options.max_speed_m_s:
            return self._reject('vins_speed_rejected', stamp)
        yaw = math.atan2(R[1, 0], R[0, 0])
        if self.history:
            previous = self.history[-1]
            dt = stamp-previous['stamp']
            if dt == 0:
                return 'duplicate_vins_stamp'
            if dt < 0:
                return self._reject('vins_time_reset', stamp)
            if (np.linalg.norm(p-previous['p']) > self.options.max_speed_m_s*dt+.5 or
                    np.linalg.norm(v-previous['v']) > self.options.max_acceleration_m_s2*dt+.2):
                return self._reject('vins_motion_jump', stamp)
            delta = (yaw-previous['yaw']+math.pi) % (2*math.pi)-math.pi
            if abs(delta) > math.radians(self.options.max_yaw_rate_deg_s)*dt+.02:
                return self._reject('vins_yaw_jump', stamp)
        self.history.append(dict(stamp=stamp, p=p, q=q/np.linalg.norm(q), v=v,
                                 yaw=yaw, variance=velocity_variance))
        while self.history and stamp-self.history[0]['stamp'] > self.options.history_s:
            self.history.popleft()
        self.last_reason = 'ready'
        return 'accepted_vins_input'

    def _pose(self, stamp, now):
        # Never use acquisition data later than the camera exposure, even if received.
        rows = [r for r in self.history if r['stamp'] <= now]
        if not rows or stamp < rows[0]['stamp']:
            return None
        times = [r['stamp'] for r in rows]
        index = int(np.searchsorted(times, stamp))
        if index < len(rows) and abs(rows[index]['stamp']-stamp) < 1e-6:
            return dict(rows[index], age=0.)
        if index == len(rows):
            last = rows[-1]
            age = stamp-last['stamp']
            if age > self.options.max_age_s:
                return None
            return dict(last, p=last['p']+age*last['v'], age=age)
        a, b = rows[index-1], rows[index]
        gap = b['stamp']-a['stamp']
        if gap > self.options.max_sync_gap_s:
            return None
        weight = (stamp-a['stamp'])/gap
        q = b['q'] if a['q']@b['q'] >= 0 else -b['q']
        q = (1-weight)*a['q']+weight*q
        return dict(p=(1-weight)*a['p']+weight*b['p'], q=q/np.linalg.norm(q),
                    v=(1-weight)*a['v']+weight*b['v'], variance=max(a['variance'], b['variance']), age=0.)

    def _ground(self, pose):
        R = quaternion_matrix(pose['q'])
        ray = R@self.T[:3, :3]@np.linalg.solve(self.K, [*self.probe, 1.])
        lever = R@self.T[:3, 3]
        if -ray[2]/np.linalg.norm(ray) < math.cos(math.radians(25.)) or self.height+lever[2] <= 0:
            raise ValueError('VINS ray outside near-nadir envelope')
        return pose['p'][:2]+lever[:2]+(self.height+lever[2])*ray[:2]/-ray[2], R

    def predict(self, epoch, anchor_epoch, anchor_pixel, anchor_angle):
        if not self.options.enabled:
            return {'valid': False, 'reason': 'disabled'}
        if anchor_epoch is None or anchor_pixel is None:
            return {'valid': False, 'reason': 'waiting_for_vps_anchor'}
        if not 0 < epoch-anchor_epoch <= self.options.max_anchor_age_s:
            return {'valid': False, 'reason': 'vps_anchor_stale'}
        if epoch < self.cooldown_until:
            return {'valid': False, 'reason': 'vins_health_cooldown', 'last_input_reason': self.last_reason}
        if len([r for r in self.history if r['stamp'] <= epoch]) < self.options.min_samples:
            return {'valid': False, 'reason': 'insufficient_vins_history', 'last_input_reason': self.last_reason}
        current, old = self._pose(epoch, epoch), self._pose(anchor_epoch, epoch)
        if current is None or old is None:
            return {'valid': False, 'reason': 'vins_stale_or_sync_gap'}
        try:
            target, R = self._ground(current)
            source, R0 = self._ground(old)
        except ValueError:
            return {'valid': False, 'reason': 'vins_ray_geometry_rejected'}
        dt = epoch-anchor_epoch
        displacement = target-source
        if np.linalg.norm(displacement) > self.options.max_speed_m_s*dt+self.options.min_radius_m:
            return {'valid': False, 'reason': 'vins_ground_motion_rejected'}
        radius = (self.options.min_radius_m+self.options.drift_m_s*dt+
                  self.options.sigma_multiplier*math.sqrt(2*max(current['variance'], old['variance']))*dt+
                  self.options.max_speed_m_s*current['age'])
        if radius > self.options.max_radius_m:
            return {'valid': False, 'reason': 'vins_uncertainty_too_large'}
        heading, old_heading = self.inverse@R[:2, 0], self.inverse@R0[:2, 0]
        turn = math.atan2(heading[1], heading[0])-math.atan2(old_heading[1], old_heading[0])
        turn = (turn+math.pi) % (2*math.pi)-math.pi
        return dict(valid=True, reason='vins_displacement_prior',
            centre=(np.asarray(anchor_pixel)+self.inverse@displacement).tolist(), angle=anchor_angle+turn,
            radius_m=radius, radius_px=radius*float(np.linalg.norm(self.inverse, ord=2)),
            displacement_m=displacement.tolist(), age_s=current['age'], anchor_age_s=dt,
            uncertainty_interpretation='bounded engineering search radius, not certified covariance')
