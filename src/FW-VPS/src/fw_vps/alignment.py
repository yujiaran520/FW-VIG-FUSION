"""Sole VPS alignment: bounded orientation/scale search with exact feature caches.

Classical or ONNX correspondences pass the shared local AND native geometry gates.
Unconfirmed hints steer search only. A caller must confirm independent exposures
before observe_outcome may commit a position/rotation anchor.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import time

import numpy as np

from fw_vps.kernel import ImageKernel, wrap_angle
from fw_vps.onnx_matching import OnnxMatcher
from fw_vps.matching import ClassicalMatcher


ALIGNMENT_METHOD='orientation_scale_cache'


def validate_alignment_parameters(parameters):
    """Reject retired switches rather than silently selecting a different pipeline."""
    retired={'search_strategy','quality_weighting','search_window_px','global_recovery_failures',
             'tracking_timeout_s','local_refine_margin_px','kernel_bootstrap_mode',
             'kernel_rotation_compensation','kernel_visual_velocity_fallback','kernel_global_fallback',
             'kernel_velocity_topic','kernel_recovery_failures','kernel_ratio_threshold'}
    invalid={key for key in parameters if key in retired or key.startswith(
        ('recovery_','coarse_','kernel_prediction_'))}
    if invalid:raise ValueError('VPS uses only orientation/scale/cache alignment; remove retired parameters: '+', '.join(sorted(invalid)))


class FeatureCache:
    """LRU bounds feature arrays, not the loaded map or inference workspace."""
    def __init__(self, identity, max_entries=64, max_bytes=96*1024*1024):
        if not identity or max_entries < 1 or max_bytes < 1:
            raise ValueError('Invalid feature cache bounds/identity')
        self.identity = identity
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.items = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def get(self, key, create):
        key = (self.identity, key)
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key][0]
        self.misses += 1
        value = create()
        size = value.points.nbytes + (0 if value.descriptors is None else value.descriptors.nbytes)
        if size <= self.max_bytes:
            while self.items and (len(self.items) >= self.max_entries or self.bytes+size > self.max_bytes):
                _, (_, old_size) = self.items.popitem(last=False)
                self.bytes -= old_size
            self.items[key] = (value, size)
            self.bytes += size
        return value


class CachedOnnxMatcher(OnnxMatcher):
    def __init__(self, options, onnx_options, runner, reference_cache, query_cache):
        super().__init__(options, onnx_options, runner)
        self.reference_cache, self.query_cache = reference_cache, query_cache
        self.context = ()
        self.exposure = None

    def spawn_local(self, options):
        return CachedOnnxMatcher(options, self.onnx_options, self.runner,
                                 self.reference_cache, self.query_cache)

    def extract(self, gray, query=False):
        if gray.dtype != np.uint8 or gray.ndim != 2:
            raise ValueError('Matcher requires uint8 grayscale')
        cache = self.query_cache if query else self.reference_cache
        key = (query, self.exposure if query else self.context, gray.shape,
               hashlib.sha256(np.ascontiguousarray(gray).tobytes()).hexdigest(),
                self.options.clahe_clip_limit, self.options.query_scale if query else 1.,
                self.onnx_options.onnx_max_edge, self.onnx_options.onnx_max_keypoints,
                self.onnx_options.onnx_keypoint_selection, self.onnx_options.onnx_selection_pool_size,
                self.onnx_options.onnx_grid_rows, self.onnx_options.onnx_grid_cols)
        return cache.get(key, lambda: super(CachedOnnxMatcher, self).extract(gray, query))


class CachedClassicalMatcher(ClassicalMatcher):
    """Cache exact AKAZE/RootSIFT features, never rotated/resized descriptors."""
    def __init__(self, options, reference_cache, query_cache):
        super().__init__(options)
        self.reference_cache,self.query_cache=reference_cache,query_cache
        self.context=()
        self.exposure=None

    def spawn_local(self, options):
        return CachedClassicalMatcher(options,self.reference_cache,self.query_cache)

    def extract(self, gray, query=False):
        if gray.dtype!=np.uint8 or gray.ndim!=2:
            raise ValueError('Matcher requires uint8 grayscale')
        o=self.options
        key=(query,self.exposure if query else self.context,gray.shape,
             hashlib.sha256(np.ascontiguousarray(gray).tobytes()).hexdigest(),
             o.detector,o.akaze_threshold,o.sift_contrast_threshold,o.max_features,
             o.clahe_clip_limit,o.query_scale if query else 1.)
        cache=self.query_cache if query else self.reference_cache
        return cache.get(key,lambda:super(CachedClassicalMatcher,self).extract(gray,query))


def cache_matcher(base, identity):
    reference,query=FeatureCache(identity),FeatureCache(identity,max_entries=2,max_bytes=4*1024*1024)
    if isinstance(base,OnnxMatcher):
        cached=CachedOnnxMatcher(base.options,base.onnx_options,base.runner,reference,query)
    else:
        cached=CachedClassicalMatcher(base.options,reference,query)
    cached.reference,cached.global_matcher=base.reference,base.global_matcher
    return cached


@dataclass
class AlignmentOptions:
    budget_ms: float = 900.
    max_attempts: int = 3
    ambiguity_radius_px: float = 30.
    initial_cost_ms: float = 250.
    audit_interval_s: float = 5.
    fast_min_confirmed: int = 3
    fast_inliers: int = 30
    fast_inlier_ratio: float = .5
    fast_coverage: float = .15
    fast_reprojection_px: float = 2.
    fast_displacement_fraction: float = .15
    fast_rotation_deg: float = 5.
    fast_max_age_s: float = 2.5
    tile_step_fraction: float = .125
    tile_angle_deg: float = 5.

    def validate(self):
        if (type(self.max_attempts) is not int or self.max_attempts < 1 or
                not all(math.isfinite(x) and x > 0 for x in
                        (self.budget_ms, self.ambiguity_radius_px, self.initial_cost_ms,
                         self.audit_interval_s, self.fast_reprojection_px, self.fast_rotation_deg,
                         self.tile_angle_deg, self.fast_max_age_s)) or
                type(self.fast_min_confirmed) is not int or self.fast_min_confirmed < 2 or
                type(self.fast_inliers) is not int or self.fast_inliers < 20 or
                not .3 <= self.fast_inlier_ratio <= 1 or not .08 <= self.fast_coverage <= 1 or
                not 0 < self.fast_displacement_fraction <= .5 or
                not 0 < self.tile_step_fraction <= .25 or not self.tile_angle_deg <= 15):
            raise ValueError('Invalid alignment budget/ambiguity options')


class AlignmentStrategy(ImageKernel):
    def __init__(self, base, reference_gray, options, alignment_options, prediction=None):
        alignment_options.validate()
        if not isinstance(base,(CachedOnnxMatcher,CachedClassicalMatcher)):
            raise ValueError('Alignment requires an exact feature cache')
        self.alignment_options = alignment_options
        self.prediction = prediction
        super().__init__(base, reference_gray, options)

    def reset(self):
        super().reset()
        self.cursor = 0
        self.hint = None
        self.cost_ms = self.alignment_options.initial_cost_ms
        self.last_epoch = None
        self.last_audit_epoch = None
        self.confirmed_streak = 0
        self.last_lightglue_confirmed_epoch = None

    def _reference_tile(self, centre, angle, size, image):
        """Select an overlapping fixed-grid template, not approximated descriptors.

        The selected template is actually warped/extracted at its declared pose;
        exact pixel+model cache keys and native-map geometry remain authoritative.
        Fall back to the requested pose if snapping would cross a map boundary.
        """
        from fw_vps.kernel import kernel_transform, transform_points
        step = size*self.alignment_options.tile_step_fraction
        snapped = np.round(np.asarray(centre)/step)*step
        angle_step = math.radians(self.alignment_options.tile_angle_deg)
        snapped_angle = float(round(angle/angle_step)*angle_step)
        h, w = image.shape
        ow = self.options.kernel_output_width or w
        oh = max(8, round(h*ow/w))
        transform = kernel_transform(snapped, snapped_angle, size, ow, oh)
        corners = transform_points([[0, 0], [ow-1, 0], [ow-1, oh-1], [0, oh-1]], transform)
        if (np.any(corners < 0) or np.any(corners[:, 0] >= self.gray.shape[1]) or
                np.any(corners[:, 1] >= self.gray.shape[0])):
            return np.asarray(centre), angle, False
        return snapped, snapped_angle, True

    def _strong_tracking_candidate(self, result, rotation):
        """Additional fast-path gates; never replace the ordinary quality gates."""
        o = self.alignment_options
        required = ('inliers', 'inlier_ratio', 'inlier_coverage', 'reprojection_rms_px', 'ref_centre')
        if self.anchor is None or rotation is None or any(k not in result for k in required):
            return False
        values = [result[k] for k in required[:-1]]
        point = np.asarray(result['ref_centre'])
        if not np.isfinite(values).all() or point.shape != (2,) or not np.isfinite(point).all():
            return False
        return bool(result['inliers'] >= max(o.fast_inliers, self.base.options.min_inliers) and
            result['inlier_ratio'] >= max(o.fast_inlier_ratio, self.base.options.min_inlier_ratio) and
            result['inlier_coverage'] >= max(o.fast_coverage, self.base.options.min_inlier_coverage) and
            result['reprojection_rms_px'] <= min(o.fast_reprojection_px, self.base.options.ransac_threshold_px) and
            np.linalg.norm(point-self.anchor) <= self.active_size*o.fast_displacement_fraction and
            abs(wrap_angle(rotation-self.angle)) <= math.radians(o.fast_rotation_deg))

    def _match_kernel(self, image, probe, centre, angle, size):
        self.local.context = (tuple(map(float, centre)), float(angle), int(size),
                              self.options.kernel_output_width or image.shape[1], image.shape)
        return super()._match_kernel(image, probe, centre, angle, size)

    def match(self, image, epoch, probe):
        if not math.isfinite(epoch):
            raise ValueError('Invalid acquisition epoch')
        if self.last_epoch is not None and epoch <= self.last_epoch:
            raise ValueError('Alignment requires strictly increasing independent exposures')
        if self.anchor_epoch is not None and (epoch-self.anchor_epoch > self.options.kernel_timeout_s or
                                              self.failures >= self.options.kernel_reset_failures):
            self.reset()
        self.last_epoch = epoch
        self.pending = None
        self.local.exposure = epoch
        start = time.monotonic()
        accepted, attempts, best = [], [], None
        anchored = self.anchor is not None
        phase = 'tracking' if anchored and self.failures == 0 else ('recovery' if anchored else 'acquisition')
        audit_due = (self.last_audit_epoch is None or
                     epoch-self.last_audit_epoch >= self.alignment_options.audit_interval_s)
        fast_eligible = bool(phase == 'tracking' and not audit_due and
                             self.confirmed_streak >= self.alignment_options.fast_min_confirmed and
                             epoch-self.anchor_epoch <= self.alignment_options.fast_max_age_s)
        fast_used = False
        prediction_fast_used = False
        prediction = (self.prediction.predict(epoch, self.anchor_epoch, self.anchor, self.angle)
                      if self.prediction is not None else {'valid': False, 'reason': 'disabled'})
        guided = bool(prediction['valid'] and not audit_due)
        tracking_options = self.base.onnx_options if isinstance(self.base, CachedOnnxMatcher) else None
        tracking_enabled = bool(tracking_options is not None and tracking_options.onnx_tracking_enabled)
        lg_age = None if self.last_lightglue_confirmed_epoch is None else epoch-self.last_lightglue_confirmed_epoch
        lightweight_eligible = bool(tracking_enabled and fast_eligible and not guided and lg_age is not None and
                                    0 < lg_age < tracking_options.onnx_tracking_refresh_s)
        lightweight = dict(enabled=tracking_enabled, eligible=lightweight_eligible, attempted=False,
                           used=False, fallback=False, ms=0., last_confirmed_lightglue_age_s=lg_age,
                           reason='eligible' if lightweight_eligible else
                           'disabled' if not tracking_enabled else 'audit_due' if audit_due else
                           'lightglue_refresh_due' if lg_age is None or lg_age >= tracking_options.onnx_tracking_refresh_s else
                           'not_stable_tracking')
        hint = self.hint if self.hint is not None and 0 < epoch-self.hint['epoch'] <= 3. else None
        self.hint = None
        for index in range(self.alignment_options.max_attempts):
            elapsed = (time.monotonic()-start)*1000
            if elapsed >= self.alignment_options.budget_ms or index and elapsed+self.cost_ms > self.alignment_options.budget_ms:
                break
            if guided and index == 0:
                centre, angle = prediction['centre'], prediction['angle']
                footprint = image.shape[1]*self.base.options.expected_scale
                size = min(self.active_size, max(32, math.ceil(footprint+2*prediction['radius_px'])))
                stage = 'vins_predicted_region'
            elif anchored or hint is not None:
                centre = self.anchor if anchored else hint['point']
                local_index = index-1 if guided else index
                angle = (self.angle if anchored else hint['angle']) + math.radians((0., -15., 15.)[local_index % 3])
                size = self.active_size if anchored else hint['size']
                stage = 'confirmed_local' if anchored else 'unconfirmed_search_hint'
            else:
                scales = (1., .8, 1.25)
                centre = [(self.gray.shape[1]-1)/2., (self.gray.shape[0]-1)/2.]
                angle = math.radians((self.cursor % 8)*45.)
                size = round(self.options.kernel_size_px*scales[(self.cursor//8) % len(scales)])
                self.cursor += 1
                stage = 'cold_orientation_then_scale'
            requested_centre, requested_angle = np.asarray(centre).copy(), angle
            tiled = False
            if anchored or hint is not None:
                centre, angle, tiled = self._reference_tile(centre, angle, size, image)
            t = time.monotonic()
            self.base.last_model = self.base.last_debug = None
            if index == 0 and lightweight_eligible:
                lightweight['attempted'] = True
                self.local.lightweight_matching = True
                try:
                    trial = self._match_kernel(image, probe, centre, angle, size)
                    trial_rotation = None
                    if trial['result'] == 'accepted_ground_point':
                        trial_rotation, methods, error = self._rotation(self.base.last_model, image.shape, probe)
                        trial['rotation_methods_deg'] = {k: math.degrees(v) for k, v in methods.items()}
                        if error:
                            trial['result'] = error
                    strong = bool(trial['result'] == 'accepted_ground_point' and
                                  self._strong_tracking_candidate(trial, trial_rotation))
                finally:
                    self.local.lightweight_matching = False
                lightweight.update(ms=(time.monotonic()-t)*1000, result=trial['result'],
                                   inliers=trial.get('inliers', 0), used=strong, fallback=not strong,
                                   reason='strong_direct_map_match' if strong else
                                   'weak_tracking_candidate' if trial['result'] == 'accepted_ground_point' else trial['result'])
                if strong:
                    result = trial
                    rotation = trial_rotation
                    result.update(kernel_used=True, kernel_provisional=False)
                    model, debug = self.base.last_model, self.base.last_debug
                    accepted.append((result, model, debug, rotation))
                    best = (result, model, debug)
                    fast_used = True
                    cost = (time.monotonic()-t)*1000
                    attempts.append(dict(stage='lightweight_confirmed_local', angle_deg=math.degrees(angle),
                        size_px=size, result=result['result'], inliers=result.get('inliers', 0),
                        ref_centre=result.get('ref_centre'), ms=cost, reference_tile=tiled,
                        requested_centre=requested_centre.tolist(), actual_centre=np.asarray(centre).tolist(),
                        requested_angle_deg=math.degrees(requested_angle)))
                    break
                # Retry the SAME real template with LightGlue in this exposure.
                # Failed NN evidence is never a candidate, hint, or committed model.
                self.base.last_model = self.base.last_debug = None
            result = self._match_kernel(image, probe, centre, angle, size)
            rotation = None
            result.update(kernel_used=True, kernel_provisional=not anchored)
            model, debug = self.base.last_model, self.base.last_debug
            if result['result'] == 'accepted_ground_point':
                rotation, methods, error = self._rotation(model, image.shape, probe)
                result['rotation_methods_deg'] = {k: math.degrees(v) for k, v in methods.items()}
                if error:
                    result['result'] = error
                elif (guided and index == 0 and np.linalg.norm(np.asarray(result['ref_centre'])-
                        prediction['centre']) > prediction['radius_px']):
                    result['result'] = 'vins_prior_inconsistent'
                else:
                    accepted.append((result, model, debug, rotation))
            cost = (time.monotonic()-t)*1000
            self.cost_ms = max(cost, .8*self.cost_ms)
            attempts.append(dict(stage=stage, angle_deg=math.degrees(angle), size_px=size,
                                  result=result['result'], inliers=result.get('inliers', 0),
                                  ref_centre=result.get('ref_centre'), ms=cost, reference_tile=tiled,
                                  requested_centre=requested_centre.tolist(),
                                  actual_centre=np.asarray(centre).tolist(),
                                  requested_angle_deg=math.degrees(requested_angle)))
            bundle = (result, model, debug)
            if best is None or result.get('inliers', 0) > best[0].get('inliers', 0):
                best = bundle
            if index == 0 and result['result'] == 'accepted_ground_point':
                if guided and phase == 'tracking' and self.confirmed_streak >= 2:
                    # Same full image/map quality gates plus an independent healthy
                    # motion prior; dual-exposure confirmation still follows outside.
                    prediction_fast_used = fast_used = True
                    break
                if fast_eligible and self._strong_tracking_candidate(result, rotation):
                    fast_used = True
                    break
        if best is None:
            best = ({'result': 'search_budget_exhausted'}, None, None)
        result, model, debug = best
        ambiguous = any(np.linalg.norm(np.asarray(a[0]['ref_centre'])-b[0]['ref_centre']) >
                        self.alignment_options.ambiguity_radius_px for i, a in enumerate(accepted) for b in accepted[i+1:])
        if accepted:
            result, model, debug, rotation = max(accepted, key=lambda x: x[0]['inliers'])
            result = dict(result)
            if ambiguous:
                result['result'] = 'ambiguous_search_candidates'
            else:
                self.pending = dict(epoch=epoch, angle=rotation, point=result['ref_centre'],
                                    fill=result.get('kernel_footprint_fill', 0.))
                # Not an anchor. The caller still has to confirm another acquisition.
                self.hint = dict(epoch=epoch, point=result['ref_centre'], angle=rotation,
                                  size=result['kernel_size_px'])
        if len(attempts) >= 2:
            self.last_audit_epoch = epoch
        self.base.last_model, self.base.last_debug = model, debug
        cost = (time.monotonic()-start)*1000
        result.update(search_strategy=ALIGNMENT_METHOD, alignment_attempts=attempts,
                      searched_candidates=len(accepted), observed_spatial_ambiguity=ambiguous,
                      uniqueness_scope='searched hypotheses only; NOT global uniqueness',
                       anchor_committed_before_frame=anchored, search_cursor=self.cursor,
                       scheduling_phase=phase, fast_tracking_used=fast_used,
                       audit_due=audit_due, ambiguity_audit_performed=len(attempts) >= 2,
                       confirmed_streak_before_frame=self.confirmed_streak,
                       vins_prediction=prediction, vins_prediction_applied=guided,
                       vins_prediction_fast_used=prediction_fast_used,
                       vins_prior_original_size_px=self.active_size if guided else None,
                        vins_prior_region_size_px=attempts[0]['size_px'] if guided and attempts else None,
                       lightweight_tracking=lightweight,
                      budget_ms=self.alignment_options.budget_ms, budget_overrun=cost > self.alignment_options.budget_ms,
                      processing_ms=cost)
        return result

    def observe_outcome(self, result, epoch):
        if result['result'] == 'accepted_ground_point' and result.get('matching_backend') == 'onnx':
            self.last_lightglue_confirmed_epoch = epoch
        elif result['result'] not in ('accepted_ground_point', 'awaiting_confirmation'):
            # Includes outer confirmation rejection: next exposure must use LG.
            self.last_lightglue_confirmed_epoch = None
        if result['result'] == 'accepted_ground_point':
            self.confirmed_streak += 1
        else:
            self.confirmed_streak = 0
        if result['result'] not in ('accepted_ground_point', 'awaiting_confirmation'):
            self.hint = None
        if result['result'] == 'accepted_ground_point' and self.pending is not None and self.pending['epoch'] == epoch:
            self.active_size = result['kernel_size_px']
        super().observe_outcome(result, epoch)


class ExposureConfirmation:
    """Shared consecutive-exposure, position and rotation confirmation gates.

    The caller publishes confirmed candidates after map validation. Consistency
    between exposures alone cannot prove the geographic match is correct.
    """
    def __init__(self, map_shape, sampling_m, frames=2, *, max_gap_s=3., max_speed_m_s=15.,
                 position_slack_m=10., max_rotation_change_deg=30.):
        if not math.isfinite(sampling_m) or sampling_m <= 0 or type(frames) is not int or frames < 2:
            raise ValueError('Invalid confirmation options')
        self.map_shape, self.sampling_m, self.frames = map_shape, sampling_m, frames
        if (not all(math.isfinite(v) for v in (max_gap_s,max_speed_m_s,position_slack_m,max_rotation_change_deg)) or
                max_gap_s<=0 or max_speed_m_s<=0 or position_slack_m<0 or not 0<max_rotation_change_deg<=180):
            raise ValueError('Invalid confirmation limits')
        self.max_gap_s,self.max_speed_m_s=max_gap_s,max_speed_m_s
        self.position_slack_m,self.max_rotation_change_deg=position_slack_m,max_rotation_change_deg
        self.reset()

    def reset(self):
        self.previous = None
        self.count = 0

    def apply(self, result, epoch):
        if not math.isfinite(epoch):raise ValueError('Invalid confirmation epoch')
        result = dict(result)
        if result['result'] != 'accepted_ground_point':
            self.previous, self.count = None, 0
            return result
        point = np.asarray(result['ref_centre'], dtype=float)
        h, w = self.map_shape
        if point.shape != (2,) or not np.isfinite(point).all() or not (0 <= point[0] < w and 0 <= point[1] < h):
            self.previous, self.count = None, 0
            result['result'] = 'outside_reference'
            return result
        angle = result.get('rotation_methods_deg', {}).get('fused')
        if angle is None or not math.isfinite(angle):
            self.reset();result['result']='invalid_rotation'
            return result
        if self.previous is None:
            self.count = 1
        else:
            old_epoch, old_point, old_angle = self.previous
            dt = epoch-old_epoch
            if dt <= 0 or np.linalg.norm(point-old_point)*self.sampling_m > self.max_speed_m_s*dt+self.position_slack_m:
                self.previous, self.count = None, 0
                result['result'] = 'position_jump_rejected'
                return result
            if angle is not None and old_angle is not None and abs(wrap_angle(math.radians(angle-old_angle))) > math.radians(self.max_rotation_change_deg):
                self.previous, self.count = None, 0
                result['result'] = 'confirmation_rotation_jump_rejected'
                return result
            self.count = self.count+1 if dt <= self.max_gap_s else 1
        self.previous = (epoch, point.copy(), angle)
        result['confirmations'] = self.count
        if self.count < self.frames:
            result['result'] = 'awaiting_confirmation'
        return result
