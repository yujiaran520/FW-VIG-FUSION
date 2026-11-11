"""Template correspondences with explicit independent-inlier and geometry gates."""
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np


@dataclass
class Options:
    detector: str = 'akaze'
    hamming_backend: str = 'cpu'
    akaze_threshold: float = 0.001
    sift_contrast_threshold: float = 0.02
    max_features: int = 12000
    query_scale: float = 1.0
    clahe_clip_limit: float = 0.0
    ratio_threshold: float = 0.75
    min_inliers: int = 20
    min_inlier_ratio: float = 0.3
    ransac_threshold_px: float = 3.0
    min_inlier_coverage: float = 0.08
    max_jacobian_condition: float = 2.5
    max_center_extrapolation_ratio: float = 0.15
    expected_scale: float = 0.0
    scale_tolerance_factor: float = 1.8

    def validate(self):
        numeric = [v for v in vars(self).values() if isinstance(v, (int, float))]
        if not all(math.isfinite(v) for v in numeric): raise ValueError('Matcher options must be finite')
        if self.detector not in ('akaze', 'rootsift'): raise ValueError('detector must be akaze or rootsift')
        if self.hamming_backend not in ('cpu','cuda'):raise ValueError('hamming_backend must be cpu or cuda')
        if self.detector!='akaze' and self.hamming_backend!='cpu':raise ValueError('CUDA Hamming only supports AKAZE binary descriptors')
        if not 0 < self.query_scale <= 1 or not 0 < self.ratio_threshold < 1:
            raise ValueError('Invalid query scale or ratio threshold')
        if (self.akaze_threshold <= 0 or self.sift_contrast_threshold <= 0 or self.max_features < 20 or
                self.min_inliers < 8 or not 0 < self.min_inlier_ratio <= 1 or self.ransac_threshold_px <= 0 or
                not 0 <= self.min_inlier_coverage <= 1 or self.max_jacobian_condition < 1 or
                not 0 <= self.max_center_extrapolation_ratio <= 1 or self.expected_scale < 0 or
                self.scale_tolerance_factor <= 1 or self.clahe_clip_limit < 0):
            raise ValueError('Invalid classical matcher settings')


@dataclass
class Features:
    points: np.ndarray
    descriptors: np.ndarray
    shape: tuple


def geometry_check(H, source_inliers, target_inliers, shape, probe, options):
    """Reject collapsed/folded/extrapolated homographies, not just low inlier counts."""
    h, w = shape
    if H is None or not np.isfinite(H).all(): return 'nonfinite_homography', {}
    corners = np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    test = np.vstack([corners, probe])
    homogeneous = np.column_stack([test, np.ones(5)]) @ H.T
    denominator = homogeneous[:, 2]
    if (np.min(np.abs(denominator)) <= 1e-9 or
            not (np.all(denominator > 0) or np.all(denominator < 0))):
        return 'projective_horizon', {}
    warped = homogeneous[:, :2] / denominator[:, None]
    polygon = warped[:4].astype(np.float32)
    if not np.isfinite(warped).all() or not cv2.isContourConvex(polygon): return 'folded_footprint', {}
    signed_area = cv2.contourArea(polygon, oriented=True)
    if signed_area <= 1e-6: return 'reflected_or_collapsed_footprint', {}
    x, y = probe
    d = H[2, 0]*x + H[2, 1]*y + H[2, 2]
    u, v = warped[4]
    jacobian = np.array([[H[0, 0]-u*H[2, 0], H[0, 1]-u*H[2, 1]],
                         [H[1, 0]-v*H[2, 0], H[1, 1]-v*H[2, 1]]]) / d
    singular = np.linalg.svd(jacobian, compute_uv=False)
    condition = float(singular[0] / max(singular[-1], 1e-12))
    scale = float(math.sqrt(max(np.linalg.det(jacobian), 0)))
    details = {'jacobian_condition': condition, 'native_pixel_scale': scale,
               'footprint_area_px': float(signed_area), 'ref_centre': warped[4].tolist()}
    if scale <= 1e-6 or condition > options.max_jacobian_condition:
        return 'degenerate_jacobian', details
    if options.expected_scale and not options.expected_scale/options.scale_tolerance_factor <= scale <= options.expected_scale*options.scale_tolerance_factor:
        return 'implausible_scale', details
    hull = cv2.convexHull(np.asarray(source_inliers, dtype=np.float32))
    coverage = float(cv2.contourArea(hull) / (h*w))
    margin = float(cv2.pointPolygonTest(hull, (float(x), float(y)), True))
    predicted = cv2.perspectiveTransform(np.float64(source_inliers).reshape(1, -1, 2), H)[0]
    residual = np.linalg.norm(predicted-target_inliers, axis=1)
    details.update(inlier_coverage=coverage, center_support_margin_px=margin,
                   reprojection_rms_px=float(np.sqrt(np.mean(residual**2))),
                   reprojection_mean_px=float(np.mean(residual)))
    if details['reprojection_rms_px'] > options.ransac_threshold_px:
        return 'excessive_reprojection_error', details
    if coverage < options.min_inlier_coverage: return 'clustered_inliers', details
    if margin < -options.max_center_extrapolation_ratio*math.hypot(w, h): return 'unsupported_center', details
    return None, details


class ClassicalMatcher:
    def __init__(self, options):
        options.validate()
        self.options = options
        self.detector = (cv2.AKAZE_create(threshold=options.akaze_threshold) if options.detector == 'akaze' else
                         cv2.SIFT_create(nfeatures=options.max_features, contrastThreshold=options.sift_contrast_threshold))
        self.clahe = cv2.createCLAHE(clipLimit=options.clahe_clip_limit, tileGridSize=(8, 8)) if options.clahe_clip_limit else None
        self.reference = None
        self.global_matcher = None
        # Opt-in GUI trace only; never used in acceptance decisions or ROS messages.
        self.capture_debug = False
        self.last_debug = None
        self.capture_model = False
        self.last_model = None

    def spawn_local(self, options):
        return ClassicalMatcher(options)

    def extract(self, gray, query=False):
        if gray.dtype != np.uint8 or gray.ndim != 2: raise ValueError('Matcher requires uint8 grayscale')
        h, w = gray.shape
        image = self.clahe.apply(gray) if self.clahe else gray
        if query and self.options.query_scale != 1:
            image = cv2.resize(image, (max(8, round(w*self.options.query_scale)), max(8, round(h*self.options.query_scale))), interpolation=cv2.INTER_AREA)
        keypoints, descriptors = self.detector.detectAndCompute(image,None)
        if descriptors is None: return Features(np.empty((0, 2)), None, gray.shape)
        if len(keypoints) > self.options.max_features:
            keep = sorted(range(len(keypoints)), key=lambda i: keypoints[i].response, reverse=True)[:self.options.max_features]
            keypoints = [keypoints[i] for i in keep]
            descriptors = descriptors[keep]
        points = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float64)
        # cv::resize maps pixel centres; undo the actual rounded dimensions, not nominal scale.
        points = (points + .5) * [w/image.shape[1], h/image.shape[0]] - .5
        if self.options.detector == 'rootsift':
            descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-9)).astype(np.float32)
        return Features(points, descriptors, gray.shape)

    def _matcher(self, descriptors):
        if self.options.detector=='akaze' and self.options.hamming_backend=='cuda':
            from fw_vps.acceleration import CudaHamming
            return CudaHamming(descriptors)
        if self.options.detector == 'rootsift':
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=128))
        else: matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matcher.add([descriptors]); matcher.train()
        return matcher

    def prepare(self, image):
        self.reference = self.extract(image)
        if len(self.reference.points) < self.options.min_inliers: raise ValueError('Reference has too few features')
        self.global_matcher = self._matcher(self.reference.descriptors)

    def _estimate(self, query, indices, ratio):
        if len(indices) < self.options.min_inliers: return {'result': 'too_few_reference_features'}
        matcher = self.global_matcher if len(indices) == len(self.reference.points) else self._matcher(self.reference.descriptors[indices])
        pairs = matcher.knnMatch(query.descriptors,k=2)
        margins = {pair[0].queryIdx: float(np.clip(1.-pair[0].distance/max(pair[1].distance,1e-9),0.,1.))
                   for pair in pairs if len(pair)==2}
        good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < ratio*n.distance]
        # Multiple query features cannot count the same reference point repeatedly.
        unique = {}
        for match in sorted(good, key=lambda m: m.distance): unique.setdefault(match.trainIdx, match)
        good = list(unique.values())
        details = {'matches': len(good), 'reference_features': len(indices), 'inliers': 0}
        if len(good) < 8:
            if self.capture_debug:
                details['_candidate_source'] = np.array([query.points[m.queryIdx] for m in good]).reshape(-1, 2)
                details['_candidate_target'] = np.array([self.reference.points[indices[m.trainIdx]] for m in good]).reshape(-1, 2)
                details['_inlier_mask'] = np.zeros(len(good), dtype=bool)
            return dict(details, result='too_few_matches')
        a = np.array([query.points[m.queryIdx] for m in good])
        b = np.array([self.reference.points[indices[m.trainIdx]] for m in good])
        H, mask = cv2.findHomography(a,b,cv2.USAC_MAGSAC,self.options.ransac_threshold_px,
                        maxIters=5000,confidence=.995)
        if self.capture_debug:
            details.update(_candidate_source=a, _candidate_target=b,
                           _inlier_mask=mask.ravel().astype(bool) if mask is not None else np.zeros(len(a), dtype=bool))
        if H is None or mask is None: return dict(details, result='homography_failed')
        mask = mask.ravel().astype(bool)
        details.update(H=H, source=a[mask], target=b[mask], inliers=int(mask.sum()), inlier_ratio=float(mask.mean()))
        details['inlier_descriptor_margin_mean'] = float(np.mean([margins[m.queryIdx] for m,flag in zip(good,mask) if flag])) if mask.any() else 0.
        return details

    def match(self, image, probe=None):
        start = time.monotonic()
        self.last_debug = None
        self.last_model = None
        query = self.extract(image, query=True)
        options = self.options
        indices = np.arange(len(self.reference.points))
        details = {'query_features': len(query.points), 'search_mode': 'template'}
        if query.descriptors is None or len(query.points) < 8:
            details.update(result='no_features', processing_ms=(time.monotonic()-start)*1000)
            return details
        probe = [image.shape[1]/2., image.shape[0]/2.] if probe is None else probe
        proposal = self._estimate(query, indices, options.ratio_threshold)
        if self.capture_debug: self.last_debug = proposal
        if self.capture_model: self.last_model = proposal
        details.update({key: value for key, value in proposal.items()
                        if key not in ('H', 'source', 'target') and not key.startswith('_')})
        if proposal.get('inliers', 0) < options.min_inliers:
            details['result'] = 'too_few_inliers' if 'H' in proposal else proposal.get('result', 'too_few_matches')
        elif proposal['inlier_ratio'] < options.min_inlier_ratio: details['result'] = 'low_inlier_ratio'
        else:
            error, geometry = geometry_check(proposal['H'],proposal['source'],proposal['target'],image.shape,probe,options)
            details.update(geometry)
            details['result'] = error or 'accepted_ground_point'
        details['processing_ms'] = (time.monotonic()-start)*1000
        return details
