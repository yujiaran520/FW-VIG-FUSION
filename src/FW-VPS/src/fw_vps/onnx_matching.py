"""SuperPoint/LightGlue via a synchronous C++ ONNX Runtime CUDA bridge.

Only extraction/correspondences differ. ClassicalMatcher.match supplies the same
MAGSAC, geometry gates and debug contract; the ROS node supplies time/confirmation.
Local kernel matchers share ONE runner, not extra GPU sessions or memory arenas.
"""
import ctypes
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

from fw_vps.matching import ClassicalMatcher, Features


@dataclass
class OnnxOptions:
    onnx_superpoint_path: str = ''
    onnx_lightglue_path: str = ''
    onnx_max_edge: int = 1024
    onnx_max_keypoints: int = 1024
    onnx_match_threshold: float = .5
    onnx_gpu_mem_limit_mb: int = 512
    onnx_min_keypoints: int = 256
    onnx_keypoint_selection: str = 'score'
    onnx_selection_pool_size: int = 1024
    onnx_grid_rows: int = 6
    onnx_grid_cols: int = 8
    onnx_tracking_enabled: bool = False
    onnx_tracking_refresh_s: float = 3.0
    onnx_tracking_ratio: float = .8
    onnx_tracking_min_similarity: float = .7

    def validate(self):
        for key in ('onnx_max_edge', 'onnx_max_keypoints', 'onnx_gpu_mem_limit_mb', 'onnx_min_keypoints',
                    'onnx_selection_pool_size', 'onnx_grid_rows', 'onnx_grid_cols'):
            value = getattr(self, key)
            if type(value) is not int: raise ValueError(f'{key} must be an integer')
        if (not 32 <= self.onnx_max_edge <= 2048 or not 20 <= self.onnx_max_keypoints <= 2048 or
                not 0 <= self.onnx_min_keypoints <= 2048 or not 16 <= self.onnx_gpu_mem_limit_mb <= 2048 or
                not np.isfinite(self.onnx_match_threshold) or not 0 <= self.onnx_match_threshold <= 1):
            raise ValueError('Invalid ONNX resource limits/threshold')
        if (self.onnx_keypoint_selection not in ('score', 'grid') or
                not 20 <= self.onnx_selection_pool_size <= 2048 or
                not 1 <= self.onnx_grid_rows <= 32 or not 1 <= self.onnx_grid_cols <= 32 or
                self.onnx_keypoint_selection == 'grid' and self.onnx_selection_pool_size < self.onnx_max_keypoints):
            raise ValueError('Invalid ONNX keypoint selection/grid/pool settings')
        if (type(self.onnx_tracking_enabled) is not bool or
                not np.isfinite(self.onnx_tracking_refresh_s) or not 0 < self.onnx_tracking_refresh_s <= 5 or
                not np.isfinite(self.onnx_tracking_ratio) or not 0 < self.onnx_tracking_ratio < 1 or
                not np.isfinite(self.onnx_tracking_min_similarity) or not 0 < self.onnx_tracking_min_similarity <= 1):
            raise ValueError('Invalid ONNX lightweight tracking settings')
        for name in ('onnx_superpoint_path', 'onnx_lightglue_path'):
            if not Path(getattr(self, name)).is_file(): raise ValueError(f'Missing ONNX model: {name}')


def library():
    from ament_index_python.packages import get_package_prefix
    lib = ctypes.CDLL(str(Path(get_package_prefix('fw_vps'))/'lib/libfw_vps_onnx.so'))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.fw_vps_onnx_error.restype = ctypes.c_char_p
    lib.fw_vps_onnx_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, integer, integer]
    lib.fw_vps_onnx_create.restype = ptr
    lib.fw_vps_onnx_destroy.argtypes = [ptr]
    lib.fw_vps_onnx_destroy.restype = None
    lib.fw_vps_onnx_extract.argtypes = [ptr, ptr, integer, integer, integer, ptr, ptr, ptr]
    lib.fw_vps_onnx_extract.restype = integer
    lib.fw_vps_onnx_match.argtypes = [ptr, ptr, ptr, integer, ptr, ptr, integer, integer, ptr, ptr]
    lib.fw_vps_onnx_match.restype = integer
    return lib


class OnnxRunner:
    def __init__(self, options):
        options.validate()
        self.options, self.lib = options, library()
        self.handle = self.lib.fw_vps_onnx_create(options.onnx_superpoint_path.encode(),
            options.onnx_lightglue_path.encode(), options.onnx_gpu_mem_limit_mb,
            options.onnx_min_keypoints)
        if not self.handle: raise RuntimeError(self.lib.fw_vps_onnx_error().decode())

    def extract(self, image):
        image = np.ascontiguousarray(image, dtype=np.float32)
        if (image.ndim != 2 or min(image.shape) < 8 or max(image.shape) > self.options.onnx_max_edge or
                not np.isfinite(image).all() or np.any(image < 0) or np.any(image > 1)):
            raise ValueError('Invalid normalized grayscale image')
        # Grid selection must see the full frozen candidate pool, not just a
        # pre-truncated top-512/768 set. The network itself is unchanged.
        n = (self.options.onnx_selection_pool_size if self.options.onnx_keypoint_selection == 'grid'
             else self.options.onnx_max_keypoints)
        points, scores, desc = np.empty((n, 2), np.float32), np.empty(n, np.float32), np.empty((n, 256), np.float32)
        count = self.lib.fw_vps_onnx_extract(self.handle, image.ctypes.data, *image.shape, n,
            points.ctypes.data, scores.ctypes.data, desc.ctypes.data)
        if count < 0: raise RuntimeError(self.lib.fw_vps_onnx_error().decode())
        if not np.isfinite(desc[:count]).all(): raise RuntimeError('Nonfinite ONNX descriptors')
        return points[:count].copy(), scores[:count].copy(), desc[:count].copy()

    def match(self, points0, desc0, points1, desc1):
        arrays = [np.ascontiguousarray(x, dtype=np.float32) for x in (points0, desc0, points1, desc1)]
        p0, d0, p1, d1 = arrays
        for p, d in ((p0, d0), (p1, d1)):
            if (p.shape != (len(p), 2) or d.shape != (len(p), 256) or
                    len(p) > self.options.onnx_max_keypoints or not np.isfinite(p).all() or not np.isfinite(d).all()):
                raise ValueError('Invalid LightGlue input arrays')
        capacity = min(len(p0), len(p1))
        pairs, scores = np.empty((capacity, 2), np.int64), np.empty(capacity, np.float32)
        count = self.lib.fw_vps_onnx_match(self.handle, p0.ctypes.data, d0.ctypes.data, len(p0),
            p1.ctypes.data, d1.ctypes.data, len(p1), capacity, pairs.ctypes.data, scores.ctypes.data)
        if count < 0: raise RuntimeError(self.lib.fw_vps_onnx_error().decode())
        return pairs[:count].copy(), scores[:count].copy()

    def close(self):
        if getattr(self, 'handle', None):
            self.lib.fw_vps_onnx_destroy(self.handle)
            self.handle = None

    def __del__(self): self.close()


def normalized_keypoints(points, shape):
    h, w = shape
    return np.ascontiguousarray((np.asarray(points)-[w/2., h/2.])/(max(h, w)/2.), dtype=np.float32)


def grid_keypoint_indices(points, scores, shape, budget, rows=6, cols=8):
    """Score-prioritized round-robin over nonempty image cells, no fake points.

    Each round selects at most one remaining point per cell. Partial rounds use
    score then original index, not top-left cell order. Return original index
    order so point/score/descriptor correspondence and baseline ordering persist.
    Exhausted cells donate capacity; sparse images are never padded with evidence.
    """
    points, scores = np.asarray(points, dtype=float), np.asarray(scores, dtype=float)
    if (len(shape) != 2 or min(shape) <= 0 or points.ndim != 2 or points.shape[1] != 2 or
            scores.shape != (len(points),) or not np.isfinite(points).all() or not np.isfinite(scores).all() or
            type(budget) is not int or budget < 1 or type(rows) is not int or type(cols) is not int or
            not 1 <= rows <= 32 or not 1 <= cols <= 32):
        raise ValueError('Invalid spatial keypoint selection inputs')
    h, w = shape
    if len(points) and (np.any(points < 0) or np.any(points[:,0] >= w) or np.any(points[:,1] >= h)):
        raise ValueError('Spatial selection point outside image')
    if len(points) <= budget:
        return np.arange(len(points), dtype=np.int64)
    cell = np.minimum((points[:,1]*rows/h).astype(int), rows-1)*cols+np.minimum(
        (points[:,0]*cols/w).astype(int), cols-1)
    buckets = [[] for _ in range(rows*cols)]
    for index in np.argsort(-scores, kind='stable'):
        buckets[cell[index]].append(int(index))
    selected = []
    depth = 0
    while len(selected) < budget:
        heads = [bucket[depth] for bucket in buckets if len(bucket) > depth]
        if not heads:
            break
        heads.sort(key=lambda i: (-float(scores[i]), i))
        selected.extend(heads[:budget-len(selected)])
        depth += 1
    return np.asarray(sorted(selected), dtype=np.int64)


def independent_matches(pairs, scores, n0, n1, threshold):
    """Validate, threshold and enforce one-to-one real indices, strongest first."""
    pairs, scores = np.asarray(pairs), np.asarray(scores)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu' or
            scores.shape != (len(pairs),) or not np.isfinite(scores).all() or
            np.any(pairs < 0) or np.any(pairs[:, 0] >= n0) or np.any(pairs[:, 1] >= n1) or
            np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError('Invalid LightGlue output')
    used0, used1, keep = set(), set(), []
    for i in np.argsort(-scores, kind='stable'):
        a, b = map(int, pairs[i])
        if scores[i] <= threshold or a in used0 or b in used1: continue
        used0.add(a); used1.add(b); keep.append(i)
    return pairs[keep], scores[keep]


def mutual_descriptor_matches(desc0, desc1, ratio=.8, min_similarity=.7):
    """Direct query/map unit-descriptor MNN + L2 ratio, no temporal pseudo-labels.

    Confidence is cosine similarity, NOT calibrated LightGlue confidence. Zero
    vectors have no evidence and are excluded. Returned original indices are
    mutual and one-to-one; ambiguity from duplicate descriptors fails the ratio.
    OpenCV owns the distance computation (no unbounded BLAS thread pool).
    """
    arrays = [np.asarray(d, dtype=np.float32) for d in (desc0, desc1)]
    if (any(d.ndim != 2 or d.shape[1] != 256 or not np.isfinite(d).all() for d in arrays) or
            not 0 < ratio < 1 or not 0 < min_similarity <= 1):
        raise ValueError('Invalid lightweight descriptor inputs')
    normalized, original = [], []
    for d in arrays:
        norms = np.linalg.norm(d, axis=1)
        ids = np.flatnonzero(norms > 1e-8)
        original.append(ids)
        normalized.append(np.ascontiguousarray(d[ids]/norms[ids, None]))
    a, b = normalized
    if len(a) < 2 or len(b) < 2:
        return np.empty((0, 2), np.int64), np.empty(0, np.float32)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(a, b, k=2)
    backward = {m.queryIdx: m.trainIdx for m in matcher.match(b, a)}
    pairs, scores = [], []
    for matches in forward:
        if len(matches) != 2:
            continue
        m, n = matches
        similarity = float(np.clip(1.-.5*m.distance*m.distance, -1., 1.))
        if (m.distance < ratio*n.distance and similarity >= min_similarity and
                backward.get(m.trainIdx) == m.queryIdx):
            pairs.append((original[0][m.queryIdx], original[1][m.trainIdx]))
            scores.append(similarity)
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), np.asarray(scores, dtype=np.float32)


class OnnxMatcher(ClassicalMatcher):
    def __init__(self, options, onnx_options, runner=None):
        options.validate()
        self.options, self.onnx_options = options, onnx_options
        self.runner = runner if runner is not None else OnnxRunner(onnx_options)
        self.clahe = cv2.createCLAHE(clipLimit=options.clahe_clip_limit, tileGridSize=(8, 8)) if options.clahe_clip_limit else None
        self.reference = self.global_matcher = None
        self.capture_debug = self.capture_model = False
        self.last_debug = self.last_model = None
        # Strategy-scoped, temporary first-candidate mode; never a backend default.
        self.lightweight_matching = False

    def spawn_local(self, options):
        return OnnxMatcher(options, self.onnx_options, self.runner)

    def extract(self, gray, query=False):
        if gray.dtype != np.uint8 or gray.ndim != 2: raise ValueError('Matcher requires uint8 grayscale')
        h, w = gray.shape
        image = self.clahe.apply(gray) if self.clahe else gray
        scale = min(1., self.onnx_options.onnx_max_edge/max(h, w))
        if query: scale = min(scale, self.options.query_scale)
        if scale != 1.:
            image = cv2.resize(image, (max(8, round(w*scale)), max(8, round(h*scale))), interpolation=cv2.INTER_AREA)
        points, scores, desc = self.runner.extract(image.astype(np.float32)/255.)
        if self.onnx_options.onnx_keypoint_selection == 'grid':
            selected = grid_keypoint_indices(points, scores, image.shape,
                self.onnx_options.onnx_max_keypoints, self.onnx_options.onnx_grid_rows, self.onnx_options.onnx_grid_cols)
            points, desc = points[selected], desc[selected]
        # Pixel-centre inverse of the actual rounded resize, never nominal scale.
        points = (points.astype(np.float64)+.5)*[w/image.shape[1], h/image.shape[0]]-.5
        return Features(points, desc if len(points) else None, gray.shape)

    def prepare(self, image):
        self.reference = self.extract(image)
        if len(self.reference.points) < self.options.min_inliers: raise ValueError('Reference has too few features')

    def _estimate(self, query, indices, ratio):
        # 'ratio' is a classical-only parameter, NOT a LightGlue confidence threshold.
        if len(indices) < self.options.min_inliers: return {'result': 'too_few_reference_features'}
        if self.lightweight_matching:
            pairs, scores = mutual_descriptor_matches(query.descriptors, self.reference.descriptors[indices],
                self.onnx_options.onnx_tracking_ratio, self.onnx_options.onnx_tracking_min_similarity)
            pairs, scores = independent_matches(pairs, scores, len(query.points), len(indices), 0.)
        else:
            pairs, scores = self.runner.match(
                normalized_keypoints(query.points, query.shape), query.descriptors,
                normalized_keypoints(self.reference.points[indices], self.reference.shape), self.reference.descriptors[indices])
            pairs, scores = independent_matches(pairs, scores, len(query.points), len(indices), self.onnx_options.onnx_match_threshold)
        a, b = query.points[pairs[:, 0]], self.reference.points[indices[pairs[:, 1]]]
        details = dict(matches=len(pairs), reference_features=len(indices), inliers=0,
            matching_backend='superpoint_mnn' if self.lightweight_matching else 'onnx',
            confidence_source='cosine_similarity' if self.lightweight_matching else 'LightGlue',
            match_threshold=self.onnx_options.onnx_tracking_min_similarity if self.lightweight_matching else self.onnx_options.onnx_match_threshold)
        if self.capture_debug:
            details.update(_candidate_source=a, _candidate_target=b, _inlier_mask=np.zeros(len(a), dtype=bool))
        if len(a) < 8: return dict(details, result='too_few_matches')
        H, mask = cv2.findHomography(a, b, cv2.USAC_MAGSAC,
            self.options.ransac_threshold_px, maxIters=5000, confidence=.995)
        if H is None or mask is None: return dict(details, result='homography_failed')
        mask = mask.ravel().astype(bool)
        details.update(H=H, source=a[mask], target=b[mask], inliers=int(mask.sum()), inlier_ratio=float(mask.mean()),
            inlier_match_confidence_mean=float(scores[mask].mean()) if mask.any() else 0.)
        if self.capture_debug: details['_inlier_mask'] = mask
        return details


def onnx_parameters(vps):
    """Merge only matcher settings; leave scheduling/search/geometry/confirmation alone."""
    settings = dict(vps.get('onnx', {}))
    unknown = set(settings)-set(asdict(OnnxOptions()))
    if unknown: raise ValueError('Unknown ONNX options: '+', '.join(sorted(unknown)))
    return dict(settings, matching_backend='onnx', hamming_backend='cpu', detector='akaze')
