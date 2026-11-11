"""Planar ray/height compensation and robust *rigid* SE(2) initialization.

No satellite/GNSS/ground-truth access. Heights and uncertainty are declared
experiment priors. VIO attitude is in its gravity-aligned, z-up local frame.
"""
import math
import numpy as np


def quaternion_matrix(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(q).all() or norm < 1e-9:
        raise ValueError('Invalid VIO orientation')
    x, y, z, w = q / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def slerp(a, b, weight):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        q = a + weight * (b - a)
        return q / np.linalg.norm(q)
    theta = math.acos(np.clip(dot, -1, 1))
    return (math.sin((1-weight)*theta)*a + math.sin(weight*theta)*b) / math.sin(theta)


def footprint_offset(quaternion, K, body_T_cam, pixel, body_height_m,
                     max_off_nadir_deg=25.0):
    """Return ground-point minus IMU xy in VIO axes, and derivative wrt height."""
    R = quaternion_matrix(quaternion)
    T = np.asarray(body_T_cam, dtype=float).reshape(4, 4)
    ray = R @ T[:3, :3] @ np.linalg.solve(np.asarray(K).reshape(3, 3), [*pixel, 1.0])
    lever = R @ T[:3, 3]
    cosine = -ray[2] / np.linalg.norm(ray)
    if not math.isfinite(body_height_m) or body_height_m <= 0:
        raise ValueError('Invalid declared cruise height')
    if cosine < math.cos(math.radians(max_off_nadir_deg)):
        raise ValueError('Image-centre ray is outside the declared near-nadir envelope')
    height = body_height_m + lever[2]
    if height <= 0:
        raise ValueError('Camera is at/below the assumed ground plane')
    derivative = ray[:2] / -ray[2]
    return lever[:2] + height * derivative, derivative


def rotation2(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def rigid_fit(source, target):
    source, target = np.asarray(source), np.asarray(target)
    a, b = source - source.mean(axis=0), target - target.mean(axis=0)
    yaw = math.atan2(float(np.sum(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])),
                     float(np.sum(a*b)))
    R = rotation2(yaw)
    return yaw, target.mean(axis=0) - R @ source.mean(axis=0)


def robust_alignment(source, target, min_pairs=12, min_baseline_m=20.0,
                     inlier_threshold_m=4.0, max_rms_m=3.0, max_yaw_std_deg=10.0,
                     scale_ratio_min=0.7, scale_ratio_max=1.3):
    """Return a frozen yaw/translation fit or None; never fit a scale to hide VIO error."""
    x, y = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if len(x) < min_pairs or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    span = lambda a: float(np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2).max())
    if min(span(x), span(y)) < min_baseline_m:
        return None
    best = None
    rng = np.random.default_rng(0)
    for _ in range(min(250, len(x)*len(x))):
        indices = rng.choice(len(x), 2, replace=False)
        if np.linalg.norm(x[indices[0]]-x[indices[1]]) < min_baseline_m * 0.25:
            continue
        yaw, offset = rigid_fit(x[indices], y[indices])
        errors = np.linalg.norm(x @ rotation2(yaw).T + offset - y, axis=1)
        mask = errors <= inlier_threshold_m
        score = (int(mask.sum()), -float(np.median(errors[mask])) if mask.any() else -np.inf)
        if best is None or score > best[0]:
            best = (score, mask)
    if best is None or best[1].sum() < min_pairs or best[1].sum() < 0.7 * len(x):
        return None
    mask = best[1]
    for _ in range(3):
        yaw, offset = rigid_fit(x[mask], y[mask])
        errors = np.linalg.norm(x @ rotation2(yaw).T + offset - y, axis=1)
        mask = errors <= inlier_threshold_m
        if mask.sum() < min_pairs:
            return None
    yaw, offset = rigid_fit(x[mask], y[mask])
    errors = np.linalg.norm(x[mask] @ rotation2(yaw).T + offset - y[mask], axis=1)
    xx, yy = x[mask]-x[mask].mean(axis=0), y[mask]-y[mask].mean(axis=0)
    spread = float(np.sum(xx*xx))
    ratio = math.sqrt(float(np.sum(yy*yy)) / max(spread, 1e-12))
    rms = math.sqrt(float(np.mean(errors**2)))
    yaw_std = rms / math.sqrt(max(spread, 1e-12))
    if (min(span(x[mask]), span(y[mask])) < min_baseline_m or rms > max_rms_m or
            math.degrees(yaw_std) > max_yaw_std_deg or not scale_ratio_min <= ratio <= scale_ratio_max):
        return None
    return {'yaw': yaw, 'offset': offset, 'inliers': int(mask.sum()), 'pairs': len(x),
            'rms_m': rms, 'yaw_std_rad': yaw_std, 'scale_ratio_diagnostic': ratio}
