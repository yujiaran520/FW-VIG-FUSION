"""Small, testable planar transform and acquisition-time alignment helpers."""
import math


def rotate_xy(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


def rotate_covariance(covariance, yaw):
    import numpy as np
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    transform = np.zeros((6, 6))
    transform[:3, :3] = transform[3:, 3:] = rotation
    return (transform @ np.array(covariance).reshape(6, 6) @ transform.T).reshape(-1).tolist()

