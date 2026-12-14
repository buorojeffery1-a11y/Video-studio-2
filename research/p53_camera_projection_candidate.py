"""Isolated MOVi camera projection candidate using the validated screen-axis convention.

This module is experimental and deliberately does not replace shared projection code.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def quat_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("camera quaternion must be four finite wxyz values")
    norm = float(np.linalg.norm(q))
    if norm < EPS:
        raise ValueError("camera quaternion has zero norm")
    w, x, y, z = q / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)


def project_world_points_candidate(
    points: np.ndarray,
    camera_position: np.ndarray,
    camera_quaternion_wxyz: np.ndarray,
    focal_length: float,
    sensor_width: float,
    image_height: int,
    image_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world XYZ to normalized image [y, x] using screen X +1, Y -1."""
    points = np.asarray(points, dtype=np.float64)
    position = np.asarray(camera_position, dtype=np.float64)
    if points.shape[-1:] != (3,) or not np.isfinite(points).all():
        raise ValueError("world points must be finite and end in xyz")
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("camera position must contain three finite xyz values")
    if image_height <= 0 or image_width <= 0 or focal_length <= 0 or sensor_width <= 0:
        raise ValueError("image dimensions and camera intrinsics must be positive")

    rotation_camera_to_world = quat_wxyz_to_matrix(camera_quaternion_wxyz)
    camera_points = (points - position) @ rotation_camera_to_world
    depth = -camera_points[..., 2]
    valid = np.isfinite(camera_points).all(axis=-1) & (depth > EPS)
    sensor_height = sensor_width * image_height / image_width
    safe_depth = np.where(valid, depth, np.nan)
    x = 0.5 + (camera_points[..., 0] / safe_depth) * (focal_length / sensor_width)
    y = 0.5 - (camera_points[..., 1] / safe_depth) * (focal_length / sensor_height)
    return np.stack([y, x], axis=-1), valid


def projected_box_candidate(
    corners: np.ndarray,
    camera_position: np.ndarray,
    camera_quaternion_wxyz: np.ndarray,
    focal_length: float,
    sensor_width: float,
    image_height: int,
    image_width: int,
) -> np.ndarray | None:
    points, valid = project_world_points_candidate(
        corners, camera_position, camera_quaternion_wxyz,
        focal_length, sensor_width, image_height, image_width,
    )
    if not bool(np.all(valid)):
        return None
    return np.clip([
        points[:, 0].min(), points[:, 1].min(),
        points[:, 0].max(), points[:, 1].max(),
    ], 0.0, 1.0)
