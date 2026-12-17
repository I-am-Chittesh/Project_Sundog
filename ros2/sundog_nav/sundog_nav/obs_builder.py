"""
obs builder for rpi5
"""
from __future__ import annotations

import math
import numpy as np

NUM_LIDAR_RAYS = 36
LIDAR_MAX_RANGE = 6.0
GOAL_DIST_NORM = 6.0


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_xyzw_to_rpy(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Convert ROS 2 quaternion (x, y, z, w) to (roll, pitch, yaw) in radians."""
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def laser_scan_to_36_rays(
    ranges: list[float] | np.ndarray,
    angle_min: float,
    angle_increment: float,
    range_min: float = 0.05,
    max_range: float = LIDAR_MAX_RANGE,
) -> np.ndarray:
    """Convert a ROS 2 LaserScan into 36 rays CCW from +X in 10-degree steps."""
    raw = np.asarray(ranges, dtype=np.float32)
    if raw.size == 0:
        return np.full((NUM_LIDAR_RAYS,), max_range, dtype=np.float32)

    valid = np.where(np.isfinite(raw) & (raw >= range_min), np.minimum(raw, max_range), max_range)

    # Fast path: exact 36-ray scan starting at angle_min == 0 (MuJoCo sim)
    expected_inc = (2.0 * math.pi) / float(NUM_LIDAR_RAYS)
    if valid.size == NUM_LIDAR_RAYS and abs(angle_min) < 1e-3 and abs(angle_increment - expected_inc) < 1e-3:
        return valid.astype(np.float32)

    # General path: resample arbitrary LiDAR (e.g. RPLIDAR S3) into 36 ten-degree sectors
    bins = np.full((NUM_LIDAR_RAYS,), max_range, dtype=np.float32)
    step = expected_inc
    angles = angle_min + np.arange(valid.size, dtype=np.float32) * float(angle_increment)
    sector_idx = np.floor(((angles + 0.5 * step) % (2.0 * math.pi)) / step).astype(np.int32) % NUM_LIDAR_RAYS
    np.minimum.at(bins, sector_idx, valid)
    return bins


def build_obs_3d(
    lidar_36: np.ndarray,
    rover_x: float,
    rover_y: float,
    rover_yaw: float,
    waypoint_x: float,
    waypoint_y: float,
    v_lin: float,
    v_ang: float,
    prev_ang_action: float,
    max_lin_vel: float = 1.0,
    max_ang_vel: float = 1.5,
) -> np.ndarray:
    """Build the 41-float normalized observation vector in [-1, 1] for policy_3d.onnx."""
    lidar_norm = np.clip(np.asarray(lidar_36, dtype=np.float32) / LIDAR_MAX_RANGE, 0.0, 1.0)
    dx = waypoint_x - rover_x
    dy = waypoint_y - rover_y
    dist_norm = min(math.hypot(dx, dy) / GOAL_DIST_NORM, 1.0)
    heading_err_norm = wrap_angle(math.atan2(dy, dx) - rover_yaw) / math.pi

    tail = np.array(
        [
            dist_norm,
            heading_err_norm,
            float(np.clip(v_lin / max_lin_vel, -1.0, 1.0)),
            float(np.clip(v_ang / max_ang_vel, -1.0, 1.0)),
            float(np.clip(prev_ang_action, -1.0, 1.0)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([lidar_norm, tail]).astype(np.float32)


def action_to_cmd_vel(
    action: np.ndarray,
    max_lin_vel: float = 1.0,
    max_rev_vel: float = 0.35,
    max_ang_vel: float = 1.5,
) -> tuple[float, float]:
    """Map normalized RL action [-1, 1]^2 -> (v_lin m/s, v_ang rad/s)."""
    a_lin = float(np.clip(action[0], -1.0, 1.0))
    a_ang = float(np.clip(action[1], -1.0, 1.0))
    v_lin = a_lin * max_lin_vel if a_lin >= 0.0 else a_lin * max_rev_vel
    v_ang = a_ang * max_ang_vel
    return v_lin, v_ang