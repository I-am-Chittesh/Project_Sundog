"""ok so basically this is a collection of geometry, kinematics, BFS aisle planner, and 41-D RL observation builder.

Pure Python + NumPy (zero MuJoCo/ROS/PyTorch imports) so the exact same math
can be mirrored inside ros2/sundog_nav on the Raspberry Pi 5.
"""
from __future__ import annotations

from collections import deque
import math
import numpy as np

# --- Farm grid constants (must match sim/mujoco/build_farm.py) ---------------
GRID_N = 10
GRID_MAX = 2 * GRID_N       # 21x21 aisle grid: 0..20
CELL_SIZE = 1.5             # metres per grid cell
HUB_CELL = (0, 0)
PANEL_CELLS: frozenset[tuple[int, int]] = frozenset(
    (2 * c + 1, 2 * r + 1) for r in range(GRID_N) for c in range(GRID_N)
)

# --- Proxy rover kinematics & sensors (must match sim/mujoco_3d/proxy_rover.xml)
WHEEL_RADIUS = 0.075        # metres
TRACK_WIDTH = 0.390         # metres
TURN_GAIN = 1.45            # compensates for 4-wheel lateral tire scrub
MAX_WHEEL_RAD_S = 22.0
NUM_LIDAR_RAYS = 36
LIDAR_MAX_RANGE = 6.0       # metres

# --- RL control contract (10 Hz) ---------------------------------------------
CONTROL_DT = 0.1
MAX_LIN_VEL = 1.0           # m/s forward
MAX_REV_VEL = 0.35          # m/s reverse
MAX_ANG_VEL = 1.5           # rad/s yaw rate
LOOKAHEAD_DIST = 2.25       # metres ahead along BFS aisle path
GOAL_DIST_NORM = 6.0        # metres cap for normalized waypoint distance
OBS_DIM = NUM_LIDAR_RAYS + 5  # 36 lidar + dist + heading_err + v + w + prev_ang = 41


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    """Convert quaternion [w, x, y, z] to (roll, pitch, yaw) in radians."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def panel_id_to_col_row(panel_id: int) -> tuple[int, int]:
    """Row-major 1..100 panel ID -> (col, row), matching build_farm.py."""
    if not (1 <= panel_id <= GRID_N * GRID_N):
        raise ValueError(f"panel_id must be in 1..{GRID_N * GRID_N}, got {panel_id}")
    idx = panel_id - 1
    return idx % GRID_N, idx // GRID_N


def panel_id_to_panel_cell(panel_id: int) -> tuple[int, int]:
    """Return grid cell (gx, gy) of the solar panel post."""
    col, row = panel_id_to_col_row(panel_id)
    return 2 * col + 1, 2 * row + 1


def panel_id_to_dock_cell(panel_id: int) -> tuple[int, int]:
    """Return safe docking aisle cell 1 step south of the panel post."""
    px, py = panel_id_to_panel_cell(panel_id)
    return px, py - 1


def grid_to_meters(gx: int, gy: int) -> tuple[float, float]:
    return gx * CELL_SIZE, gy * CELL_SIZE


def meters_to_nearest_free_cell(
    x: float,
    y: float,
    blocked: set[tuple[int, int]] | None = None,
) -> tuple[int, int]:
    """Snap world (x, y) metres to the closest valid non-panel aisle cell."""
    blocked_set = blocked or set()
    gx = max(0, min(GRID_MAX, int(round(x / CELL_SIZE))))
    gy = max(0, min(GRID_MAX, int(round(y / CELL_SIZE))))
    if (gx, gy) not in PANEL_CELLS and (gx, gy) not in blocked_set:
        return gx, gy

    best_cell = HUB_CELL
    best_d2 = float("inf")
    for cx in range(max(0, gx - 2), min(GRID_MAX, gx + 2) + 1):
        for cy in range(max(0, gy - 2), min(GRID_MAX, gy + 2) + 1):
            if (cx, cy) in PANEL_CELLS or (cx, cy) in blocked_set:
                continue
            mx, my = grid_to_meters(cx, cy)
            d2 = (mx - x) ** 2 + (my - y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_cell = (cx, cy)
    return best_cell


def bfs_grid_path(
    start_cell: tuple[int, int],
    goal_cell: tuple[int, int],
    blocked_cells: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]] | None:
    """4-connected shortest grid path on [0..20]^2 avoiding solar posts & blocked cells."""
    if start_cell == goal_cell:
        return [start_cell]

    blocked = blocked_cells or set()
    queue = deque([start_cell])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start_cell: None}

    while queue:
        cx, cy = queue.popleft()
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx <= GRID_MAX and 0 <= ny <= GRID_MAX):
                continue
            nxt = (nx, ny)
            if nxt in parent or nxt in PANEL_CELLS or (nxt in blocked and nxt != goal_cell):
                continue
            parent[nxt] = (cx, cy)
            if nxt == goal_cell:
                path: list[tuple[int, int]] = []
                cur: tuple[int, int] | None = nxt
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            queue.append(nxt)
    return None


def path_cells_to_meters(path_cells: list[tuple[int, int]]) -> list[tuple[float, float]]:
    return [grid_to_meters(gx, gy) for gx, gy in path_cells]


def compute_cumulative_remaining(path_meters: list[tuple[float, float]]) -> list[float]:
    """cum[i] = polyline distance from path_meters[i] to final goal path_meters[-1]."""
    n = len(path_meters)
    cum = [0.0] * n
    for i in range(n - 2, -1, -1):
        dx = path_meters[i + 1][0] - path_meters[i][0]
        dy = path_meters[i + 1][1] - path_meters[i][1]
        cum[i] = cum[i + 1] + math.hypot(dx, dy)
    return cum


def advance_path_index(
    rover_xy: tuple[float, float],
    path_meters: list[tuple[float, float]],
    current_idx: int,
    reach_thresh: float = 0.75,
) -> int:
    """Monotonically advance active waypoint index along the BFS path."""
    last_idx = len(path_meters) - 1
    idx = min(current_idx, last_idx)

    # Check a short forward window so corner-cutting doesn't drag the carrot backward
    window_end = min(idx + 3, last_idx)
    best_i = idx
    best_d = math.hypot(path_meters[idx][0] - rover_xy[0], path_meters[idx][1] - rover_xy[1])
    for i in range(idx + 1, window_end + 1):
        d = math.hypot(path_meters[i][0] - rover_xy[0], path_meters[i][1] - rover_xy[1])
        if d < best_d:
            best_d = d
            best_i = i
    idx = best_i

    while idx < last_idx:
        d = math.hypot(path_meters[idx][0] - rover_xy[0], path_meters[idx][1] - rover_xy[1])
        if d <= reach_thresh:
            idx += 1
        else:
            break
    return idx


def get_lookahead_waypoint(
    rover_xy: tuple[float, float],
    path_meters: list[tuple[float, float]],
    current_idx: int,
    lookahead_dist: float = LOOKAHEAD_DIST,
) -> tuple[float, float]:
    """Return a smooth carrot point ~lookahead_dist ahead along path_meters."""
    last_idx = len(path_meters) - 1
    if current_idx >= last_idx:
        return path_meters[last_idx]

    # Walk forward from current_idx until cumulative distance >= lookahead_dist
    rx, ry = rover_xy
    px, py = path_meters[current_idx]
    accum = math.hypot(px - rx, py - ry)
    if accum >= lookahead_dist:
        return px, py

    for i in range(current_idx, last_idx):
        x0, y0 = path_meters[i]
        x1, y1 = path_meters[i + 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if accum + seg >= lookahead_dist and seg > 1e-6:
            frac = (lookahead_dist - accum) / seg
            return x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)
        accum += seg

    return path_meters[last_idx]


def remaining_path_distance(
    rover_xy: tuple[float, float],
    path_meters: list[tuple[float, float]],
    current_idx: int,
    cum_rem: list[float],
) -> float:
    """Smooth remaining distance along path (never spikes when waypoints advance)."""
    wx, wy = path_meters[current_idx]
    return math.hypot(wx - rover_xy[0], wy - rover_xy[1]) + cum_rem[current_idx]


def action_to_cmd_vel(action: np.ndarray) -> tuple[float, float]:
    """Map normalized RL action [-1, 1]^2 -> (v_lin m/s, v_ang rad/s)."""
    a_lin = float(np.clip(action[0], -1.0, 1.0))
    a_ang = float(np.clip(action[1], -1.0, 1.0))
    v_lin = a_lin * MAX_LIN_VEL if a_lin >= 0.0 else a_lin * MAX_REV_VEL
    v_ang = a_ang * MAX_ANG_VEL
    return v_lin, v_ang


def diff_drive_to_wheels(v_lin: float, v_ang: float) -> np.ndarray:
    """Convert (v_linear m/s, v_angular rad/s) -> [FL, FR, RL, RR] rad/s."""
    half_diff = 0.5 * TRACK_WIDTH * v_ang * TURN_GAIN
    w_left = np.clip((v_lin - half_diff) / WHEEL_RADIUS, -MAX_WHEEL_RAD_S, MAX_WHEEL_RAD_S)
    w_right = np.clip((v_lin + half_diff) / WHEEL_RADIUS, -MAX_WHEEL_RAD_S, MAX_WHEEL_RAD_S)
    return np.array([w_left, w_right, w_left, w_right], dtype=np.float64)


def build_obs_3d(
    lidar_ranges: np.ndarray,
    rover_x: float,
    rover_y: float,
    rover_yaw: float,
    waypoint_x: float,
    waypoint_y: float,
    v_lin: float,
    v_ang: float,
    prev_ang_action: float,
) -> np.ndarray:
    """Build the 41-float normalized observation vector in [-1, 1]."""
    lidar_norm = np.clip(np.asarray(lidar_ranges, dtype=np.float32) / LIDAR_MAX_RANGE, 0.0, 1.0)
    dx = waypoint_x - rover_x
    dy = waypoint_y - rover_y
    dist_norm = min(math.hypot(dx, dy) / GOAL_DIST_NORM, 1.0)
    heading_err_norm = wrap_angle(math.atan2(dy, dx) - rover_yaw) / math.pi

    tail = np.array(
        [
            dist_norm,
            heading_err_norm,
            float(np.clip(v_lin / MAX_LIN_VEL, -1.0, 1.0)),
            float(np.clip(v_ang / MAX_ANG_VEL, -1.0, 1.0)),
            float(np.clip(prev_ang_action, -1.0, 1.0)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([lidar_norm, tail]).astype(np.float32)