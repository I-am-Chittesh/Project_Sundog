"""
ehh good luck running this on yo lap w out burning the fuh outta it.
so this got the world file and the rover file in the mujoco folder.

Global guide: 21x21 BFS path avoiding solar posts.
Local policy: 10 Hz continuous 3D RL controller tracking a 2.25 m lookahead
waypoint while avoiding physical obstacles (rocks, crates, logs, bollards, posts).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

RL_3D_DIR = Path(__file__).resolve().parent
SIM_DIR = RL_3D_DIR.parent
MUJOCO_3D_DIR = SIM_DIR / "mujoco_3d"
MUJOCO_ORIG_DIR = SIM_DIR / "mujoco"
WORKER_SCENE_DIR = MUJOCO_3D_DIR / ".worker_scenes"

if str(RL_3D_DIR) not in sys.path:
    sys.path.insert(0, str(RL_3D_DIR))
if str(MUJOCO_ORIG_DIR) not in sys.path:
    sys.path.insert(0, str(MUJOCO_ORIG_DIR))

from build_farm import build_solar_farm_xml  # noqa: E402
from obs_utils import (  # noqa: E402
    CELL_SIZE,
    CONTROL_DT,
    GRID_MAX,
    GRID_N,
    HUB_CELL,
    LIDAR_MAX_RANGE,
    LOOKAHEAD_DIST,
    NUM_LIDAR_RAYS,
    OBS_DIM,
    PANEL_CELLS,
    action_to_cmd_vel,
    advance_path_index,
    bfs_grid_path,
    build_obs_3d,
    compute_cumulative_remaining,
    diff_drive_to_wheels,
    get_lookahead_waypoint,
    grid_to_meters,
    panel_id_to_dock_cell,
    path_cells_to_meters,
    quat_to_rpy,
    remaining_path_distance,
    wrap_angle,
)

# don't fcking mess w this shi 
# don't even think of changing this clearance i spent 3 full hrs perfecting this shi
OBS_CLEARANCE_M = 0.72          # min distance from obstacles for training spawns/docks
GOAL_REACH_TOL_M = 0.38         # arrival radius at final waypoint
TIP_LIMIT_RAD = math.radians(30.0)
STUCK_WINDOW_STEPS = 60         # 6.0 s at 10 Hz
STUCK_MIN_MOVE_M = 0.15


def _build_worker_scene(num_obstacles: int, layout_seed: int, tag: str) -> tuple[Path, Path]:
    """Generate an isolated farm XML + scene XML without touching sim/mujoco/."""
    WORKER_SCENE_DIR.mkdir(parents=True, exist_ok=True)
    farm_xml = WORKER_SCENE_DIR / f"farm_{tag}.xml"
    scene_xml = WORKER_SCENE_DIR / f"scene_{tag}.xml"

    build_solar_farm_xml(output_path=farm_xml, num_obstacles=num_obstacles, seed=layout_seed)

    root = ET.Element("mujoco", model=f"sundog_scene_{tag}")
    ET.SubElement(root, "include", file=farm_xml.name)
    ET.SubElement(root, "include", file="../proxy_rover.xml")
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(scene_xml, encoding="utf-8", xml_declaration=True)
    return scene_xml, farm_xml


class SunDog3DEnv(gym.Env):
    """3D MuJoCo local-navigation environment for SunDog's 4-wheel proxy rover."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        stage: int = 2,
        num_obstacles: int | None = None,
        layout_seed: int = 0,
        worker_id: int = 0,
        domain_rand: bool | None = None,
        max_steps: int = 450,
        use_default_scene: bool = False,
    ):
        super().__init__()
        self.stage = int(stage)
        self.num_obstacles = (
            int(num_obstacles)
            if num_obstacles is not None
            else (8 if self.stage == 1 else 30)
        )
        self.layout_seed = int(layout_seed)
        self.worker_id = int(worker_id)
        self.domain_rand = (self.stage >= 2) if domain_rand is None else bool(domain_rand)
        self.max_steps = int(max_steps)

        self._temp_files: list[Path] = []
        if use_default_scene:
            self.scene_xml = MUJOCO_3D_DIR / "scene_3d.xml"
        else:
            tag = f"p{os.getpid()}_w{self.worker_id}_s{self.stage}_seed{self.layout_seed}"
            scene_xml, farm_xml = _build_worker_scene(self.num_obstacles, self.layout_seed, tag)
            self.scene_xml = scene_xml
            self._temp_files = [scene_xml, farm_xml]

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_xml))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        # Spaces
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Substeps per 10 Hz RL step
        self.substeps = int(round(CONTROL_DT / self.model.opt.timestep))

        # Cache MuJoCo IDs & sensor addresses once
        self.base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rover_base")
        free_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rover_freejoint")
        self.free_qpos_adr = int(self.model.jnt_qposadr[free_jid])
        self.ground_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")

        rover_bids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("rover_base", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")
        }
        self.rover_gids = {
            gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) in rover_bids
        }
        self.wheel_gids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("wheel_fl_geom", "wheel_fr_geom", "wheel_rl_geom", "wheel_rr_geom")
        ]

        # Base physics params for domain randomization
        self.orig_chassis_mass = float(self.model.body_mass[self.base_bid])
        self.orig_wheel_fric = np.array(
            [self.model.geom_friction[gid, 0] for gid in self.wheel_gids], dtype=np.float64
        )

        self.lidar_adrs = np.array(
            [
                self.model.sensor_adr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, f"lidar_{i:02d}")
                ]
                for i in range(NUM_LIDAR_RAYS)
            ],
            dtype=np.int32,
        )
        self.quat_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "rover_quat")
            ]
        )
        self.gyro_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "rover_gyro")
            ]
        )
        self.vel_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "rover_vel")
            ]
        )

        # Record obstacle world (x, y) positions for safe spawn/goal sampling
        obs_xy: list[tuple[float, float]] = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("obs_"):
                obs_xy.append((float(self.data.geom_xpos[gid, 0]), float(self.data.geom_xpos[gid, 1])))
        self.obs_xy = np.array(obs_xy, dtype=np.float64).reshape(-1, 2)

        # Precompute obstacle-clear aisle cells and clear panel IDs for training
        self.clear_aisle_cells: list[tuple[int, int]] = [
            (gx, gy)
            for gx in range(GRID_MAX + 1)
            for gy in range(GRID_MAX + 1)
            if (gx, gy) not in PANEL_CELLS and self._is_cell_clear(gx, gy)
        ]
        self.clear_panel_ids: list[int] = [
            pid
            for pid in range(1, GRID_N * GRID_N + 1)
            if self._is_cell_clear(*panel_id_to_dock_cell(pid))
        ]
        if not self.clear_aisle_cells:
            self.clear_aisle_cells = [HUB_CELL]
        if not self.clear_panel_ids:
            self.clear_panel_ids = list(range(1, GRID_N * GRID_N + 1))

        # Episode state
        self.path_meters: list[tuple[float, float]] = [(0.0, 0.0)]
        self.cum_rem: list[float] = [0.0]
        self.path_idx: int = 0
        self.goal_xy: tuple[float, float] = (0.0, 0.0)
        self.prev_rem_dist: float = 0.0
        self.prev_ang_action: float = 0.0
        self.step_count: int = 0
        self.stuck_anchor_xy: tuple[float, float] = (0.0, 0.0)
        self.stuck_steps: int = 0

    def _is_cell_clear(self, gx: int, gy: int) -> bool:
        if len(self.obs_xy) == 0:
            return True
        mx, my = grid_to_meters(gx, gy)
        d2 = (self.obs_xy[:, 0] - mx) ** 2 + (self.obs_xy[:, 1] - my) ** 2
        return float(d2.min()) >= OBS_CLEARANCE_M ** 2

    def _get_lidar(self, add_noise: bool = False) -> np.ndarray:
        raw = self.data.sensordata[self.lidar_adrs]
        ranges = np.where(raw < 0.0, LIDAR_MAX_RANGE, np.minimum(raw, LIDAR_MAX_RANGE))
        if add_noise and self.domain_rand:
            ranges = ranges + self.np_random.normal(0.0, 0.02, size=NUM_LIDAR_RAYS)
            drop_mask = self.np_random.random(NUM_LIDAR_RAYS) < 0.02
            ranges[drop_mask] = LIDAR_MAX_RANGE
            ranges = np.clip(ranges, 0.05, LIDAR_MAX_RANGE)
        return ranges.astype(np.float32)

    def _has_collision(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.rover_gids and g2 not in self.rover_gids and g2 != self.ground_gid) or (
                g2 in self.rover_gids and g1 not in self.rover_gids and g1 != self.ground_gid
            ):
                return True
        return False

    def _set_rover_pose(self, x: float, y: float, yaw: float) -> None:
        mujoco.mj_resetData(self.model, self.data)
        adr = self.free_qpos_adr
        self.data.qpos[adr : adr + 3] = [x, y, 0.075]
        self.data.qpos[adr + 3 : adr + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _apply_domain_randomization(self) -> None:
        if self.domain_rand:
            fric_scale = float(self.np_random.uniform(0.75, 1.25))
            for idx, gid in enumerate(self.wheel_gids):
                self.model.geom_friction[gid, 0] = self.orig_wheel_fric[idx] * fric_scale
            self.model.body_mass[self.base_bid] = float(
                self.orig_chassis_mass * self.np_random.uniform(0.85, 1.25)
            )
            mujoco.mj_setConst(self.model, self.data)
        else:
            for idx, gid in enumerate(self.wheel_gids):
                self.model.geom_friction[gid, 0] = self.orig_wheel_fric[idx]
            self.model.body_mass[self.base_bid] = self.orig_chassis_mass
            mujoco.mj_setConst(self.model, self.data)

    def _sample_start_and_goal(
        self, options: dict | None
    ) -> tuple[tuple[int, int], tuple[int, int], float | None]:
        if options and "start_cell" in options and "goal_cell" in options:
            return tuple(options["start_cell"]), tuple(options["goal_cell"]), options.get("yaw")

        if options and "panel_id" in options:
            pid = int(options["panel_id"])
            return HUB_CELL, panel_id_to_dock_cell(pid), options.get("yaw", 0.0)

        if self.stage == 1:
            # Stage 1: short-to-medium local trips (3 m to 9 m) across random aisle cells
            for _ in range(40):
                s = self.clear_aisle_cells[int(self.np_random.integers(len(self.clear_aisle_cells)))]
                g = self.clear_aisle_cells[int(self.np_random.integers(len(self.clear_aisle_cells)))]
                d = math.hypot((g[0] - s[0]) * CELL_SIZE, (g[1] - s[1]) * CELL_SIZE)
                if 3.0 <= d <= 9.0:
                    return s, g, None
            return HUB_CELL, panel_id_to_dock_cell(int(self.np_random.choice(self.clear_panel_ids))), 0.0

        # Stage 2: mirror actual outbound (hub -> panel), return (panel -> hub), and cross-farm trips
        roll = float(self.np_random.random())
        pid = int(self.clear_panel_ids[int(self.np_random.integers(len(self.clear_panel_ids)))])
        dock = panel_id_to_dock_cell(pid)
        if roll < 0.35:
            return HUB_CELL, dock, float(self.np_random.uniform(-0.4, 1.9))
        if roll < 0.70:
            return dock, HUB_CELL, None
        s = self.clear_aisle_cells[int(self.np_random.integers(len(self.clear_aisle_cells)))]
        if s == dock:
            s = HUB_CELL
        return s, dock, None

    def _get_obs(self, add_noise: bool = True) -> tuple[np.ndarray, float, float, tuple[float, float]]:
        pos = self.data.xpos[self.base_bid]
        rx, ry = float(pos[0]), float(pos[1])
        roll, pitch, yaw = quat_to_rpy(self.data.sensordata[self.quat_adr : self.quat_adr + 4])
        vx = float(self.data.sensordata[self.vel_adr])
        wz = float(self.data.sensordata[self.gyro_adr + 2])
        lidar = self._get_lidar(add_noise=add_noise)

        self.path_idx = advance_path_index((rx, ry), self.path_meters, self.path_idx)
        wp_x, wp_y = get_lookahead_waypoint((rx, ry), self.path_meters, self.path_idx, LOOKAHEAD_DIST)
        heading_err = wrap_angle(math.atan2(wp_y - ry, wp_x - rx) - yaw)

        obs = build_obs_3d(lidar, rx, ry, yaw, wp_x, wp_y, vx, wz, self.prev_ang_action)
        return obs, heading_err, float(lidar.min()), (roll, pitch)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._apply_domain_randomization()

        for _ in range(25):
            start_cell, goal_cell, forced_yaw = self._sample_start_and_goal(options)
            path_cells = bfs_grid_path(start_cell, goal_cell)
            if not path_cells or len(path_cells) < 2:
                continue

            sx, sy = grid_to_meters(*start_cell)
            if forced_yaw is not None:
                yaw = float(forced_yaw)
            else:
                nx, ny = grid_to_meters(*path_cells[1])
                base_yaw = math.atan2(ny - sy, nx - sx)
                yaw = wrap_angle(base_yaw + float(self.np_random.uniform(-math.pi / 2, math.pi / 2)))

            self._set_rover_pose(sx, sy, yaw)
            if not self._has_collision():
                break

        self.path_meters = path_cells_to_meters(path_cells)
        self.cum_rem = compute_cumulative_remaining(self.path_meters)
        self.path_idx = 0
        self.goal_xy = self.path_meters[-1]

        rx = float(self.data.xpos[self.base_bid, 0])
        ry = float(self.data.xpos[self.base_bid, 1])
        self.prev_rem_dist = remaining_path_distance((rx, ry), self.path_meters, self.path_idx, self.cum_rem)
        self.prev_ang_action = 0.0
        self.step_count = 0
        self.stuck_anchor_xy = (rx, ry)
        self.stuck_steps = 0

        obs, _, _, _ = self._get_obs(add_noise=True)
        return obs, {"goal_xy": self.goal_xy}

    def step(self, action: np.ndarray):
        self.step_count += 1
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        v_lin_cmd, v_ang_cmd = action_to_cmd_vel(act)
        self.data.ctrl[:4] = diff_drive_to_wheels(v_lin_cmd, v_ang_cmd)

        collided = False
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            if self._has_collision():
                collided = True
                break

        obs, heading_err, min_lidar, (roll, pitch) = self._get_obs(add_noise=True)
        rx = float(self.data.xpos[self.base_bid, 0])
        ry = float(self.data.xpos[self.base_bid, 1])

        curr_rem_dist = remaining_path_distance((rx, ry), self.path_meters, self.path_idx, self.cum_rem)
        dist_to_goal = math.hypot(self.goal_xy[0] - rx, self.goal_xy[1] - ry)

        # Dense reward shaping
        progress = self.prev_rem_dist - curr_rem_dist
        self.prev_rem_dist = curr_rem_dist

        reward = 4.0 * progress
        reward += 0.04 * math.cos(heading_err)
        reward -= 0.03 * abs(float(act[1]) - self.prev_ang_action)
        reward -= 0.02  # time step cost
        if v_lin_cmd < -0.05:
            reward -= 0.05  # discourage unnecessary reversing
        if min_lidar < 0.55:
            reward -= 0.40 * (((0.55 - min_lidar) / 0.25) ** 2)

        self.prev_ang_action = float(act[1])

        # Track stuck condition
        if math.hypot(rx - self.stuck_anchor_xy[0], ry - self.stuck_anchor_xy[1]) >= STUCK_MIN_MOVE_M:
            self.stuck_anchor_xy = (rx, ry)
            self.stuck_steps = 0
        else:
            self.stuck_steps += 1

        terminated = False
        truncated = False
        info: dict[str, object] = {"status": "running", "dist_to_goal": dist_to_goal}

        if collided:
            reward -= 35.0
            terminated = True
            info["status"] = "collision"
        elif abs(roll) > TIP_LIMIT_RAD or abs(pitch) > TIP_LIMIT_RAD:
            reward -= 35.0
            terminated = True
            info["status"] = "tipped"
        elif dist_to_goal <= GOAL_REACH_TOL_M:
            reward += 50.0
            terminated = True
            info["status"] = "reached"
        elif self.stuck_steps >= STUCK_WINDOW_STEPS:
            reward -= 20.0
            truncated = True
            info["status"] = "stuck"
        elif self.step_count >= self.max_steps:
            truncated = True
            info["status"] = "timeout"

        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        for path in self._temp_files:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self._temp_files.clear()


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = SunDog3DEnv(stage=2, layout_seed=0, worker_id=99)
    try:
        check_env(env, warn=True)
        obs, info = env.reset(seed=42)
        print(f"check_env passed! obs.shape={obs.shape}, min={obs.min():.2f}, max={obs.max():.2f}, goal={info['goal_xy']}")
    finally:
        env.close()