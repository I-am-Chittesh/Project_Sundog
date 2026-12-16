"""
basically evaluates the trained model.
what it does is:
1. seletcts a random panel(1 to 100) and colours it.
2. outbounds a bfs path to the panel and drives.
3. servcing lowk jus holds for 5 seconds.
4. return_home plans and drives back
5. finally reports if reached or failed.

how to run for dummies:
    python eval_mission_3d.py                         # for 5 random rounds in 3D viewer
    python eval_mission_3d.py --panel 47              # for test one specific panel in viewer
    python eval_mission_3d.py --rounds 20 --headless  # for fast 20-round benchmarkig
    python eval_mission_3d.py --speed 2.0             # watch viewer at 2x real-time
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import random
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

RL_3D_DIR = Path(__file__).resolve().parent
SIM_DIR = RL_3D_DIR.parent
DEFAULT_SCENE_XML = SIM_DIR / "mujoco_3d" / "scene_3d.xml"
DEFAULT_ONNX = RL_3D_DIR / "models" / "policy_3d.onnx"

if str(RL_3D_DIR) not in sys.path:
    sys.path.insert(0, str(RL_3D_DIR))

from obs_utils import (  # noqa: E402
    CONTROL_DT,
    GRID_N,
    HUB_CELL,
    LIDAR_MAX_RANGE,
    LOOKAHEAD_DIST,
    NUM_LIDAR_RAYS,
    action_to_cmd_vel,
    advance_path_index,
    bfs_grid_path,
    build_obs_3d,
    diff_drive_to_wheels,
    get_lookahead_waypoint,
    grid_to_meters,
    meters_to_nearest_free_cell,
    panel_id_to_dock_cell,
    path_cells_to_meters,
    quat_to_rpy,
)

# Mission thresholds
DOCK_REACH_TOL_M = 0.42         # arrival tolerance at target panel docking cell
HUB_REACH_TOL_M = 0.45          # arrival tolerance on black hub pad
SERVICE_HOLD_SEC = 5.0          # cleaning pause at the target panel
HUB_SETTLE_SEC = 1.0            # brake settle time on hub pad before ending round
TIP_LIMIT_RAD = math.radians(30.0)
REPLAN_STUCK_STEPS = 25         # 2.5 s without progress -> try local aisle detour
FAIL_STUCK_STEPS = 60           # 6.0 s without progress -> declare FAILED (stuck)
STUCK_MIN_MOVE_M = 0.15
MAX_REPLANS_PER_LEG = 2
OBS_NEAR_DOCK_M = 0.65          # flag if a random obstacle sits right on a dock cell


class MissionRunner3D:
    """Runs stateful 3D MuJoCo round-trip missions with an ONNX RL policy."""

    def __init__(self, scene_xml: Path, onnx_path: Path):
        if not scene_xml.exists():
            raise FileNotFoundError(f"Scene XML not found: {scene_xml}")
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX policy not found: {onnx_path}")

        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        self.substeps = int(round(CONTROL_DT / self.model.opt.timestep))

        # Cache body, joint, geom, and sensor IDs once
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

        # Record obstacle positions to flag or filter physically blocked dock cells
        obs_xy: list[tuple[float, float]] = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("obs_"):
                obs_xy.append((float(self.data.geom_xpos[gid, 0]), float(self.data.geom_xpos[gid, 1])))
        self.obs_xy = np.array(obs_xy, dtype=np.float64).reshape(-1, 2)

        # Active visual highlight state for restoring original panel appearance
        self._highlight_backup: dict[str, object] | None = None
        self.infer_times_ms: list[float] = []

    # --- Sensor & physics helpers --------------------------------------------

    def is_dock_clear(self, panel_id: int) -> bool:
        if len(self.obs_xy) == 0:
            return True
        dx, dy = grid_to_meters(*panel_id_to_dock_cell(panel_id))
        d2 = (self.obs_xy[:, 0] - dx) ** 2 + (self.obs_xy[:, 1] - dy) ** 2
        return float(d2.min()) >= OBS_NEAR_DOCK_M ** 2

    def get_rover_state(self) -> tuple[float, float, float, float, float, float, float]:
        pos = self.data.xpos[self.base_bid]
        roll, pitch, yaw = quat_to_rpy(self.data.sensordata[self.quat_adr : self.quat_adr + 4])
        vx = float(self.data.sensordata[self.vel_adr])
        wz = float(self.data.sensordata[self.gyro_adr + 2])
        return float(pos[0]), float(pos[1]), roll, pitch, yaw, vx, wz

    def get_lidar(self) -> np.ndarray:
        raw = self.data.sensordata[self.lidar_adrs]
        return np.where(raw < 0.0, LIDAR_MAX_RANGE, np.minimum(raw, LIDAR_MAX_RANGE)).astype(np.float32)

    def first_collision(self) -> str | None:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.rover_gids and g2 not in self.rover_gids and g2 != self.ground_gid:
                return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
            if g2 in self.rover_gids and g1 not in self.rover_gids and g1 != self.ground_gid:
                return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
        return None

    def reset_to_hub(self, viewer=None) -> None:
        lock = viewer.lock() if viewer is not None else nullcontext()
        with lock:
            mujoco.mj_resetData(self.model, self.data)
            adr = self.free_qpos_adr
            self.data.qpos[adr : adr + 3] = [0.0, 0.0, 0.075]
            self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
        if viewer is not None:
            viewer.sync()

    # --- Visual target highlighting (red = locked, green = serviced) ---------

    def highlight_panel(self, panel_id: int, rgba: tuple[float, float, float, float], viewer=None) -> None:
        plate_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"plate_{panel_id:03d}")
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"panel_site_{panel_id:03d}")
        if plate_gid < 0:
            return

        lock = viewer.lock() if viewer is not None else nullcontext()
        with lock:
            if self._highlight_backup is None or self._highlight_backup["plate_gid"] != plate_gid:
                self._restore_highlight_unlocked()
                self._highlight_backup = {
                    "plate_gid": plate_gid,
                    "matid": int(self.model.geom_matid[plate_gid]),
                    "geom_rgba": self.model.geom_rgba[plate_gid].copy(),
                    "site_id": site_id,
                    "site_rgba": self.model.site_rgba[site_id].copy() if site_id >= 0 else None,
                    "site_size": self.model.site_size[site_id].copy() if site_id >= 0 else None,
                }
            # Detach shared panel_mat so geom_rgba controls this single panel's color
            self.model.geom_matid[plate_gid] = -1
            self.model.geom_rgba[plate_gid] = rgba
            if site_id >= 0:
                self.model.site_rgba[site_id] = [rgba[0], rgba[1], rgba[2], 0.95]
                self.model.site_size[site_id] = [0.18, 0.18, 0.18]
        if viewer is not None:
            viewer.sync()

    def _restore_highlight_unlocked(self) -> None:
        if self._highlight_backup is None:
            return
        plate_gid = int(self._highlight_backup["plate_gid"])
        self.model.geom_matid[plate_gid] = int(self._highlight_backup["matid"])
        self.model.geom_rgba[plate_gid] = self._highlight_backup["geom_rgba"]
        site_id = int(self._highlight_backup["site_id"])
        if site_id >= 0 and self._highlight_backup["site_rgba"] is not None:
            self.model.site_rgba[site_id] = self._highlight_backup["site_rgba"]
            self.model.site_size[site_id] = self._highlight_backup["site_size"]
        self._highlight_backup = None

    def clear_highlight(self, viewer=None) -> None:
        lock = viewer.lock() if viewer is not None else nullcontext()
        with lock:
            self._restore_highlight_unlocked()
        if viewer is not None:
            viewer.sync()

    # --- Low-level step & ONNX inference -------------------------------------

    def predict_action(self, obs: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        out = self.session.run([self.output_name], {self.input_name: obs[None, :]})[0][0]
        self.infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return np.clip(out, -1.0, 1.0)

    def _step_physics(self, wheel_ctrl: np.ndarray, viewer=None, speed: float = 1.0) -> tuple[str | None, bool]:
        """Advance one 10 Hz control tick (substeps x 0.002s); returns (collision_geom, ok)."""
        t0 = time.perf_counter()
        hit: str | None = None
        lock = viewer.lock() if viewer is not None else nullcontext()
        with lock:
            self.data.ctrl[:4] = wheel_ctrl
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
                if hit is None:
                    hit = self.first_collision()
                    if hit is not None:
                        break
        if viewer is not None:
            if not viewer.is_running():
                return hit, False
            viewer.sync()
            sleep_s = (CONTROL_DT / max(speed, 1e-3)) - (time.perf_counter() - t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
        return hit, True

    # --- Leg navigation & servicing hold -------------------------------------

    def _run_hold(
        self,
        duration_sec: float,
        label: str,
        viewer=None,
        speed: float = 1.0,
    ) -> tuple[str, str]:
        ticks = int(round(duration_sec / CONTROL_DT))
        zero_ctrl = np.zeros(4, dtype=np.float64)
        for tick in range(ticks):
            hit, ok = self._step_physics(zero_ctrl, viewer=viewer, speed=speed)
            if not ok:
                return "aborted", "viewer_closed"
            if hit is not None:
                return "failed", f"collision:{hit}"
            if label == "SERVICING" and (tick + 1) % 10 == 0:
                sec = (tick + 1) * CONTROL_DT
                print(f"    [SERVICING] holding at panel... {sec:.0f}/{duration_sec:.0f}s", flush=True)
        return "reached", "ok"

    def _run_leg(
        self,
        leg_name: str,
        goal_cell: tuple[int, int],
        reach_tol: float,
        max_steps: int,
        viewer=None,
        speed: float = 1.0,
    ) -> tuple[str, str, int]:
        rx, ry, _, _, _, _, _ = self.get_rover_state()
        start_cell = meters_to_nearest_free_cell(rx, ry)
        path_cells = bfs_grid_path(start_cell, goal_cell)
        if not path_cells:
            return "failed", "no_path", 0

        path_meters = path_cells_to_meters(path_cells)
        path_idx = 0
        goal_xy = path_meters[-1]

        prev_ang_action = 0.0
        stuck_anchor_xy = (rx, ry)
        stuck_steps = 0
        temp_blocked: set[tuple[int, int]] = set()
        replans_used = 0

        for step in range(1, max_steps + 1):
            rx, ry, roll, pitch, yaw, vx, wz = self.get_rover_state()
            if abs(roll) > TIP_LIMIT_RAD or abs(pitch) > TIP_LIMIT_RAD:
                return "failed", "tipped", step

            dist_to_goal = math.hypot(goal_xy[0] - rx, goal_xy[1] - ry)
            if dist_to_goal <= reach_tol:
                return "reached", "ok", step

            path_idx = advance_path_index((rx, ry), path_meters, path_idx)
            wp_x, wp_y = get_lookahead_waypoint((rx, ry), path_meters, path_idx, LOOKAHEAD_DIST)

            lidar = self.get_lidar()
            obs = build_obs_3d(lidar, rx, ry, yaw, wp_x, wp_y, vx, wz, prev_ang_action)
            action = self.predict_action(obs)
            v_lin, v_ang = action_to_cmd_vel(action)
            prev_ang_action = float(action[1])

            hit, ok = self._step_physics(diff_drive_to_wheels(v_lin, v_ang), viewer=viewer, speed=speed)
            if not ok:
                return "aborted", "viewer_closed", step
            if hit is not None:
                return "failed", f"collision:{hit}", step

            # Stuck monitor + optional local detour replanning
            rx2, ry2, _, _, _, _, _ = self.get_rover_state()
            if math.hypot(rx2 - stuck_anchor_xy[0], ry2 - stuck_anchor_xy[1]) >= STUCK_MIN_MOVE_M:
                stuck_anchor_xy = (rx2, ry2)
                stuck_steps = 0
            else:
                stuck_steps += 1

            if stuck_steps == REPLAN_STUCK_STEPS and replans_used < MAX_REPLANS_PER_LEG:
                cand_idx = min(path_idx, len(path_cells) - 1)
                blocked_cell = path_cells[cand_idx]
                cur_cell = meters_to_nearest_free_cell(rx2, ry2, temp_blocked)
                if blocked_cell == cur_cell and cand_idx + 1 < len(path_cells):
                    blocked_cell = path_cells[cand_idx + 1]

                if blocked_cell != goal_cell and blocked_cell != cur_cell:
                    temp_blocked.add(blocked_cell)
                    new_path = bfs_grid_path(cur_cell, goal_cell, temp_blocked)
                    if new_path:
                        path_cells = new_path
                        path_meters = path_cells_to_meters(path_cells)
                        path_idx = 0
                        replans_used += 1
                        stuck_steps = 0
                        stuck_anchor_xy = (rx2, ry2)
                        print(
                            f"    [{leg_name}] aisle blocked near {blocked_cell} -> "
                            f"replanned detour ({len(path_cells)} cells)",
                            flush=True,
                        )

            if stuck_steps >= FAIL_STUCK_STEPS:
                return "failed", "stuck", step

        return "failed", "timeout", max_steps

    # --- Complete round-trip mission -----------------------------------------

    def run_round(
        self,
        round_idx: int,
        panel_id: int,
        max_leg_steps: int,
        viewer=None,
        speed: float = 1.0,
        force_reset: bool = True,
    ) -> dict[str, object]:
        if force_reset:
            self.reset_to_hub(viewer=viewer)

        dock_cell = panel_id_to_dock_cell(panel_id)
        dock_xy = grid_to_meters(*dock_cell)
        dock_clear = self.is_dock_clear(panel_id)

        note = "" if dock_clear else " [NOTE: obstacle near dock]"
        print(
            f"\n[Round {round_idx}] Locked Panel #{panel_id:03d} -> "
            f"dock cell {dock_cell} ({dock_xy[0]:.1f}m, {dock_xy[1]:.1f}m){note}",
            flush=True,
        )

        # Highlight target panel bright red while outbound & servicing
        self.highlight_panel(panel_id, (0.95, 0.22, 0.15, 1.0), viewer=viewer)

        t_start = self.data.time

        # Leg 1: Hub -> Target Panel Dock
        out_status, out_reason, out_steps = self._run_leg(
            "OUTBOUND", dock_cell, DOCK_REACH_TOL_M, max_leg_steps, viewer=viewer, speed=speed
        )
        if out_status != "reached":
            print(f"  -> FAILED on OUTBOUND ({out_reason}) after {out_steps * CONTROL_DT:.1f}s sim", flush=True)
            return {
                "panel_id": panel_id,
                "dock_clear": dock_clear,
                "status": out_status,
                "stage": "outbound",
                "reason": out_reason,
                "sim_sec": self.data.time - t_start,
            }
        print(f"  [OUTBOUND] Reached Panel #{panel_id:03d} dock in {out_steps * CONTROL_DT:.1f}s sim", flush=True)

        # Hold: 5-second servicing pause
        hold_status, hold_reason = self._run_hold(SERVICE_HOLD_SEC, "SERVICING", viewer=viewer, speed=speed)
        if hold_status != "reached":
            print(f"  -> FAILED during SERVICING ({hold_reason})", flush=True)
            return {
                "panel_id": panel_id,
                "dock_clear": dock_clear,
                "status": hold_status,
                "stage": "servicing",
                "reason": hold_reason,
                "sim_sec": self.data.time - t_start,
            }

        # Mark panel bright green once servicing finishes
        self.highlight_panel(panel_id, (0.18, 0.80, 0.30, 1.0), viewer=viewer)

        # Leg 2: Target Panel Dock -> Black Hub Pad
        ret_status, ret_reason, ret_steps = self._run_leg(
            "RETURN_HOME", HUB_CELL, HUB_REACH_TOL_M, max_leg_steps, viewer=viewer, speed=speed
        )
        if ret_status != "reached":
            print(f"  -> FAILED on RETURN_HOME ({ret_reason}) after {ret_steps * CONTROL_DT:.1f}s sim", flush=True)
            return {
                "panel_id": panel_id,
                "dock_clear": dock_clear,
                "status": ret_status,
                "stage": "return_home",
                "reason": ret_reason,
                "sim_sec": self.data.time - t_start,
            }

        # Brief settle on the black hub pad
        settle_status, settle_reason = self._run_hold(HUB_SETTLE_SEC, "HUB_SETTLE", viewer=viewer, speed=speed)
        if settle_status != "reached":
            return {
                "panel_id": panel_id,
                "dock_clear": dock_clear,
                "status": settle_status,
                "stage": "hub_settle",
                "reason": settle_reason,
                "sim_sec": self.data.time - t_start,
            }

        total_sim_s = self.data.time - t_start
        print(
            f"  -> SUCCESS! Panel #{panel_id:03d} serviced & rover parked at hub "
            f"(outbound={out_steps * CONTROL_DT:.1f}s, sleep={SERVICE_HOLD_SEC:.0f}s, "
            f"return={ret_steps * CONTROL_DT:.1f}s, total={total_sim_s:.1f}s sim)",
            flush=True,
        )
        return {
            "panel_id": panel_id,
            "dock_clear": dock_clear,
            "status": "reached",
            "stage": "complete",
            "reason": "ok",
            "sim_sec": total_sim_s,
        }


def print_summary(results: list[dict[str, object]], infer_times_ms: list[float]) -> None:
    completed = [r for r in results if r["status"] != "aborted"]
    if not completed:
        print("\nNo rounds completed.")
        return

    n = len(completed)
    ok = sum(1 for r in completed if r["status"] == "reached")
    clear_runs = [r for r in completed if r["dock_clear"]]
    clear_ok = sum(1 for r in clear_runs if r["status"] == "reached")

    reasons: dict[str, int] = {}
    for r in completed:
        if r["status"] != "reached":
            key = f"{r['stage']}:{str(r['reason']).split(':')[0]}"
            reasons[key] = reasons.get(key, 0) + 1

    print("\n================ Phase 3 Mission Scorecard ================")
    print(f"  Total Rounds:        {n}")
    print(f"  Full Round-Trips OK: {ok}/{n} ({100.0 * ok / n:.1f}%)")
    if clear_runs and len(clear_runs) != n:
        print(f"  Clear-Dock Rounds:   {clear_ok}/{len(clear_runs)} ({100.0 * clear_ok / len(clear_runs):.1f}%)")
    if reasons:
        print(f"  Failure Breakdown:   {reasons}")
    if infer_times_ms:
        arr = np.array(infer_times_ms, dtype=np.float64)
        print(f"  ONNX Inference Time: mean={arr.mean():.3f} ms | p95={np.percentile(arr, 95):.3f} ms")
    print("===========================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xml", type=Path, default=DEFAULT_SCENE_XML, help="Path to scene_3d.xml")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX, help="Path to policy_3d.onnx")
    parser.add_argument("--rounds", type=int, default=5, help="Number of mission rounds (default: 5)")
    parser.add_argument("--panel", type=int, default=None, help="Lock a specific panel ID (1..100)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for panel sampling")
    parser.add_argument("--max-leg-steps", type=int, default=450, help="Max 10 Hz steps per leg (default: 450)")
    parser.add_argument("--speed", type=float, default=1.0, help="Viewer playback speed multiplier (default: 1.0)")
    parser.add_argument(
        "--camera",
        type=str,
        default="overview",
        choices=("overview", "rover_chase"),
        help="Initial MuJoCo viewer camera (default: overview)",
    )
    parser.add_argument("--clear-docks-only", action="store_true", help="Sample only panels without an obstacle on their dock")
    parser.add_argument("--reset-each-round", action="store_true", help="Hard-reset rover to (0,0) before every round")
    parser.add_argument("--headless", action="store_true", help="Run fast benchmark without GUI viewer")
    args = parser.parse_args()

    runner = MissionRunner3D(args.xml, args.onnx)
    rng = random.Random(args.seed)

    if args.panel is not None:
        if not (1 <= args.panel <= GRID_N * GRID_N):
            raise ValueError(f"--panel must be in 1..{GRID_N * GRID_N}")
        panel_schedule = [args.panel]
    else:
        pool = list(range(1, GRID_N * GRID_N + 1))
        if args.clear_docks_only:
            pool = [pid for pid in pool if runner.is_dock_clear(pid)]
        panel_schedule = [rng.choice(pool) for _ in range(args.rounds)]

    results: list[dict[str, object]] = []

    def execute_all(viewer=None) -> None:
        prev_ok = False
        for i, pid in enumerate(panel_schedule, start=1):
            # Keep rover parked on hub pad after a clean return unless --reset-each-round is set
            need_reset = args.reset_each_round or (i == 1) or (not prev_ok)
            res = runner.run_round(
                round_idx=i,
                panel_id=pid,
                max_leg_steps=args.max_leg_steps,
                viewer=viewer,
                speed=args.speed,
                force_reset=need_reset,
            )
            results.append(res)
            prev_ok = res["status"] == "reached"
            if res["status"] == "aborted":
                break
        runner.clear_highlight(viewer=viewer)

    if args.headless:
        execute_all(viewer=None)
        print_summary(results, runner.infer_times_ms)
        return

    with mujoco.viewer.launch_passive(runner.model, runner.data) as viewer:
        cam_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
        if cam_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam_id

        execute_all(viewer=viewer)
        print_summary(results, runner.infer_times_ms)
        print("All rounds finished. Press ESC or close the MuJoCo window to exit.")
        while viewer.is_running():
            time.sleep(0.05)


if __name__ == "__main__":
    main()