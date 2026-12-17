"""
full final autonomous pi control file
"""
from __future__ import annotations

import math
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import String
from sundog_interfaces.msg import MissionStatus, PanelTarget

from sundog_nav.grid_planner import SolarFarmGridPlanner
from sundog_nav.obs_builder import (
    action_to_cmd_vel,
    build_obs_3d,
    laser_scan_to_36_rays,
    quat_xyzw_to_rpy,
)


class MissionRLNode(Node):
    """Stateful ROS 2 autonomy node executing BFS guidance + ONNX 3D RL control."""

    def __init__(self) -> None:
        super().__init__("mission_rl_node")

        # Declare parameters matching config/farm_layout.yaml
        self.declare_parameter("grid_n", 10)
        self.declare_parameter("cell_size", 1.5)
        self.declare_parameter("control_hz", 10.0)
        self.declare_parameter("lookahead_dist", 2.25)
        self.declare_parameter("max_lin_vel", 1.0)
        self.declare_parameter("max_rev_vel", 0.35)
        self.declare_parameter("max_ang_vel", 1.5)
        self.declare_parameter("dock_reach_tol", 0.42)
        self.declare_parameter("hub_reach_tol", 0.45)
        self.declare_parameter("service_hold_sec", 5.0)
        self.declare_parameter("hub_settle_sec", 1.0)
        self.declare_parameter("max_leg_sec", 45.0)
        self.declare_parameter("tip_limit_deg", 30.0)
        self.declare_parameter("replan_stuck_sec", 2.5)
        self.declare_parameter("fail_stuck_sec", 6.0)
        self.declare_parameter("stuck_min_move", 0.15)
        self.declare_parameter("max_replans_per_leg", 2)
        self.declare_parameter("sensor_timeout_sec", 1.5)
        self.declare_parameter("intra_op_threads", 2)
        self.declare_parameter("model_path", "")

        grid_n = int(self.get_parameter("grid_n").value)
        cell_size = float(self.get_parameter("cell_size").value)
        self.control_hz = float(self.get_parameter("control_hz").value)
        self.control_dt = 1.0 / max(self.control_hz, 1.0)
        self.lookahead_dist = float(self.get_parameter("lookahead_dist").value)
        self.max_lin_vel = float(self.get_parameter("max_lin_vel").value)
        self.max_rev_vel = float(self.get_parameter("max_rev_vel").value)
        self.max_ang_vel = float(self.get_parameter("max_ang_vel").value)
        self.dock_reach_tol = float(self.get_parameter("dock_reach_tol").value)
        self.hub_reach_tol = float(self.get_parameter("hub_reach_tol").value)
        self.service_hold_ticks = max(1, int(round(float(self.get_parameter("service_hold_sec").value) / self.control_dt)))
        self.hub_settle_ticks = max(1, int(round(float(self.get_parameter("hub_settle_sec").value) / self.control_dt)))
        self.max_leg_ticks = max(10, int(round(float(self.get_parameter("max_leg_sec").value) / self.control_dt)))
        self.tip_limit_rad = math.radians(float(self.get_parameter("tip_limit_deg").value))
        self.replan_stuck_ticks = max(5, int(round(float(self.get_parameter("replan_stuck_sec").value) / self.control_dt)))
        self.fail_stuck_ticks = max(10, int(round(float(self.get_parameter("fail_stuck_sec").value) / self.control_dt)))
        self.stuck_min_move = float(self.get_parameter("stuck_min_move").value)
        self.max_replans_per_leg = int(self.get_parameter("max_replans_per_leg").value)
        self.sensor_timeout_sec = float(self.get_parameter("sensor_timeout_sec").value)
        intra_threads = int(self.get_parameter("intra_op_threads").value)

        self.planner = SolarFarmGridPlanner(grid_n=grid_n, cell_size=cell_size)

        # Resolve and load ONNX Runtime policy
        onnx_path = self._resolve_model_path(str(self.get_parameter("model_path").value))
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, intra_threads)
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Warm up ONNX Runtime once so first real step has zero cold-start latency spike
        _ = self.session.run([self.output_name], {self.input_name: np.zeros((1, 41), dtype=np.float32)})

        # Latest sensor state
        self._odom_received = False
        self._scan_received = False
        self._last_odom_mono = 0.0
        self._last_scan_mono = 0.0
        self._rx = 0.0
        self._ry = 0.0
        self._yaw = 0.0
        self._roll = 0.0
        self._pitch = 0.0
        self._v_lin = 0.0
        self._v_ang = 0.0
        self._lidar_36 = np.full((36,), 6.0, dtype=np.float32)
        self._latest_collision = ""
        self._last_wait_log_mono = 0.0

        # Mission FSM state
        self.state = "IDLE"
        self.reason = "ok"
        self.active_panel_id = 0
        self.path_cells: list[tuple[int, int]] = []
        self.path_meters: list[tuple[float, float]] = []
        self.path_idx = 0
        self.goal_cell = self.planner.hub_cell
        self.goal_xy = (0.0, 0.0)
        self.reach_tol = self.dock_reach_tol

        self.leg_ticks = 0
        self.hold_ticks = 0
        self.prev_ang_action = 0.0
        self.stuck_anchor_xy = (0.0, 0.0)
        self.stuck_ticks = 0
        self.temp_blocked: set[tuple[int, int]] = set()
        self.replans_used = 0
        self.last_infer_ms = 0.0

        # Publishers
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.status_pub = self.create_publisher(MissionStatus, "/sundog/mission_status", 10)

        # Subscribers
        self.create_subscription(PanelTarget, "/sundog/target_panel", self._on_target_panel, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.create_subscription(Imu, "/imu/data", self._on_imu, 10)
        self.create_subscription(String, "/sundog/sim/collision", self._on_collision, 10)

        # 10 Hz control loop timer
        self.timer = self.create_timer(self.control_dt, self._control_tick)

        self.get_logger().info(
            f"SunDog MissionRLNode ready | model={onnx_path.name} | "
            f"rate={self.control_hz:.1f} Hz | threads={intra_threads} | waiting for /sundog/target_panel"
        )

    @staticmethod
    def _resolve_model_path(override: str) -> Path:
        if override:
            p = Path(override).expanduser()
            if p.exists():
                return p
            raise FileNotFoundError(f"Configured model_path does not exist: {p}")

        share_model = Path(get_package_share_directory("sundog_nav")) / "models" / "policy_3d.onnx"
        if share_model.exists():
            return share_model

        local_model = Path(__file__).resolve().parents[1] / "models" / "policy_3d.onnx"
        if local_model.exists():
            return local_model

        raise FileNotFoundError(
            "policy_3d.onnx not found in sundog_nav/models/. "
            "Copy sim/rl_3d/models/policy_3d.onnx into ros2/sundog_nav/models/ and rebuild."
        )

    # --- Sensor & dispatch callbacks -----------------------------------------

    def _on_odom(self, msg: Odometry) -> None:
        self._rx = float(msg.pose.pose.position.x)
        self._ry = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        roll, pitch, yaw = quat_xyzw_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        self._yaw = yaw
        # Use odom roll/pitch as fallback if /imu/data is absent
        self._roll = roll
        self._pitch = pitch
        self._v_lin = float(msg.twist.twist.linear.x)
        self._v_ang = float(msg.twist.twist.angular.z)
        self._odom_received = True
        self._last_odom_mono = time.monotonic()

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        roll, pitch, _ = quat_xyzw_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        self._roll = roll
        self._pitch = pitch

    def _on_scan(self, msg: LaserScan) -> None:
        self._lidar_36 = laser_scan_to_36_rays(
            msg.ranges,
            float(msg.angle_min),
            float(msg.angle_increment),
            range_min=float(msg.range_min) if msg.range_min > 0.0 else 0.05,
        )
        self._scan_received = True
        self._last_scan_mono = time.monotonic()

    def _on_collision(self, msg: String) -> None:
        self._latest_collision = msg.data.strip()

    def _on_target_panel(self, msg: PanelTarget) -> None:
        pid = int(msg.panel_id)

        # Panel ID 0 acts as an immediate emergency stop / abort to IDLE
        if pid == 0:
            self.get_logger().warn("Abort signal received (panel_id=0) -> stopping rover & returning to IDLE.")
            self.state = "IDLE"
            self.reason = "aborted"
            self.active_panel_id = 0
            self._publish_cmd(0.0, 0.0)
            self._publish_status(0.0)
            return

        if not self.planner.is_valid_panel_id(pid):
            self.get_logger().error(f"Rejected invalid panel_id={pid} (expected 1..100).")
            self.active_panel_id = pid
            self.state = "FAILED"
            self.reason = "invalid_panel"
            self._publish_cmd(0.0, 0.0)
            self._publish_status(0.0)
            return

        if self.state in ("OUTBOUND", "SERVICING", "RETURN_HOME", "HUB_SETTLE"):
            self.get_logger().warn(
                f"Mission already active ({self.state} for Panel #{self.active_panel_id:03d}); "
                f"ignoring Panel #{pid:03d} (send panel_id=0 to abort)."
            )
            return

        if not self._sensors_fresh():
            self.get_logger().error("Cannot start mission: no fresh /odom and /scan from rover/sim.")
            self.active_panel_id = pid
            self.state = "FAILED"
            self.reason = "no_sensors"
            self._publish_cmd(0.0, 0.0)
            self._publish_status(0.0)
            return

        self.active_panel_id = pid
        self._latest_collision = ""
        dock_cell = self.planner.panel_id_to_dock_cell(pid)
        if not self._start_leg("OUTBOUND", dock_cell, self.dock_reach_tol):
            self._fail_mission("no_path")
            return

        src = msg.source if msg.source else "dispatch"
        self.get_logger().info(
            f"[DISPATCH:{src}] Locked Panel #{pid:03d} (severity={msg.severity:.2f}) -> "
            f"OUTBOUND to dock {dock_cell} ({self.goal_xy[0]:.1f}m, {self.goal_xy[1]:.1f}m) | "
            f"path={len(self.path_cells)} cells"
        )
        self._publish_status(self._dist_to_goal())

    # --- Helpers -------------------------------------------------------------

    def _sensors_fresh(self) -> bool:
        if not (self._odom_received and self._scan_received):
            return False
        now = time.monotonic()
        return (now - self._last_odom_mono) <= self.sensor_timeout_sec and (
            now - self._last_scan_mono
        ) <= self.sensor_timeout_sec

    def _dist_to_goal(self) -> float:
        return math.hypot(self.goal_xy[0] - self._rx, self.goal_xy[1] - self._ry)

    def _publish_cmd(self, v_lin: float, v_ang: float) -> None:
        twist = Twist()
        twist.linear.x = float(v_lin)
        twist.angular.z = float(v_ang)
        self.cmd_pub.publish(twist)

    def _publish_status(self, dist_to_goal: float) -> None:
        st = MissionStatus()
        st.panel_id = int(self.active_panel_id)
        # Map internal HUB_SETTLE cleanly to RETURN_HOME for external listeners
        st.state = "RETURN_HOME" if self.state == "HUB_SETTLE" else self.state
        st.reason = self.reason
        st.dist_to_goal = float(dist_to_goal)
        st.infer_ms = float(self.last_infer_ms)
        self.status_pub.publish(st)

    def _start_leg(self, state_name: str, goal_cell: tuple[int, int], reach_tol: float) -> bool:
        start_cell = self.planner.meters_to_nearest_free_cell(self._rx, self._ry)
        path_cells = self.planner.bfs_path(start_cell, goal_cell)
        if not path_cells:
            return False

        self.state = state_name
        self.reason = "ok"
        self.goal_cell = goal_cell
        self.path_cells = path_cells
        self.path_meters = self.planner.path_cells_to_meters(path_cells)
        self.path_idx = 0
        self.goal_xy = self.path_meters[-1]
        self.reach_tol = reach_tol

        self.leg_ticks = 0
        self.prev_ang_action = 0.0
        self.stuck_anchor_xy = (self._rx, self._ry)
        self.stuck_ticks = 0
        self.temp_blocked = set()
        self.replans_used = 0
        return True

    def _fail_mission(self, reason: str) -> None:
        dist = self._dist_to_goal()
        self.get_logger().error(
            f"[FAILED] Panel #{self.active_panel_id:03d} failed during {self.state} "
            f"(reason={reason}, dist={dist:.2f}m)"
        )
        self.state = "FAILED"
        self.reason = reason
        self._publish_cmd(0.0, 0.0)
        self._publish_status(dist)

    def _predict_action(self, obs: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        out = self.session.run([self.output_name], {self.input_name: obs[None, :]})[0][0]
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return np.clip(out, -1.0, 1.0)

    # --- 10 Hz Control Loop --------------------------------------------------

    def _control_tick(self) -> None:
        if self.state in ("IDLE", "REACHED", "FAILED"):
            return

        if not self._sensors_fresh():
            self._publish_cmd(0.0, 0.0)
            now = time.monotonic()
            if now - self._last_wait_log_mono >= 2.0:
                self._last_wait_log_mono = now
                self.get_logger().warn("Sensor stream stale (/odom or /scan); holding zero velocity.")
            return

        # Safety checks: collision & tip-over
        if self._latest_collision:
            self._fail_mission(f"collision:{self._latest_collision}")
            return
        if abs(self._roll) > self.tip_limit_rad or abs(self._pitch) > self.tip_limit_rad:
            self._fail_mission("tipped")
            return

        # State: 5-second servicing pause at target solar panel
        if self.state == "SERVICING":
            self._publish_cmd(0.0, 0.0)
            self.hold_ticks += 1
            if self.hold_ticks % int(round(self.control_hz)) == 0:
                sec = self.hold_ticks * self.control_dt
                total = self.service_hold_ticks * self.control_dt
                self.get_logger().info(
                    f"[SERVICING] Panel #{self.active_panel_id:03d} cleaning hold... {sec:.0f}/{total:.0f}s"
                )
            self._publish_status(self._dist_to_goal())

            if self.hold_ticks >= self.service_hold_ticks:
                if not self._start_leg("RETURN_HOME", self.planner.hub_cell, self.hub_reach_tol):
                    self._fail_mission("no_path")
                    return
                self.get_logger().info(
                    f"[RETURN_HOME] Panel #{self.active_panel_id:03d} serviced -> "
                    f"returning to black hub pad (path={len(self.path_cells)} cells)"
                )
                self._publish_status(self._dist_to_goal())
            return

        # State: brief brake settle on the black hub pad before declaring REACHED
        if self.state == "HUB_SETTLE":
            self._publish_cmd(0.0, 0.0)
            self.hold_ticks += 1
            if self.hold_ticks >= self.hub_settle_ticks:
                self.state = "REACHED"
                self.reason = "ok"
                self.get_logger().info(
                    f"[REACHED] Mission complete for Panel #{self.active_panel_id:03d}! "
                    f"Rover parked on hub pad (last ONNX infer={self.last_infer_ms:.2f} ms)."
                )
                self._publish_status(self._dist_to_goal())
            return

        # States: OUTBOUND or RETURN_HOME (BFS lookahead + ONNX 3D RL inference)
        dist = self._dist_to_goal()
        if dist <= self.reach_tol:
            self._publish_cmd(0.0, 0.0)
            self.hold_ticks = 0
            if self.state == "OUTBOUND":
                self.state = "SERVICING"
                self.get_logger().info(
                    f"[OUTBOUND] Reached Panel #{self.active_panel_id:03d} dock "
                    f"({self.leg_ticks * self.control_dt:.1f}s) -> starting 5s SERVICING hold."
                )
                self._publish_status(dist)
            else:
                self.state = "HUB_SETTLE"
                self.get_logger().info(
                    f"[RETURN_HOME] Reached black hub pad ({self.leg_ticks * self.control_dt:.1f}s) -> settling."
                )
                self._publish_status(dist)
            return

        self.leg_ticks += 1
        if self.leg_ticks > self.max_leg_ticks:
            self._fail_mission("timeout")
            return

        # Stuck monitor + local detour replanning
        if math.hypot(self._rx - self.stuck_anchor_xy[0], self._ry - self.stuck_anchor_xy[1]) >= self.stuck_min_move:
            self.stuck_anchor_xy = (self._rx, self._ry)
            self.stuck_ticks = 0
        else:
            self.stuck_ticks += 1

        if self.stuck_ticks == self.replan_stuck_ticks and self.replans_used < self.max_replans_per_leg:
            cand_idx = min(self.path_idx, len(self.path_cells) - 1)
            blocked_cell = self.path_cells[cand_idx]
            cur_cell = self.planner.meters_to_nearest_free_cell(self._rx, self._ry, self.temp_blocked)
            if blocked_cell == cur_cell and cand_idx + 1 < len(self.path_cells):
                blocked_cell = self.path_cells[cand_idx + 1]

            if blocked_cell != self.goal_cell and blocked_cell != cur_cell:
                self.temp_blocked.add(blocked_cell)
                new_path = self.planner.bfs_path(cur_cell, self.goal_cell, self.temp_blocked)
                if new_path:
                    self.path_cells = new_path
                    self.path_meters = self.planner.path_cells_to_meters(new_path)
                    self.path_idx = 0
                    self.replans_used += 1
                    self.stuck_ticks = 0
                    self.stuck_anchor_xy = (self._rx, self._ry)
                    self.get_logger().warn(
                        f"[{self.state}] Aisle blocked near {blocked_cell} -> "
                        f"replanned detour ({len(new_path)} cells)."
                    )

        if self.stuck_ticks >= self.fail_stuck_ticks:
            self._fail_mission("stuck")
            return

        # Advance carrot waypoint, run ONNX actor, publish /cmd_vel
        self.path_idx = self.planner.advance_path_index((self._rx, self._ry), self.path_meters, self.path_idx)
        wp_x, wp_y = self.planner.get_lookahead_waypoint(
            (self._rx, self._ry), self.path_meters, self.path_idx, self.lookahead_dist
        )

        obs = build_obs_3d(
            self._lidar_36,
            self._rx,
            self._ry,
            self._yaw,
            wp_x,
            wp_y,
            self._v_lin,
            self._v_ang,
            self.prev_ang_action,
            max_lin_vel=self.max_lin_vel,
            max_ang_vel=self.max_ang_vel,
        )
        action = self._predict_action(obs)
        v_lin, v_ang = action_to_cmd_vel(
            action,
            max_lin_vel=self.max_lin_vel,
            max_rev_vel=self.max_rev_vel,
            max_ang_vel=self.max_ang_vel,
        )
        self.prev_ang_action = float(action[1])

        self._publish_cmd(v_lin, v_ang)
        self._publish_status(dist)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionRLNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Send one final zero-velocity command before shutting down
        try:
            node._publish_cmd(0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()