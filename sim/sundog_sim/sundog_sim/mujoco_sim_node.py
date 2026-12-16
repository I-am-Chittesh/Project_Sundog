"""this is the bridge bw the lap and wtv sbc you rockin
    This is a ROS 2 node that bridges the 3D MuJoCo solar farm simulation to standard ROS 2 topics.

topics:
    /odom                  (nav_msgs/Odometry)       - rover world pose & local velocity
    /scan                  (sensor_msgs/LaserScan)   - 36-ray 360-deg LiDAR (10-deg steps, 6.0 m max)
    /imu/data              (sensor_msgs/Imu)         - chassis orientation, gyro & accelerometer
    /sundog/sim/collision  (std_msgs/String)         - non-ground geom name on contact (empty when clear)

subscribed topics
    /cmd_vel               (geometry_msgs/Twist)     - linear.x (m/s) & angular.z (rad/s)
    /sundog/mission_status (sundog_interfaces/MissionStatus) - colors locked panel red -> green

services
    /sundog/sim/reset      (std_srvs/Trigger)        - resets rover back to black hub pad (0, 0)

how to run for dummies:d
    ros2 launch sundog_sim sim_bridge.launch.py
    ros2 launch sundog_sim sim_bridge.launch.py camera:=rover_chase
    ros2 launch sundog_sim sim_bridge.launch.py use_viewer:=false
"""
from __future__ import annotations

from contextlib import nullcontext
import math
import os
from pathlib import Path
import sys
import time


def _inject_simenv_site_packages() -> None:
    """Allow system ROS 2 Python 3.12 to import mujoco/numpy from ~/simenv cleanly."""
    simenv = Path(os.environ.get("SUNDOG_SIMENV", str(Path.home() / "simenv"))).expanduser()
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_pkgs = simenv / "lib" / py_ver / "site-packages"
    if site_pkgs.is_dir() and str(site_pkgs) not in sys.path:
        sys.path.insert(0, str(site_pkgs))


_inject_simenv_site_packages()

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import Imu, LaserScan  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from sundog_interfaces.msg import MissionStatus  # noqa: E402

# Kinematics & sensor constants (must match sim/mujoco_3d/proxy_rover.xml & sim/rl_3d/obs_utils.py)
CONTROL_DT = 0.1            # 10 Hz physics tick & sensor publish rate
WHEEL_RADIUS = 0.075        # metres
TRACK_WIDTH = 0.390         # metres
TURN_GAIN = 1.45            # compensates for 4-wheel lateral scrub
MAX_WHEEL_RAD_S = 22.0
NUM_LIDAR_RAYS = 36
LIDAR_MIN_RANGE = 0.05
LIDAR_MAX_RANGE = 6.0


def _default_scene_xml() -> str:
    """Resolve sim/mujoco_3d/scene_3d.xml relative to this file (works with --symlink-install)."""
    candidate = Path(__file__).resolve().parents[2] / "mujoco_3d" / "scene_3d.xml"
    if candidate.exists():
        return str(candidate)
    fallback = Path.home() / "jazzy_ws" / "src" / "Project_Sundog" / "sim" / "mujoco_3d" / "scene_3d.xml"
    return str(fallback)


def diff_drive_to_wheels(v_lin: float, v_ang: float) -> np.ndarray:
    """Convert (v_linear m/s, v_angular rad/s) to [FL, FR, RL, RR] rad/s."""
    half_diff = 0.5 * TRACK_WIDTH * v_ang * TURN_GAIN
    w_left = np.clip((v_lin - half_diff) / WHEEL_RADIUS, -MAX_WHEEL_RAD_S, MAX_WHEEL_RAD_S)
    w_right = np.clip((v_lin + half_diff) / WHEEL_RADIUS, -MAX_WHEEL_RAD_S, MAX_WHEEL_RAD_S)
    return np.array([w_left, w_right, w_left, w_right], dtype=np.float64)


class MuJoCoSimNode(Node):
    """Bridges the 3D MuJoCo solar farm scene to ROS 2 Jazzy topics."""

    def __init__(self) -> None:
        super().__init__("mujoco_sim_node")

        self.declare_parameter("scene_xml", _default_scene_xml())
        self.declare_parameter("use_viewer", True)
        self.declare_parameter("camera", "overview")
        self.declare_parameter("cmd_timeout", 0.5)

        scene_xml = Path(str(self.get_parameter("scene_xml").value)).expanduser()
        self.use_viewer = bool(self.get_parameter("use_viewer").value)
        self.camera_name = str(self.get_parameter("camera").value)
        self.cmd_timeout = float(self.get_parameter("cmd_timeout").value)

        if not scene_xml.exists():
            raise FileNotFoundError(
                f"scene_3d.xml not found at '{scene_xml}'. Pass -p scene_xml:=/full/path/to/scene_3d.xml"
            )

        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.substeps = max(1, int(round(CONTROL_DT / self.model.opt.timestep)))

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
        self.accel_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "rover_accel")
            ]
        )
        self.vel_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "rover_vel")
            ]
        )

        # Command watchdog & queued sim actions (applied inside viewer.lock())
        self._cmd_v_lin = 0.0
        self._cmd_v_ang = 0.0
        self._last_cmd_mono = 0.0
        self._reset_requested = False
        self._pending_highlight: tuple[int, tuple[float, float, float, float] | None] | None = None
        self._highlight_backup: dict[str, object] | None = None

        # ROS 2 Publishers
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.imu_pub = self.create_publisher(Imu, "/imu/data", 10)
        self.coll_pub = self.create_publisher(String, "/sundog/sim/collision", 10)

        # ROS 2 Subscribers & Services
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(MissionStatus, "/sundog/mission_status", self._on_mission_status, 10)
        self.create_service(Trigger, "/sundog/sim/reset", self._on_reset_srv)

        self.get_logger().info(
            f"Loaded {scene_xml.name} | substeps={self.substeps} (10 Hz) | "
            f"viewer={self.use_viewer} | camera={self.camera_name} | watchdog={self.cmd_timeout:.2f}s"
        )

    # --- ROS 2 callbacks -----------------------------------------------------

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._cmd_v_lin = float(msg.linear.x)
        self._cmd_v_ang = float(msg.angular.z)
        self._last_cmd_mono = time.monotonic()

    def _on_mission_status(self, msg: MissionStatus) -> None:
        pid = int(msg.panel_id)
        state = msg.state.upper()
        if 1 <= pid <= 100:
            if state in ("OUTBOUND", "SERVICING"):
                self._pending_highlight = (pid, (0.95, 0.22, 0.15, 1.0))  # bright red
            elif state in ("RETURN_HOME", "REACHED"):
                self._pending_highlight = (pid, (0.18, 0.80, 0.30, 1.0))  # bright green
            elif state == "IDLE":
                self._pending_highlight = (0, None)

    def _on_reset_srv(self, _request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        self._reset_requested = True
        self._cmd_v_lin = 0.0
        self._cmd_v_ang = 0.0
        response.success = True
        response.message = "Rover reset to black hub pad (0, 0)."
        self.get_logger().info("Reset requested -> returning proxy rover to hub pad (0, 0).")
        return response

    # --- MuJoCo helpers (called inside viewer.lock()) ------------------------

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

    def _apply_pending_highlight_unlocked(self) -> None:
        if self._pending_highlight is None:
            return
        panel_id, rgba = self._pending_highlight
        self._pending_highlight = None

        if rgba is None or panel_id <= 0:
            self._restore_highlight_unlocked()
            return

        plate_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"plate_{panel_id:03d}")
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"panel_site_{panel_id:03d}")
        if plate_gid < 0:
            return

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
        self.model.geom_matid[plate_gid] = -1
        self.model.geom_rgba[plate_gid] = rgba
        if site_id >= 0:
            self.model.site_rgba[site_id] = [rgba[0], rgba[1], rgba[2], 0.95]
            self.model.site_size[site_id] = [0.18, 0.18, 0.18]

    def _reset_to_hub_unlocked(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        adr = self.free_qpos_adr
        self.data.qpos[adr : adr + 3] = [0.0, 0.0, 0.075]
        self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self._restore_highlight_unlocked()
        mujoco.mj_forward(self.model, self.data)

    def _first_collision_unlocked(self) -> str:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.rover_gids and g2 not in self.rover_gids and g2 != self.ground_gid:
                return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
            if g2 in self.rover_gids and g1 not in self.rover_gids and g1 != self.ground_gid:
                return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
        return ""

    # --- 10 Hz physics step + ROS 2 sensor publishing ------------------------

    def step_and_publish(self, viewer=None) -> None:
        now_mono = time.monotonic()
        if (now_mono - self._last_cmd_mono) > self.cmd_timeout:
            v_lin, v_ang = 0.0, 0.0
        else:
            v_lin, v_ang = self._cmd_v_lin, self._cmd_v_ang

        wheel_ctrl = diff_drive_to_wheels(v_lin, v_ang)

        lock = viewer.lock() if viewer is not None else nullcontext()
        with lock:
            if self._reset_requested:
                self._reset_to_hub_unlocked()
                self._reset_requested = False

            self._apply_pending_highlight_unlocked()

            self.data.ctrl[:4] = wheel_ctrl
            hit_geom = ""
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
                if not hit_geom:
                    hit_geom = self._first_collision_unlocked()

            pos = self.data.xpos[self.base_bid].copy()
            quat_wxyz = self.data.sensordata[self.quat_adr : self.quat_adr + 4].copy()
            gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3].copy()
            accel = self.data.sensordata[self.accel_adr : self.accel_adr + 3].copy()
            vel = self.data.sensordata[self.vel_adr : self.vel_adr + 3].copy()
            raw_lidar = self.data.sensordata[self.lidar_adrs].copy()

        stamp = self.get_clock().now().to_msg()

        # 1. Publish /odom (convert MuJoCo [w, x, y, z] -> ROS [x, y, z, w])
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = float(pos[0])
        odom.pose.pose.position.y = float(pos[1])
        odom.pose.pose.position.z = float(pos[2])
        odom.pose.pose.orientation.x = float(quat_wxyz[1])
        odom.pose.pose.orientation.y = float(quat_wxyz[2])
        odom.pose.pose.orientation.z = float(quat_wxyz[3])
        odom.pose.pose.orientation.w = float(quat_wxyz[0])
        odom.twist.twist.linear.x = float(vel[0])
        odom.twist.twist.linear.y = float(vel[1])
        odom.twist.twist.linear.z = float(vel[2])
        odom.twist.twist.angular.x = float(gyro[0])
        odom.twist.twist.angular.y = float(gyro[1])
        odom.twist.twist.angular.z = float(gyro[2])
        self.odom_pub.publish(odom)

        # 2. Publish /scan (36 rays CCW from +X in 10-deg steps)
        ranges = np.where(raw_lidar < 0.0, LIDAR_MAX_RANGE, np.minimum(raw_lidar, LIDAR_MAX_RANGE))
        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = "lidar_link"
        scan.angle_min = 0.0
        scan.angle_increment = (2.0 * math.pi) / float(NUM_LIDAR_RAYS)
        scan.angle_max = scan.angle_min + (NUM_LIDAR_RAYS - 1) * scan.angle_increment
        scan.time_increment = 0.0
        scan.scan_time = CONTROL_DT
        scan.range_min = LIDAR_MIN_RANGE
        scan.range_max = LIDAR_MAX_RANGE
        scan.ranges = ranges.astype(float).tolist()
        self.scan_pub.publish(scan)

        # 3. Publish /imu/data
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "imu_link"
        imu.orientation.x = float(quat_wxyz[1])
        imu.orientation.y = float(quat_wxyz[2])
        imu.orientation.z = float(quat_wxyz[3])
        imu.orientation.w = float(quat_wxyz[0])
        imu.angular_velocity.x = float(gyro[0])
        imu.angular_velocity.y = float(gyro[1])
        imu.angular_velocity.z = float(gyro[2])
        imu.linear_acceleration.x = float(accel[0])
        imu.linear_acceleration.y = float(accel[1])
        imu.linear_acceleration.z = float(accel[2])
        self.imu_pub.publish(imu)

        # 4. Publish /sundog/sim/collision
        coll_msg = String()
        coll_msg.data = hit_geom
        self.coll_pub.publish(coll_msg)


def _spin_sleep(node: Node, duration_sec: float) -> None:
    """Sleep up to duration_sec while draining incoming ROS 2 callbacks promptly."""
    deadline = time.perf_counter() + duration_sec
    while rclpy.ok():
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            break
        rclpy.spin_once(node, timeout_sec=min(0.01, remaining))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MuJoCoSimNode()

    try:
        if node.use_viewer:
            with mujoco.viewer.launch_passive(node.model, node.data) as viewer:
                cam_id = mujoco.mj_name2id(node.model, mujoco.mjtObj.mjOBJ_CAMERA, node.camera_name)
                if cam_id >= 0:
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = cam_id

                while rclpy.ok() and viewer.is_running():
                    t0 = time.perf_counter()
                    for _ in range(10):
                        rclpy.spin_once(node, timeout_sec=0.0)
                    node.step_and_publish(viewer=viewer)
                    viewer.sync()
                    _spin_sleep(node, CONTROL_DT - (time.perf_counter() - t0))
        else:
            while rclpy.ok():
                t0 = time.perf_counter()
                for _ in range(10):
                    rclpy.spin_once(node, timeout_sec=0.0)
                node.step_and_publish(viewer=None)
                _spin_sleep(node, CONTROL_DT - (time.perf_counter() - t0))
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()