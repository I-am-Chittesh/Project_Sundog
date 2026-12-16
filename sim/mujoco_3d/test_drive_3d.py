"""okay so like i have 0 idea why my lap tweakin over this simple world file but will just hope it'll 
get better.
So this is a simple test drive of the rover in the world.
the world files are the same directory but in mujoco folder.


Usage:
    python test_drive_3d.py             # interactive 3D viewer (real-time)
    python test_drive_3d.py --headless  # fast verification without GUI
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

SCENE_XML = Path(__file__).parent / "scene_3d.xml"

WHEEL_RADIUS = 0.075       # metres
TRACK_WIDTH = 0.390        # metres (y = +-0.195)
TURN_GAIN = 1.45           # compensates for 4-wheel lateral tire scrub during turns
MAX_WHEEL_RAD_S = 22.0
NUM_LIDAR_RAYS = 36
LIDAR_MAX_RANGE = 6.0


def diff_drive_to_wheels(v_lin: float, v_ang: float) -> np.ndarray:
    """Convert (v_linear m/s, v_angular rad/s) to [FL, FR, RL, RR] rad/s."""
    half_diff = 0.5 * TRACK_WIDTH * v_ang * TURN_GAIN
    w_left = np.clip((v_lin - half_diff) / WHEEL_RADIUS, -MAX_WHEEL_RAD_S, MAX_WHEEL_RAD_S)
    w_right = np.clip((v_lin + half_diff) / WHEEL_RADIUS, -MAX_WHEEL_RAD_S, MAX_WHEEL_RAD_S)
    return np.array([w_left, w_right, w_left, w_right], dtype=np.float64)


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo quaternion [w, x, y, z] to (roll, pitch, yaw) in radians."""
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


def get_lidar_ranges(model: mujoco.MjModel, data: mujoco.MjData, lidar_adrs: np.ndarray) -> np.ndarray:
    """Read 36 rangefinder rays in metres; misses (-1) map to LIDAR_MAX_RANGE."""
    raw = data.sensordata[lidar_adrs]
    return np.where(raw < 0.0, LIDAR_MAX_RANGE, np.minimum(raw, LIDAR_MAX_RANGE))


def get_rover_collisions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rover_gids: set[int],
    ground_gid: int,
) -> list[str]:
    """Return names of non-ground geoms currently touching any rover body/wheel."""
    hits: list[str] = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in rover_gids and g2 not in rover_gids and g2 != ground_gid:
            hits.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}")
        elif g2 in rover_gids and g1 not in rover_gids and g1 != ground_gid:
            hits.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}")
    return hits


def scripted_cmd(sim_t: float) -> tuple[float, float, str]:
    """Safe 10-second scripted drive from hub (0, 0) -> east -> turn left -> north -> stop."""
    if sim_t < 0.5:
        return 0.0, 0.0, "SETTLE"
    if sim_t < 3.5:
        return 0.6, 0.0, "FORWARD (+X)"
    if sim_t < 5.3:
        return 0.0, 0.9, "TURN LEFT (+90 deg)"
    if sim_t < 8.3:
        return 0.6, 0.0, "FORWARD (+Y)"
    return 0.0, 0.0, "STOP & HOLD"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=SCENE_XML, help="Path to scene_3d.xml")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI viewer")
    parser.add_argument("--duration", type=float, default=10.0, help="Test duration in sim seconds")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Resolve sensor addresses and body/geom IDs once
    lidar_adrs = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"lidar_{i:02d}")]
         for i in range(NUM_LIDAR_RAYS)],
        dtype=np.int32,
    )
    quat_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "rover_quat")]
    gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "rover_gyro")]
    vel_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "rover_vel")]

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover_base")
    ground_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    rover_bids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("rover_base", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")
    }
    rover_gids = {gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) in rover_bids}

    print(f"Loaded {args.xml.name}: bodies={model.nbody}, geoms={model.ngeom}, "
          f"actuators={model.nu}, sensors={model.nsensor}, dt={model.opt.timestep}s")

    dt = model.opt.timestep
    substeps_per_tick = int(round(0.1 / dt))  # 10 Hz control rate (50 substeps @ 0.002s)
    total_ticks = int(round(args.duration / 0.1))

    def step_once(tick: int) -> None:
        sim_t = data.time
        v_cmd, w_cmd, label = scripted_cmd(sim_t)
        data.ctrl[:4] = diff_drive_to_wheels(v_cmd, w_cmd)

        hits_seen: set[str] = set()
        for _ in range(substeps_per_tick):
            mujoco.mj_step(model, data)
            hits_seen.update(get_rover_collisions(model, data, rover_gids, ground_gid))

        if tick % 5 == 0:  # print every 0.5 sim seconds
            pos = data.xpos[base_bid]
            roll, pitch, yaw = quat_to_rpy(data.sensordata[quat_adr : quat_adr + 4])
            vx = float(data.sensordata[vel_adr])
            wz = float(data.sensordata[gyro_adr + 2])
            ranges = get_lidar_ranges(model, data, lidar_adrs)
            hit_str = ",".join(sorted(hits_seen)) if hits_seen else "none"
            print(
                f"t={data.time:4.1f}s [{label:<19}] "
                f"pos=({pos[0]:5.2f},{pos[1]:5.2f},{pos[2]:4.2f}) "
                f"yaw={math.degrees(yaw):6.1f}deg tilt=({math.degrees(roll):+4.1f},{math.degrees(pitch):+4.1f}) "
                f"v={vx:+.2f}m/s w={wz:+.2f}rad/s | "
                f"lidar F/L/B/R=({ranges[0]:.2f},{ranges[9]:.2f},{ranges[18]:.2f},{ranges[27]:.2f}) "
                f"min={ranges.min():.2f}m hits={hit_str}"
            )

    if args.headless:
        for tick in range(total_ticks):
            step_once(tick)
        print("Headless Phase 1 verification complete.")
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Start on rover_chase camera so you can see the rover on the black pad right away
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_chase")
        if cam_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam_id

        for tick in range(total_ticks):
            if not viewer.is_running():
                break
            t0 = time.perf_counter()
            step_once(tick)
            viewer.sync()
            sleep_s = 0.1 - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)

        print("Scripted maneuver finished. Press ESC or close the MuJoCo window to exit.")
        while viewer.is_running():
            time.sleep(0.05)


if __name__ == "__main__":
    main()