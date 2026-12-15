"""Generate the SunDog 10x10 solar-farm MuJoCo model.

Usage:
    python build_farm.py                          # 30 obstacles, default seed
    python build_farm.py --obstacles 40 --seed 7  # different layout
    python build_farm.py --validate               # also load the XML in MuJoCo
"""
from __future__ import annotations

import argparse
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path


GRID_N = 10                   # 10x10 panels (100 total)
GRID_MAX = 2 * GRID_N         # aisle grid spans 0..20 (21x21 cells)
CELL_SIZE = 1.5               # metres per grid step
HUB_CELL = (0, 0)
HUB_KEEPOUT = 1               # no obstacles within this many cells of the hub
WALL_MARGIN = CELL_SIZE * 0.6
GROUND_BORDER_CELLS = 3       # ground extends this many cells beyond the grid

# --- Panel geometry (half-sizes, metres) -------------------------------------
POST_HALF = (0.12, 0.12, 0.48)
PLATE_HALF = (0.60, 0.52, 0.03)
PLATE_HEIGHT = 1.00
PLATE_TILT_DEG = 15

DEFAULT_OBSTACLES = 30
DEFAULT_SEED = 0              # fixed default so runs are reproducible
OUT_XML = Path(__file__).parent / "solar_farm_10x10.xml"


def grid_to_meters(gx: int, gy: int) -> tuple[float, float]:
    return gx * CELL_SIZE, gy * CELL_SIZE


def fmt(*vals: float, nd: int = 3) -> str:
    """Format numbers as a space-separated MuJoCo attribute string."""
    return " ".join(f"{v:.{nd}f}" for v in vals)


def add(parent: ET.Element, tag: str, **attrs) -> ET.Element:
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def panel_cell(col: int, row: int) -> tuple[int, int]:
    return 2 * col + 1, 2 * row + 1


def panel_name(col: int, row: int) -> str:
    return f"{row * GRID_N + col + 1:03d}"


def add_assets(root: ET.Element, ground_tiles: float) -> None:
    asset = add(root, "asset")
    add(asset, "texture", name="sky", type="skybox", builtin="gradient",
        rgb1="0.45 0.72 0.96", rgb2="0.85 0.94 1.00", width=512, height=512)
    add(asset, "texture", name="grass_tex", type="2d", builtin="checker",
        rgb1="0.34 0.62 0.26", rgb2="0.28 0.54 0.22", width=512, height=512)
    add(asset, "material", name="ground_mat", texture="grass_tex",
        texrepeat=fmt(ground_tiles, ground_tiles, nd=2), specular=0.05, shininess=0.05)
    add(asset, "material", name="panel_mat", rgba="0.14 0.34 0.65 1", specular=0.6, shininess=0.5)
    add(asset, "material", name="post_mat", rgba="0.65 0.68 0.70 1")
    add(asset, "material", name="hub_mat", rgba="0.07 0.07 0.08 1", specular=0.2, shininess=0.2)
    add(asset, "material", name="wall_mat", rgba="0.68 0.70 0.72 1")
    # Obstacle materials (compatible with all MuJoCo versions)
    add(asset, "material", name="rock_mat", rgba="0.46 0.43 0.39 1", specular=0.1, shininess=0.1)
    add(asset, "material", name="crate_mat", rgba="0.62 0.44 0.24 1", specular=0.1, shininess=0.1)
    add(asset, "material", name="log_mat", rgba="0.36 0.24 0.14 1", specular=0.1, shininess=0.1)
    add(asset, "material", name="bollard_mat", rgba="0.92 0.36 0.08 1", specular=0.3, shininess=0.3)


def add_environment(world: ET.Element, span: float, center: float) -> None:
    add(world, "light", name="sun", pos=fmt(center, center, 28), dir="0 0 -1",
        diffuse="1.0 1.0 0.95", ambient="0.35 0.35 0.35")
    add(world, "camera", name="overview", pos=fmt(center, -span * 0.35, span * 0.75),
        xyaxes="1 0 0 0 0.85 0.5")

    # Grass ground: half-extent is a whole number of cells so checks line up with the grid.
    half = (GRID_MAX / 2 + GROUND_BORDER_CELLS) * CELL_SIZE
    add(world, "geom", name="ground", type="plane", size=fmt(half, half, 0.1),
        pos=fmt(center, center, 0), material="ground_mat")

    # Black hub pad: visual marker only (no collision), plus a site to reference it.
    hx, hy = grid_to_meters(*HUB_CELL)
    add(world, "geom", name="hub_pad", type="box", size="0.55 0.55 0.01",
        pos=fmt(hx, hy, 0.01), material="hub_mat", contype=0, conaffinity=0)
    add(world, "site", name="hub_site", pos=fmt(hx, hy, 0.05), size=0.05, rgba="1 1 1 0.5")

    # Boundary walls around the [0..GRID_MAX] grid.
    wall_len, wall_h = center + WALL_MARGIN, 0.4
    far = span + WALL_MARGIN
    for name, pos, size in [
        ("wall_south", (center, -WALL_MARGIN), (wall_len, 0.1)),
        ("wall_north", (center, far), (wall_len, 0.1)),
        ("wall_west", (-WALL_MARGIN, center), (0.1, wall_len)),
        ("wall_east", (far, center), (0.1, wall_len)),
    ]:
        add(world, "geom", name=name, type="box", pos=fmt(*pos, wall_h),
            size=fmt(*size, wall_h), material="wall_mat")


def add_panels(world: ET.Element) -> set[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    for col in range(GRID_N):
        for row in range(GRID_N):
            gx, gy = panel_cell(col, row)
            cells.add((gx, gy))
            px, py = grid_to_meters(gx, gy)
            n = panel_name(col, row)
            body = add(world, "body", name=f"panel_{n}", pos=fmt(px, py, 0, nd=2))
            add(body, "geom", name=f"post_{n}", type="box", size=fmt(*POST_HALF),
                pos=fmt(0, 0, POST_HALF[2]), material="post_mat")
            add(body, "geom", name=f"plate_{n}", type="box", size=fmt(*PLATE_HALF),
                pos=fmt(0, 0, PLATE_HEIGHT), euler=f"{PLATE_TILT_DEG} 0 0", material="panel_mat")
            add(body, "site", name=f"panel_site_{n}", pos=fmt(0, 0, PLATE_HEIGHT + 0.05),
                size=0.04, rgba="1 1 0 0")
    return cells


def add_obstacles(world: ET.Element, rng: random.Random,
                  panel_cells: set[tuple[int, int]], num_obstacles: int) -> int:
    hx, hy = HUB_CELL
    free = [
        (gx, gy)
        for gx in range(GRID_MAX + 1)
        for gy in range(GRID_MAX + 1)
        if (gx, gy) not in panel_cells
        and max(abs(gx - hx), abs(gy - hy)) > HUB_KEEPOUT
    ]
    chosen = rng.sample(free, k=min(max(num_obstacles, 0), len(free)))
    obs_types = ("rock", "crate", "log", "bollard")

    for i, (gx, gy) in enumerate(chosen, start=1):
        mx, my = grid_to_meters(gx, gy)
        mx += rng.uniform(-0.15, 0.15)
        my += rng.uniform(-0.15, 0.15)
        kind = rng.choice(obs_types)

        if kind == "rock":
            rx, ry, rz = rng.uniform(0.22, 0.36), rng.uniform(0.20, 0.34), rng.uniform(0.18, 0.30)
            add(world, "geom", name=f"obs_{i:02d}_rock", type="ellipsoid",
                size=fmt(rx, ry, rz, nd=2), pos=fmt(mx, my, rz * 0.65, nd=2),
                euler=f"{rng.uniform(-12, 12):.1f} 0 {rng.uniform(0, 180):.1f}", material="rock_mat")

        elif kind == "crate":
            sx, sy, sz = rng.uniform(0.20, 0.30), rng.uniform(0.20, 0.30), rng.uniform(0.18, 0.28)
            add(world, "geom", name=f"obs_{i:02d}_crate", type="box",
                size=fmt(sx, sy, sz, nd=2), pos=fmt(mx, my, sz, nd=2),
                euler=f"0 0 {rng.uniform(0, 90):.1f}", material="crate_mat")

        elif kind == "log":
            # A lying cylinder is defined by its end points (fromto). Using
            # euler="90 0 yaw" would spin the log about its own axis, so every
            # log would point the same way.
            rad, half_len = rng.uniform(0.10, 0.15), rng.uniform(0.28, 0.42)
            yaw = math.radians(rng.uniform(0, 180))
            dx, dy = half_len * math.cos(yaw), half_len * math.sin(yaw)
            add(world, "geom", name=f"obs_{i:02d}_log", type="cylinder",
                size=fmt(rad, nd=2),
                fromto=fmt(mx - dx, my - dy, rad, mx + dx, my + dy, rad, nd=3),
                material="log_mat")

        else:  # bollard
            rad, half_h = rng.uniform(0.10, 0.14), rng.uniform(0.25, 0.35)
            add(world, "geom", name=f"obs_{i:02d}_bollard", type="cylinder",
                size=fmt(rad, half_h, nd=2), pos=fmt(mx, my, half_h, nd=2),
                material="bollard_mat")

    return len(chosen)


def build_solar_farm_xml(output_path: Path = OUT_XML, num_obstacles: int = DEFAULT_OBSTACLES,
                         seed: int | None = DEFAULT_SEED) -> Path:
    rng = random.Random(seed)
    span = GRID_MAX * CELL_SIZE
    center = span / 2.0
    ground_tiles = GRID_MAX / 2 + GROUND_BORDER_CELLS  # one texture tile = 2 checks = 2 cells

    root = ET.Element("mujoco", model="sundog_solar_farm_10x10")
    add(root, "compiler", angle="degree")
    add(root, "option", timestep=0.002, gravity="0 0 -9.81")
    add(root, "statistic", extent=span + 6.0, center=fmt(center, center, 1.0))

    visual = add(root, "visual")
    add(visual, "headlight", ambient="0.55 0.55 0.55", diffuse="0.7 0.7 0.7", specular="0.2 0.2 0.2")

    add_assets(root, ground_tiles)

    world = add(root, "worldbody")
    add_environment(world, span, center)
    panel_cells = add_panels(world)
    n_obs = add_obstacles(world, rng, panel_cells, num_obstacles)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    output_path = Path(output_path)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    print(f"Generated {GRID_N ** 2}-panel grass farm with {n_obs} obstacles (seed={seed}) -> {output_path}")
    return output_path


def validate(xml_path: Path) -> None:
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    print(f"Loaded OK: {model.nbody} bodies, {model.ngeom} geoms, {model.nsite} sites")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--obstacles", type=int, default=DEFAULT_OBSTACLES, help="number of obstacles (default 30)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default 0)")
    p.add_argument("--out", type=Path, default=OUT_XML, help="output XML path")
    p.add_argument("--validate", action="store_true", help="load the result with MuJoCo")
    args = p.parse_args()
    path = build_solar_farm_xml(args.out, num_obstacles=args.obstacles, seed=args.seed)
    if args.validate:
        validate(path)


if __name__ == "__main__":
    main()