"""
this is for rpi5 grid planner
"""
from __future__ import annotations

from collections import deque
import math


class SolarFarmGridPlanner:
    """Computes 4-connected BFS aisle paths and smooth lookahead carrots."""

    def __init__(self, grid_n: int = 10, cell_size: float = 1.5) -> None:
        self.grid_n = int(grid_n)
        self.grid_max = 2 * self.grid_n
        self.cell_size = float(cell_size)
        self.hub_cell = (0, 0)
        self.panel_cells: frozenset[tuple[int, int]] = frozenset(
            (2 * c + 1, 2 * r + 1)
            for r in range(self.grid_n)
            for c in range(self.grid_n)
        )

    def is_valid_panel_id(self, panel_id: int) -> bool:
        return 1 <= panel_id <= (self.grid_n * self.grid_n)

    def panel_id_to_col_row(self, panel_id: int) -> tuple[int, int]:
        """Row-major 1..100 panel ID -> (col, row), matching build_farm.py."""
        if not self.is_valid_panel_id(panel_id):
            raise ValueError(f"panel_id must be in 1..{self.grid_n * self.grid_n}, got {panel_id}")
        idx = panel_id - 1
        return idx % self.grid_n, idx // self.grid_n

    def panel_id_to_dock_cell(self, panel_id: int) -> tuple[int, int]:
        """Return safe docking aisle cell 1 step south of the panel post."""
        col, row = self.panel_id_to_col_row(panel_id)
        return 2 * col + 1, 2 * row

    def grid_to_meters(self, gx: int, gy: int) -> tuple[float, float]:
        return gx * self.cell_size, gy * self.cell_size

    def meters_to_nearest_free_cell(
        self,
        x: float,
        y: float,
        blocked: set[tuple[int, int]] | None = None,
    ) -> tuple[int, int]:
        """Snap world (x, y) metres to the closest valid non-panel aisle cell."""
        blocked_set = blocked or set()
        gx = max(0, min(self.grid_max, int(round(x / self.cell_size))))
        gy = max(0, min(self.grid_max, int(round(y / self.cell_size))))
        if (gx, gy) not in self.panel_cells and (gx, gy) not in blocked_set:
            return gx, gy

        best_cell = self.hub_cell
        best_d2 = float("inf")
        for cx in range(max(0, gx - 2), min(self.grid_max, gx + 2) + 1):
            for cy in range(max(0, gy - 2), min(self.grid_max, gy + 2) + 1):
                if (cx, cy) in self.panel_cells or (cx, cy) in blocked_set:
                    continue
                mx, my = self.grid_to_meters(cx, cy)
                d2 = (mx - x) ** 2 + (my - y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_cell = (cx, cy)
        return best_cell

    def bfs_path(
        self,
        start_cell: tuple[int, int],
        goal_cell: tuple[int, int],
        blocked_cells: set[tuple[int, int]] | None = None,
    ) -> list[tuple[int, int]] | None:
        """Shortest 4-connected path on [0..grid_max]^2 avoiding posts and blocked cells."""
        if start_cell == goal_cell:
            return [start_cell]

        blocked = blocked_cells or set()
        queue = deque([start_cell])
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start_cell: None}

        while queue:
            cx, cy = queue.popleft()
            for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx <= self.grid_max and 0 <= ny <= self.grid_max):
                    continue
                nxt = (nx, ny)
                if nxt in parent or nxt in self.panel_cells or (nxt in blocked and nxt != goal_cell):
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

    def path_cells_to_meters(self, path_cells: list[tuple[int, int]]) -> list[tuple[float, float]]:
        return [self.grid_to_meters(gx, gy) for gx, gy in path_cells]

    @staticmethod
    def advance_path_index(
        rover_xy: tuple[float, float],
        path_meters: list[tuple[float, float]],
        current_idx: int,
        reach_thresh: float = 0.75,
    ) -> int:
        """Monotonically advance active waypoint index along the BFS path."""
        last_idx = len(path_meters) - 1
        idx = min(current_idx, last_idx)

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

    @staticmethod
    def get_lookahead_waypoint(
        rover_xy: tuple[float, float],
        path_meters: list[tuple[float, float]],
        current_idx: int,
        lookahead_dist: float = 2.25,
    ) -> tuple[float, float]:
        """Return a smooth carrot point ~lookahead_dist ahead along path_meters."""
        last_idx = len(path_meters) - 1
        if current_idx >= last_idx:
            return path_meters[last_idx]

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