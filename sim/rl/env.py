from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np

GAMMA = 0.99


def build_obs(
    pos: tuple[int, int],
    goal: tuple[int, int],
    phase: int,
    grid_max: int,
    is_free_fn,
    visited: set[tuple[int, int]],
) -> np.ndarray:
    """Pure state-to-observation function (15 floats, reusable in ROS 2)."""
    x, y = pos
    gx, gy = goal

    def ray_dist(dx: int, dy: int) -> float:
        dist = 0
        while is_free_fn(x + dx * (dist + 1), y + dy * (dist + 1)):
            dist += 1
        return dist / grid_max

    return np.array(
        [
            x / grid_max,
            y / grid_max,
            gx / grid_max,
            gy / grid_max,
            (gx - x) / grid_max,
            (gy - y) / grid_max,
            float(phase),
            ray_dist(0, 1),
            ray_dist(0, -1),
            ray_dist(1, 0),
            ray_dist(-1, 0),
            float((x, y + 1) in visited),
            float((x, y - 1) in visited),
            float((x + 1, y) in visited),
            float((x - 1, y) in visited),
        ],
        dtype=np.float32,
    )


class SolarFarmGridEnv(gym.Env):
    def __init__(
        self,
        num_obstacles: int = 5,
        gamma: float = GAMMA,
        turn_penalty: float = 0.05,
        force_path_obstacles: bool = False,
        curriculum_hard: bool = False,
        wall_clusters: bool = False,
    ):
        super().__init__()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(15,), dtype=np.float32
        )

        self.grid_max = 20  # 21x21 grid (0..20)
        self.hub = (0, 0)
        self.num_obstacles = num_obstacles
        self.gamma = gamma
        self.turn_penalty = turn_penalty
        self.force_path_obstacles = force_path_obstacles
        self.curriculum_hard = curriculum_hard
        self.wall_clusters = wall_clusters

        self.active_ray_dropout = 0.0
        self.will_spawn_mid = False
        self.mid_spawn_step = 4
        self.mid_remove_mode = False
        self.spawned_mid = False

        # 100 panels (10x10) at odd coordinates (1,1) .. (19,19)
        self.panels = [(2 * c + 1, 2 * r + 1) for c in range(10) for r in range(10)]
        self.panel_set = set(self.panels)
        self.max_steps = 220
        self.moves = {0: (0, 1), 1: (0, -1), 2: (1, 0), 3: (-1, 0)}
        self.yaw_map = {0: 90, 1: -90, 2: 0, 3: 180}

    def is_free(self, x: int, y: int) -> bool:
        if not (0 <= x <= self.grid_max and 0 <= y <= self.grid_max):
            return False
        return (x, y) not in self.panel_set and (x, y) not in self.obstacles

    def action_masks(self) -> np.ndarray:
        """Safety mask: blocks walls, panels, and detected obstacles."""
        x, y = self.pos
        mask = np.array(
            [self.is_free(x + dx, y + dy) for dx, dy in self.moves.values()],
            dtype=bool,
        )
        return mask if mask.any() else np.ones(4, dtype=bool)

    def bfs_path(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
        q, parent = deque([start]), {start: None}
        while q:
            curr = q.popleft()
            if curr == goal:
                path = []
                while curr is not None:
                    path.append(curr)
                    curr = parent[curr]
                return path[::-1]
            for dx, dy in self.moves.values():
                nxt = (curr[0] + dx, curr[1] + dy)
                if self.is_free(*nxt) and nxt not in parent:
                    parent[nxt] = curr
                    q.append(nxt)
        return None

    def _add_wall_clusters(self):
        """Add 2 contiguous 2-to-3 cell wall segments along aisles (OOD suite)."""
        for _ in range(2):
            for _attempt in range(20):
                wx = int(self.np_random.integers(0, self.grid_max + 1))
                wy = int(self.np_random.integers(0, self.grid_max + 1))
                dx, dy = self.moves[int(self.np_random.integers(0, 4))]
                seg_len = int(self.np_random.integers(2, 4))
                cells = [(wx + dx * k, wy + dy * k) for k in range(seg_len)]
                if all(
                    0 <= cx <= self.grid_max
                    and 0 <= cy <= self.grid_max
                    and (cx, cy) not in self.panel_set
                    and (cx, cy) not in (self.hub, self.dock_spot)
                    for cx, cy in cells
                ):
                    self.obstacles.update(cells)
                    break

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = self.hub

        if options and "panel_idx" in options:
            idx = int(options["panel_idx"])
        else:
            idx = int(self.np_random.integers(len(self.panels)))

        self.target_panel = self.panels[idx]
        self.dock_spot = (self.target_panel[0], self.target_panel[1] - 1)

        if self.curriculum_hard:
            self.num_obstacles = int(self.np_random.integers(3, 10))  # 3 to 9
            self.force_path_obstacles = bool(self.np_random.random() < 0.5)
            self.active_ray_dropout = 0.10 if self.np_random.random() < 0.3 else 0.0
            self.will_spawn_mid = bool(self.np_random.random() < 0.3)
            self.mid_spawn_step = int(self.np_random.integers(2, 31))  # [2, 30]
            self.mid_remove_mode = bool(self.np_random.random() < 0.10)  # 10% remove
        else:
            self.active_ray_dropout = 0.0
            self.will_spawn_mid = False
            self.mid_remove_mode = False
        self.spawned_mid = False

        while True:
            self.obstacles = set()
            if self.wall_clusters:
                self._add_wall_clusters()

            if self.force_path_obstacles:
                base_path = self.bfs_path(self.hub, self.dock_spot) or []
                candidates = [c for c in base_path if c not in (self.hub, self.dock_spot)]
                if len(candidates) >= 2:
                    chosen = self.np_random.choice(len(candidates), size=min(2, len(candidates)), replace=False)
                    for ci in chosen:
                        self.obstacles.add(candidates[int(ci)])

            while len(self.obstacles) < self.num_obstacles:
                ox = int(self.np_random.integers(0, self.grid_max + 1))
                oy = int(self.np_random.integers(0, self.grid_max + 1))
                if (ox, oy) not in self.panel_set and (ox, oy) not in (self.hub, self.dock_spot):
                    self.obstacles.add((ox, oy))

            if self.bfs_path(self.hub, self.dock_spot) is not None:
                break

        self.phase = 0
        self.goal = self.dock_spot
        self.prev_dist = abs(self.goal[0] - self.pos[0]) + abs(self.goal[1] - self.pos[1])
        self.steps = 0
        self.yaw_deg = 90
        self.visited = {self.pos}
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        obs = build_obs(
            self.pos, self.goal, self.phase, self.grid_max, self.is_free, self.visited
        )
        if self.active_ray_dropout > 0.0:
            for idx in range(7, 11):
                if self.np_random.random() < self.active_ray_dropout:
                    obs[idx] = 0.0
        return obs

    def _apply_mid_episode_event(self):
        if self.mid_remove_mode:
            if self.obstacles:
                obs_list = sorted(self.obstacles)
                drop = obs_list[int(self.np_random.integers(len(obs_list)))]
                self.obstacles.remove(drop)
            return

        path_rem = self.bfs_path(self.pos, self.goal) or []
        cands = [c for c in path_rem[1:-1] if c not in (self.hub, self.dock_spot)]
        if not cands:
            return
        # Bias toward earlier cells on the upcoming path
        weights = np.linspace(2.0, 1.0, len(cands))
        probs = weights / weights.sum()
        pick = cands[int(self.np_random.choice(len(cands), p=probs))]
        self.obstacles.add(pick)
        # Keep episode solvable if the spawn sealed the only route
        if self.bfs_path(self.pos, self.goal) is None:
            self.obstacles.remove(pick)

    def step(self, action):
        self.steps += 1

        if self.will_spawn_mid and not self.spawned_mid and self.steps == self.mid_spawn_step:
            self._apply_mid_episode_event()
            self.spawned_mid = True

        act = int(action)
        dx, dy = self.moves[act]
        nx, ny = self.pos[0] + dx, self.pos[1] + dy
        new_yaw = self.yaw_map[act]

        if self.is_free(nx, ny):
            turn_cost = self.turn_penalty if new_yaw != self.yaw_deg else 0.0
            self.pos = (nx, ny)
            self.yaw_deg = new_yaw
            dist = abs(self.goal[0] - nx) + abs(self.goal[1] - ny)
            revisit_penalty = -0.8 if self.pos in self.visited else 0.0
            self.visited.add(self.pos)
            shaping = (self.prev_dist - self.gamma * dist) * 2.0
            reward = shaping - 0.1 - turn_cost + revisit_penalty
            self.prev_dist = dist
        else:
            reward = -5.0

        if self.pos == self.goal:
            if self.phase == 0:
                self.yaw_deg = 90
                reward += 30.0
                self.phase = 1
                self.goal = self.hub
                self.visited = {self.pos}
                self.prev_dist = abs(self.goal[0] - self.pos[0]) + abs(self.goal[1] - self.pos[1])
            else:
                reward += 100.0
                return self._get_obs(), reward, True, False, {"status": "cycle_complete"}

        truncated = self.steps >= self.max_steps
        return self._get_obs(), reward, False, truncated, {}


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env
    check_env(SolarFarmGridEnv(curriculum_hard=True))
    print("check_env passed.")