import os
import math
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sb3_contrib import MaskablePPO
from env import SolarFarmGridEnv

SEEDS = [0, 1, 2]
MODEL_DIR = "models"


def sense_obstacles(env: SolarFarmGridEnv, pos: tuple[int, int], known_obs: set):
    """Update known_obs using only 4-direction line-of-sight rays."""
    x, y = pos
    for dx, dy in env.moves.values():
        k = 1
        while True:
            nx, ny = x + dx * k, y + dy * k
            if not (0 <= nx <= env.grid_max and 0 <= ny <= env.grid_max):
                break
            if (nx, ny) in env.panel_set:
                break
            if (nx, ny) in env.obstacles:
                known_obs.add((nx, ny))
                break
            k += 1


def local_bfs_next_action(env: SolarFarmGridEnv, start, goal, known_obs: set) -> int:
    """Classical replanner using only static panels + obstacles sensed so far."""
    q, parent = deque([start]), {start: None}
    while q:
        curr = q.popleft()
        if curr == goal:
            path = []
            while curr is not None:
                path.append(curr)
                curr = parent[curr]
            nxt = path[-2] if len(path) >= 2 else start
            dx, dy = nxt[0] - start[0], nxt[1] - start[1]
            for act, mv in env.moves.items():
                if mv == (dx, dy):
                    return act
        for dx, dy in env.moves.values():
            nx, ny = curr[0] + dx, curr[1] + dy
            if (
                0 <= nx <= env.grid_max
                and 0 <= ny <= env.grid_max
                and (nx, ny) not in env.panel_set
                and (nx, ny) not in known_obs
                and (nx, ny) not in parent
            ):
                parent[(nx, ny)] = curr
                q.append((nx, ny))
    return 0


def run_episode(
    model,
    env: SolarFarmGridEnv,
    seed: int,
    options=None,
    mode: str = "pure",  # "pure", "local_fallback", or "classical_local"
    ray_dropout: float = 0.0,
    mid_episode_spawn: bool = False,
):
    obs, _ = env.reset(seed=seed, options=options)
    rng = np.random.default_rng(seed + 999)
    visits, outbound, ret = {}, [env.pos], []
    known_obs = set()
    spawned = False

    for step in range(1, env.max_steps + 1):
        sense_obstacles(env, env.pos, known_obs)

        if mid_episode_spawn and not spawned and step == 4:
            path_rem = env.bfs_path(env.pos, env.goal) or []
            cands = [c for c in path_rem[1:-1] if c != env.hub and c != env.dock_spot]
            if cands:
                env.obstacles.add(cands[0])
                spawned = True

        obs_in = obs.copy()
        if ray_dropout > 0.0:
            for idx in range(7, 11):
                if rng.random() < ray_dropout:
                    obs_in[idx] = 0.0

        key = (env.pos, env.phase)
        visits[key] = visits.get(key, 0) + 1

        if mode == "classical_local":
            action = local_bfs_next_action(env, env.pos, env.goal, known_obs)
        elif mode == "local_fallback" and visits[key] > 2:
            action = local_bfs_next_action(env, env.pos, env.goal, known_obs)
        else:
            action, _ = model.predict(obs_in, action_masks=env.action_masks(), deterministic=True)

        phase_before = env.phase
        obs, _, done, trunc, _ = env.step(action)
        (outbound if phase_before == 0 else ret).append(env.pos)

        if done:
            return True, step, outbound, ret, env.obstacles.copy()
        if trunc:
            break
    return False, env.max_steps, outbound, ret, env.obstacles.copy()


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def compare_suite(models, label: str, num_obs: int, force_path: bool, episodes: int = 300, base_seed: int = 5000, **kwargs):
    env = SolarFarmGridEnv(num_obstacles=num_obs, force_path_obstacles=force_path)
    print(f"\n--- {label} ---")

    for mode in ("pure", "local_fallback", "classical_local"):
        active_models = models if mode != "classical_local" else [models[0]]
        seed_rates, ratios = [], []
        total_succ, total_eps = 0, 0

        for m in active_models:
            succ = 0
            for ep in range(episodes):
                ok, steps, _, _, _ = run_episode(m, env, seed=base_seed + ep, mode=mode, **kwargs)
                bfs_out = len(env.bfs_path(env.hub, env.dock_spot) or [0]) - 1
                bfs_ret = len(env.bfs_path(env.dock_spot, env.hub) or [0]) - 1
                if ok and (bfs_out + bfs_ret) > 0:
                    succ += 1
                    ratios.append(steps / (bfs_out + bfs_ret))
            seed_rates.append(100.0 * succ / episodes)
            total_succ += succ
            total_eps += episodes

        lo, hi = wilson_ci(total_succ, total_eps)
        med_r = float(np.median(ratios)) if ratios else 0.0
        p95_r = float(np.percentile(ratios, 95)) if ratios else 0.0
        print(
            f"  {mode:15s} | Success: {np.mean(seed_rates):5.1f}% +/- {np.std(seed_rates):.1f}% "
            f"(CI {lo:.1f}-{hi:.1f}%) | Ratio med: {med_r:.2f}x, p95: {p95_r:.2f}x"
        )


def plot_failures(model):
    env = SolarFarmGridEnv(num_obstacles=5, force_path_obstacles=True)
    failures = []
    for ep in range(300):
        ok, _, outbound, ret, obs_set = run_episode(model, env, seed=7000 + ep, mode="pure")
        if not ok:
            failures.append((env.target_panel, obs_set, outbound, ret))
        if len(failures) == 4:
            break

    if not failures:
        print("\nNo failures found to plot.")
        return

    fig, axes = plt.subplots(1, len(failures), figsize=(4.5 * len(failures), 4.5))
    if len(failures) == 1:
        axes = [axes]

    for ax, (t_panel, obs_set, outbound, ret) in zip(axes, failures):
        ax.set_xlim(-0.8, 12.8)
        ax.set_ylim(-0.8, 12.8)
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", alpha=0.3)
        for px, py in env.panels:
            col = "orange" if (px, py) == t_panel else "steelblue"
            ax.add_patch(patches.Rectangle((px - 0.4, py - 0.4), 0.8, 0.8, color=col, alpha=0.8))
        ax.plot(0, 0, "gs", markersize=10)
        for ox, oy in obs_set:
            ax.plot(ox, oy, "kx", markersize=9, markeredgewidth=2)
        out_arr = np.array(outbound)
        ax.plot(out_arr[:, 0], out_arr[:, 1], "b-", linewidth=2)
        if ret:
            ret_arr = np.vstack([out_arr[-1], np.array(ret)])
            ax.plot(ret_arr[:, 0], ret_arr[:, 1], "r--", linewidth=2)
        ax.set_title(f"Failed Panel {t_panel}")

    plt.tight_layout()
    plt.savefig("failed_cases.png", dpi=150)
    plt.show()


def plot_stratified_and_sample(model):
    env = SolarFarmGridEnv(num_obstacles=5)
    grid_succ = np.zeros((6, 6))
    layouts_per_panel = 5

    for idx in range(36):
        c, r = idx // 6, idx % 6
        s = 0
        for k in range(layouts_per_panel):
            ok, _, _, _, _ = run_episode(
                model, env, seed=9000 + idx * 10 + k, options={"panel_idx": idx}, mode="pure"
            )
            s += int(ok)
        grid_succ[r, c] = 100.0 * s / layouts_per_panel

    ok, steps, outbound, ret, _ = run_episode(model, env, seed=9999, mode="local_fallback")
    print(f"\nSample Panel: {env.target_panel} | Success: {ok} | Steps: {steps}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.set_xlim(-0.8, 12.8)
    ax1.set_ylim(-0.8, 12.8)
    ax1.set_aspect("equal")
    ax1.grid(True, linestyle="--", alpha=0.35)
    for px, py in env.panels:
        col = "orange" if (px, py) == env.target_panel else "steelblue"
        ax1.add_patch(patches.Rectangle((px - 0.42, py - 0.42), 0.84, 0.84, color=col, alpha=0.85))
    ax1.plot(env.hub[0], env.hub[1], "gs", markersize=14, label="Hub (0,0)")
    for ox, oy in env.obstacles:
        ax1.plot(ox, oy, "kx", markersize=12, markeredgewidth=3)
    out_arr = np.array(outbound)
    ax1.plot(out_arr[:, 0], out_arr[:, 1], "b-", linewidth=2.5, label="Outbound")
    if ret:
        ret_arr = np.vstack([out_arr[-1], np.array(ret)])
        ax1.plot(ret_arr[:, 0], ret_arr[:, 1], "r--", linewidth=2.5, label="Return")
    ax1.legend(loc="upper right")
    ax1.set_title("Sample Cycle (Fixed Outbound/Return Split)")

    im = ax2.imshow(grid_succ, origin="lower", cmap="YlGn", vmin=0, vmax=100)
    for r in range(6):
        for c in range(6):
            ax2.text(c, r, f"{grid_succ[r, c]:.0f}%", ha="center", va="center", color="black")
    ax2.set_title("Per-Panel Pure Policy Success (%)")
    ax2.set_xlabel("Column")
    ax2.set_ylabel("Row")
    fig.colorbar(im, ax=ax2, fraction=0.046)

    plt.tight_layout()
    plt.savefig("eval_report.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    models = []
    for s in SEEDS:
        v4 = os.path.join(MODEL_DIR, f"solar_rover_maskable_v4_hard_seed{s}.zip")
        v3 = os.path.join(MODEL_DIR, f"solar_rover_maskable_v3_obs15_seed{s}.zip")
        path = v4 if os.path.exists(v4) else v3
        print(f"Loading {path}")
        models.append(MaskablePPO.load(path))

    compare_suite(models, "5 Obstacles (On-Path)", 5, True, episodes=300, base_seed=7000)
    compare_suite(models, "Sim-to-Real: 10% Ray Dropout", 5, False, episodes=300, base_seed=8000, ray_dropout=0.10)
    compare_suite(models, "Sim-to-Real: Mid-Episode Obstacle", 5, False, episodes=300, base_seed=9000, mid_episode_spawn=True)
    plot_failures(models[0])
    plot_stratified_and_sample(models[0])