import os
import sys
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
    mode: str = "pure",
    ray_dropout: float = 0.0,
    mid_episode_spawn: bool = False,
):
    obs, _ = env.reset(seed=seed, options=options)
    rng = np.random.default_rng(seed + 999)
    visits, outbound, ret = {}, [env.pos], []
    known_obs = set()
    spawned = False
    used_fallback = False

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
            used_fallback = True
            action = local_bfs_next_action(env, env.pos, env.goal, known_obs)
        else:
            action, _ = model.predict(obs_in, action_masks=env.action_masks(), deterministic=True)

        phase_before = env.phase
        obs, _, done, trunc, _ = env.step(action)
        (outbound if phase_before == 0 else ret).append(env.pos)

        if done:
            return True, step, outbound, ret, env.obstacles.copy(), used_fallback
        if trunc:
            break
    return False, env.max_steps, outbound, ret, env.obstacles.copy(), used_fallback


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def compare_suite(
    models,
    label: str,
    num_obs: int,
    force_path: bool,
    wall_clusters: bool = False,
    episodes: int = 300,
    base_seed: int = 5000,
    **kwargs,
):
    env = SolarFarmGridEnv(
        num_obstacles=num_obs, force_path_obstacles=force_path, wall_clusters=wall_clusters
    )
    print(f"\n=== {label} ===")

    for mode in ("pure", "local_fallback", "classical_local"):
        active_models = models if mode != "classical_local" else [models[0]]
        seed_rates, seed_meds, seed_p95s = [], [], []
        fb_rates, rl_only_succs, fb_succs = [], [], []

        for s_idx, m in enumerate(active_models):
            succ, ratios = 0, []
            fb_cnt, rl_only_ok, rl_only_n, fb_ok, fb_n = 0, 0, 0, 0, 0

            for ep in range(episodes):
                ok, steps, _, _, _, used_fb = run_episode(
                    m, env, seed=base_seed + ep, mode=mode, **kwargs
                )
                bfs_out = len(env.bfs_path(env.hub, env.dock_spot) or [0]) - 1
                bfs_ret = len(env.bfs_path(env.dock_spot, env.hub) or [0]) - 1
                if ok and (bfs_out + bfs_ret) > 0:
                    succ += 1
                    ratios.append(steps / (bfs_out + bfs_ret))

                if mode == "local_fallback":
                    if used_fb:
                        fb_cnt += 1
                        fb_n += 1
                        fb_ok += int(ok)
                    else:
                        rl_only_n += 1
                        rl_only_ok += int(ok)

            rate = 100.0 * succ / episodes
            lo, hi = wilson_ci(succ, episodes)
            med_r = float(np.median(ratios)) if ratios else 0.0
            p95_r = float(np.percentile(ratios, 95)) if ratios else 0.0
            seed_rates.append(rate)
            seed_meds.append(med_r)
            seed_p95s.append(p95_r)

            seed_tag = f"seed{SEEDS[s_idx]}" if mode != "classical_local" else "oracle0"
            extra = ""
            if mode == "local_fallback":
                fb_pct = 100.0 * fb_cnt / episodes
                rl_pct = 100.0 * rl_only_ok / rl_only_n if rl_only_n else 0.0
                fa_pct = 100.0 * fb_ok / fb_n if fb_n else 100.0
                fb_rates.append(fb_pct)
                rl_only_succs.append(rl_pct)
                fb_succs.append(fa_pct)
                extra = f" | FB fired: {fb_pct:4.1f}% (RL-only: {rl_pct:5.1f}%, FB-assisted: {fa_pct:5.1f}%)"

            print(
                f"  {mode:15s} [{seed_tag}] | Succ: {rate:5.1f}% (95% CI {lo:4.1f}-{hi:4.1f}%) "
                f"| Med: {med_r:.2f}x, p95: {p95_r:.2f}x{extra}"
            )

        if len(active_models) > 1:
            fb_summary = ""
            if mode == "local_fallback":
                fb_summary = f" | Mean FB fired: {np.mean(fb_rates):.1f}%"
            print(
                f"  {mode:15s} [MEAN  ] | Succ: {np.mean(seed_rates):5.1f}% +/- {np.std(seed_rates):.1f}% "
                f"| Med: {np.mean(seed_meds):.2f}x, p95: {np.mean(seed_p95s):.2f}x{fb_summary}"
            )


def plot_failures(model, tag: str):
    env = SolarFarmGridEnv(num_obstacles=5, force_path_obstacles=True)
    failures = []
    for ep in range(300):
        ok, _, outbound, ret, obs_set, _ = run_episode(model, env, seed=7000 + ep, mode="pure")
        if not ok:
            failures.append((env.target_panel, obs_set, outbound, ret))
        if len(failures) == 4:
            break

    if not failures:
        print(f"\n[{tag}] Zero pure-policy failures found on 5 Obstacles (On-Path).")
        return

    fig, axes = plt.subplots(1, len(failures), figsize=(4.5 * len(failures), 4.5))
    if len(failures) == 1:
        axes = [axes]

    for ax, (t_panel, obs_set, outbound, ret) in zip(axes, failures):
        ax.set_xlim(-0.8, env.grid_max + 0.8)
        ax.set_ylim(-0.8, env.grid_max + 0.8)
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
    plt.savefig(f"failed_cases_{tag}.png", dpi=150)
    plt.show()


def plot_successes(model, tag: str, count: int = 3):
    env = SolarFarmGridEnv(num_obstacles=7, force_path_obstacles=True)
    successes = []
    for ep in range(300):
        ok, steps, outbound, ret, obs_set, _ = run_episode(
            model, env, seed=11000 + ep, mode="local_fallback"
        )
        if ok:
            successes.append((env.target_panel, steps, obs_set, outbound, ret))
        if len(successes) == count:
            break

    if not successes:
        print(f"\n[{tag}] No successful runs found.")
        return

    fig, axes = plt.subplots(1, len(successes), figsize=(5 * len(successes), 5))
    if len(successes) == 1:
        axes = [axes]

    for ax, (t_panel, steps, obs_set, outbound, ret) in zip(axes, successes):
        ax.set_xlim(-0.8, env.grid_max + 0.8)
        ax.set_ylim(-0.8, env.grid_max + 0.8)
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", alpha=0.3)
        for px, py in env.panels:
            col = "orange" if (px, py) == t_panel else "steelblue"
            ax.add_patch(patches.Rectangle((px - 0.4, py - 0.4), 0.8, 0.8, color=col, alpha=0.85))
        ax.plot(0, 0, "gs", markersize=10, label="Hub (0,0)")
        for ox, oy in obs_set:
            ax.plot(ox, oy, "kx", markersize=8, markeredgewidth=2)
        out_arr = np.array(outbound)
        ax.plot(out_arr[:, 0], out_arr[:, 1], "b-", linewidth=2, label="Outbound")
        if ret:
            ret_arr = np.vstack([out_arr[-1], np.array(ret)])
            ax.plot(ret_arr[:, 0], ret_arr[:, 1], "r--", linewidth=2, label="Return")
        ax.set_title(f"Accepted {t_panel} ({steps} steps)")

    axes[0].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(f"success_cases_{tag}.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else "v4"
    models = []
    for s in SEEDS:
        fname = (
            f"solar_rover_maskable_v4_hard_seed{s}.zip"
            if ver == "v4"
            else f"solar_rover_maskable_v3_obs15_seed{s}.zip"
        )
        path = os.path.join(MODEL_DIR, fname)
        print(f"Loading {path}")
        models.append(MaskablePPO.load(path))

    compare_suite(models, f"[{ver}] 4 Obstacles (Random)", 4, False, episodes=300, base_seed=5000)
    compare_suite(models, f"[{ver}] 7 Obstacles (Random)", 7, False, episodes=300, base_seed=6000)
    compare_suite(models, f"[{ver}] 5 Obstacles (On-Path)", 5, True, episodes=300, base_seed=7000)
    compare_suite(models, f"[{ver}] Sim-to-Real: 10% Ray Dropout", 5, False, episodes=300, base_seed=8000, ray_dropout=0.10)
    compare_suite(models, f"[{ver}] Sim-to-Real: Mid-Episode Obstacle", 5, False, episodes=300, base_seed=9000, mid_episode_spawn=True)
    compare_suite(models, f"[{ver}] OOD: 11 Obstacles + Wall Clusters", 11, False, wall_clusters=True, episodes=300, base_seed=10000)
   
    plot_successes(models[0], ver)
    plot_failures(models[0], ver)