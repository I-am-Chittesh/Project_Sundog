import os
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sb3_contrib import MaskablePPO
from env import SolarFarmGridEnv

SEEDS = [0, 1, 2]
MODEL_DIR = "models"


def run_episode(model, env: SolarFarmGridEnv, seed=None, options=None, fallback: bool = True):
    obs, _ = env.reset(seed=seed, options=options)
    visits, outbound, ret = {}, [env.pos], []

    for step in range(1, env.max_steps + 1):
        key = (env.pos, env.phase)
        visits[key] = visits.get(key, 0) + 1
        det = not (fallback and visits[key] > 2)  # Sample only if oscillating
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=det)

        phase_before = env.phase
        obs, _, done, trunc, _ = env.step(action)
        (outbound if phase_before == 0 else ret).append(env.pos)

        if done:
            return True, step, outbound, ret
        if trunc:
            break
    return False, env.max_steps, outbound, ret


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def evaluate_suite(models, num_obstacles: int, force_path: bool, episodes: int = 300, base_seed: int = 5000):
    env = SolarFarmGridEnv(num_obstacles=num_obstacles, force_path_obstacles=force_path)
    label = f"{num_obstacles} obs ({'on-path' if force_path else 'random'})"

    for fallback in (False, True):
        seed_rates, all_ratios = [], []
        total_succ, total_eps = 0, 0

        for model in models:
            succ = 0
            for ep in range(episodes):
                p_out = env.bfs_path(env.hub, env.dock_spot) if False else None
                ok, steps, _, _ = run_episode(model, env, seed=base_seed + ep, fallback=fallback)
                bfs_out = len(env.bfs_path(env.hub, env.dock_spot)) - 1
                bfs_ret = len(env.bfs_path(env.dock_spot, env.hub)) - 1
                if ok:
                    succ += 1
                    all_ratios.append(steps / (bfs_out + bfs_ret))
            seed_rates.append(100.0 * succ / episodes)
            total_succ += succ
            total_eps += episodes

        mean_rate = float(np.mean(seed_rates))
        std_rate = float(np.std(seed_rates))
        lo, hi = wilson_ci(total_succ, total_eps)
        med_r = float(np.median(all_ratios)) if all_ratios else 0.0
        p95_r = float(np.percentile(all_ratios, 95)) if all_ratios else 0.0

        mode = "fallback=True " if fallback else "fallback=False"
        print(
            f"[{label} | {mode}] Success: {mean_rate:.1f}% +/- {std_rate:.1f}% "
            f"(95% CI: {lo:.1f}%-{hi:.1f}%) | Ratio median: {med_r:.2f}x, p95: {p95_r:.2f}x"
        )


def plot_stratified_and_sample(model):
    env = SolarFarmGridEnv(num_obstacles=5)
    grid_succ = np.zeros((6, 6))
    layouts_per_panel = 5

    for idx in range(36):
        c, r = idx // 6, idx % 6
        s = 0
        for k in range(layouts_per_panel):
            ok, _, _, _ = run_episode(
                model, env, seed=9000 + idx * 10 + k, options={"panel_idx": idx}, fallback=False
            )
            s += int(ok)
        grid_succ[r, c] = 100.0 * s / layouts_per_panel

    ok, steps, outbound, ret = run_episode(model, env, seed=9999, fallback=True)
    print(f"\nSample Panel: {env.target_panel} | Success: {ok} | Steps: {steps}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Sample cycle path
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

    # Right: Per-panel 6x6 success heatmap (pure policy)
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
    models = [
        MaskablePPO.load(os.path.join(MODEL_DIR, f"solar_rover_maskable_v3_obs15_seed{s}.zip"))
        for s in SEEDS
    ]
    evaluate_suite(models, num_obstacles=4, force_path=False, episodes=300, base_seed=5000)
    evaluate_suite(models, num_obstacles=7, force_path=False, episodes=300, base_seed=6000)
    evaluate_suite(models, num_obstacles=5, force_path=True, episodes=300, base_seed=7000)
    plot_stratified_and_sample(models[0])