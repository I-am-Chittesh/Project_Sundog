"""nav policy training for 3D MuJoCo environment this is the main curricullum.
rim 1: light clutter (8 obstacles), short-to-medium trips -> learns smooth 3D driving.
rim 2: full clutter (30 obstacles, distinct seeds per worker), hub<->panel trips,
         mild friction/mass/LiDAR randomization -> mainly for ROS 2 & Pi 5 deployment.

how to use for dummies:
    python train_3d.py                                   # full run (200k + 600k steps(meh gonna defo be more than that))
    python train_3d.py --stage1-steps 100000 --stage2-steps 300000
    python train_3d.py --resume models/ppo_stage1.zip --skip-stage1
"""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

RL_3D_DIR = Path(__file__).resolve().parent
if str(RL_3D_DIR) not in sys.path:
    sys.path.insert(0, str(RL_3D_DIR))

from env_3d import SunDog3DEnv  # noqa: E402
from export_onnx import export_ppo_to_onnx  # noqa: E402

MODELS_DIR = RL_3D_DIR / "models"


def make_env(stage: int, worker_id: int, base_seed: int, max_steps: int):
    def _init():
        # Worker 0 in Stage 2 always trains on seed=0 (exact match to default solar_farm_10x10.xml)
        layout_seed = 0 if (stage == 2 and worker_id == 0) else (base_seed + worker_id * 17)
        env = SunDog3DEnv(
            stage=stage,
            layout_seed=layout_seed,
            worker_id=worker_id,
            max_steps=max_steps,
        )
        return Monitor(env)

    return _init


class MissionStatsCallback(BaseCallback):
    """Logs rolling reach/collision/stuck rates and saves the best checkpoint."""

    def __init__(self, stage_name: str, save_path: Path, log_freq: int = 20_000, window: int = 100):
        super().__init__()
        self.stage_name = stage_name
        self.save_path = save_path
        self.log_freq = log_freq
        self.outcomes: deque[str] = deque(maxlen=window)
        self.ep_lens: deque[int] = deque(maxlen=window)
        self.best_reach_rate = -1.0
        self.last_log_step = 0
        self.start_time = time.perf_counter()

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if done:
                self.outcomes.append(str(info.get("status", "unknown")))
                if "episode" in info:
                    self.ep_lens.append(int(info["episode"]["l"]))

        if self.num_timesteps - self.last_log_step >= self.log_freq and len(self.outcomes) >= 10:
            self.last_log_step = self.num_timesteps
            n = len(self.outcomes)
            reach = sum(s == "reached" for s in self.outcomes) / n
            coll = sum(s == "collision" for s in self.outcomes) / n
            stuck = sum(s == "stuck" for s in self.outcomes) / n
            tout = sum(s == "timeout" for s in self.outcomes) / n
            mean_len = float(np.mean(self.ep_lens)) if self.ep_lens else 0.0
            elapsed = time.perf_counter() - self.start_time
            fps = self.num_timesteps / max(elapsed, 1e-6)

            print(
                f"[{self.stage_name}] steps={self.num_timesteps:>7,d} | fps={fps:6.0f} | "
                f"reach={reach*100:5.1f}% coll={coll*100:4.1f}% stuck={stuck*100:4.1f}% "
                f"timeout={tout*100:4.1f}% | mean_len={mean_len:5.1f}",
                flush=True,
            )

            if reach > self.best_reach_rate and len(self.outcomes) >= 30:
                self.best_reach_rate = reach
                self.model.save(str(self.save_path))
                print(
                    f"  -> New best {self.stage_name} reach rate ({reach*100:.1f}%) saved to {self.save_path.name}",
                    flush=True,
                )
        return True


def run_stage(
    stage: int,
    total_steps: int,
    n_envs: int,
    device: str,
    seed: int,
    load_path: Path | None,
) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    max_steps = 280 if stage == 1 else 450
    stage_name = f"Stage{stage}"

    vec_env = SubprocVecEnv(
        [make_env(stage, i, seed + stage * 100, max_steps) for i in range(n_envs)],
        start_method="spawn",
    )

    try:
        if load_path is not None:
            print(f"\n=== {stage_name}: Loading weights from {load_path} ===", flush=True)
            model = PPO.load(str(load_path), env=vec_env, device=device)
            model.learning_rate = 1.5e-4 if stage == 2 else 3e-4
            model.ent_coef = 0.003 if stage == 2 else 0.006
        else:
            print(f"\n=== {stage_name}: Starting fresh PPO on device={device} ({n_envs} workers) ===", flush=True)
            model = PPO(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=3e-4,
                n_steps=1024,
                batch_size=256,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.006,
                policy_kwargs=dict(
                    net_arch=dict(pi=[256, 256], vf=[256, 256]),
                    activation_fn=torch.nn.Tanh,
                ),
                seed=seed,
                device=device,
                verbose=0,
            )

        best_path = MODELS_DIR / f"best_stage{stage}.zip"
        final_path = MODELS_DIR / f"ppo_stage{stage}.zip"

        callbacks = CallbackList(
            [
                MissionStatsCallback(stage_name=stage_name, save_path=best_path, log_freq=20_000),
                CheckpointCallback(
                    save_freq=max(1, 100_000 // n_envs),
                    save_path=str(MODELS_DIR / "checkpoints"),
                    name_prefix=f"ppo_stage{stage}",
                ),
            ]
        )

        model.learn(total_timesteps=total_steps, callback=callbacks, reset_num_timesteps=True)
        model.save(str(final_path))
        print(f"=== {stage_name} complete -> {final_path} ===", flush=True)
        return best_path if best_path.exists() else final_path
    finally:
        vec_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-steps", type=int, default=200_000)
    parser.add_argument("--stage2-steps", type=int, default=600_000)
    parser.add_argument("--n-envs", type=int, default=min(8, max(2, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .zip to load")
    parser.add_argument("--skip-stage1", action="store_true", help="Go straight to Stage 2")
    args = parser.parse_args()

    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()} | workers={args.n_envs}")

    stage1_out = args.resume
    if not args.skip_stage1 and args.stage1_steps > 0:
        stage1_out = run_stage(
            stage=1,
            total_steps=args.stage1_steps,
            n_envs=args.n_envs,
            device=args.device,
            seed=args.seed,
            load_path=args.resume,
        )

    final_model = stage1_out
    if args.stage2_steps > 0:
        final_model = run_stage(
            stage=2,
            total_steps=args.stage2_steps,
            n_envs=args.n_envs,
            device=args.device,
            seed=args.seed + 1000,
            load_path=stage1_out,
        )

    if final_model is not None and final_model.exists():
        onnx_out = MODELS_DIR / "policy_3d.onnx"
        export_ppo_to_onnx(final_model, onnx_out)


if __name__ == "__main__":
    main()