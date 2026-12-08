import os
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from env import GAMMA, SolarFarmGridEnv

SEEDS = [0, 1, 2]
TIMESTEPS = 500_000
MODEL_DIR = "models"


def train_seed(seed: int):
    os.makedirs(MODEL_DIR, exist_ok=True)
    log_dir = os.path.join("logs_v4", f"seed_{seed}")
    ckpt_dir = os.path.join(MODEL_DIR, f"checkpoints_seed{seed}")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, f"solar_rover_maskable_v4_hard_seed{seed}.zip")
    vec_env = make_vec_env(
        lambda: SolarFarmGridEnv(curriculum_hard=True),
        n_envs=4,
        seed=seed,
        monitor_dir=log_dir,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=25_000,  # 25k * 4 envs = every 100k steps
        save_path=ckpt_dir,
        name_prefix="ckpt",
    )

    if os.path.exists(model_path):
        print(f"[Seed {seed}] Resuming v4 hard-curriculum model...")
        model = MaskablePPO.load(model_path, env=vec_env)
        model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False, callback=ckpt_cb)
    else:
        print(f"[Seed {seed}] Training new v4 hard-curriculum model...")
        model = MaskablePPO("MlpPolicy", vec_env, gamma=GAMMA, ent_coef=0.02, seed=seed, verbose=1)
        model.learn(total_timesteps=TIMESTEPS, callback=ckpt_cb)

    model.save(model_path)
    print(f"[Seed {seed}] Saved to {model_path}")


if __name__ == "__main__":
    for s in SEEDS:
        train_seed(s)