import os
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env
from env import GAMMA, SolarFarmGridEnv

SEEDS = [0, 1, 2]
TIMESTEPS = 400_000
MODEL_DIR = "models"


def train_seed(seed: int):
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"solar_rover_maskable_v3_obs15_seed{seed}.zip")
    vec_env = make_vec_env(lambda: SolarFarmGridEnv(num_obstacles=5), n_envs=4, seed=seed)

    if os.path.exists(model_path):
        print(f"[Seed {seed}] Loading existing model to continue training...")
        model = MaskablePPO.load(model_path, env=vec_env)
        model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False)
    else:
        print(f"[Seed {seed}] Training new MaskablePPO model...")
        model = MaskablePPO("MlpPolicy", vec_env, gamma=GAMMA, ent_coef=0.02, seed=seed, verbose=1)
        model.learn(total_timesteps=TIMESTEPS)

    model.save(model_path)
    print(f"[Seed {seed}] Saved to {model_path}")


if __name__ == "__main__":
    for s in SEEDS:
        train_seed(s)