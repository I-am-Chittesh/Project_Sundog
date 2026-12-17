"""jus hope that the jazzy community didn't come up w a better way of exporting onnx models than this shi.
this was wrriten on 16th dec 2026.

"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from stable_baselines3 import PPO
import torch
import torch.nn as nn


class OnnxablePPOActor(nn.Module):
    """Deterministic clipped PPO actor matching model.predict(obs, deterministic=True)."""

    def __init__(self, policy):
        super().__init__()
        self.features_extractor = policy.features_extractor
        self.policy_net = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.features_extractor(obs)
        latent_pi = self.policy_net(features)
        mean_actions = self.action_net(latent_pi)
        return torch.clamp(mean_actions, -1.0, 1.0)


def export_ppo_to_onnx(model_zip: Path, onnx_path: Path) -> Path:
    model_zip = Path(model_zip)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    ppo = PPO.load(str(model_zip), device="cpu")
    ppo.policy.set_training_mode(False)

    actor = OnnxablePPOActor(ppo.policy).eval()
    obs_dim = int(ppo.observation_space.shape[0])
    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)

    # PyTorch 2.9+ defaults to dynamo=True (requires onnxscript); fall back cleanly if absent
    exported = False
    try:
        torch.onnx.export(
            actor,
            (dummy_obs,),
            str(onnx_path),
            input_names=["obs"],
            output_names=["action"],
            external_data=False,
            dynamo=True,
        )
        exported = True
    except (ImportError, ModuleNotFoundError, TypeError):
        pass

    if not exported:
        torch.onnx.export(
            actor,
            (dummy_obs,),
            str(onnx_path),
            input_names=["obs"],
            output_names=["action"],
            opset_version=17,
            dynamo=False,
        )

    # Verify exact numerical parity against SB3 deterministic predict()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    max_diff = 0.0
    for _ in range(20):
        sample = rng.uniform(-1.0, 1.0, size=(obs_dim,)).astype(np.float32)
        sb3_act, _ = ppo.predict(sample, deterministic=True)
        ort_act = sess.run(["action"], {"obs": sample[None, :]})[0][0]
        max_diff = max(max_diff, float(np.max(np.abs(sb3_act - ort_act))))

    size_kb = onnx_path.stat().st_size / 1024.0
    print(f"Exported {model_zip.name} -> {onnx_path} ({size_kb:.1f} KB) | max parity diff = {max_diff:.2e}")
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX parity mismatch too large: {max_diff}")
    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_zip", type=Path, help="Path to trained SB3 PPO .zip")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / "policy_3d.onnx",
        help="Output .onnx file path",
    )
    args = parser.parse_args()
    export_ppo_to_onnx(args.model_zip, args.out)


if __name__ == "__main__":
    main()