#!/usr/bin/env python3
"""
Mechanical Horse - Policy Export Script

Exports a trained policy to ONNX format for deployment in Isaac Sim
or on real hardware. Uses the same policy architecture as training.

Usage:
    python scripts/export_onnx.py --checkpoint logs/experiment/model.pt
    python scripts/export_onnx.py --checkpoint logs/experiment/model.pt --output policy.onnx
    python scripts/export_onnx.py --checkpoint logs/experiment/model.pt --no_normalizer

The exported ONNX model can be loaded in:
- Isaac Sim for visualization and testing
- ROS2 nodes for real-time control
- Embedded systems for hardware deployment
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export trained policy to ONNX format"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained model checkpoint (.pt file)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output ONNX file path (default: same dir as checkpoint)"
    )
    parser.add_argument(
        "--no_normalizer",
        action="store_true",
        help="Disable observation normalizer export"
    )
    parser.add_argument(
        "--opset_version",
        type=int,
        default=11,
        help="ONNX opset version (default: 11)"
    )
    parser.add_argument(
        "--usd",
        type=str,
        default=None,
        help="USD path (default: assets/usd/mechanical_horse_ground.usda)"
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=1,
        help="Number of envs for export (default: 1)"
    )

    return parser.parse_args()


def export_policy(
    checkpoint_path: str,
    output_path: str = None,
    include_normalizer: bool = True,
    opset_version: int = 11,
    usd_path: str | None = None,
    num_envs: int = 1,
):
    """
    Export trained policy to ONNX.

    Args:
        checkpoint_path: Path to .pt checkpoint
        output_path: Output .onnx path
        include_normalizer: Whether to include normalizer
        opset_version: ONNX opset version
    """
    import torch
    import onnx

    try:
        from omni.isaac.lab.app import AppLauncher
    except ImportError:
        from isaaclab.app import AppLauncher

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if output_path is None:
        output_path = checkpoint_path.with_suffix(".onnx")
    else:
        output_path = Path(output_path)

    print(f"[INFO] Loading checkpoint: {checkpoint_path}")

    app_launcher = AppLauncher(headless=True)
    simulation_app = app_launcher.app

    from horse_lab.tasks import make_cfg, MechanicalHorseVelocityEnv
    cfg = make_cfg(usd_path=usd_path, num_envs=num_envs, headless=True)
    env = MechanicalHorseVelocityEnv(cfg)

    try:
        from omni.isaac.lab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
    except ImportError:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner

    env = RslRlVecEnvWrapper(env)

    train_cfg = {
        "runner": {
            "policy_class_name": "ActorCritic",
            "algorithm_class_name": "PPO",
            "num_steps_per_env": 24,
            "max_iterations": 1,
            "save_interval": 1,
            "experiment_name": "export",
            "run_name": "export",
            "seed": 42,
        },
        "algorithm": {
            "learning_rate": 3e-4,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "clip_param": 0.2,
            "gamma": 0.99,
            "lam": 0.95,
            "entropy_coef": 0.01,
            "value_loss_coef": 1.0,
            "max_grad_norm": 1.0,
        },
        "policy": {
            "init_noise_std": 0.8,
            "actor_hidden_dims": [256, 128, 64],
            "critic_hidden_dims": [256, 128, 64],
            "activation": "elu",
        },
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    runner = OnPolicyRunner(env, train_cfg, checkpoint_path.parent, device=device)
    runner.load(checkpoint_path)

    policy = runner.get_inference_policy(device=device)
    obs_dim = env.num_obs
    act_dim = env.num_actions

    if hasattr(policy, "module"):
        policy = policy.module

    if include_normalizer and hasattr(runner, "obs_normalizer"):
        normalizer = runner.obs_normalizer
        normalizer.eval()

        class PolicyWithNorm(torch.nn.Module):
            def __init__(self, policy_module, obs_norm):
                super().__init__()
                self.policy = policy_module
                self.obs_norm = obs_norm

            def forward(self, obs):
                obs = self.obs_norm(obs)
                return self.policy(obs)

        export_model = PolicyWithNorm(policy, normalizer)
    else:
        export_model = policy

    export_model.eval()
    dummy_input = torch.zeros(1, obs_dim, device=device)

    print(f"[INFO] Exporting to ONNX: {output_path}")
    torch.onnx.export(
        export_model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["observation"],
        output_names=["action"],
        dynamic_axes={
            "observation": {0: "batch_size"},
            "action": {0: "batch_size"},
        },
    )

    print("[INFO] Verifying exported ONNX model...")
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    print(f"\n[SUCCESS] Policy exported to: {output_path}")
    print(f"  Input shape:  [batch, {obs_dim}]")
    print(f"  Output shape: [batch, {act_dim}]")

    simulation_app.close()
    return output_path


def main():
    args = parse_args()

    try:
        import torch
        import onnx
    except ImportError as e:
        print(f"[ERROR] Required packages not installed: {e}")
        print("  pip install torch onnx")
        sys.exit(1)

    try:
        export_policy(
            checkpoint_path=args.checkpoint,
            output_path=args.output,
            include_normalizer=not args.no_normalizer,
            opset_version=args.opset_version,
            usd_path=args.usd,
            num_envs=args.num_envs,
        )
    except Exception as e:
        print(f"[ERROR] Export failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
