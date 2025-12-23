#!/usr/bin/env python3
"""
Mechanical Horse - PPO Locomotion Training Script

This script trains a velocity-tracking locomotion policy using PPO.
The policy learns to track commanded velocities (vx, vy, yaw_rate) with
reward shaping for rider comfort and graceful motion.

Usage:
    # Headless training (fastest)
    python scripts/train_locomotion.py --headless --num_envs 4096

    # With visualization
    python scripts/train_locomotion.py --num_envs 256

    # Resume from checkpoint
    python scripts/train_locomotion.py --resume logs/mechanical_horse/latest

Requirements:
    - Isaac Lab installed and activated (conda activate isaaclab)
    - GPU with sufficient VRAM (8GB+ for 2048 envs)
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train MechanicalHorse locomotion policy with PPO"
    )

    # Environment
    parser.add_argument(
        "--usd",
        type=str,
        default=None,
        help="Path to robot USD file. Default: assets/usd/mechanical_horse_ground.usda"
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=2048,
        help="Number of parallel environments (default: 2048)"
    )

    # Training
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=15000,
        help="Maximum training iterations (default: 15000)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )

    # Rendering
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no visualization, faster)"
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Record videos during training"
    )

    # Logging
    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs",
        help="Directory for logs and checkpoints (default: logs)"
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment name (default: timestamp)"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Set experiment name
    if args.experiment_name is None:
        args.experiment_name = f"mechanical_horse_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    log_path = Path(args.log_dir) / args.experiment_name
    log_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Mechanical Horse - Locomotion Training")
    print("=" * 60)
    print(f"  Experiment: {args.experiment_name}")
    print(f"  Num envs:   {args.num_envs}")
    print(f"  Max iters:  {args.max_iterations}")
    print(f"  Headless:   {args.headless}")
    print(f"  Log dir:    {log_path}")
    print("=" * 60)

    try:
        import torch
        try:
            from omni.isaac.lab.app import AppLauncher
        except ImportError:
            from isaaclab.app import AppLauncher

        app_launcher = AppLauncher(headless=args.headless)
        simulation_app = app_launcher.app

        from horse_lab.tasks import make_cfg, MechanicalHorseVelocityEnv

        cfg = make_cfg(
            usd_path=args.usd,
            num_envs=args.num_envs,
            headless=args.headless,
        )

        print(f"\n[INFO] Environment config created")
        print(f"  Robot USD: {cfg.robot_cfg.spawn.usd_path if cfg.robot_cfg else 'N/A'}")
        print(f"  Num envs:  {cfg.num_envs}")
        print(f"  Action:    {cfg.action_type}")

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
                "max_iterations": args.max_iterations,
                "save_interval": 100,
                "experiment_name": args.experiment_name,
                "run_name": args.experiment_name,
                "seed": args.seed,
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
        runner = OnPolicyRunner(env, train_cfg, log_path, device=device)

        if args.resume:
            runner.load(args.resume)
            print(f"[INFO] Resumed from checkpoint: {args.resume}")

        print("\n[INFO] Starting PPO training...")
        runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
        runner.save(log_path / "model.pt")

        simulation_app.close()

    except ImportError as e:
        print(f"\n[ERROR] Isaac Lab or rsl_rl not available: {e}")
        print("\nTo run training:")
        print("  1. Install Isaac Sim and Isaac Lab")
        print("  2. Activate the environment: conda activate isaaclab")
        print("  3. Install rsl-rl: pip install rsl-rl")
        print("  4. Run this script again")
        sys.exit(1)


if __name__ == "__main__":
    main()
