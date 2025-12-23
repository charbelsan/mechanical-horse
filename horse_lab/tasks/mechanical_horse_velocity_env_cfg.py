"""
Mechanical Horse - Velocity Tracking Environment Configuration

This environment trains the horse to track commanded velocities (vx, vy, yaw_rate)
with reward shaping for:
- Rider comfort (minimize saddle acceleration/jerk)
- Smooth, graceful motion (action rate penalties)
- Energy efficiency
- Foot slip prevention

No motion reference is used - the policy learns from scratch with these rewards.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional
from pathlib import Path

# Try to import Isaac Lab utilities
try:
    from omni.isaac.lab.utils import configclass
    from omni.isaac.lab.envs import DirectRLEnvCfg
    ISAAC_LAB_AVAILABLE = True
except ImportError:
    try:
        from isaaclab.utils import configclass
        from isaaclab.envs import DirectRLEnvCfg
        ISAAC_LAB_AVAILABLE = True
    except ImportError:
        # Fallback for testing without Isaac Lab
        ISAAC_LAB_AVAILABLE = False
        def configclass(cls):
            return dataclass(cls)
        @dataclass
        class DirectRLEnvCfg:
            pass


@configclass
class MechanicalHorseVelocityEnvCfg(DirectRLEnvCfg):
    """Configuration for velocity-tracking locomotion task."""

    # ===================
    # Simulation settings
    # ===================
    decimation: int = 4  # Control frequency = sim_freq / decimation
    episode_length_s: float = 20.0
    dt: float = 1.0 / 240.0  # Simulation timestep

    # Environment
    num_envs: int = 2048
    env_spacing: float = 4.0

    # Robot config (set via make_cfg)
    robot_cfg = None

    # Action control
    action_type: str = "torque"  # "torque" or "position"
    action_scale: float = 1.0
    command_resample_time: float = 2.0

    # Link names
    saddle_link_name: str = "saddle_link"
    foot_link_names = ("fl_foot", "fr_foot", "rl_foot", "rr_foot")

    # ===================
    # Command ranges
    # ===================
    cmd_lin_vel_x: Tuple[float, float] = (-1.0, 1.5)  # m/s forward/backward
    cmd_lin_vel_y: Tuple[float, float] = (-0.6, 0.6)  # m/s lateral
    cmd_ang_vel_yaw: Tuple[float, float] = (-1.5, 1.5)  # rad/s turning

    # ===================
    # Domain randomization
    # ===================
    randomize_mass: bool = True
    mass_scale_range: Tuple[float, float] = (0.8, 1.2)  # ±20%

    randomize_friction: bool = True
    friction_range: Tuple[float, float] = (0.5, 1.2)

    randomize_motor_strength: bool = True
    motor_strength_range: Tuple[float, float] = (0.85, 1.15)  # ±15%

    randomize_base_mass: bool = True
    base_mass_range: Tuple[float, float] = (50.0, 60.0)  # kg (torso)

    # ===================
    # Reward weights
    # ===================
    # Velocity tracking (main objective)
    w_track_lin: float = 1.0
    w_track_yaw: float = 0.5

    # Stability
    w_upright: float = 0.5
    w_base_height: float = 0.1
    base_height_target: float = 0.85

    # Energy efficiency
    w_energy: float = 2e-4
    w_torque: float = 1e-5

    # Smoothness (for graceful "horse feel")
    w_action_rate: float = 0.02
    w_torque_rate: float = 0.01

    # Ground contact
    w_slip: float = 0.3
    w_foot_clearance: float = 0.1
    foot_clearance_height: float = 0.06

    # Rider comfort (critical for rideable robot)
    w_saddle_accel_z: float = 0.2  # Penalize vertical acceleration at saddle
    w_saddle_jerk_z: float = 0.02  # Penalize jerk (derivative of accel)
    w_saddle_roll: float = 0.1  # Penalize roll oscillation
    w_saddle_pitch: float = 0.1  # Penalize pitch oscillation

    # Termination penalties
    w_fall: float = -10.0

    # ===================
    # Observation config
    # ===================
    obs_scales = {
        "lin_vel": 2.0,
        "ang_vel": 0.25,
        "dof_pos": 1.0,
        "dof_vel": 0.05,
        "height": 5.0,
        "commands": 1.0,
    }

    # ===================
    # Termination conditions
    # ===================
    terminate_on_contact: bool = True  # Terminate if body contacts ground
    min_base_height: float = 0.3  # Terminate if base falls below this
    max_roll: float = 1.0  # rad, terminate if exceeded
    max_pitch: float = 1.0  # rad, terminate if exceeded


def make_cfg(
    usd_path: Optional[str] = None,
    num_envs: int = 2048,
    headless: bool = True,
) -> MechanicalHorseVelocityEnvCfg:
    """
    Create a ready-to-use environment configuration.

    Args:
        usd_path: Path to robot USD file. If None, uses default.
        num_envs: Number of parallel environments.
        headless: Run without rendering (faster training).

    Returns:
        Configured MechanicalHorseVelocityEnvCfg
    """
    from horse_lab.robots.mechanical_horse_cfg import get_mechanical_horse_cfg

    cfg = MechanicalHorseVelocityEnvCfg()
    cfg.num_envs = int(num_envs)

    if usd_path is None:
        project_root = Path(__file__).parent.parent.parent
        usd_path = str(project_root / "assets" / "usd" / "mechanical_horse_ground.usda")

    cfg.robot_cfg = get_mechanical_horse_cfg(
        usd_path=usd_path,
        actuation_mode=cfg.action_type,
    )

    return cfg


# ===================
# Reward functions (for reference, implement in actual env class)
# ===================

def compute_velocity_tracking_reward(
    base_lin_vel,
    base_ang_vel,
    cmd_lin_vel,
    cmd_ang_vel,
    lin_vel_weight: float = 1.0,
    ang_vel_weight: float = 0.5,
) -> float:
    """
    Compute reward for tracking commanded velocity.

    Uses exponential kernel: exp(-error^2 / sigma^2)
    """
    import torch

    lin_vel_error = torch.sum(torch.square(base_lin_vel[:, :2] - cmd_lin_vel[:, :2]), dim=1)
    ang_vel_error = torch.square(base_ang_vel[:, 2] - cmd_ang_vel[:, 2])

    lin_vel_reward = torch.exp(-lin_vel_error / 0.25) * lin_vel_weight
    ang_vel_reward = torch.exp(-ang_vel_error / 0.25) * ang_vel_weight

    return lin_vel_reward + ang_vel_reward


def compute_saddle_comfort_reward(
    saddle_accel_z,
    saddle_jerk_z,
    accel_weight: float = 0.2,
    jerk_weight: float = 0.02,
) -> float:
    """
    Compute rider comfort reward based on saddle motion.

    Lower vertical acceleration/jerk = more comfortable ride.
    """
    import torch

    accel_penalty = torch.square(saddle_accel_z) * accel_weight
    jerk_penalty = torch.square(saddle_jerk_z) * jerk_weight

    return -(accel_penalty + jerk_penalty)


def compute_smoothness_reward(
    action,
    last_action,
    torque,
    last_torque,
    action_rate_weight: float = 0.02,
    torque_rate_weight: float = 0.01,
) -> float:
    """
    Compute smoothness reward to encourage graceful motion.
    """
    import torch

    action_rate = torch.sum(torch.square(action - last_action), dim=1)
    torque_rate = torch.sum(torch.square(torque - last_torque), dim=1)

    return -(action_rate * action_rate_weight + torque_rate * torque_rate_weight)
