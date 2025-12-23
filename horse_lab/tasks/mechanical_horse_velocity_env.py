"""
Mechanical Horse - Direct RL Environment

Implements velocity-tracking locomotion with comfort and smoothness rewards.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

try:
    from omni.isaac.lab.envs import DirectRLEnv
    from omni.isaac.lab.assets import Articulation
except ImportError:
    from isaaclab.envs import DirectRLEnv
    from isaaclab.assets import Articulation

from horse_lab.robots import JOINT_NAMES, JOINT_LIMITS, TORQUE_LIMITS, get_default_joint_positions
from horse_lab.tasks.mechanical_horse_velocity_env_cfg import MechanicalHorseVelocityEnvCfg


def _quat_to_euler_xyz(quat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert quaternion (x, y, z, w) to XYZ Euler angles."""
    x, y, z, w = quat.unbind(dim=-1)
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(t0, t1)

    t2 = 2.0 * (w * y - z * x)
    t2 = torch.clamp(t2, -1.0, 1.0)
    pitch = torch.asin(t2)

    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(t3, t4)
    return roll, pitch, yaw


class MechanicalHorseVelocityEnv(DirectRLEnv):
    """Velocity-tracking locomotion environment for Mechanical Horse."""

    cfg: MechanicalHorseVelocityEnvCfg

    def __init__(self, cfg: MechanicalHorseVelocityEnvCfg, render_mode: str | None = None):
        super().__init__(cfg, render_mode)

        self._device = getattr(self, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_actions = len(JOINT_NAMES)
        self.num_observations = 48
        self.num_obs = self.num_observations
        self.num_privileged_obs = 0

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self._device)
        self.last_actions = torch.zeros_like(self.actions)

        self.commands = torch.zeros((self.num_envs, 3), device=self._device)
        self._command_timer = torch.zeros(self.num_envs, device=self._device)

        self._last_root_lin_vel_z = torch.zeros(self.num_envs, device=self._device)
        self._last_root_accel_z = torch.zeros(self.num_envs, device=self._device)

        self._default_joint_pos = self._build_default_joint_pos()
        self._joint_limits = self._build_joint_limits()
        self._torque_limits = self._build_torque_limits()

    def _build_default_joint_pos(self) -> torch.Tensor:
        defaults = get_default_joint_positions()
        return torch.tensor([defaults[name] for name in JOINT_NAMES], device=self._device)

    def _build_joint_limits(self) -> torch.Tensor:
        limits = []
        for name in JOINT_NAMES:
            low_deg, high_deg = JOINT_LIMITS[name]
            limits.append((math.radians(low_deg), math.radians(high_deg)))
        return torch.tensor(limits, device=self._device)

    def _build_torque_limits(self) -> torch.Tensor:
        limits = []
        for name in JOINT_NAMES:
            if name.startswith("fl_") or name.startswith("fr_"):
                limits.append(TORQUE_LIMITS["front_legs"])
            elif name.startswith("rl_") or name.startswith("rr_"):
                limits.append(TORQUE_LIMITS["rear_legs"])
            else:
                limits.append(TORQUE_LIMITS["neck"])
        return torch.tensor(limits, device=self._device)

    def setup_scene(self) -> None:
        self.robot = Articulation(self.cfg.robot_cfg)
        self.scene.add(self.robot)
        self._foot_indices = None
        if hasattr(self.robot, "find_bodies"):
            self._foot_indices = self.robot.find_bodies(self.cfg.foot_link_names)

    def pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = torch.clamp(actions, -1.0, 1.0)

        if self.cfg.action_type == "torque":
            effort_targets = self.actions * self._torque_limits * self.cfg.action_scale
            self._apply_joint_efforts(effort_targets)
        else:
            pos_targets = self._default_joint_pos + self.actions * self.cfg.action_scale
            pos_targets = torch.max(torch.min(pos_targets, self._joint_limits[:, 1]), self._joint_limits[:, 0])
            self._apply_joint_positions(pos_targets)

    def post_physics_step(self) -> None:
        self._resample_commands()
        self.last_actions = self.actions.clone()

    def _apply_joint_positions(self, targets: torch.Tensor) -> None:
        if hasattr(self.robot, "set_joint_position_targets"):
            self.robot.set_joint_position_targets(targets)
        elif hasattr(self.robot, "set_joint_position_target"):
            self.robot.set_joint_position_target(targets)

    def _apply_joint_efforts(self, efforts: torch.Tensor) -> None:
        if hasattr(self.robot, "set_joint_effort_targets"):
            self.robot.set_joint_effort_targets(efforts)
        elif hasattr(self.robot, "set_joint_effort_target"):
            self.robot.set_joint_effort_target(efforts)
        else:
            self._apply_joint_positions(self._default_joint_pos)

    def _resample_commands(self) -> None:
        self._command_timer += self.cfg.dt * self.cfg.decimation
        mask = self._command_timer > self.cfg.command_resample_time
        if torch.any(mask):
            num = mask.sum()
            self.commands[mask, 0] = torch.empty(num, device=self._device).uniform_(
                self.cfg.cmd_lin_vel_x[0], self.cfg.cmd_lin_vel_x[1]
            )
            self.commands[mask, 1] = torch.empty(num, device=self._device).uniform_(
                self.cfg.cmd_lin_vel_y[0], self.cfg.cmd_lin_vel_y[1]
            )
            self.commands[mask, 2] = torch.empty(num, device=self._device).uniform_(
                self.cfg.cmd_ang_vel_yaw[0], self.cfg.cmd_ang_vel_yaw[1]
            )
            self._command_timer[mask] = 0.0

    def get_observations(self) -> dict:
        data = self.robot.data
        lin_vel = data.root_lin_vel_b
        ang_vel = data.root_ang_vel_b
        gravity = data.projected_gravity_b if hasattr(data, "projected_gravity_b") else torch.tensor(
            [[0.0, 0.0, -1.0]], device=self._device
        ).repeat(self.num_envs, 1)
        dof_pos = data.joint_pos
        dof_vel = data.joint_vel

        obs = torch.cat(
            (
                lin_vel * self.cfg.obs_scales["lin_vel"],
                ang_vel * self.cfg.obs_scales["ang_vel"],
                gravity,
                dof_pos * self.cfg.obs_scales["dof_pos"],
                dof_vel * self.cfg.obs_scales["dof_vel"],
                self.commands * self.cfg.obs_scales["commands"],
            ),
            dim=-1,
        )
        return {"policy": obs}

    def get_rewards(self) -> torch.Tensor:
        data = self.robot.data
        lin_vel = data.root_lin_vel_b
        ang_vel = data.root_ang_vel_b

        lin_vel_error = torch.sum(torch.square(lin_vel[:, :2] - self.commands[:, :2]), dim=1)
        ang_vel_error = torch.square(ang_vel[:, 2] - self.commands[:, 2])

        reward_track = torch.exp(-lin_vel_error / 0.25) * self.cfg.w_track_lin
        reward_track += torch.exp(-ang_vel_error / 0.25) * self.cfg.w_track_yaw

        gravity = data.projected_gravity_b if hasattr(data, "projected_gravity_b") else torch.tensor(
            [[0.0, 0.0, -1.0]], device=self._device
        ).repeat(self.num_envs, 1)
        upright_penalty = torch.square(gravity[:, 0]) + torch.square(gravity[:, 1])

        base_height = data.root_pos_w[:, 2]
        height_penalty = torch.square(base_height - self.cfg.base_height_target)

        action_rate = torch.sum(torch.square(self.actions - self.last_actions), dim=1)

        if self.cfg.action_type == "torque":
            energy = torch.sum(torch.square(self.actions * self._torque_limits), dim=1)
            torque_penalty = energy
            torque_rate = action_rate
        else:
            energy = torch.sum(torch.square(self.actions), dim=1)
            torque_penalty = torch.zeros_like(energy)
            torque_rate = torch.zeros_like(energy)

        accel_z = (lin_vel[:, 2] - self._last_root_lin_vel_z) / (self.cfg.dt * self.cfg.decimation)
        jerk_z = (accel_z - self._last_root_accel_z) / (self.cfg.dt * self.cfg.decimation)
        self._last_root_lin_vel_z = lin_vel[:, 2].clone()
        self._last_root_accel_z = accel_z.clone()

        saddle_accel_penalty = torch.square(accel_z)
        saddle_jerk_penalty = torch.square(jerk_z)

        roll, pitch, _ = _quat_to_euler_xyz(data.root_quat_w)
        roll_penalty = torch.square(roll)
        pitch_penalty = torch.square(pitch)

        slip_penalty = torch.zeros(self.num_envs, device=self._device)
        clearance_penalty = torch.zeros(self.num_envs, device=self._device)
        if self._foot_indices is not None and hasattr(data, "body_pos_w") and hasattr(data, "body_lin_vel_w"):
            foot_pos = data.body_pos_w[:, self._foot_indices, 2]
            foot_vel = data.body_lin_vel_w[:, self._foot_indices, :2]
            contact = foot_pos < 0.02
            slip_penalty = torch.sum(torch.linalg.norm(foot_vel, dim=-1) * contact, dim=1)
            clearance_penalty = torch.sum(torch.relu(self.cfg.foot_clearance_height - foot_pos), dim=1)

        reward = reward_track
        reward += -upright_penalty * self.cfg.w_upright
        reward += -height_penalty * self.cfg.w_base_height
        reward += -energy * self.cfg.w_energy
        reward += -torque_penalty * self.cfg.w_torque
        reward += -torque_rate * self.cfg.w_torque_rate
        reward += -action_rate * self.cfg.w_action_rate
        reward += -saddle_accel_penalty * self.cfg.w_saddle_accel_z
        reward += -saddle_jerk_penalty * self.cfg.w_saddle_jerk_z
        reward += -roll_penalty * self.cfg.w_saddle_roll
        reward += -pitch_penalty * self.cfg.w_saddle_pitch
        reward += -slip_penalty * self.cfg.w_slip
        reward += -clearance_penalty * self.cfg.w_foot_clearance

        return reward

    def get_dones(self) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        base_height = data.root_pos_w[:, 2]
        root_quat = data.root_quat_w
        roll, pitch, _ = _quat_to_euler_xyz(root_quat)

        fallen = base_height < self.cfg.min_base_height
        tipped = torch.abs(roll) > self.cfg.max_roll
        tipped |= torch.abs(pitch) > self.cfg.max_pitch

        terminated = fallen | tipped
        truncated = self.episode_length_buf >= (self.cfg.episode_length_s / (self.cfg.dt * self.cfg.decimation))
        return terminated, truncated

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return

        joint_pos = self._default_joint_pos.repeat(env_ids.numel(), 1)
        joint_vel = torch.zeros_like(joint_pos)

        if hasattr(self.robot, "write_joint_state_to_sim"):
            self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        if hasattr(self.robot, "write_root_state_to_sim"):
            root_state = self.robot.data.default_root_state[env_ids].clone()
            root_state[:, 2] = 0.85
            self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

        self.commands[env_ids, :] = 0.0
        self._command_timer[env_ids] = 0.0
        self._last_root_lin_vel_z[env_ids] = 0.0
        self._last_root_accel_z[env_ids] = 0.0
