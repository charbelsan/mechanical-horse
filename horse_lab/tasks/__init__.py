"""Training tasks for Mechanical Horse."""

from .mechanical_horse_velocity_env_cfg import (
    MechanicalHorseVelocityEnvCfg,
    make_cfg,
)
from .mechanical_horse_velocity_env import MechanicalHorseVelocityEnv

__all__ = [
    "MechanicalHorseVelocityEnvCfg",
    "make_cfg",
    "MechanicalHorseVelocityEnv",
]
