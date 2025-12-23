"""
Mechanical Horse - Isaac Lab Package

A rideable quadruped robot (Pegasus-style) for embodied AI.
Designed for training in Isaac Lab and deployment in Isaac Sim with ROS2.

Robot specifications:
- 16-DoF legs (4 per leg: hip_roll, hip_pitch, knee, ankle)
- 2-DoF neck (pitch, yaw)
- Total mass: ~117kg (robot) + ~75kg (rider) = ~192kg
- Optional: 8 or 12 rotor wings for flight

Usage:
    from horse_lab.robots import get_mechanical_horse_cfg
    from horse_lab.tasks import MechanicalHorseVelocityEnvCfg
"""

__version__ = "0.1.0"
__author__ = "Claude & Charbel"
