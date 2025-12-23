"""
MechanicalHorse ROS2 Control Package

Provides ROS2 nodes for controlling the MechanicalHorse robot in Isaac Sim.

Nodes:
- send_joint_pose: Send joint position commands
- teleop_cmd_vel: Velocity teleop interface
- send_rotor_thrust: Control flight rotors
- policy_runner: Run trained ONNX policy
"""

__version__ = "0.1.0"

# Joint names for convenience
JOINT_NAMES = [
    "fl_hip_roll_joint", "fl_hip_pitch_joint", "fl_knee_joint", "fl_ankle_joint",
    "fr_hip_roll_joint", "fr_hip_pitch_joint", "fr_knee_joint", "fr_ankle_joint",
    "rl_hip_roll_joint", "rl_hip_pitch_joint", "rl_knee_joint", "rl_ankle_joint",
    "rr_hip_roll_joint", "rr_hip_pitch_joint", "rr_knee_joint", "rr_ankle_joint",
    "neck_pitch_joint", "neck_yaw_joint",
]
