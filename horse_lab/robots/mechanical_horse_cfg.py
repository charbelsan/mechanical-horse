"""
Mechanical Horse - Isaac Lab Articulation Configuration

This file defines the robot configuration for training in Isaac Lab.
Uses DCMotor actuators with PD control + torque-speed saturation for sim-to-real.

Joint Layout (18 total):
- 16 leg joints: 4 per leg (hip_roll, hip_pitch, knee, ankle)
- 2 neck joints: pitch, yaw

Action Space:
- Policy outputs joint position targets
- DCMotor actuator computes torques via PD + motor model
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Dict, Tuple

# Joint name constants (ROS-friendly naming)
LEG_JOINTS = [
    "fl_hip_roll_joint", "fl_hip_pitch_joint", "fl_knee_joint", "fl_ankle_joint",
    "fr_hip_roll_joint", "fr_hip_pitch_joint", "fr_knee_joint", "fr_ankle_joint",
    "rl_hip_roll_joint", "rl_hip_pitch_joint", "rl_knee_joint", "rl_ankle_joint",
    "rr_hip_roll_joint", "rr_hip_pitch_joint", "rr_knee_joint", "rr_ankle_joint",
]

NECK_JOINTS = ["neck_pitch_joint", "neck_yaw_joint"]

JOINT_NAMES = LEG_JOINTS + NECK_JOINTS

WING_JOINTS = ["left_wing_fold_joint", "right_wing_fold_joint"]

# Joint limits (degrees) from the USD model
JOINT_LIMITS: Dict[str, Tuple[float, float]] = {
    "neck_pitch_joint": (-45.0, 60.0),
    "neck_yaw_joint": (-75.0, 75.0),
    "fl_hip_roll_joint": (-25.0, 25.0),
    "fr_hip_roll_joint": (-25.0, 25.0),
    "fl_hip_pitch_joint": (-60.0, 60.0),
    "fr_hip_pitch_joint": (-60.0, 60.0),
    "fl_knee_joint": (-150.0, 0.0),
    "fr_knee_joint": (-150.0, 0.0),
    "fl_ankle_joint": (-45.0, 45.0),
    "fr_ankle_joint": (-45.0, 45.0),
    "rl_hip_roll_joint": (-30.0, 30.0),
    "rr_hip_roll_joint": (-30.0, 30.0),
    "rl_hip_pitch_joint": (-70.0, 70.0),
    "rr_hip_pitch_joint": (-70.0, 70.0),
    "rl_knee_joint": (-150.0, 0.0),
    "rr_knee_joint": (-150.0, 0.0),
    "rl_ankle_joint": (-45.0, 45.0),
    "rr_ankle_joint": (-45.0, 45.0),
}

# Torque limits (Nm) for torque control
TORQUE_LIMITS = {
    "front_legs": 350.0,
    "rear_legs": 520.0,
    "neck": 120.0,
}

# Default actuator parameters
FRONT_LEG_PARAMS = {
    "stiffness": 120.0,
    "damping": 6.0,
    "saturation_effort": TORQUE_LIMITS["front_legs"],
    "velocity_limit": 25.0,
}

REAR_LEG_PARAMS = {
    "stiffness": 150.0,
    "damping": 7.0,
    "saturation_effort": TORQUE_LIMITS["rear_legs"],
    "velocity_limit": 25.0,
}

NECK_PARAMS = {
    "stiffness": 40.0,
    "damping": 3.0,
    "saturation_effort": TORQUE_LIMITS["neck"],
    "velocity_limit": 15.0,
}


def get_mechanical_horse_cfg(
    usd_path: Optional[str] = None,
    activate_contact_sensors: bool = True,
    actuation_mode: str = "torque",
):
    """
    Create Isaac Lab ArticulationCfg for the Mechanical Horse.

    Args:
        usd_path: Path to USD file. If None, uses default ground robot.
        activate_contact_sensors: Enable foot contact sensing.

    Returns:
        ArticulationCfg configured for the mechanical horse.

    Raises:
        RuntimeError: If Isaac Lab imports fail.
    """
    # Lazy import to allow running without Isaac Lab for testing
    try:
        from omni.isaac.lab.assets import ArticulationCfg
        from omni.isaac.lab.sim import UsdFileCfg
        from omni.isaac.lab.actuators import DCMotorCfg
    except ImportError:
        try:
            # Fallback to older import paths
            from isaaclab.assets import ArticulationCfg
            from isaaclab.sim import UsdFileCfg
            from isaaclab.actuators import DCMotorCfg
        except ImportError as e:
            raise RuntimeError(
                "Isaac Lab imports failed. Run inside Isaac Lab environment.\n"
                "Ensure you have activated the isaaclab conda env:\n"
                "  conda activate isaaclab\n"
                f"Import error: {e}"
            )

    # Default USD path
    if usd_path is None:
        project_root = Path(__file__).parent.parent.parent
        usd_path = str(project_root / "assets" / "usd" / "mechanical_horse_ground.usda")

    def _make_dc_motor_cfg(**kwargs):
        try:
            return DCMotorCfg(**kwargs)
        except TypeError:
            kwargs.pop("control_type", None)
            return DCMotorCfg(**kwargs)

    control_type = "effort" if actuation_mode == "torque" else "position"

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=activate_contact_sensors,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.85),
            joint_pos={
                # Slight knee bend for stable initial pose
                "fl_knee_joint": -0.4,
                "fr_knee_joint": -0.4,
                "rl_knee_joint": -0.4,
                "rr_knee_joint": -0.4,
                # Slight ankle compensation
                "fl_ankle_joint": 0.2,
                "fr_ankle_joint": 0.2,
                "rl_ankle_joint": 0.2,
                "rr_ankle_joint": 0.2,
            },
        ),
        actuators={
            "front_legs": _make_dc_motor_cfg(
                joint_names_expr=[
                    "fl_hip_roll_joint", "fl_hip_pitch_joint", "fl_knee_joint", "fl_ankle_joint",
                    "fr_hip_roll_joint", "fr_hip_pitch_joint", "fr_knee_joint", "fr_ankle_joint",
                ],
                stiffness=FRONT_LEG_PARAMS["stiffness"],
                damping=FRONT_LEG_PARAMS["damping"],
                saturation_effort=FRONT_LEG_PARAMS["saturation_effort"],
                velocity_limit=FRONT_LEG_PARAMS["velocity_limit"],
                control_type=control_type,
            ),
            "rear_legs": _make_dc_motor_cfg(
                joint_names_expr=[
                    "rl_hip_roll_joint", "rl_hip_pitch_joint", "rl_knee_joint", "rl_ankle_joint",
                    "rr_hip_roll_joint", "rr_hip_pitch_joint", "rr_knee_joint", "rr_ankle_joint",
                ],
                stiffness=REAR_LEG_PARAMS["stiffness"],
                damping=REAR_LEG_PARAMS["damping"],
                saturation_effort=REAR_LEG_PARAMS["saturation_effort"],
                velocity_limit=REAR_LEG_PARAMS["velocity_limit"],
                control_type=control_type,
            ),
            "neck": _make_dc_motor_cfg(
                joint_names_expr=["neck_pitch_joint", "neck_yaw_joint"],
                stiffness=NECK_PARAMS["stiffness"],
                damping=NECK_PARAMS["damping"],
                saturation_effort=NECK_PARAMS["saturation_effort"],
                velocity_limit=NECK_PARAMS["velocity_limit"],
                control_type=control_type,
            ),
        },
    )


# Alias for backwards compatibility
MECHANICAL_HORSE_CFG = None  # Set lazily to avoid import errors


def get_default_joint_positions() -> dict:
    """Get default standing joint positions."""
    return {
        # Hip roll (lateral stability)
        "fl_hip_roll_joint": 0.0,
        "fr_hip_roll_joint": 0.0,
        "rl_hip_roll_joint": 0.0,
        "rr_hip_roll_joint": 0.0,
        # Hip pitch (forward/back)
        "fl_hip_pitch_joint": 0.0,
        "fr_hip_pitch_joint": 0.0,
        "rl_hip_pitch_joint": 0.0,
        "rr_hip_pitch_joint": 0.0,
        # Knee (bent for stability)
        "fl_knee_joint": -0.4,
        "fr_knee_joint": -0.4,
        "rl_knee_joint": -0.4,
        "rr_knee_joint": -0.4,
        # Ankle (compensate for knee bend)
        "fl_ankle_joint": 0.2,
        "fr_ankle_joint": 0.2,
        "rl_ankle_joint": 0.2,
        "rr_ankle_joint": 0.2,
        # Neck (neutral)
        "neck_pitch_joint": 0.0,
        "neck_yaw_joint": 0.0,
    }
