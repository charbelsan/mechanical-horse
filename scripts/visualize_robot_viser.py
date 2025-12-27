#!/usr/bin/env python3
"""
Mechanical Horse Viser Visualizer

Interactive 3D visualization of the mechanical horse robot using viser.
Run this script and open http://localhost:8080 in your browser.

Usage:
    python scripts/visualize_robot_viser.py
"""

import numpy as np
import time
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import viser
    import viser.transforms as tf
    import trimesh
except ImportError as e:
    print(f"Error: Missing dependency - {e}")
    print("Install with: pip install viser trimesh")
    sys.exit(1)

from horse_lab.robots.mechanical_horse_cfg import (
    JOINT_NAMES,
    LEG_JOINTS,
    NECK_JOINTS,
    JOINT_LIMITS,
    get_default_joint_positions,
)


# Robot geometry from USD file (in meters)
BODY_HEIGHT = 0.85  # Height of torso above ground

# Kinematic chain offsets from USD
LEG_OFFSETS = {
    "fl": np.array([0.30, 0.18, 0.0]),   # Front left attachment on torso
    "fr": np.array([0.30, -0.18, 0.0]),  # Front right
    "rl": np.array([-0.35, 0.20, 0.0]),  # Rear left
    "rr": np.array([-0.35, -0.20, 0.0]), # Rear right
}

# Leg segment lengths
FRONT_LEG = {"upper": 0.35, "lower": 0.35, "foot_offset": 0.04}
REAR_LEG = {"upper": 0.40, "lower": 0.35, "foot_offset": 0.045}


def color_to_rgb(color_tuple):
    """Convert 0-1 color to 0-255 RGB."""
    return tuple(int(c * 255) for c in color_tuple)


def create_capsule_mesh(radius: float, height: float) -> trimesh.Trimesh:
    """Create a capsule mesh (cylinder with hemisphere caps) along Z axis."""
    # Capsule = cylinder + 2 hemispheres
    cylinder = trimesh.creation.cylinder(radius=radius, height=height, sections=16)
    sphere_top = trimesh.creation.icosphere(radius=radius, subdivisions=2)
    sphere_top.apply_translation([0, 0, height / 2])
    sphere_bottom = trimesh.creation.icosphere(radius=radius, subdivisions=2)
    sphere_bottom.apply_translation([0, 0, -height / 2])
    capsule = trimesh.util.concatenate([cylinder, sphere_top, sphere_bottom])
    return capsule


def create_cylinder_mesh(radius: float, height: float) -> trimesh.Trimesh:
    """Create a cylinder mesh along Z axis."""
    return trimesh.creation.cylinder(radius=radius, height=height, sections=16)


def create_cone_mesh(radius: float, height: float) -> trimesh.Trimesh:
    """Create a cone mesh pointing along +X."""
    cone = trimesh.creation.cone(radius=radius, height=height, sections=16)
    # Rotate to point along +X instead of +Z
    rot = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
    cone.apply_transform(rot)
    return cone


class MechanicalHorseViser:
    """Viser visualizer for the Mechanical Horse robot."""

    # Colors (RGB 0-255)
    BODY_COLOR = (217, 222, 230)       # Light gray-blue metallic
    CHEST_COLOR = (191, 199, 209)      # Slightly darker
    HAUNCHES_COLOR = (204, 209, 219)   # Medium gray
    SADDLE_COLOR = (31, 31, 33)        # Dark gray/black
    NECK_COLOR = (209, 214, 224)       # Light gray
    HEAD_COLOR = (224, 230, 237)       # Lighter gray
    SNOUT_COLOR = (179, 186, 196)      # Medium gray
    SENSOR_COLOR = (51, 51, 64)        # Dark blue-gray
    LEG_COLOR = (191, 196, 204)        # Gray metallic
    FOOT_COLOR = (46, 46, 51)          # Dark gray

    def __init__(self, server: viser.ViserServer):
        self.server = server
        self.joint_positions = get_default_joint_positions()
        self.frames = {}
        self.meshes = {}

        # Build the robot
        self._create_robot()
        self._create_gui()

    def _add_mesh(self, name: str, mesh: trimesh.Trimesh, color: tuple, position: tuple = (0, 0, 0), wxyz: tuple = (1, 0, 0, 0)):
        """Add a trimesh to the scene."""
        self.meshes[name] = self.server.scene.add_mesh_simple(
            name,
            vertices=mesh.vertices.astype(np.float32),
            faces=mesh.faces.astype(np.uint32),
            color=color,
            position=position,
            wxyz=wxyz,
        )

    def _create_robot(self):
        """Create the robot's visual elements."""
        # Add ground grid
        self.server.scene.add_grid("/grid", width=4, height=4, cell_size=0.5)

        # Create root frame
        self.frames["root"] = self.server.scene.add_frame(
            "/robot",
            position=(0, 0, BODY_HEIGHT),
            wxyz=(1, 0, 0, 0),
            axes_length=0.15,
            axes_radius=0.008,
        )

        # Create body
        self._create_body()

        # Create neck and head
        self._create_neck_head()

        # Create legs
        for leg_prefix in ["fl", "fr", "rl", "rr"]:
            self._create_leg(leg_prefix)

    def _create_body(self):
        """Create the main body (torso, chest, haunches, saddle)."""
        # Torso - horizontal capsule (rotated 90 deg around Y)
        torso_mesh = create_capsule_mesh(radius=0.22, height=0.95)
        # Rotate to horizontal (along X axis)
        rot = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        torso_mesh.apply_transform(rot)
        self._add_mesh("/robot/torso", torso_mesh, self.BODY_COLOR, position=(0, 0, 0))

        # Chest armor - cylinder at front
        chest_mesh = create_cylinder_mesh(radius=0.26, height=0.35)
        rot = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        chest_mesh.apply_transform(rot)
        self._add_mesh("/robot/chest", chest_mesh, self.CHEST_COLOR, position=(0.32, 0, 0))

        # Haunches - sphere at rear
        haunches_mesh = trimesh.creation.icosphere(radius=0.30, subdivisions=3)
        self._add_mesh("/robot/haunches", haunches_mesh, self.HAUNCHES_COLOR, position=(-0.38, 0, 0))

        # Saddle - box on top
        saddle_mesh = trimesh.creation.box(extents=[0.35, 0.28, 0.12])
        self._add_mesh("/robot/saddle", saddle_mesh, self.SADDLE_COLOR, position=(-0.05, 0, 0.28))

    def _create_neck_head(self):
        """Create neck and head with joints."""
        neck_base = np.array([0.45, 0.0, 0.10])

        # Neck pitch frame (rotates around Y)
        self.frames["neck_pitch"] = self.server.scene.add_frame(
            "/robot/neck_pitch",
            position=tuple(neck_base),
            wxyz=(1, 0, 0, 0),
            axes_length=0.08,
            axes_radius=0.004,
        )

        # Neck link - vertical capsule
        neck_mesh = create_capsule_mesh(radius=0.12, height=0.50)
        self._add_mesh("/robot/neck_pitch/neck_link", neck_mesh, self.NECK_COLOR, position=(0, 0, 0.25))

        # Neck yaw frame (at top of neck)
        self.frames["neck_yaw"] = self.server.scene.add_frame(
            "/robot/neck_pitch/neck_yaw",
            position=(0, 0, 0.50),
            wxyz=(1, 0, 0, 0),
            axes_length=0.08,
            axes_radius=0.004,
        )

        # Head - sphere
        head_mesh = trimesh.creation.icosphere(radius=0.16, subdivisions=3)
        self._add_mesh("/robot/neck_pitch/neck_yaw/head", head_mesh, self.HEAD_COLOR, position=(0, 0, 0.15))

        # Snout - cone pointing forward
        snout_mesh = create_cone_mesh(radius=0.10, height=0.25)
        self._add_mesh("/robot/neck_pitch/neck_yaw/snout", snout_mesh, self.SNOUT_COLOR, position=(0.18, 0, 0.15))

        # Lidar unit - small cylinder on top
        lidar_mesh = create_cylinder_mesh(radius=0.08, height=0.06)
        self._add_mesh("/robot/neck_pitch/neck_yaw/lidar", lidar_mesh, self.SENSOR_COLOR, position=(0, 0, 0.35))

        # Eyes - small dark spheres
        eye_mesh = trimesh.creation.icosphere(radius=0.03, subdivisions=2)
        self._add_mesh("/robot/neck_pitch/neck_yaw/left_eye", eye_mesh, self.SENSOR_COLOR, position=(0.12, 0.08, 0.20))
        self._add_mesh("/robot/neck_pitch/neck_yaw/right_eye", eye_mesh, self.SENSOR_COLOR, position=(0.12, -0.08, 0.20))

    def _create_leg(self, prefix: str):
        """Create a leg with all its joints and links."""
        offset = LEG_OFFSETS[prefix]
        is_rear = prefix.startswith("r")
        leg_params = REAR_LEG if is_rear else FRONT_LEG

        hip_radius = 0.065 if is_rear else 0.06
        upper_radius = 0.07 if is_rear else 0.06
        lower_radius = 0.055 if is_rear else 0.05
        foot_radius = 0.075 if is_rear else 0.07

        # Hip roll frame (rotates around X)
        self.frames[f"{prefix}_hip_roll"] = self.server.scene.add_frame(
            f"/robot/{prefix}_hip_roll",
            position=tuple(offset),
            wxyz=(1, 0, 0, 0),
            axes_length=0.06,
            axes_radius=0.003,
        )

        # Hip sphere (joint housing)
        hip_mesh = trimesh.creation.icosphere(radius=hip_radius, subdivisions=2)
        self._add_mesh(f"/robot/{prefix}_hip_roll/hip", hip_mesh, self.LEG_COLOR, position=(0, 0, 0))

        # Hip pitch frame (rotates around Y)
        self.frames[f"{prefix}_hip_pitch"] = self.server.scene.add_frame(
            f"/robot/{prefix}_hip_roll/{prefix}_hip_pitch",
            position=(0, 0, 0),
            wxyz=(1, 0, 0, 0),
            axes_length=0.06,
            axes_radius=0.003,
        )

        # Upper leg - vertical capsule
        upper_len = leg_params["upper"]
        upper_mesh = create_capsule_mesh(radius=upper_radius, height=upper_len)
        self._add_mesh(
            f"/robot/{prefix}_hip_roll/{prefix}_hip_pitch/upper",
            upper_mesh, self.LEG_COLOR,
            position=(0, 0, -upper_len / 2)
        )

        # Knee frame
        self.frames[f"{prefix}_knee"] = self.server.scene.add_frame(
            f"/robot/{prefix}_hip_roll/{prefix}_hip_pitch/{prefix}_knee",
            position=(0, 0, -upper_len),
            wxyz=(1, 0, 0, 0),
            axes_length=0.05,
            axes_radius=0.003,
        )

        # Lower leg - vertical capsule
        lower_len = leg_params["lower"]
        lower_mesh = create_capsule_mesh(radius=lower_radius, height=lower_len)
        self._add_mesh(
            f"/robot/{prefix}_hip_roll/{prefix}_hip_pitch/{prefix}_knee/lower",
            lower_mesh, self.LEG_COLOR,
            position=(0, 0, -lower_len / 2)
        )

        # Ankle frame
        self.frames[f"{prefix}_ankle"] = self.server.scene.add_frame(
            f"/robot/{prefix}_hip_roll/{prefix}_hip_pitch/{prefix}_knee/{prefix}_ankle",
            position=(0, 0, -lower_len),
            wxyz=(1, 0, 0, 0),
            axes_length=0.04,
            axes_radius=0.002,
        )

        # Foot - short cylinder (hoof)
        foot_mesh = create_cylinder_mesh(radius=foot_radius, height=0.08)
        self._add_mesh(
            f"/robot/{prefix}_hip_roll/{prefix}_hip_pitch/{prefix}_knee/{prefix}_ankle/foot",
            foot_mesh, self.FOOT_COLOR,
            position=(0, 0, -leg_params["foot_offset"])
        )

    def _create_gui(self):
        """Create GUI controls for joint positions."""
        self.sliders = {}

        # Neck controls
        with self.server.gui.add_folder("Neck"):
            for joint_name in NECK_JOINTS:
                limits = JOINT_LIMITS[joint_name]
                lower_rad = np.deg2rad(limits[0])
                upper_rad = np.deg2rad(limits[1])
                initial = self.joint_positions.get(joint_name, 0.0)

                slider = self.server.gui.add_slider(
                    label=joint_name.replace("_joint", ""),
                    min=lower_rad,
                    max=upper_rad,
                    step=0.01,
                    initial_value=initial,
                )
                self.sliders[joint_name] = slider

                @slider.on_update
                def _(event, jn=joint_name):
                    self.joint_positions[jn] = self.sliders[jn].value
                    self._update_robot()

        # Leg controls
        for leg_name, leg_prefix in [("Front Left", "fl"), ("Front Right", "fr"),
                                      ("Rear Left", "rl"), ("Rear Right", "rr")]:
            with self.server.gui.add_folder(leg_name):
                leg_joints = [j for j in LEG_JOINTS if j.startswith(leg_prefix)]
                for joint_name in leg_joints:
                    limits = JOINT_LIMITS[joint_name]
                    lower_rad = np.deg2rad(limits[0])
                    upper_rad = np.deg2rad(limits[1])
                    initial = self.joint_positions.get(joint_name, 0.0)

                    # Shorter display name
                    display_name = joint_name.replace(f"{leg_prefix}_", "").replace("_joint", "")

                    slider = self.server.gui.add_slider(
                        label=display_name,
                        min=lower_rad,
                        max=upper_rad,
                        step=0.01,
                        initial_value=initial,
                    )
                    self.sliders[joint_name] = slider

                    @slider.on_update
                    def _(event, jn=joint_name):
                        self.joint_positions[jn] = self.sliders[jn].value
                        self._update_robot()

        # Preset buttons
        with self.server.gui.add_folder("Presets"):
            reset_btn = self.server.gui.add_button("Reset to Default")
            @reset_btn.on_click
            def _(event):
                self._reset_to_default()

            crouch_btn = self.server.gui.add_button("Crouch")
            @crouch_btn.on_click
            def _(event):
                self._set_crouch_pose()

            stand_btn = self.server.gui.add_button("Stand Tall")
            @stand_btn.on_click
            def _(event):
                self._set_stand_pose()

    def _update_robot(self):
        """Update robot visualization based on current joint positions."""
        # Update neck pitch
        pitch = self.joint_positions.get("neck_pitch_joint", 0.0)
        rot_pitch = tf.SO3.from_y_radians(pitch)
        self.frames["neck_pitch"].wxyz = rot_pitch.wxyz

        # Update neck yaw
        yaw = self.joint_positions.get("neck_yaw_joint", 0.0)
        rot_yaw = tf.SO3.from_z_radians(yaw)
        self.frames["neck_yaw"].wxyz = rot_yaw.wxyz

        # Update each leg
        for prefix in ["fl", "fr", "rl", "rr"]:
            # Hip roll (around X)
            hip_roll = self.joint_positions.get(f"{prefix}_hip_roll_joint", 0.0)
            rot_roll = tf.SO3.from_x_radians(hip_roll)
            self.frames[f"{prefix}_hip_roll"].wxyz = rot_roll.wxyz

            # Hip pitch (around Y)
            hip_pitch = self.joint_positions.get(f"{prefix}_hip_pitch_joint", 0.0)
            rot_pitch = tf.SO3.from_y_radians(hip_pitch)
            self.frames[f"{prefix}_hip_pitch"].wxyz = rot_pitch.wxyz

            # Knee (around Y)
            knee = self.joint_positions.get(f"{prefix}_knee_joint", 0.0)
            rot_knee = tf.SO3.from_y_radians(knee)
            self.frames[f"{prefix}_knee"].wxyz = rot_knee.wxyz

            # Ankle (around Y)
            ankle = self.joint_positions.get(f"{prefix}_ankle_joint", 0.0)
            rot_ankle = tf.SO3.from_y_radians(ankle)
            self.frames[f"{prefix}_ankle"].wxyz = rot_ankle.wxyz

    def _reset_to_default(self):
        """Reset all joints to default positions."""
        self.joint_positions = get_default_joint_positions()
        for joint_name, slider in self.sliders.items():
            slider.value = self.joint_positions.get(joint_name, 0.0)
        self._update_robot()

    def _set_crouch_pose(self):
        """Set a crouching pose."""
        crouch = {
            "fl_knee_joint": -1.2, "fr_knee_joint": -1.2,
            "rl_knee_joint": -1.2, "rr_knee_joint": -1.2,
            "fl_ankle_joint": 0.6, "fr_ankle_joint": 0.6,
            "rl_ankle_joint": 0.6, "rr_ankle_joint": 0.6,
            "fl_hip_pitch_joint": 0.3, "fr_hip_pitch_joint": 0.3,
            "rl_hip_pitch_joint": -0.3, "rr_hip_pitch_joint": -0.3,
            "neck_pitch_joint": 0.3,
        }
        for joint_name in self.joint_positions:
            self.joint_positions[joint_name] = crouch.get(joint_name, 0.0)
            if joint_name in self.sliders:
                self.sliders[joint_name].value = self.joint_positions[joint_name]
        self._update_robot()

    def _set_stand_pose(self):
        """Set a tall standing pose."""
        stand = {
            "fl_knee_joint": -0.1, "fr_knee_joint": -0.1,
            "rl_knee_joint": -0.1, "rr_knee_joint": -0.1,
            "neck_pitch_joint": 0.5,
        }
        for joint_name in self.joint_positions:
            self.joint_positions[joint_name] = stand.get(joint_name, 0.0)
            if joint_name in self.sliders:
                self.sliders[joint_name].value = self.joint_positions[joint_name]
        self._update_robot()


def main():
    print("Starting Mechanical Horse Viser Visualizer...")
    print("Open http://localhost:8080 in your browser")
    print("Press Ctrl+C to exit\n")

    server = viser.ViserServer()
    robot = MechanicalHorseViser(server)

    # Initial update
    robot._update_robot()

    # Keep running
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == "__main__":
    main()
