"""
MechanicalHorse Demo Launch File

Launches the joint pose sender and teleop nodes for testing in Isaac Sim.

Usage:
    ros2 launch mechanical_horse_ros2 demo.launch.py
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # Joint pose sender (standing pose + head motion)
        Node(
            package="mechanical_horse_ros2",
            executable="send_joint_pose",
            name="joint_pose_sender",
            output="screen",
        ),
        # Velocity teleop
        Node(
            package="mechanical_horse_ros2",
            executable="teleop_cmd_vel",
            name="velocity_teleop",
            output="screen",
            parameters=[
                {"forward_speed": 0.6},
                {"turn_amplitude": 0.3},
                {"turn_frequency": 0.2},
            ],
        ),
    ])
