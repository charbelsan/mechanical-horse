#!/usr/bin/env python3
"""
Send Joint Pose Node

Publishes joint position commands to control the MechanicalHorse.
Demonstrates basic joint control with a standing pose and head motion.

Topics:
- /joint_command (sensor_msgs/JointState): Joint position commands

Usage:
    ros2 run mechanical_horse_ros2 send_joint_pose
"""

import math
import time
from typing import List

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


# Joint names matching USD
JOINTS: List[str] = [
    "fl_hip_roll_joint", "fl_hip_pitch_joint", "fl_knee_joint", "fl_ankle_joint",
    "fr_hip_roll_joint", "fr_hip_pitch_joint", "fr_knee_joint", "fr_ankle_joint",
    "rl_hip_roll_joint", "rl_hip_pitch_joint", "rl_knee_joint", "rl_ankle_joint",
    "rr_hip_roll_joint", "rr_hip_pitch_joint", "rr_knee_joint", "rr_ankle_joint",
    "neck_pitch_joint", "neck_yaw_joint",
]


class JointPoseSender(Node):
    """Node that sends joint position commands."""

    def __init__(self):
        super().__init__("send_joint_pose")

        # Publisher
        self.pub = self.create_publisher(JointState, "/joint_command", 10)

        # Timer at 50 Hz
        self.t0 = time.time()
        self.timer = self.create_timer(0.02, self.tick)

        self.get_logger().info("JointPoseSender started. Publishing to /joint_command")

    def tick(self):
        """Publish joint positions at each tick."""
        t = time.time() - self.t0

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINTS

        # Initialize all positions to 0
        pos = [0.0] * len(JOINTS)

        # Standing pose: bent knees
        for jn in ["fl_knee_joint", "fr_knee_joint", "rl_knee_joint", "rr_knee_joint"]:
            pos[JOINTS.index(jn)] = -0.6

        # Ankle compensation
        for jn in ["fl_ankle_joint", "fr_ankle_joint", "rl_ankle_joint", "rr_ankle_joint"]:
            pos[JOINTS.index(jn)] = 0.3

        # Animated head motion (looking around)
        pos[JOINTS.index("neck_yaw_joint")] = 0.3 * math.sin(0.5 * t)
        pos[JOINTS.index("neck_pitch_joint")] = 0.15 * math.sin(0.7 * t)

        msg.position = pos
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = JointPoseSender()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
