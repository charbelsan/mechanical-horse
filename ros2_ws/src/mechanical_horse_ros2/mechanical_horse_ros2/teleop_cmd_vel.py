#!/usr/bin/env python3
"""
Velocity Teleop Node

Publishes velocity commands for the MechanicalHorse locomotion policy.
Generates sinusoidal velocity commands for testing.

Topics:
- /cmd_vel (geometry_msgs/Twist): Velocity commands

Usage:
    ros2 run mechanical_horse_ros2 teleop_cmd_vel
"""

import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class VelocityTeleop(Node):
    """Node that publishes velocity commands."""

    def __init__(self):
        super().__init__("teleop_cmd_vel")

        # Publisher
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # Timer at 20 Hz
        self.t0 = time.time()
        self.timer = self.create_timer(0.05, self.tick)

        # Parameters
        self.declare_parameter("forward_speed", 0.6)
        self.declare_parameter("turn_amplitude", 0.3)
        self.declare_parameter("turn_frequency", 0.2)

        self.get_logger().info("VelocityTeleop started. Publishing to /cmd_vel")
        self.get_logger().info("  Forward speed: 0.6 m/s")
        self.get_logger().info("  Turn amplitude: 0.3 rad/s")

    def tick(self):
        """Publish velocity command at each tick."""
        t = time.time() - self.t0

        forward_speed = self.get_parameter("forward_speed").value
        turn_amplitude = self.get_parameter("turn_amplitude").value
        turn_frequency = self.get_parameter("turn_frequency").value

        msg = Twist()

        # Forward velocity (constant)
        msg.linear.x = forward_speed

        # Turning (sinusoidal for demonstration)
        msg.angular.z = turn_amplitude * math.sin(turn_frequency * t)

        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VelocityTeleop()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
