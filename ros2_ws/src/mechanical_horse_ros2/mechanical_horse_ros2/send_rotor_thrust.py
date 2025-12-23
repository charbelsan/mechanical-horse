#!/usr/bin/env python3
"""
Rotor Thrust Node

Publishes thrust commands for the MechanicalHorse flight rotors.
Used for testing the flying version (8 or 12 rotors).

Topics:
- /rotor_thrust_cmd (std_msgs/Float32MultiArray): Thrust per rotor [N]

Usage:
    ros2 run mechanical_horse_ros2 send_rotor_thrust
"""

import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class RotorThrustSender(Node):
    """Node that sends rotor thrust commands."""

    def __init__(self):
        super().__init__("send_rotor_thrust")

        # Publisher
        self.pub = self.create_publisher(Float32MultiArray, "/rotor_thrust_cmd", 10)

        # Timer at 50 Hz
        self.t0 = time.time()
        self.timer = self.create_timer(0.02, self.tick)

        # Parameters
        self.declare_parameter("num_rotors", 12)
        self.declare_parameter("hover_thrust", 200.0)  # N per rotor for hover
        self.declare_parameter("pulse_amplitude", 20.0)  # N variation

        self.get_logger().info("RotorThrustSender started. Publishing to /rotor_thrust_cmd")

    def tick(self):
        """Publish rotor thrusts at each tick."""
        t = time.time() - self.t0

        num_rotors = self.get_parameter("num_rotors").value
        hover_thrust = self.get_parameter("hover_thrust").value
        pulse_amplitude = self.get_parameter("pulse_amplitude").value

        # Sinusoidal pulse for demonstration
        pulse = pulse_amplitude * max(0.0, math.sin(0.8 * t))

        msg = Float32MultiArray()

        # Equal thrust on all rotors for hover
        msg.data = [hover_thrust + pulse] * num_rotors

        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = RotorThrustSender()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
