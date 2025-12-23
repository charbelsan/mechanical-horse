#!/usr/bin/env python3
"""
Policy Runner Node

Runs the trained ONNX policy to generate joint commands from observations.

Subscribes:
- /joint_states (sensor_msgs/JointState): Current joint states
- /cmd_vel (geometry_msgs/Twist): Velocity commands

Publishes:
- /joint_command (sensor_msgs/JointState): Joint position commands from policy

Usage:
    ros2 run mechanical_horse_ros2 policy_runner --ros-args -p policy_path:=path/to/policy.onnx
"""

import math
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu


# Joint names
JOINTS = [
    "fl_hip_roll_joint", "fl_hip_pitch_joint", "fl_knee_joint", "fl_ankle_joint",
    "fr_hip_roll_joint", "fr_hip_pitch_joint", "fr_knee_joint", "fr_ankle_joint",
    "rl_hip_roll_joint", "rl_hip_pitch_joint", "rl_knee_joint", "rl_ankle_joint",
    "rr_hip_roll_joint", "rr_hip_pitch_joint", "rr_knee_joint", "rr_ankle_joint",
    "neck_pitch_joint", "neck_yaw_joint",
]

JOINT_LIMITS = {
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

TORQUE_LIMITS = {
    "front_legs": 350.0,
    "rear_legs": 520.0,
    "neck": 120.0,
}

DEFAULT_POSE = {
    "fl_knee_joint": -0.4,
    "fr_knee_joint": -0.4,
    "rl_knee_joint": -0.4,
    "rr_knee_joint": -0.4,
    "fl_ankle_joint": 0.2,
    "fr_ankle_joint": 0.2,
    "rl_ankle_joint": 0.2,
    "rr_ankle_joint": 0.2,
}


class PolicyRunner(Node):
    """Node that runs trained policy for locomotion."""

    def __init__(self):
        super().__init__("policy_runner")

        # Parameters
        self.declare_parameter("policy_path", "")
        self.declare_parameter("control_frequency", 50.0)
        self.declare_parameter("action_mode", "torque")  # "torque" or "position"
        self.declare_parameter("action_scale", 1.0)
        self.declare_parameter("action_is_delta", True)
        self.declare_parameter("use_odom", True)
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("use_imu", False)
        self.declare_parameter("imu_topic", "/imu")

        policy_path = self.get_parameter("policy_path").value
        control_freq = self.get_parameter("control_frequency").value
        self.action_mode = self.get_parameter("action_mode").value
        self.action_scale = float(self.get_parameter("action_scale").value)
        self.action_is_delta = bool(self.get_parameter("action_is_delta").value)
        self.use_odom = bool(self.get_parameter("use_odom").value)
        self.odom_topic = self.get_parameter("odom_topic").value
        self.use_imu = bool(self.get_parameter("use_imu").value)
        self.imu_topic = self.get_parameter("imu_topic").value

        # Load ONNX policy
        self.policy = None
        if policy_path:
            self._load_policy(policy_path)
        else:
            self.get_logger().warn("No policy_path specified. Running in passthrough mode.")

        # State
        self.joint_positions = np.zeros(len(JOINTS))
        self.joint_velocities = np.zeros(len(JOINTS))
        self.cmd_vel = np.zeros(3)  # vx, vy, yaw_rate
        self.last_action = np.zeros(len(JOINTS))
        self.base_lin_vel = np.zeros(3)
        self.base_ang_vel = np.zeros(3)
        self.base_quat = np.array([0.0, 0.0, 0.0, 1.0])

        # Subscribers
        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self._joint_callback, 10
        )
        self.cmd_sub = self.create_subscription(
            Twist, "/cmd_vel", self._cmd_callback, 10
        )

        if self.use_odom:
            self.odom_sub = self.create_subscription(
                Odometry, self.odom_topic, self._odom_callback, 10
            )
        if self.use_imu:
            self.imu_sub = self.create_subscription(
                Imu, self.imu_topic, self._imu_callback, 10
            )

        # Publisher
        self.cmd_pub = self.create_publisher(JointState, "/joint_command", 10)

        # Control loop timer
        self.timer = self.create_timer(1.0 / control_freq, self._control_loop)

        self.get_logger().info(f"PolicyRunner started at {control_freq} Hz")
        self.get_logger().info(f"  Action mode: {self.action_mode}")
        self.get_logger().info(f"  Use odom: {self.use_odom} ({self.odom_topic})")
        self.get_logger().info(f"  Use IMU: {self.use_imu} ({self.imu_topic})")

    def _load_policy(self, path: str):
        """Load ONNX policy."""
        try:
            import onnxruntime as ort

            self.policy = ort.InferenceSession(path)
            self.get_logger().info(f"Loaded policy from {path}")

            # Get input/output info
            input_info = self.policy.get_inputs()[0]
            output_info = self.policy.get_outputs()[0]
            self.get_logger().info(f"  Input: {input_info.name} shape {input_info.shape}")
            self.get_logger().info(f"  Output: {output_info.name} shape {output_info.shape}")

        except Exception as e:
            self.get_logger().error(f"Failed to load policy: {e}")
            self.policy = None

    def _joint_callback(self, msg: JointState):
        """Update joint state from Isaac Sim."""
        for i, name in enumerate(msg.name):
            if name in JOINTS:
                idx = JOINTS.index(name)
                if msg.position:
                    self.joint_positions[idx] = msg.position[i]
                if msg.velocity:
                    self.joint_velocities[idx] = msg.velocity[i]

    def _cmd_callback(self, msg: Twist):
        """Update velocity command."""
        self.cmd_vel[0] = msg.linear.x
        self.cmd_vel[1] = msg.linear.y
        self.cmd_vel[2] = msg.angular.z

    def _odom_callback(self, msg: Odometry):
        """Update base velocity and orientation from odometry."""
        self.base_lin_vel[0] = msg.twist.twist.linear.x
        self.base_lin_vel[1] = msg.twist.twist.linear.y
        self.base_lin_vel[2] = msg.twist.twist.linear.z
        self.base_ang_vel[0] = msg.twist.twist.angular.x
        self.base_ang_vel[1] = msg.twist.twist.angular.y
        self.base_ang_vel[2] = msg.twist.twist.angular.z
        self.base_quat = np.array([
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        ])

    def _imu_callback(self, msg: Imu):
        """Update angular velocity/orientation from IMU if odom is unavailable."""
        if not self.use_odom:
            self.base_ang_vel[0] = msg.angular_velocity.x
            self.base_ang_vel[1] = msg.angular_velocity.y
            self.base_ang_vel[2] = msg.angular_velocity.z
            self.base_quat = np.array([
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
                msg.orientation.w,
            ])

    @staticmethod
    def _quat_rotate_inverse(q, v):
        """Rotate vector v by inverse quaternion q."""
        x, y, z, w = q
        tx = 2.0 * (y * v[2] - z * v[1])
        ty = 2.0 * (z * v[0] - x * v[2])
        tz = 2.0 * (x * v[1] - y * v[0])
        vx = v[0] + w * tx + (y * tz - z * ty)
        vy = v[1] + w * ty + (z * tx - x * tz)
        vz = v[2] + w * tz + (x * ty - y * tx)
        return np.array([vx, vy, vz])

    def _build_observation(self) -> np.ndarray:
        """Build observation vector for policy."""
        # Observation format (48 dims):
        # - base_lin_vel (3) - estimated from proprioception
        # - base_ang_vel (3) - estimated
        # - gravity_vec (3) - [0, 0, -1] in base frame
        # - joint_pos (18)
        # - joint_vel (18)
        # - commands (3)

        obs = np.zeros(48, dtype=np.float32)

        obs[0:3] = self.base_lin_vel
        obs[3:6] = self.base_ang_vel

        gravity_world = np.array([0.0, 0.0, -1.0])
        obs[6:9] = self._quat_rotate_inverse(self.base_quat, gravity_world)

        # Joint states
        obs[9:27] = self.joint_positions
        obs[27:45] = self.joint_velocities

        # Commands
        obs[45:48] = self.cmd_vel

        return obs

    def _control_loop(self):
        """Run policy and publish joint commands."""
        # Build observation
        obs = self._build_observation()

        # Run policy or use default
        if self.policy is not None:
            try:
                input_name = self.policy.get_inputs()[0].name
                action = self.policy.run(None, {input_name: obs.reshape(1, -1)})[0]
                action = action.flatten()
            except Exception as e:
                self.get_logger().error(f"Policy inference failed: {e}")
                action = self.last_action
        else:
            # Default standing pose
            action = np.zeros(len(JOINTS))
            action[JOINTS.index("fl_knee_joint")] = -0.4
            action[JOINTS.index("fr_knee_joint")] = -0.4
            action[JOINTS.index("rl_knee_joint")] = -0.4
            action[JOINTS.index("rr_knee_joint")] = -0.4

        self.last_action = action.copy()

        # Publish joint command
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINTS
        if self.action_mode == "torque":
            torque_limits = []
            for name in JOINTS:
                if name.startswith("fl_") or name.startswith("fr_"):
                    torque_limits.append(TORQUE_LIMITS["front_legs"])
                elif name.startswith("rl_") or name.startswith("rr_"):
                    torque_limits.append(TORQUE_LIMITS["rear_legs"])
                else:
                    torque_limits.append(TORQUE_LIMITS["neck"])
            torque_limits = np.array(torque_limits)
            action = np.clip(action, -1.0, 1.0) * torque_limits * self.action_scale
            msg.effort = action.tolist()
        else:
            default_pos = np.array([DEFAULT_POSE.get(name, 0.0) for name in JOINTS])
            if self.action_is_delta:
                action = default_pos + action * self.action_scale
            lower = np.array([math.radians(JOINT_LIMITS[name][0]) for name in JOINTS])
            upper = np.array([math.radians(JOINT_LIMITS[name][1]) for name in JOINTS])
            action = np.clip(action, lower, upper)
            msg.position = action.tolist()

        self.cmd_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PolicyRunner()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
