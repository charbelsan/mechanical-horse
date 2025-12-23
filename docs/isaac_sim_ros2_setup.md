# Isaac Sim ROS2 Setup Guide

This guide explains how to set up the MechanicalHorse robot in Isaac Sim with ROS2 control.

## Prerequisites

- Isaac Sim 2023.1.1 or later
- ROS2 Humble installed
- `omni.isaac.ros2_bridge` extension enabled

## Step 1: Enable ROS2 Bridge Extension

1. Open Isaac Sim
2. Go to **Window > Extensions**
3. Search for `ros2_bridge`
4. Enable `omni.isaac.ros2_bridge`

## Step 2: Load the Robot

1. **File > Open** or drag-and-drop one of:
   - `assets/usd/mechanical_horse_ground.usda` (ground locomotion)
   - `assets/usd/mechanical_horse_wings_12rotor.usda` (flying version)

2. The robot should appear at the origin with all joints visible

3. Set the robot prim path to `/World/MechanicalHorse`

## Step 3: Create Action Graph for ROS2 Control

### Minimum Setup (Joint Control)

Create an Action Graph with these nodes:

```
[On Playback Tick]
        |
        v
[ROS2 Subscribe JointState] --> [Articulation Controller]
        topic: /joint_command        target: /World/MechanicalHorse/body/torso
        |
        v
[ROS2 Publish JointState]
        topic: /joint_states
```

### Detailed Node Configuration:

1. **ROS2 Subscribe JointState**
   - Topic: `/joint_command`
   - QoS: Reliable

2. **Articulation Controller**
   - Robot Prim: `/World/MechanicalHorse/body/torso`
   - Use position targets for PD control, or effort targets for torque mode

3. **ROS2 Publish JointState**
   - Topic: `/joint_states`
   - Frame ID: `base_link`

4. **ROS2 Publish Odometry** (recommended for policy runner)
   - Topic: `/odom`
   - Base Frame: `base_link`

## Step 4: Add Camera Publishers (Optional)

For stereo vision:

```
[Isaac Sim Camera] --> [ROS2 Publish Image]
   prim: /World/MechanicalHorse/neck/head/left_eye_camera
   topic: /left_eye/image_raw

[Isaac Sim Camera] --> [ROS2 Publish Image]
   prim: /World/MechanicalHorse/neck/head/right_eye_camera
   topic: /right_eye/image_raw
```

## Step 5: Test the Setup

1. Start Isaac Sim and press **Play**

2. In a terminal, source ROS2 and check topics:
   ```bash
   source /opt/ros/humble/setup.bash
   ros2 topic list
   ```

3. You should see:
   - `/joint_states`
   - `/joint_command`

4. Run the demo:
   ```bash
   cd mechanical_horse_project/ros2_ws
   colcon build
   source install/setup.bash
   ros2 run mechanical_horse_ros2 send_joint_pose
   ```

5. The robot should stand with animated head motion.

## Step 6: Run with Trained Policy

1. Export your trained policy to ONNX:
   ```bash
   python scripts/export_onnx.py --checkpoint logs/model.pt
   ```

2. Run the policy node:
   ```bash
   ros2 run mechanical_horse_ros2 policy_runner \
       --ros-args -p policy_path:=exports/policy.onnx
   ```

   For torque control, add:
   ```bash
   --ros-args -p action_mode:=torque
   ```

3. Send velocity commands:
   ```bash
   ros2 run mechanical_horse_ros2 teleop_cmd_vel
   ```

## Troubleshooting

### Robot doesn't move
- Check that the Articulation Controller is connected to the correct prim
- Verify the articulation root is at `/World/MechanicalHorse/body/torso`

### Joint names don't match
- Ensure joint names in ROS messages match USD joint names exactly
- Check for typos in `fl_hip_roll_joint`, etc.

### ROS2 bridge not working
- Restart Isaac Sim after enabling the extension
- Check `RMW_IMPLEMENTATION` environment variable

## Flight Mode (Wings Version)

For the flying version, add rotor thrust control:

1. Load `mechanical_horse_wings_12rotor.usda`

2. Create a custom OmniGraph node that:
   - Subscribes to `/rotor_thrust_cmd` (Float32MultiArray)
   - Applies forces at each `rotor_XX` frame

3. Run rotor thrust node:
   ```bash
   ros2 run mechanical_horse_ros2 send_rotor_thrust
   ```

Note: Flight dynamics require additional aerodynamics scripting (not included in base USD).
