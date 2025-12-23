# MechanicalHorse - Rideable Quadruped Robot

A rideable quadruped robot (Pegasus-style) designed for embodied AI, capable of ground locomotion and optional flight.

## Features

- **16-DoF Legs**: 4 joints per leg (hip_roll, hip_pitch, knee, ankle)
- **2-DoF Neck**: Pitch and yaw for head tracking
- **Rider Support**: Saddle mount for ~75kg human payload
- **Stereo Vision**: 16cm baseline cameras + LiDAR
- **Optional Flight**: 8 or 12 rotor configurations with folding wings

## Project Structure

```
mechanical_horse_project/
├── assets/usd/                    # Robot USD files
│   ├── mechanical_horse_ground.usda      # Ground locomotion version
│   ├── mechanical_horse_wings_8rotor.usda
│   └── mechanical_horse_wings_12rotor.usda
├── horse_lab/                     # Isaac Lab training package
│   ├── robots/                    # Robot configurations
│   └── tasks/                     # Training environments
├── scripts/                       # Training & export scripts
│   ├── train_locomotion.py
│   └── export_onnx.py
├── ros2_ws/                       # ROS2 control package
│   └── src/mechanical_horse_ros2/
├── docs/                          # Documentation
├── setup.sh                       # One-command installer
└── environment.yml                # Conda environment
```

## Quick Start

### 1. Setup Environment

```bash
# Clone and setup
cd mechanical_horse_project
chmod +x setup.sh
./setup.sh
```

This will:
- Clone Isaac Lab
- Create conda environment with all dependencies
- Install the project

### 2. Train Locomotion Policy

```bash
conda activate isaaclab

# Headless training (fastest)
python scripts/train_locomotion.py --headless --num_envs 4096

# With visualization
python scripts/train_locomotion.py --num_envs 256
```

### 3. Export Policy

```bash
python scripts/export_onnx.py --checkpoint logs/experiment/model.pt
```

### 4. Test in Isaac Sim

1. Open Isaac Sim
2. Load `assets/usd/mechanical_horse_ground.usda`
3. Enable ROS2 bridge (see `docs/isaac_sim_ros2_setup.md`)
4. Run ROS2 control:

```bash
cd ros2_ws && colcon build && source install/setup.bash
ros2 run mechanical_horse_ros2 send_joint_pose
```

For torque control with the trained policy, configure the Articulation Controller to accept effort targets
and run `policy_runner` with `action_mode:=torque`.

## Robot Specifications

| Parameter | Value |
|-----------|-------|
| Total Mass (robot) | ~117 kg |
| Rider Capacity | ~75 kg |
| Total DoF | 18 (16 leg + 2 neck) |
| Height (standing) | ~1.6 m |
| Length | ~1.5 m |
| Width | ~0.5 m |

### Actuator Limits

| Joint Group | Max Torque | Velocity Limit |
|-------------|-----------|----------------|
| Front legs | 350 Nm | 25 rad/s |
| Rear legs | 520 Nm | 25 rad/s |
| Neck | 120 Nm | 15 rad/s |

## Training Configuration

The locomotion policy is trained with:

- **Observations**: Proprioception only (joint pos/vel, base vel, gravity, commands)
- **Actions**: Joint torques by default (effort control). Position targets can be enabled.
- **Rewards**:
  - Velocity tracking (vx, vy, yaw_rate)
  - Rider comfort (saddle acceleration/jerk)
  - Smoothness (action rate, torque rate)
  - Energy efficiency

### Domain Randomization

| Parameter | Range |
|-----------|-------|
| Mass | ±20% |
| Friction | 0.5 - 1.2 |
| Motor strength | ±15% |

## ROS2 Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/joint_states` | JointState | Current joint positions/velocities |
| `/joint_command` | JointState | Joint position/effort commands |
| `/cmd_vel` | Twist | Velocity commands for policy |
| `/odom` | Odometry | Base velocity for policy observations |
| `/rotor_thrust_cmd` | Float32MultiArray | Rotor thrusts (flying version) |

Policy runner parameters:
- `action_mode`: `torque` (default) or `position`
- `use_odom`: use `/odom` for base velocity (recommended)

## Flight Mode

The flying version (`mechanical_horse_wings_12rotor.usda`) includes:

- 12 rotors (6 per wing) for VTOL capability
- Folding wings for ground locomotion
- ~6m wingspan when extended

**Note**: Flight requires rotor thrust force application in Isaac Sim (see `docs/isaac_sim_ros2_setup.md`).

## Development

### Adding New Features

1. Modify USD in `assets/usd/`
2. Update robot config in `horse_lab/robots/`
3. Adjust rewards in `horse_lab/tasks/`

### Testing Without Isaac Lab

```bash
# Create dev environment
conda env create -f environment.yml
conda activate mechanical-horse-dev

# Run tests
python -c "from horse_lab.robots import JOINT_NAMES; print(JOINT_NAMES)"
python scripts/validate_config.py
```

## License

Apache 2.0

## Acknowledgments

- Built for Isaac Lab / Isaac Sim
- Inspired by B't X mechanical horse design
- Designed for embodied AI research
