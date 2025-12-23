from setuptools import setup, find_packages
import os
from glob import glob

package_name = "mechanical_horse_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Charbel",
    maintainer_email="charbel@example.com",
    description="ROS2 control interface for MechanicalHorse in Isaac Sim",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "send_joint_pose = mechanical_horse_ros2.send_joint_pose:main",
            "teleop_cmd_vel = mechanical_horse_ros2.teleop_cmd_vel:main",
            "send_rotor_thrust = mechanical_horse_ros2.send_rotor_thrust:main",
            "policy_runner = mechanical_horse_ros2.policy_runner:main",
        ],
    },
)
