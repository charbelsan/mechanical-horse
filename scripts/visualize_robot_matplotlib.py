#!/usr/bin/env python3
"""
Visualize MechanicalHorse Robot with Matplotlib

Pure CPU visualization - no GPU required.
Shows robot skeleton/structure as 3D wireframe.

Usage:
    python3 scripts/visualize_robot_matplotlib.py
    python3 scripts/visualize_robot_matplotlib.py --output robot_preview.png
"""

from __future__ import annotations
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def parse_args():
    parser = argparse.ArgumentParser(description="Visualize MechanicalHorse with Matplotlib")
    parser.add_argument("--output", type=str, default="robot_preview.png", help="Output image path")
    return parser.parse_args()


def create_cylinder(center, radius, height, axis='z', n_segments=16):
    """Create cylinder vertices for 3D plotting."""
    theta = np.linspace(0, 2*np.pi, n_segments)

    if axis == 'z':
        x = center[0] + radius * np.cos(theta)
        y = center[1] + radius * np.sin(theta)
        z_bottom = np.full_like(theta, center[2] - height/2)
        z_top = np.full_like(theta, center[2] + height/2)
    elif axis == 'x':
        y = center[1] + radius * np.cos(theta)
        z = center[2] + radius * np.sin(theta)
        x_bottom = np.full_like(theta, center[0] - height/2)
        x_top = np.full_like(theta, center[0] + height/2)
        return (x_bottom, y, z), (x_top, y, z)

    return (x, y, z_bottom), (x, y, z_top)


def create_sphere(center, radius, n_segments=10):
    """Create sphere vertices for 3D plotting."""
    u = np.linspace(0, 2 * np.pi, n_segments)
    v = np.linspace(0, np.pi, n_segments)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
    return x, y, z


def draw_capsule(ax, center, radius, height, color='silver', alpha=0.7):
    """Draw a capsule (cylinder + hemisphere caps)."""
    # Cylinder
    bottom, top = create_cylinder(center, radius, height)
    ax.plot_surface(
        np.array([bottom[0], top[0]]),
        np.array([bottom[1], top[1]]),
        np.array([bottom[2], top[2]]),
        color=color, alpha=alpha
    )

    # Top sphere cap
    x, y, z = create_sphere([center[0], center[1], center[2] + height/2], radius)
    ax.plot_surface(x, y, z, color=color, alpha=alpha)

    # Bottom sphere cap
    x, y, z = create_sphere([center[0], center[1], center[2] - height/2], radius)
    ax.plot_surface(x, y, z, color=color, alpha=alpha)


def draw_box(ax, center, size, color='gray', alpha=0.8):
    """Draw a 3D box."""
    sx, sy, sz = size if hasattr(size, '__len__') else (size, size, size)
    x = [center[0] - sx/2, center[0] + sx/2]
    y = [center[1] - sy/2, center[1] + sy/2]
    z = [center[2] - sz/2, center[2] + sz/2]

    # Vertices of the box
    vertices = [
        [[x[0], y[0], z[0]], [x[1], y[0], z[0]], [x[1], y[1], z[0]], [x[0], y[1], z[0]]],  # bottom
        [[x[0], y[0], z[1]], [x[1], y[0], z[1]], [x[1], y[1], z[1]], [x[0], y[1], z[1]]],  # top
        [[x[0], y[0], z[0]], [x[1], y[0], z[0]], [x[1], y[0], z[1]], [x[0], y[0], z[1]]],  # front
        [[x[0], y[1], z[0]], [x[1], y[1], z[0]], [x[1], y[1], z[1]], [x[0], y[1], z[1]]],  # back
        [[x[0], y[0], z[0]], [x[0], y[1], z[0]], [x[0], y[1], z[1]], [x[0], y[0], z[1]]],  # left
        [[x[1], y[0], z[0]], [x[1], y[1], z[0]], [x[1], y[1], z[1]], [x[1], y[0], z[1]]],  # right
    ]

    ax.add_collection3d(Poly3DCollection(vertices, facecolors=color, linewidths=0.5, edgecolors='black', alpha=alpha))


def main():
    args = parse_args()

    print("=" * 60)
    print("  MechanicalHorse Robot Visualization (Matplotlib)")
    print("=" * 60)

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    print("[1/4] Drawing torso...")
    # Torso (main body at z=0.85)
    x, y, z = create_sphere([0, 0, 0.85], 0.22)
    ax.plot_surface(x, y, z, color='silver', alpha=0.8)

    # Chest
    x, y, z = create_sphere([0.32, 0, 0.85], 0.26)
    ax.plot_surface(x, y, z, color='lightgray', alpha=0.7)

    # Haunches
    x, y, z = create_sphere([-0.38, 0, 0.85], 0.30)
    ax.plot_surface(x, y, z, color='lightgray', alpha=0.7)

    # Saddle
    draw_box(ax, [-0.05, 0, 1.10], 0.28, color='black', alpha=0.9)

    print("[2/4] Drawing neck and head...")
    # Neck
    x, y, z = create_sphere([0.45, 0, 1.20], 0.12)
    ax.plot_surface(x, y, z, color='silver', alpha=0.8)

    # Head
    x, y, z = create_sphere([0.45, 0, 1.60], 0.16)
    ax.plot_surface(x, y, z, color='white', alpha=0.9)

    # Snout (cone approximated as small sphere)
    x, y, z = create_sphere([0.65, 0, 1.60], 0.08)
    ax.plot_surface(x, y, z, color='lightgray', alpha=0.8)

    # LiDAR
    x, y, z = create_sphere([0.45, 0, 1.80], 0.08)
    ax.plot_surface(x, y, z, color='darkgray', alpha=0.9)

    # Eyes (cameras)
    ax.scatter([0.55, 0.55], [0.08, -0.08], [1.65, 1.65], c='blue', s=50, marker='o')

    print("[3/4] Drawing legs...")
    leg_positions = [
        ([0.30, 0.18, 0.85], False, "FL"),  # Front left
        ([0.30, -0.18, 0.85], False, "FR"),  # Front right
        ([-0.35, 0.20, 0.85], True, "RL"),  # Rear left
        ([-0.35, -0.20, 0.85], True, "RR"),  # Rear right
    ]

    for base, is_rear, name in leg_positions:
        x, y, z = base

        # Hip joint
        ax.scatter([x], [y], [z], c='red', s=30, marker='o')

        # Upper leg
        upper_z = z - 0.20
        ax.plot([x, x], [y, y], [z, upper_z], 'k-', linewidth=4)
        x_sph, y_sph, z_sph = create_sphere([x, y, upper_z], 0.07 if is_rear else 0.06)
        ax.plot_surface(x_sph, y_sph, z_sph, color='silver', alpha=0.7)

        # Knee joint
        knee_z = z - 0.40
        ax.scatter([x], [y], [knee_z], c='orange', s=25, marker='o')
        ax.plot([x, x], [y, y], [upper_z, knee_z], 'k-', linewidth=3)

        # Lower leg
        lower_z = z - 0.60
        ax.plot([x, x], [y, y], [knee_z, lower_z], 'k-', linewidth=3)
        x_sph, y_sph, z_sph = create_sphere([x, y, lower_z], 0.055 if is_rear else 0.05)
        ax.plot_surface(x_sph, y_sph, z_sph, color='gray', alpha=0.7)

        # Ankle joint
        ankle_z = z - 0.70 if is_rear else z - 0.68
        ax.scatter([x], [y], [ankle_z], c='yellow', s=20, marker='o')

        # Foot
        foot_z = 0.08
        ax.plot([x, x], [y, y], [ankle_z, foot_z], 'k-', linewidth=2)
        x_sph, y_sph, z_sph = create_sphere([x, y, foot_z], 0.075 if is_rear else 0.07)
        ax.plot_surface(x_sph, y_sph, z_sph, color='darkgray', alpha=0.9)

    print("[4/4] Adding ground plane and labels...")
    # Ground plane
    xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 10), np.linspace(-1.5, 1.5, 10))
    zz = np.zeros_like(xx)
    ax.plot_surface(xx, yy, zz, color='green', alpha=0.3)

    # Set labels and view
    ax.set_xlabel('X (forward)')
    ax.set_ylabel('Y (lateral)')
    ax.set_zlabel('Z (up)')
    ax.set_title('MechanicalHorse - Rideable Quadruped Robot\n(16-DoF Legs + 2-DoF Neck)', fontsize=14)

    # Set equal aspect ratio
    ax.set_xlim([-1, 1.5])
    ax.set_ylim([-1, 1])
    ax.set_zlim([0, 2])

    # Nice viewing angle
    ax.view_init(elev=20, azim=45)

    # Legend for joints
    ax.scatter([], [], c='red', s=30, marker='o', label='Hip joints')
    ax.scatter([], [], c='orange', s=25, marker='o', label='Knee joints')
    ax.scatter([], [], c='yellow', s=20, marker='o', label='Ankle joints')
    ax.scatter([], [], c='blue', s=50, marker='o', label='Cameras (stereo)')
    ax.legend(loc='upper left')

    # Save
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\n[SUCCESS] Screenshot saved to: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
