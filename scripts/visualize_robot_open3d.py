#!/usr/bin/env python3
"""
Visualize MechanicalHorse Robot with Open3D

Lightweight visualization that works with minimal VRAM (~300MB).
Parses USD primitives and renders with Open3D.

Usage:
    python scripts/visualize_robot_open3d.py
    python scripts/visualize_robot_open3d.py --output robot_preview.png
"""

from __future__ import annotations
import argparse
import numpy as np
from pathlib import Path
import sys

def parse_args():
    parser = argparse.ArgumentParser(description="Visualize MechanicalHorse with Open3D")
    parser.add_argument("--usd", type=str, default=None, help="Path to USD file")
    parser.add_argument("--output", type=str, default="robot_preview.png", help="Output image path")
    parser.add_argument("--interactive", action="store_true", help="Show interactive window")
    return parser.parse_args()


def create_capsule_mesh(radius: float, height: float, resolution: int = 16):
    """Create a capsule mesh (cylinder with hemispherical caps)."""
    import open3d as o3d

    # Create cylinder body
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(
        radius=radius, height=height, resolution=resolution
    )

    # Create sphere caps
    sphere_top = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
    sphere_top.translate([0, 0, height/2])

    sphere_bottom = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
    sphere_bottom.translate([0, 0, -height/2])

    # Combine
    capsule = cylinder + sphere_top + sphere_bottom
    return capsule


def create_robot_geometry():
    """Create robot geometry from USD parameters."""
    import open3d as o3d

    geometries = []

    # Colors
    body_color = [0.85, 0.87, 0.90]
    leg_color = [0.75, 0.78, 0.82]
    foot_color = [0.18, 0.18, 0.20]
    head_color = [0.88, 0.90, 0.93]

    # Torso (main body) - Capsule at z=0.85
    torso = create_capsule_mesh(radius=0.22, height=0.95)
    torso.rotate(o3d.geometry.get_rotation_matrix_from_xyz([0, np.pi/2, 0]), center=[0,0,0])
    torso.translate([0, 0, 0.85])
    torso.paint_uniform_color(body_color)
    geometries.append(torso)

    # Chest armor
    chest = o3d.geometry.TriangleMesh.create_cylinder(radius=0.26, height=0.35)
    chest.rotate(o3d.geometry.get_rotation_matrix_from_xyz([0, np.pi/2, 0]), center=[0,0,0])
    chest.translate([0.32, 0, 0.85])
    chest.paint_uniform_color([0.75, 0.78, 0.82])
    geometries.append(chest)

    # Haunches
    haunches = o3d.geometry.TriangleMesh.create_sphere(radius=0.30)
    haunches.translate([-0.38, 0, 0.85])
    haunches.paint_uniform_color([0.80, 0.82, 0.86])
    geometries.append(haunches)

    # Saddle
    saddle = o3d.geometry.TriangleMesh.create_box(width=0.28, height=0.28, depth=0.28)
    saddle.translate([-0.05 - 0.14, -0.14, 0.85 + 0.25 - 0.14])
    saddle.paint_uniform_color([0.12, 0.12, 0.13])
    geometries.append(saddle)

    # Neck
    neck = create_capsule_mesh(radius=0.12, height=0.50)
    neck.translate([0.45, 0, 0.95 + 0.25])
    neck.paint_uniform_color([0.82, 0.84, 0.88])
    geometries.append(neck)

    # Head
    head = o3d.geometry.TriangleMesh.create_sphere(radius=0.16)
    head.translate([0.45, 0, 0.95 + 0.65])
    head.paint_uniform_color(head_color)
    geometries.append(head)

    # Snout (cone approximated as cylinder)
    snout = o3d.geometry.TriangleMesh.create_cone(radius=0.10, height=0.25)
    snout.rotate(o3d.geometry.get_rotation_matrix_from_xyz([0, -np.pi/2, 0]), center=[0,0,0])
    snout.translate([0.45 + 0.18, 0, 0.95 + 0.65])
    snout.paint_uniform_color([0.70, 0.73, 0.77])
    geometries.append(snout)

    # LiDAR unit
    lidar = o3d.geometry.TriangleMesh.create_cylinder(radius=0.08, height=0.06)
    lidar.translate([0.45, 0, 0.95 + 0.65 + 0.20])
    lidar.paint_uniform_color([0.2, 0.2, 0.25])
    geometries.append(lidar)

    # Legs - simplified as cylinders
    leg_positions = [
        # Front left
        {"base": [0.30, 0.18, 0.85], "is_rear": False, "prefix": "FL"},
        # Front right
        {"base": [0.30, -0.18, 0.85], "is_rear": False, "prefix": "FR"},
        # Rear left
        {"base": [-0.35, 0.20, 0.85], "is_rear": True, "prefix": "RL"},
        # Rear right
        {"base": [-0.35, -0.20, 0.85], "is_rear": True, "prefix": "RR"},
    ]

    for leg in leg_positions:
        x, y, z = leg["base"]
        is_rear = leg["is_rear"]

        # Upper leg
        upper_height = 0.40 if is_rear else 0.35
        upper_radius = 0.07 if is_rear else 0.06
        upper = o3d.geometry.TriangleMesh.create_cylinder(radius=upper_radius, height=upper_height)
        upper.translate([x, y, z - 0.20])
        upper.paint_uniform_color(leg_color)
        geometries.append(upper)

        # Lower leg
        lower_height = 0.35
        lower_radius = 0.055 if is_rear else 0.05
        lower = o3d.geometry.TriangleMesh.create_cylinder(radius=lower_radius, height=lower_height)
        lower.translate([x, y, z - 0.55])
        lower.paint_uniform_color(leg_color)
        geometries.append(lower)

        # Foot (hoof)
        foot_radius = 0.075 if is_rear else 0.07
        foot = o3d.geometry.TriangleMesh.create_cylinder(radius=foot_radius, height=0.08)
        foot.translate([x, y, z - 0.76 if is_rear else z - 0.74])
        foot.paint_uniform_color(foot_color)
        geometries.append(foot)

    # Ground plane
    ground = o3d.geometry.TriangleMesh.create_box(width=4, height=4, depth=0.01)
    ground.translate([-2, -2, -0.01])
    ground.paint_uniform_color([0.3, 0.35, 0.3])
    geometries.append(ground)

    return geometries


def main():
    args = parse_args()

    print("=" * 60)
    print("  MechanicalHorse Robot Visualization (Open3D)")
    print("=" * 60)

    try:
        import open3d as o3d
    except ImportError:
        print("[ERROR] Open3D not installed. Run: pip install open3d")
        sys.exit(1)

    print("[1/3] Creating robot geometry...")
    geometries = create_robot_geometry()

    print(f"[2/3] Created {len(geometries)} mesh parts")

    # Compute normals for better lighting
    for geom in geometries:
        geom.compute_vertex_normals()

    # Try headless rendering first
    print("[3/3] Rendering...")

    try:
        # Use offscreen renderer for headless mode
        renderer = o3d.visualization.rendering.OffscreenRenderer(1280, 720)
        renderer.scene.set_background([0.1, 0.1, 0.15, 1.0])  # Dark background

        # Add material
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLit"

        # Add all geometries
        for i, geom in enumerate(geometries):
            renderer.scene.add_geometry(f"mesh_{i}", geom, mat)

        # Set camera
        bounds = o3d.geometry.AxisAlignedBoundingBox([-1, -1, 0], [1, 1, 2])
        renderer.setup_camera(60.0, bounds, [0, 0, 0.8])
        renderer.scene.scene.set_sun_light([0.5, 0.5, -1], [1, 1, 1], 75000)

        # Render and save
        img = renderer.render_to_image()
        o3d.io.write_image(args.output, img)
        print(f"\n[SUCCESS] Screenshot saved to: {args.output}")

    except Exception as e:
        print(f"[WARN] Offscreen rendering failed: {e}")
        print("[INFO] Trying window-based rendering...")

        # Fallback to window-based rendering
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="MechanicalHorse", width=1280, height=720, visible=False)

        for geom in geometries:
            vis.add_geometry(geom)

        ctr = vis.get_view_control()
        if ctr is not None:
            ctr.set_zoom(0.5)
            ctr.set_front([0.5, 0.5, 0.3])
            ctr.set_lookat([0, 0, 0.8])
            ctr.set_up([0, 0, 1])

        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(args.output)
        vis.destroy_window()
        print(f"\n[SUCCESS] Screenshot saved to: {args.output}")

    if args.interactive:
        print("\n[INFO] Interactive mode requested but may not work in headless environment")

    print("=" * 60)


if __name__ == "__main__":
    main()
