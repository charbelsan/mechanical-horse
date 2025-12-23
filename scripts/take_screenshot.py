#!/usr/bin/env python3
"""
Take Screenshot of MechanicalHorse Robot

Loads the robot USD in Isaac Sim headless mode and saves a screenshot.
Optimized for low VRAM usage (6GB target).

Usage:
    python scripts/take_screenshot.py
    python scripts/take_screenshot.py --output my_screenshot.png
    python scripts/take_screenshot.py --usd assets/usd/mechanical_horse_wings_12rotor.usda
"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Take screenshot of MechanicalHorse")
    parser.add_argument(
        "--usd",
        type=str,
        default=None,
        help="Path to robot USD file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="robot_screenshot.png",
        help="Output screenshot path"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Screenshot width"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Screenshot height"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  MechanicalHorse Screenshot Capture")
    print("=" * 60)
    print(f"  Resolution: {args.width}x{args.height}")
    print(f"  Output: {args.output}")
    print("=" * 60)

    # Find project root and USD path
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    if args.usd is None:
        usd_path = project_root / "assets" / "usd" / "mechanical_horse_ground.usda"
    else:
        usd_path = Path(args.usd)
        if not usd_path.is_absolute():
            usd_path = project_root / usd_path

    print(f"  USD file: {usd_path}")

    if not usd_path.exists():
        print(f"[ERROR] USD file not found: {usd_path}")
        sys.exit(1)

    # Launch Isaac Sim with minimal settings for low VRAM
    print("\n[1/5] Launching Isaac Sim (headless, minimal VRAM)...")

    from isaacsim import SimulationApp

    # Minimal config for 6GB VRAM
    config = {
        "headless": True,
        "width": args.width,
        "height": args.height,
        "anti_aliasing": 0,  # Disable anti-aliasing
        "renderer": "RayTracedLighting",  # Lighter than PathTracing
        "samples_per_pixel_per_frame": 1,
        "max_bounces": 1,
        "max_specular_transmission_bounces": 1,
        "denoiser": False,
        "subdiv_refinement_level": 0,
    }

    simulation_app = SimulationApp(config)

    print("[2/5] Setting up stage...")

    # Import after SimulationApp is created
    import omni.usd
    from pxr import Usd, UsdGeom, Gf, Sdf
    import omni.kit.commands

    # Get the stage
    stage = omni.usd.get_context().get_stage()

    # Set up axis and units
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Create a simple ground plane
    print("[3/5] Creating ground plane...")
    ground_path = "/World/GroundPlane"
    ground_prim = stage.DefinePrim(ground_path, "Plane")
    ground_xform = UsdGeom.Xformable(ground_prim)
    ground_xform.AddScaleOp().Set(Gf.Vec3f(10.0, 10.0, 1.0))

    # Add the robot as a reference
    print("[4/5] Loading robot USD...")
    robot_path = "/World/MechanicalHorse"
    robot_prim = stage.DefinePrim(robot_path)
    robot_prim.GetReferences().AddReference(str(usd_path))

    # Create and position camera
    print("[5/5] Setting up camera and rendering...")
    camera_path = "/World/Camera"
    camera_prim = stage.DefinePrim(camera_path, "Camera")
    camera = UsdGeom.Camera(camera_prim)

    # Position camera to see the robot (side view, slightly elevated)
    camera_xform = UsdGeom.Xformable(camera_prim)
    # Camera at position (3, 3, 2) looking at origin
    camera_xform.AddTranslateOp().Set(Gf.Vec3d(3.0, 3.0, 2.0))
    camera_xform.AddRotateXYZOp().Set(Gf.Vec3f(-20.0, 0.0, 45.0))

    # Set camera properties
    camera.GetFocalLengthAttr().Set(24.0)

    # Step simulation to render
    simulation_app.update()
    simulation_app.update()

    # Capture screenshot
    try:
        import omni.kit.viewport.utility as viewport_utility

        viewport = viewport_utility.get_active_viewport()
        if viewport:
            viewport.set_active_camera(camera_path)

            # Render a few frames
            for _ in range(5):
                simulation_app.update()

            # Capture
            import omni.kit.capture.viewport as capture
            capture.capture_viewport_to_file(viewport, args.output)
            print(f"\n[SUCCESS] Screenshot saved to: {args.output}")
        else:
            print("[WARN] No viewport available, trying alternative capture...")

            # Alternative: use replicator if available
            try:
                import omni.replicator.core as rep

                render_product = rep.create.render_product(camera_path, (args.width, args.height))

                # Render
                for _ in range(5):
                    simulation_app.update()

                rep.orchestrator.step()

                # Write to file
                writer = rep.WriterRegistry.get("BasicWriter")
                writer.initialize(output_dir=str(Path(args.output).parent), rgb=True)
                writer.attach([render_product])
                rep.orchestrator.step()

                print(f"\n[SUCCESS] Screenshot saved via replicator")
            except Exception as e:
                print(f"[ERROR] Replicator capture failed: {e}")

    except Exception as e:
        print(f"[ERROR] Screenshot capture failed: {e}")
        import traceback
        traceback.print_exc()

    # Cleanup
    print("\n[INFO] Closing Isaac Sim...")
    simulation_app.close()
    print("[DONE]")


if __name__ == "__main__":
    main()
