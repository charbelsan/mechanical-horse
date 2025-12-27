#!/usr/bin/env python3
"""
Bind generated GLB meshes to the physics USD skeleton.

This script creates:
1. mechanical_horse_visual.usda - Visual layer with high-poly meshes
2. mechanical_horse_root.usda - Composition referencing both physics and visual

The visual layer binds each mesh to its corresponding physics link frame,
so meshes follow joint articulation correctly.

Usage:
    python scripts/bind_meshes_to_physics.py --mesh_dir assets/meshes --output_dir assets/usd

Requirements:
    - Generated GLB meshes in assets/meshes/
    - USD library (pxr) - comes with Isaac Sim or can be pip installed
"""

import argparse
from pathlib import Path


# Mapping from mesh names to physics link paths
MESH_TO_LINK_MAPPING = {
    # Main body (attached to torso)
    "torso": "/MechanicalHorse/body/torso",
    "chest": "/MechanicalHorse/body/torso",
    "haunches": "/MechanicalHorse/body/torso",
    "saddle": "/MechanicalHorse/body/torso/saddle_link",

    # Head and neck
    "neck": "/MechanicalHorse/neck/neck_link",
    "head": "/MechanicalHorse/neck/head",

    # Front left leg
    "fl_hip": "/MechanicalHorse/fl_leg/fl_hip_roll_link",
    "fl_upper": "/MechanicalHorse/fl_leg/fl_upper",
    "fl_lower": "/MechanicalHorse/fl_leg/fl_lower",
    "fl_foot": "/MechanicalHorse/fl_leg/fl_foot",

    # Front right leg
    "fr_hip": "/MechanicalHorse/fr_leg/fr_hip_roll_link",
    "fr_upper": "/MechanicalHorse/fr_leg/fr_upper",
    "fr_lower": "/MechanicalHorse/fr_leg/fr_lower",
    "fr_foot": "/MechanicalHorse/fr_leg/fr_foot",

    # Rear left leg
    "rl_hip": "/MechanicalHorse/rl_leg/rl_hip_roll_link",
    "rl_upper": "/MechanicalHorse/rl_leg/rl_upper",
    "rl_lower": "/MechanicalHorse/rl_leg/rl_lower",
    "rl_foot": "/MechanicalHorse/rl_leg/rl_foot",

    # Rear right leg
    "rr_hip": "/MechanicalHorse/rr_leg/rr_hip_roll_link",
    "rr_upper": "/MechanicalHorse/rr_leg/rr_upper",
    "rr_lower": "/MechanicalHorse/rr_leg/rr_lower",
    "rr_foot": "/MechanicalHorse/rr_leg/rr_foot",

    # Wings (for flying version)
    "left_wing": "/MechanicalHorse/wings/left_wing_root",
    "right_wing": "/MechanicalHorse/wings/right_wing_root",
}

# Generic parts that get duplicated to all legs
GENERIC_LEG_PARTS = {
    "hip_joint": ["fl_hip", "fr_hip", "rl_hip", "rr_hip"],
    "upper_leg": ["fl_upper", "fr_upper", "rl_upper", "rr_upper"],
    "lower_leg": ["fl_lower", "fr_lower", "rl_lower", "rr_lower"],
    "hoof": ["fl_foot", "fr_foot", "rl_foot", "rr_foot"],
}


def generate_visual_usda(mesh_dir: Path, output_path: Path, physics_usd: str = "mechanical_horse_ground.usda"):
    """Generate the visual USD layer with mesh references."""

    visual_content = f'''#usda 1.0
(
    defaultPrim = "MechanicalHorse"
    upAxis = "Z"
    metersPerUnit = 1.0
    doc = "Visual layer for MechanicalHorse - high-poly meshes bound to physics skeleton"
)

# This layer is meant to be composed over the physics layer.
# Each mesh is parented to its corresponding physics link frame.

over "MechanicalHorse"
{{
    # ============================================
    # Visual Meshes - Body
    # ============================================
'''

    # Add mesh references for each part
    meshes_found = list(mesh_dir.glob("*.glb"))
    mesh_names = {m.stem: m for m in meshes_found}

    print(f"[INFO] Found {len(meshes_found)} mesh files")

    # Body parts
    if "torso" in mesh_names:
        visual_content += f'''
    over "body"
    {{
        over "torso"
        {{
            def Xform "visual_torso"
            {{
                def "mesh" (
                    references = @../../../meshes/torso.glb@
                )
                {{
                }}
            }}
        }}
    }}
'''

    # Neck and head
    if "neck" in mesh_names or "head" in mesh_names:
        visual_content += '''
    over "neck"
    {
'''
        if "neck" in mesh_names:
            visual_content += '''        over "neck_link"
        {
            def Xform "visual_neck"
            {
                def "mesh" (
                    references = @../../../meshes/neck.glb@
                )
                {
                }
            }
        }
'''
        if "head" in mesh_names:
            visual_content += '''        over "head"
        {
            def Xform "visual_head"
            {
                def "mesh" (
                    references = @../../../meshes/head.glb@
                )
                {
                }
            }
        }
'''
        visual_content += '''    }
'''

    # Generate leg visuals (using generic parts or specific)
    for leg_prefix, leg_name in [("fl", "fl_leg"), ("fr", "fr_leg"), ("rl", "rl_leg"), ("rr", "rr_leg")]:
        visual_content += f'''
    over "{leg_name}"
    {{
'''
        # Hip
        hip_mesh = f"{leg_prefix}_hip" if f"{leg_prefix}_hip" in mesh_names else "hip_joint"
        if hip_mesh in mesh_names:
            visual_content += f'''        over "{leg_prefix}_hip_roll_link"
        {{
            def Xform "visual_hip"
            {{
                def "mesh" (
                    references = @../../../meshes/{hip_mesh}.glb@
                )
                {{
                }}
            }}
        }}
'''
        # Upper leg
        upper_mesh = f"{leg_prefix}_upper" if f"{leg_prefix}_upper" in mesh_names else "upper_leg"
        if upper_mesh in mesh_names:
            visual_content += f'''        over "{leg_prefix}_upper"
        {{
            def Xform "visual_upper"
            {{
                def "mesh" (
                    references = @../../../meshes/{upper_mesh}.glb@
                )
                {{
                }}
            }}
        }}
'''
        # Lower leg
        lower_mesh = f"{leg_prefix}_lower" if f"{leg_prefix}_lower" in mesh_names else "lower_leg"
        if lower_mesh in mesh_names:
            visual_content += f'''        over "{leg_prefix}_lower"
        {{
            def Xform "visual_lower"
            {{
                def "mesh" (
                    references = @../../../meshes/{lower_mesh}.glb@
                )
                {{
                }}
            }}
        }}
'''
        # Foot
        foot_mesh = f"{leg_prefix}_foot" if f"{leg_prefix}_foot" in mesh_names else "hoof"
        if foot_mesh in mesh_names:
            visual_content += f'''        over "{leg_prefix}_foot"
        {{
            def Xform "visual_foot"
            {{
                def "mesh" (
                    references = @../../../meshes/{foot_mesh}.glb@
                )
                {{
                }}
            }}
        }}
'''
        visual_content += '''    }
'''

    # Wings (if present)
    if "left_wing" in mesh_names or "right_wing" in mesh_names or "wing_segment" in mesh_names:
        visual_content += '''
    over "wings"
    {
'''
        wing_mesh = "wing_segment" if "wing_segment" in mesh_names else "left_wing"
        if wing_mesh in mesh_names:
            visual_content += f'''        over "left_wing_root"
        {{
            def Xform "visual_wing"
            {{
                def "mesh" (
                    references = @../../../meshes/{wing_mesh}.glb@
                )
                {{
                }}
            }}
        }}
        over "right_wing_root"
        {{
            def Xform "visual_wing"
            {{
                double3 xformOp:scale = (-1, 1, 1)
                uniform token[] xformOpOrder = ["xformOp:scale"]
                def "mesh" (
                    references = @../../../meshes/{wing_mesh}.glb@
                )
                {{
                }}
            }}
        }}
'''
        visual_content += '''    }
'''

    visual_content += '''
}
'''

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(visual_content)
    print(f"[DONE] Written: {output_path}")


def generate_root_usda(output_path: Path, physics_usd: str, visual_usd: str):
    """Generate the root USD that composes physics and visual layers."""

    root_content = f'''#usda 1.0
(
    defaultPrim = "MechanicalHorse"
    upAxis = "Z"
    metersPerUnit = 1.0
    doc = "MechanicalHorse - Composed physics + visual layers"
    subLayers = [
        @{visual_usd}@,
        @{physics_usd}@
    ]
)

# This file composes:
# 1. Physics layer (articulation, joints, collision shapes, masses)
# 2. Visual layer (high-poly meshes, PBR materials)
#
# Load this file in Isaac Sim for demo/visualization.
# Load the physics layer directly for Isaac Lab training.
'''

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(root_content)
    print(f"[DONE] Written: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Bind generated meshes to physics USD skeleton")
    parser.add_argument("--mesh_dir", type=str, default="assets/meshes",
                        help="Directory containing generated GLB meshes")
    parser.add_argument("--output_dir", type=str, default="assets/usd",
                        help="Output directory for USD files")
    parser.add_argument("--physics_usd", type=str, default="mechanical_horse_ground.usda",
                        help="Physics USD filename")
    args = parser.parse_args()

    mesh_dir = Path(args.mesh_dir)
    output_dir = Path(args.output_dir)

    if not mesh_dir.exists():
        print(f"[ERROR] Mesh directory not found: {mesh_dir}")
        print("Run generate_visual_meshes.py first to create meshes.")
        return

    print("=" * 60)
    print("Binding meshes to physics USD skeleton")
    print("=" * 60)

    # Generate visual layer
    visual_path = output_dir / "mechanical_horse_visual.usda"
    generate_visual_usda(mesh_dir, visual_path, args.physics_usd)

    # Generate root composition
    root_path = output_dir / "mechanical_horse_root.usda"
    generate_root_usda(root_path, args.physics_usd, "mechanical_horse_visual.usda")

    print("\n" + "=" * 60)
    print("Generated USD files:")
    print(f"  - {visual_path} (visual layer)")
    print(f"  - {root_path} (composed physics + visual)")
    print("\nUsage:")
    print("  - Isaac Lab training: Load mechanical_horse_ground.usda (physics only)")
    print("  - Isaac Sim demo: Load mechanical_horse_root.usda (full visual)")
    print("=" * 60)


if __name__ == "__main__":
    main()
