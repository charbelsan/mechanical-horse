#!/usr/bin/env python3
"""
Generate high-quality 3D meshes for MechanicalHorse using TRELLIS.

This script generates GLB meshes for each robot link from reference images,
then exports them for binding to the physics USD skeleton.

Usage:
    # Generate from reference images
    python scripts/generate_visual_meshes.py --input_dir assets/reference_images --output_dir assets/meshes

    # Generate from text prompts (less recommended)
    python scripts/generate_visual_meshes.py --from_text --output_dir assets/meshes

Requirements:
    - TRELLIS environment activated (conda activate trellis)
    - NVIDIA GPU with 16GB+ VRAM
    - Reference images for each robot part (or use text prompts)
"""

import os
import sys
import argparse
from pathlib import Path

# Set environment before imports
os.environ['SPCONV_ALGO'] = 'native'  # Faster for single runs

def check_trellis_available():
    """Check if TRELLIS is properly installed."""
    try:
        from trellis.pipelines import TrellisImageTo3DPipeline
        return True
    except ImportError as e:
        print(f"[ERROR] TRELLIS not available: {e}")
        print("Make sure to activate the trellis environment: conda activate trellis")
        return False


# Robot parts to generate
ROBOT_PARTS = {
    # Main body
    "torso": {
        "prompt": "mechanical horse robot torso body, white armor plates, robotic, mecha style, hard surface, isolated on white background",
        "description": "Main body/torso of the mechanical horse"
    },
    "chest": {
        "prompt": "mechanical robot chest armor piece, white metal plates, robotic horse front, mecha style, isolated",
        "description": "Front chest armor piece"
    },
    "haunches": {
        "prompt": "mechanical robot rear hip armor, white metal plates, robotic horse hindquarters, mecha style, isolated",
        "description": "Rear haunches armor"
    },
    "saddle": {
        "prompt": "futuristic mechanical saddle seat, black leather and metal, robotic horse saddle, sci-fi, isolated",
        "description": "Rider saddle"
    },

    # Head and neck
    "head": {
        "prompt": "mechanical horse robot head, white armor, blue glowing eyes, mecha style, equine face, isolated on white",
        "description": "Robot horse head with sensors"
    },
    "neck": {
        "prompt": "mechanical robot neck segment, white armor plates, flexible joint covers, mecha style, isolated",
        "description": "Articulated neck segment"
    },

    # Legs (we generate one and mirror for efficiency)
    "upper_leg": {
        "prompt": "mechanical robot leg upper segment, white armor plate, robotic thigh, mecha style, cylindrical, isolated",
        "description": "Upper leg segment (thigh)"
    },
    "lower_leg": {
        "prompt": "mechanical robot leg lower segment, white armor plate, robotic shin, mecha style, cylindrical, isolated",
        "description": "Lower leg segment (shin)"
    },
    "hoof": {
        "prompt": "mechanical robot horse hoof foot, dark metal, robotic, mecha style, cylindrical base, isolated",
        "description": "Foot/hoof"
    },
    "hip_joint": {
        "prompt": "mechanical robot ball joint housing, white and gray metal, robotic joint cover, spherical, isolated",
        "description": "Hip joint housing"
    },

    # Wings (for flying version)
    "wing_root": {
        "prompt": "mechanical robot wing base mount, white armor, robotic wing attachment, mecha style, isolated",
        "description": "Wing root attachment"
    },
    "wing_segment": {
        "prompt": "mechanical robot wing segment, white feather-like armor plates, robotic pegasus wing, mecha style, isolated",
        "description": "Wing segment with feather plates"
    },
}


def generate_mesh_from_image(pipeline, image_path: Path, output_path: Path, simplify: float = 0.9):
    """Generate a 3D mesh from an input image using TRELLIS."""
    from PIL import Image
    from trellis.utils import postprocessing_utils

    print(f"  Loading image: {image_path}")
    image = Image.open(image_path)

    print(f"  Running TRELLIS pipeline...")
    outputs = pipeline.run(
        image,
        seed=42,
        sparse_structure_sampler_params={
            "steps": 12,
            "cfg_strength": 7.5,
        },
        slat_sampler_params={
            "steps": 12,
            "cfg_strength": 3,
        },
    )

    print(f"  Exporting GLB mesh...")
    glb = postprocessing_utils.to_glb(
        outputs['gaussian'][0],
        outputs['mesh'][0],
        simplify=simplify,
        texture_size=1024,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    glb.export(str(output_path))
    print(f"  Saved: {output_path}")

    return output_path


def generate_mesh_from_text(pipeline, prompt: str, output_path: Path, simplify: float = 0.9):
    """Generate a 3D mesh from a text prompt using TRELLIS-text."""
    from trellis.utils import postprocessing_utils

    print(f"  Generating from prompt: {prompt[:50]}...")
    outputs = pipeline.run(
        prompt,
        seed=42,
    )

    print(f"  Exporting GLB mesh...")
    glb = postprocessing_utils.to_glb(
        outputs['gaussian'][0],
        outputs['mesh'][0],
        simplify=simplify,
        texture_size=1024,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    glb.export(str(output_path))
    print(f"  Saved: {output_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Generate visual meshes for MechanicalHorse using TRELLIS")
    parser.add_argument("--input_dir", type=str, default="assets/reference_images",
                        help="Directory containing reference images for each part")
    parser.add_argument("--output_dir", type=str, default="assets/meshes",
                        help="Output directory for generated GLB meshes")
    parser.add_argument("--from_text", action="store_true",
                        help="Generate from text prompts instead of images")
    parser.add_argument("--parts", nargs="+", default=None,
                        help="Specific parts to generate (default: all)")
    parser.add_argument("--simplify", type=float, default=0.9,
                        help="Mesh simplification ratio (0.0-1.0, higher = more triangles removed)")
    parser.add_argument("--model", type=str, default="microsoft/TRELLIS-image-large",
                        help="TRELLIS model to use")
    args = parser.parse_args()

    if not check_trellis_available():
        sys.exit(1)

    # Import after environment check
    if args.from_text:
        from trellis.pipelines import TrellisTextTo3DPipeline as Pipeline
        model_name = "microsoft/TRELLIS-text-large"
    else:
        from trellis.pipelines import TrellisImageTo3DPipeline as Pipeline
        model_name = args.model

    print(f"[INFO] Loading TRELLIS model: {model_name}")
    pipeline = Pipeline.from_pretrained(model_name)
    pipeline.cuda()
    print("[INFO] Model loaded successfully!")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parts_to_generate = args.parts if args.parts else list(ROBOT_PARTS.keys())

    print(f"\n[INFO] Generating {len(parts_to_generate)} mesh parts...")
    print("=" * 60)

    for part_name in parts_to_generate:
        if part_name not in ROBOT_PARTS:
            print(f"[WARN] Unknown part: {part_name}, skipping")
            continue

        part_info = ROBOT_PARTS[part_name]
        output_path = output_dir / f"{part_name}.glb"

        print(f"\n[{part_name}] {part_info['description']}")

        if args.from_text:
            # Generate from text prompt
            generate_mesh_from_text(
                pipeline,
                part_info['prompt'],
                output_path,
                simplify=args.simplify
            )
        else:
            # Generate from image
            image_path = input_dir / f"{part_name}.png"
            if not image_path.exists():
                image_path = input_dir / f"{part_name}.jpg"

            if not image_path.exists():
                print(f"  [WARN] No image found for {part_name}, using text prompt fallback")
                # Fall back to text prompt
                from trellis.pipelines import TrellisTextTo3DPipeline
                text_pipeline = TrellisTextTo3DPipeline.from_pretrained("microsoft/TRELLIS-text-large")
                text_pipeline.cuda()
                generate_mesh_from_text(
                    text_pipeline,
                    part_info['prompt'],
                    output_path,
                    simplify=args.simplify
                )
            else:
                generate_mesh_from_image(
                    pipeline,
                    image_path,
                    output_path,
                    simplify=args.simplify
                )

    print("\n" + "=" * 60)
    print(f"[DONE] Generated meshes saved to: {output_dir}")
    print("\nNext steps:")
    print("  1. Review generated meshes in a 3D viewer")
    print("  2. Run: python scripts/bind_meshes_to_physics.py")
    print("  3. Load mechanical_horse_visual.usda in Isaac Sim")


if __name__ == "__main__":
    main()
