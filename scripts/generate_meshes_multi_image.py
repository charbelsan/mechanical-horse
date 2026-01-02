#!/usr/bin/env python3
"""
Generate high-quality 3D meshes using TRELLIS multi-image conditioning.

This script combines:
1. Physics visualization renders (showing structure/pose)
2. Style reference image (B't X aesthetic)

To generate meshes that match both the physics skeleton AND the desired style.

Usage:
    # Generate all parts using style reference
    python scripts/generate_meshes_multi_image.py \
        --style_image assets/reference_images/btx_horse_style.png \
        --output_dir assets/meshes

    # Generate specific parts
    python scripts/generate_meshes_multi_image.py \
        --style_image assets/reference_images/btx_horse_style.png \
        --parts torso head upper_leg \
        --output_dir assets/meshes

Requirements:
    - TRELLIS environment (conda activate trellis)
    - NVIDIA GPU with 16GB+ VRAM
    - Style reference image (the B't X robot horse image)
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Optional
import math

os.environ['SPCONV_ALGO'] = 'native'

# Robot part definitions with cropping hints for the style reference
ROBOT_PARTS = {
    # Body parts - crop from full image
    "torso": {
        "description": "Main body/torso armor",
        "crop_region": (0.25, 0.25, 0.75, 0.65),  # (left, top, right, bottom) normalized
        "fallback_prompt": "mechanical horse robot torso, white armor plates, mecha style, isolated",
    },
    "chest": {
        "description": "Front chest armor",
        "crop_region": (0.15, 0.30, 0.45, 0.60),
        "fallback_prompt": "mechanical robot chest armor, white metal plates, mecha horse front, isolated",
    },
    "haunches": {
        "description": "Rear haunches armor",
        "crop_region": (0.55, 0.25, 0.85, 0.55),
        "fallback_prompt": "mechanical robot rear armor, white plates with feather details, mecha horse, isolated",
    },
    "saddle": {
        "description": "Rider saddle",
        "crop_region": (0.35, 0.20, 0.55, 0.35),
        "fallback_prompt": "futuristic mechanical saddle, black seat, robotic horse saddle, isolated",
    },

    # Head and neck
    "head": {
        "description": "Dragon-like head with eyes",
        "crop_region": (0.0, 0.0, 0.35, 0.40),
        "fallback_prompt": "mechanical dragon horse head, white armor, yellow glowing eyes, spiky mane, mecha, isolated",
    },
    "neck": {
        "description": "Articulated neck segment",
        "crop_region": (0.15, 0.15, 0.40, 0.45),
        "fallback_prompt": "mechanical robot neck segment, white segmented armor, mecha style, isolated",
    },

    # Leg parts - use front-left leg region as reference
    "upper_leg": {
        "description": "Upper leg segment (thigh)",
        "crop_region": (0.20, 0.50, 0.40, 0.75),
        "fallback_prompt": "mechanical robot upper leg, white armor segment, black ball joint, mecha thigh, isolated",
    },
    "lower_leg": {
        "description": "Lower leg segment (shin)",
        "crop_region": (0.22, 0.65, 0.38, 0.88),
        "fallback_prompt": "mechanical robot lower leg, white armor segment, mecha shin, cylindrical, isolated",
    },
    "hip_joint": {
        "description": "Hip ball joint housing",
        "crop_region": (0.25, 0.48, 0.38, 0.58),
        "fallback_prompt": "mechanical robot ball joint, black housing with yellow accent, mecha joint, spherical, isolated",
    },
    "hoof": {
        "description": "Foot/hoof",
        "crop_region": (0.23, 0.85, 0.37, 1.0),
        "fallback_prompt": "mechanical robot horse hoof, dark gray metal, cylindrical base, mecha foot, isolated",
    },

    # Wings - need separate generation
    "wing_folded": {
        "description": "Folded wing (ground mode)",
        "crop_region": (0.60, 0.30, 0.80, 0.55),  # The small feather plates visible
        "fallback_prompt": "mechanical pegasus wing folded, white armor feather plates, layered metallic segments, mecha style, isolated on white",
    },
    "wing_extended": {
        "description": "Extended wing (flight mode)",
        "crop_region": None,  # No crop - use prompt only
        "fallback_prompt": "mechanical robot pegasus wing extended, white metallic feather armor plates, articulated segments, 6 rotor mounts between feathers, mecha B't X style, side view, isolated on white background",
    },
}


def check_trellis():
    """Check TRELLIS availability."""
    try:
        from trellis.pipelines import TrellisImageTo3DPipeline
        return True
    except ImportError as e:
        print(f"[ERROR] TRELLIS not available: {e}")
        print("Activate trellis environment: conda activate trellis")
        return False


def crop_image(image, region):
    """Crop image to normalized region (left, top, right, bottom)."""
    w, h = image.size
    left = int(region[0] * w)
    top = int(region[1] * h)
    right = int(region[2] * w)
    bottom = int(region[3] * h)
    return image.crop((left, top, right, bottom))


def render_physics_part(part_name: str, output_path: Path) -> Optional[Path]:
    """
    Render a physics part from USD.

    This is a placeholder - in production, use Isaac Sim or Open3D to render
    the specific link from the physics USD.
    """
    # For now, we'll skip physics renders and rely on style reference + crop
    # TODO: Integrate with Isaac Sim headless rendering or Open3D
    return None


def generate_mesh_multi_image(pipeline, images: list, output_path: Path, simplify: float = 0.9):
    """Generate mesh from multiple images using TRELLIS."""
    from trellis.utils import postprocessing_utils

    print(f"  Running TRELLIS multi-image pipeline with {len(images)} images...")

    outputs = pipeline.run_multi_image(
        images,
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


def generate_mesh_single_image(pipeline, image, output_path: Path, simplify: float = 0.9):
    """Generate mesh from a single image."""
    from trellis.utils import postprocessing_utils

    print(f"  Running TRELLIS single-image pipeline...")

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


def generate_mesh_from_text(text_pipeline, prompt: str, output_path: Path, simplify: float = 0.9):
    """Generate mesh from text prompt (fallback)."""
    from trellis.utils import postprocessing_utils

    print(f"  Running TRELLIS text pipeline...")
    print(f"  Prompt: {prompt[:80]}...")

    outputs = text_pipeline.run(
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
    parser = argparse.ArgumentParser(description="Generate meshes with TRELLIS multi-image")
    parser.add_argument("--style_image", type=str, required=True,
                        help="Path to B't X style reference image")
    parser.add_argument("--physics_renders_dir", type=str, default=None,
                        help="Directory with physics part renders (optional)")
    parser.add_argument("--output_dir", type=str, default="assets/meshes",
                        help="Output directory for GLB meshes")
    parser.add_argument("--parts", nargs="+", default=None,
                        help="Specific parts to generate (default: all)")
    parser.add_argument("--simplify", type=float, default=0.9,
                        help="Mesh simplification ratio")
    parser.add_argument("--use_crop", action="store_true", default=True,
                        help="Crop style image for each part (recommended)")
    parser.add_argument("--text_fallback", action="store_true",
                        help="Use text prompts as fallback for parts without good crops")
    args = parser.parse_args()

    if not check_trellis():
        sys.exit(1)

    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline

    # Load style reference
    style_path = Path(args.style_image)
    if not style_path.exists():
        print(f"[ERROR] Style image not found: {style_path}")
        sys.exit(1)

    print(f"[INFO] Loading style reference: {style_path}")
    style_image = Image.open(style_path).convert("RGB")

    # Ensure white background (TRELLIS works better with white bg)
    # The user's image already has white background, but let's ensure

    print(f"[INFO] Loading TRELLIS-image-large model...")
    pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipeline.cuda()
    print("[INFO] Model loaded!")

    # Optional: load text model for fallback
    text_pipeline = None
    if args.text_fallback:
        print("[INFO] Loading TRELLIS-text-large for fallback...")
        from trellis.pipelines import TrellisTextTo3DPipeline
        text_pipeline = TrellisTextTo3DPipeline.from_pretrained("microsoft/TRELLIS-text-large")
        text_pipeline.cuda()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parts_to_generate = args.parts if args.parts else list(ROBOT_PARTS.keys())

    print(f"\n{'='*60}")
    print(f"Generating {len(parts_to_generate)} mesh parts")
    print(f"{'='*60}")

    # Load physics renders if available
    physics_images = {}
    if args.physics_renders_dir:
        physics_dir = Path(args.physics_renders_dir)
        for part_name in parts_to_generate:
            physics_path = physics_dir / f"{part_name}.png"
            if physics_path.exists():
                physics_images[part_name] = Image.open(physics_path).convert("RGB")
                print(f"[INFO] Loaded physics render for {part_name}")

    for part_name in parts_to_generate:
        if part_name not in ROBOT_PARTS:
            print(f"[WARN] Unknown part: {part_name}, skipping")
            continue

        part_info = ROBOT_PARTS[part_name]
        output_path = output_dir / f"{part_name}.glb"

        print(f"\n[{part_name}] {part_info['description']}")

        images_for_part = []

        # Add physics render if available
        if part_name in physics_images:
            images_for_part.append(physics_images[part_name])
            print(f"  + Using physics render")

        # Add cropped style reference
        if args.use_crop and part_info.get("crop_region"):
            cropped = crop_image(style_image, part_info["crop_region"])
            # Resize to reasonable size for TRELLIS
            cropped = cropped.resize((512, 512), Image.Resampling.LANCZOS)
            images_for_part.append(cropped)
            print(f"  + Using cropped style reference")

            # Save crop for debugging
            crop_debug_path = output_dir / "debug_crops" / f"{part_name}_crop.png"
            crop_debug_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(crop_debug_path)
        elif part_info.get("crop_region") is None:
            # No crop region - use full image or text fallback
            if text_pipeline and part_info.get("fallback_prompt"):
                print(f"  Using text prompt (no crop region)")
                generate_mesh_from_text(
                    text_pipeline,
                    part_info["fallback_prompt"],
                    output_path,
                    simplify=args.simplify
                )
                continue
            else:
                images_for_part.append(style_image)
                print(f"  + Using full style reference")

        # Generate mesh
        if len(images_for_part) == 0:
            if text_pipeline:
                print(f"  No images, using text fallback")
                generate_mesh_from_text(
                    text_pipeline,
                    part_info["fallback_prompt"],
                    output_path,
                    simplify=args.simplify
                )
            else:
                print(f"  [SKIP] No images and no text fallback")
            continue
        elif len(images_for_part) == 1:
            generate_mesh_single_image(
                pipeline,
                images_for_part[0],
                output_path,
                simplify=args.simplify
            )
        else:
            generate_mesh_multi_image(
                pipeline,
                images_for_part,
                output_path,
                simplify=args.simplify
            )

    print(f"\n{'='*60}")
    print(f"[DONE] Meshes saved to: {output_dir}")
    print(f"\nDebug crops saved to: {output_dir}/debug_crops/")
    print(f"\nNext steps:")
    print(f"  1. Review meshes and debug crops")
    print(f"  2. Adjust crop regions in script if needed")
    print(f"  3. Run: python scripts/bind_meshes_to_physics.py")


if __name__ == "__main__":
    main()
