# Visual Mesh Pipeline

This document describes how to generate high-quality 3D meshes for the MechanicalHorse using TRELLIS (Microsoft's image-to-3D model).

## Overview

The pipeline has two layers:
- **Physics Layer** (`mechanical_horse_ground.usda`) - Simple collision shapes for training
- **Visual Layer** (`mechanical_horse_visual.usda`) - High-poly meshes for rendering

## Prerequisites

### 1. Install TRELLIS

```bash
# Clone TRELLIS (if not already done)
git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git
cd TRELLIS

# Create environment and install dependencies
. ./setup.sh --new-env --basic --xformers --flash-attn --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast
```

**Requirements:**
- NVIDIA GPU with 16GB+ VRAM (L40S, A100, A6000 recommended)
- CUDA 11.8 or 12.x
- ~20GB disk space for models

### 2. Prepare Reference Images

Place reference images in `assets/reference_images/`:

```
assets/reference_images/
├── torso.png       # Main body
├── head.png        # Horse head with eyes
├── neck.png        # Neck segment
├── upper_leg.png   # Upper leg (thigh)
├── lower_leg.png   # Lower leg (shin)
├── hoof.png        # Foot/hoof
├── hip_joint.png   # Hip joint housing
├── saddle.png      # Rider saddle
├── wing_segment.png # Wing panel (for flying version)
└── ...
```

**Tips for best results:**
- Use images with white/neutral background
- Isolate single parts (no full robot)
- Match B't X style: white armor, mechanical details
- Front or 3/4 view works best

## Usage

### Step 1: Generate Meshes

```bash
# Activate TRELLIS environment
conda activate trellis

# Generate from reference images
python scripts/generate_visual_meshes.py \
    --input_dir assets/reference_images \
    --output_dir assets/meshes

# Or generate from text prompts (lower quality but no images needed)
python scripts/generate_visual_meshes.py \
    --from_text \
    --output_dir assets/meshes
```

**Options:**
- `--parts torso head` - Generate specific parts only
- `--simplify 0.8` - More aggressive mesh simplification (default 0.9)
- `--model microsoft/TRELLIS-image-large` - Model to use

### Step 2: Bind Meshes to Physics

```bash
python scripts/bind_meshes_to_physics.py \
    --mesh_dir assets/meshes \
    --output_dir assets/usd
```

This creates:
- `mechanical_horse_visual.usda` - Visual layer
- `mechanical_horse_root.usda` - Composed physics + visual

### Step 3: Load in Isaac Sim

```python
# For demo/visualization (pretty rendering)
stage = omni.usd.get_context().open_stage("assets/usd/mechanical_horse_root.usda")

# For training (physics only, no visual overhead)
stage = omni.usd.get_context().open_stage("assets/usd/mechanical_horse_ground.usda")
```

## Mesh Binding Architecture

```
mechanical_horse_root.usda (composition)
├── subLayers:
│   ├── mechanical_horse_visual.usda
│   └── mechanical_horse_ground.usda
│
└── Composed result:
    └── /MechanicalHorse
        ├── /body/torso
        │   ├── [physics: Capsule collider]
        │   └── /visual_torso/mesh [visual: GLB mesh]
        ├── /fl_leg/fl_upper
        │   ├── [physics: Capsule collider]
        │   └── /visual_upper/mesh [visual: GLB mesh]
        └── ...
```

## Part List

| Part Name | Description | Physics Link |
|-----------|-------------|--------------|
| `torso` | Main body | `/body/torso` |
| `chest` | Front chest armor | `/body/torso` |
| `haunches` | Rear hip armor | `/body/torso` |
| `saddle` | Rider seat | `/body/torso/saddle_link` |
| `neck` | Neck segment | `/neck/neck_link` |
| `head` | Head with sensors | `/neck/head` |
| `hip_joint` | Hip joint housing | `/*_leg/*_hip_roll_link` |
| `upper_leg` | Upper leg (thigh) | `/*_leg/*_upper` |
| `lower_leg` | Lower leg (shin) | `/*_leg/*_lower` |
| `hoof` | Foot/hoof | `/*_leg/*_foot` |
| `wing_segment` | Wing panel | `/wings/*_wing_root` |

## Troubleshooting

### CUDA out of memory
- Reduce `--simplify` to 0.7 or lower
- Process fewer parts at once with `--parts`
- Use smaller model: `microsoft/TRELLIS-text-base`

### Mesh not aligned with physics
- Check GLB origin matches link frame
- May need manual adjustment in Blender
- Use Isaac Sim transform editor to fine-tune

### Model download fails
- Check HuggingFace connectivity
- Download models manually to `~/.cache/huggingface/`

## References

- [TRELLIS GitHub](https://github.com/microsoft/TRELLIS)
- [TRELLIS Paper](https://arxiv.org/abs/2412.01506)
- [USD Composition](https://graphics.pixar.com/usd/docs/USD-Glossary.html#USDGlossary-Composition)
