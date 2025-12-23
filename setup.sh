#!/bin/bash
# =============================================================================
# Mechanical Horse Project - One-Command Setup Script
# =============================================================================
# This script sets up the complete environment for training and deploying
# the MechanicalHorse robot in Isaac Lab/Isaac Sim.
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# Requirements:
#   - Ubuntu 22.04 LTS
#   - NVIDIA GPU with CUDA 12.x
#   - ~50GB disk space
#   - conda installed
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}================================================${NC}"
echo -e "${GREEN}  Mechanical Horse Project Setup${NC}"
echo -e "${GREEN}================================================${NC}"

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ISAAC_LAB_DIR="${SCRIPT_DIR}/IsaacLab"

# Check for NVIDIA GPU
echo -e "\n${YELLOW}[1/6] Checking system requirements...${NC}"
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}ERROR: nvidia-smi not found. Please install NVIDIA drivers.${NC}"
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo -e "${GREEN}GPU detected!${NC}"

# Check for conda
if ! command -v conda &> /dev/null; then
    echo -e "${RED}ERROR: conda not found. Please install Miniconda or Anaconda.${NC}"
    exit 1
fi
echo -e "${GREEN}conda detected!${NC}"

# Clone Isaac Lab if not present
echo -e "\n${YELLOW}[2/6] Setting up Isaac Lab...${NC}"
if [ ! -d "$ISAAC_LAB_DIR" ]; then
    echo "Cloning Isaac Lab..."
    git clone https://github.com/isaac-sim/IsaacLab.git "$ISAAC_LAB_DIR"
else
    echo "Isaac Lab already exists, updating..."
    cd "$ISAAC_LAB_DIR" && git pull
fi

# Run Isaac Lab installer (creates conda env)
echo -e "\n${YELLOW}[3/6] Running Isaac Lab installer...${NC}"
cd "$ISAAC_LAB_DIR"
if [ ! -d "${HOME}/.conda/envs/isaaclab" ] && [ ! -d "${CONDA_PREFIX}/envs/isaaclab" ]; then
    echo "Installing Isaac Lab environment (this may take 10-20 minutes)..."
    ./isaaclab.sh --install
else
    echo "Isaac Lab environment already exists."
fi

# Activate environment and install additional packages
echo -e "\n${YELLOW}[4/6] Installing additional dependencies...${NC}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate isaaclab

# Install RSL-RL for PPO training
pip install rsl-rl --quiet

# Install ONNX for policy export
pip install onnx onnxruntime-gpu --quiet

# Install additional utilities
pip install matplotlib tensorboard --quiet

echo -e "${GREEN}Dependencies installed!${NC}"

# Install this project as editable package
echo -e "\n${YELLOW}[5/6] Installing Mechanical Horse project...${NC}"
cd "$SCRIPT_DIR"
pip install -e . --quiet
echo -e "${GREEN}Project installed!${NC}"

# Verify installation
echo -e "\n${YELLOW}[6/6] Verifying installation...${NC}"

python3 -c "
import sys
try:
    import isaaclab
    print(f'  Isaac Lab: {isaaclab.__version__}')
except Exception as e:
    print(f'  Isaac Lab: NOT FOUND ({e})')

try:
    import rsl_rl
    print(f'  RSL-RL: OK')
except Exception as e:
    print(f'  RSL-RL: NOT FOUND ({e})')

try:
    import onnx
    print(f'  ONNX: {onnx.__version__}')
except Exception as e:
    print(f'  ONNX: NOT FOUND ({e})')

try:
    import torch
    print(f'  PyTorch: {torch.__version__}')
    print(f'  CUDA available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'  GPU: {torch.cuda.get_device_name(0)}')
except Exception as e:
    print(f'  PyTorch: NOT FOUND ({e})')
"

echo -e "\n${GREEN}================================================${NC}"
echo -e "${GREEN}  Setup Complete!${NC}"
echo -e "${GREEN}================================================${NC}"
echo -e ""
echo -e "To activate the environment:"
echo -e "  ${YELLOW}conda activate isaaclab${NC}"
echo -e ""
echo -e "To start training:"
echo -e "  ${YELLOW}python scripts/train_locomotion.py --headless --num_envs 2048${NC}"
echo -e ""
echo -e "To test USD in Isaac Sim:"
echo -e "  ${YELLOW}Open Isaac Sim > File > Open > assets/usd/mechanical_horse_ground.usda${NC}"
echo -e ""
