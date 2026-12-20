#!/bin/bash
# r7-engine: Build llama.cpp with OpenCL support for AMD GCN 1.0 GPUs
# Run this on the target server (labadmin@192.168.100.24)

set -e

echo "=== r7-engine: llama.cpp builder for AMD GCN 1.0 ==="
echo "Target: AMD Radeon R7 240/340 (Oland PRO)"
echo ""

# 1. Dependencies
echo "[1/4] Installing build dependencies..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    cmake \
    build-essential \
    git \
    ocl-icd-opencl-dev \
    mesa-opencl-icd \
    clinfo

# 2. Verify OpenCL
echo "[2/4] Checking OpenCL..."
if ! clinfo | grep -q "Device"; then
    echo "WARNING: No OpenCL devices found."
    echo "Trying to install AMDGPU-PRO OpenCL for GCN 1.0..."
    # GCN 1.0 needs legacy AMDGPU-PRO or ROCm 3.x OpenCL
    # Fallback: mesa OpenCL (clover) for older cards
    sudo apt-get install -y -qq mesa-opencl-icd
    echo "OpenCL may still not work — will fall back to CPU."
fi

# 3. Clone and build llama.cpp
LLAMA_DIR="$HOME/.cache/r7-engine/llama.cpp"

if [ -d "$LLAMA_DIR" ]; then
    echo "[3/4] llama.cpp already cloned, updating..."
    cd "$LLAMA_DIR"
    git pull --ff-only 2>/dev/null || true
else
    echo "[3/4] Cloning llama.cpp..."
    mkdir -p "$(dirname "$LLAMA_DIR")"
    git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMA_DIR"
fi

echo "[4/4] Building with OpenCL backend..."
cd "$LLAMA_DIR"
rm -rf build
mkdir -p build
cd build

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENCL=ON \
    -DCMAKE_C_COMPILER=gcc \
    -DCMAKE_CXX_COMPILER=g++

make -j"$(nproc)" llama-cli

# Install
sudo cp bin/llama-cli /usr/local/bin/

echo ""
echo "=== Done! ==="
echo "llama-cli installed to /usr/local/bin/llama-cli"
echo ""
echo "Next: r7-engine download qwen2.5-0.5b  # download model"
echo "      r7-engine run qwen2.5-0.5b --prompt 'Hello'  # run inference"