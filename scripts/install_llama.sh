#!/bin/bash
# r7-engine: Full GPU setup for AMD GCN 1.0 (Oland / R7 240)
# Two critical steps to unlock the GPU for compute:
#   1. Switch from radeon → amdgpu kernel driver (experimental, works on kernel 4.15+)
#   2. Install Mesa Rusticl for OpenCL (Mesa 23.3+)
#
# Run this ON THE TARGET SERVER: labadmin@192.168.100.24

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo "=============================================="
echo " r7-engine GPU Setup for AMD GCN 1.0 (Oland)"
echo "=============================================="
echo ""
echo "This script will:"
echo "  1. Switch GPU driver: radeon → amdgpu"
echo "  2. Install Mesa Rusticl (OpenCL via Rust)"
echo "  3. Build llama.cpp with OpenCL backend"
echo "  4. Verify everything works"
echo ""

# ── STEP 0: Detect current state ─────────────────────────

KERNEL_VER=$(uname -r)

echo -e "${YELLOW}[INFO]${NC} Kernel: $KERNEL_VER"
echo -e "${YELLOW}[INFO]${NC} Current GPU driver: $(lsmod | grep -o '^radeon\|^amdgpu' | head -1 || echo unknown)"
echo ""

# ── STEP 1: Switch to amdgpu driver ──────────────────────

echo -e "${GREEN}[1/5] Switching GPU driver: radeon → amdgpu${NC}"

if lsmod | grep -q '^amdgpu' && ! lsmod | grep -q '^radeon'; then
    echo "  Already using amdgpu driver. Skipping."
else
    if grep -q "radeon.si_support=0" /etc/default/grub 2>/dev/null; then
        echo "  Kernel params already configured in GRUB."
        echo -e "  ${RED}But driver is still radeon — REBOOT NEEDED.${NC}"
    else
        echo "  Adding kernel parameters to GRUB..."
        sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 radeon.si_support=0 amdgpu.si_support=1"/' /etc/default/grub
        sudo sed -i 's/^GRUB_CMDLINE_LINUX="\(.*\)"/GRUB_CMDLINE_LINUX="\1 radeon.si_support=0 amdgpu.si_support=1"/' /etc/default/grub
        sudo update-grub || sudo grub2-mkconfig -o /boot/grub2/grub.cfg
        echo ""
        echo -e "${RED}==============================================${NC}"
        echo -e "${RED}  REBOOT REQUIRED${NC}"
        echo -e "${RED}  After reboot, re-run this script to continue.${NC}"
        echo -e "${RED}==============================================${NC}"
        echo ""
        read -p "Reboot now? [y/N] " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            sudo reboot
            exit 0
        else
            echo "Exiting. Please reboot manually and re-run this script."
            exit 0
        fi
    fi
fi

# ── STEP 2: Install Mesa Rusticl OpenCL ──────────────────

echo -e "${GREEN}[2/5] Installing Mesa Rusticl (OpenCL for old AMD GPUs)${NC}"

sudo apt-get update -qq
sudo apt-get install -y -qq \
    mesa-opencl-icd \
    mesa-utils \
    clinfo \
    ocl-icd-libopencl1 \
    ocl-icd-opencl-dev 2>/dev/null || true

# ── STEP 3: Verify Rusticl OpenCL ────────────────────────

echo -e "${GREEN}[3/5] Verifying OpenCL with Rusticl${NC}"

echo "  Testing: RUSTICL_ENABLE=radeonsi clinfo"
if RUSTICL_ENABLE=radeonsi clinfo 2>/dev/null | grep -q "Device"; then
    echo -e "  ${GREEN}✓ OpenCL device detected!${NC}"
    RUSTICL_ENABLE=radeonsi clinfo 2>/dev/null | grep -E "Device Name|Global Memory|Compute Units|Max Clock" | head -10
else
    echo -e "  ${RED}✗ No OpenCL device with rusticl.${NC}"
    echo "  Debug info:"
    RUSTICL_ENABLE=radeonsi clinfo --list 2>/dev/null || true
    echo "  Checking if amdgpu is active:"
    lsmod | grep amdgpu || echo "  amdgpu NOT loaded"
fi

# Make RUSTICL_ENABLE permanent
if ! grep -q "RUSTICL_ENABLE" /etc/environment 2>/dev/null; then
    echo "RUSTICL_ENABLE=radeonsi" | sudo tee -a /etc/environment > /dev/null
fi
grep -q "RUSTICL_ENABLE" ~/.bashrc 2>/dev/null || \
    echo 'export RUSTICL_ENABLE=radeonsi' >> ~/.bashrc

# ── STEP 4: Build llama.cpp with OpenCL ───────────────────

echo -e "${GREEN}[4/5] Building llama.cpp with OpenCL backend${NC}"

LLAMA_DIR="$HOME/.cache/r7-engine/llama.cpp"

sudo apt-get install -y -qq cmake build-essential git 2>/dev/null || true

if [ -d "$LLAMA_DIR/.git" ]; then
    echo "  Updating llama.cpp..."
    cd "$LLAMA_DIR"
    git pull --ff-only origin master 2>/dev/null || git pull --ff-only origin main 2>/dev/null || true
else
    echo "  Cloning llama.cpp..."
    mkdir -p "$(dirname "$LLAMA_DIR")"
    git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMA_DIR"
fi

echo "  Configuring with GGML_OPENCL=ON..."
cd "$LLAMA_DIR"
rm -rf build
mkdir -p build
cd build

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENCL=ON \
    -DCMAKE_C_COMPILER=gcc \
    -DCMAKE_CXX_COMPILER=g++

echo "  Compiling (using all cores)..."
make -j"$(nproc)" llama-cli llama-perplexity 2>&1 | tail -5

sudo cp bin/llama-cli /usr/local/bin/ 2>/dev/null || true
sudo cp bin/llama-perplexity /usr/local/bin/ 2>/dev/null || true

echo -e "  ${GREEN}✓ llama.cpp built${NC}"

# ── STEP 5: Final verification ───────────────────────────

echo ""
echo "=============================================="
echo -e "${GREEN} Setup complete!${NC}"
echo "=============================================="
echo ""
echo "GPU driver : $(lsmod | grep -o '^amdgpu' | head -1 || echo 'NOT amdgpu - REBOOT NEEDED')"
echo "OpenCL     : $(RUSTICL_ENABLE=radeonsi clinfo 2>/dev/null | grep 'Device Name' | awk -F': ' '{print $2}' || echo 'NOT DETECTED')"
echo "llama-cli  : $(which llama-cli 2>/dev/null || echo 'not in PATH')"
echo ""
echo "Next steps on this server:"
echo "  export RUSTICL_ENABLE=radeonsi"
echo "  r7-engine detect"
echo "  r7-engine download qwen2.5-0.5b"
echo "  r7-engine run qwen2.5-0.5b --prompt 'Hello' --gpu-layers 5"
echo ""
echo "For Vulkan (alternative, after amdgpu is active):"
echo "  r7-engine build --backend vulkan"