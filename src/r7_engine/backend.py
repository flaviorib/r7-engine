"""
Hardware detection and backend selection for r7-engine.

Detects available compute backends and selects the optimal one:
1. GPU via OpenCL (llama.cpp CLBlast)
2. GPU via Vulkan (llama.cpp Vulkan)
3. CPU multi-threaded (llama.cpp default)

Prioriza GPU mesmo que lenta — offload parcial com fallback CPU.
"""

import os
import subprocess
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class Backend(Enum):
    OPENCL = "opencl"
    VULKAN = "vulkan"
    CPU = "cpu"
    NONE = "none"


@dataclass
class GPUInfo:
    name: str = "unknown"
    vendor: str = "unknown"
    vram_mb: int = 0
    opencl_available: bool = False
    vulkan_available: bool = False


@dataclass
class CPUInfo:
    model: str = "unknown"
    cores: int = 1
    ram_gb: float = 0


@dataclass
class HardwareProfile:
    gpu: GPUInfo = field(default_factory=GPUInfo)
    cpu: CPUInfo = field(default_factory=CPUInfo)
    recommended_backend: Backend = Backend.CPU
    max_model_size_mb: int = 512  # conservative default


def _run(cmd: list[str]) -> str:
    """Run a command and return stdout, or empty string on failure."""
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=10).decode()
    except Exception:
        return ""


def detect_cpu() -> CPUInfo:
    """Detect CPU capabilities."""
    info = CPUInfo()

    # CPU model
    if sys.platform == "linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("model name"):
                    info.model = line.split(":", 1)[1].strip()
                    break

    # Core count
    info.cores = os.cpu_count() or 1

    # RAM
    try:
        import psutil
        info.ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except ImportError:
        pass

    if not info.model:
        info.model = f"{info.cores}-core CPU"

    return info


def detect_gpu() -> GPUInfo:
    """Detect AMD GPU capabilities via multiple probes."""
    info = GPUInfo()

    # --- lspci (Linux) ---
    lspci = _run(["lspci"])
    for line in lspci.splitlines():
        if "VGA" in line or "3D" in line or "Display" in line:
            if "AMD" in line or "ATI" in line or "Radeon" in line:
                info.vendor = "amd"
                # Extract model name
                if "[" in line and "]" in line:
                    info.name = line[line.index("[") + 1 : line.index("]")]
                else:
                    info.name = line.split(":")[-1].strip()

    # --- VRAM via sysfs (Linux) ---
    for card in Path("/sys/class/drm").glob("card*"):
        vram_path = card / "device" / "mem_info_vram_total"
        if vram_path.exists():
            try:
                info.vram_mb = int(vram_path.read_text().strip()) // (1024 * 1024)
            except (ValueError, OSError):
                pass

    # --- OpenCL ---
    clinfo = _run(["clinfo"])
    if "Number of devices" in clinfo and '"Number of devices"' not in clinfo:
        # Parse device count
        for line in clinfo.splitlines():
            if "Number of devices" in line and "Platform" not in line:
                try:
                    count = int(line.split(":")[-1].strip())
                    info.opencl_available = count > 0
                except ValueError:
                    pass

    # --- Vulkan ---
    vulkaninfo = _run(["vulkaninfo", "--summary"])
    if "GPU" in vulkaninfo:
        for line in vulkaninfo.splitlines():
            if "deviceType" in line and "CPU" not in line:
                info.vulkan_available = True
                break

    # Fallback: try to use clinfo device name
    if not info.name or info.name == "unknown":
        for line in clinfo.splitlines():
            if "Board name" in line:
                info.name = line.split(":", 1)[1].strip()
                break

    return info


def select_backend(gpu: GPUInfo, cpu: CPUInfo) -> tuple[Backend, int]:
    """
    Select optimal backend and estimate max model size in MB.

    Strategy:
    - If GPU has >= 512MB VRAM + OpenCL: use OpenCL with partial offload
    - If GPU has Vulkan: use Vulkan
    - Otherwise: pure CPU, using 75% of available RAM
    """
    if gpu.opencl_available and gpu.vram_mb >= 512:
        # GPU with OpenCL: offload as many layers as fit
        max_model = min(gpu.vram_mb - 128, 2048)  # leave 128MB headroom, cap at 2GB
        return Backend.OPENCL, max_model
    elif gpu.vulkan_available and gpu.vram_mb >= 512:
        max_model = min(gpu.vram_mb - 128, 2048)
        return Backend.VULKAN, max_model
    else:
        # CPU fallback: use 75% of RAM for the model
        max_model = int(cpu.ram_gb * 0.75 * 1024) if cpu.ram_gb > 0 else 4096
        return Backend.CPU, max_model


def detect() -> HardwareProfile:
    """Full hardware detection and backend selection."""
    cpu = detect_cpu()
    gpu = detect_gpu()
    backend, max_model = select_backend(gpu, cpu)

    return HardwareProfile(
        gpu=gpu,
        cpu=cpu,
        recommended_backend=backend,
        max_model_size_mb=max_model,
    )


def print_profile(profile: HardwareProfile) -> None:
    """Pretty-print the hardware profile."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="r7-engine Hardware Profile")
    table.add_column("Component", style="cyan")
    table.add_column("Detail", style="green")

    table.add_row("CPU", f"{profile.cpu.model} ({profile.cpu.cores} cores)")
    table.add_row("RAM", f"{profile.cpu.ram_gb} GB")
    table.add_row("GPU", f"{profile.gpu.name} ({profile.gpu.vendor})")
    table.add_row("VRAM", f"{profile.gpu.vram_mb} MB" if profile.gpu.vram_mb else "unknown")
    table.add_row("OpenCL", "✓ available" if profile.gpu.opencl_available else "✗ not available")
    table.add_row("Vulkan", "✓ available" if profile.gpu.vulkan_available else "✗ not available")
    table.add_row("Backend", f"[bold]{profile.recommended_backend.value}[/bold]")
    table.add_row("Max Model", f"{profile.max_model_size_mb} MB")

    console.print(table)