"""
Hardware detection and backend selection for r7-engine.

Strategy for AMD GCN 1.0 GPUs (Oland / R7 240):
1. Switch driver: radeon → amdgpu (kernel param: radeon.si_support=0 amdgpu.si_support=1)
2. Enable OpenCL via Mesa Rusticl (RUSTICL_ENABLE=radeonsi)
3. llama.cpp with GGML_OPENCL=ON for layer offloading
4. Vulkan via RADV as alternative (available after amdgpu switch)

Detects and recommends the best backend automatically.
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


class DriverType(Enum):
    AMDGPU = "amdgpu"
    RADEON = "radeon"
    UNKNOWN = "unknown"


@dataclass
class GPUInfo:
    name: str = "unknown"
    vendor: str = "unknown"
    vram_mb: int = 0
    opencl_available: bool = False
    vulkan_available: bool = False
    driver: DriverType = DriverType.UNKNOWN
    amdgpu_reboot_needed: bool = False
    rusticl_supported: bool = False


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
    """Detect AMD GPU capabilities including driver type and Rusticl support."""
    info = GPUInfo()

    # --- lspci (Linux) ---
    lspci = _run(["lspci"])
    for line in lspci.splitlines():
        if "VGA" in line or "3D" in line or "Display" in line:
            if "AMD" in line or "ATI" in line or "Radeon" in line:
                info.vendor = "amd"
                # Extract model name more precisely
                if "[" in line and "]" in line:
                    # lspci format: ... [Vendor/ATI] RealName [Model Detail]
                    # Take the LAST bracket content as it's usually the model name
                    brackets = []
                    start = 0
                    while True:
                        b_start = line.find("[", start)
                        b_end = line.find("]", b_start)
                        if b_start == -1 or b_end == -1:
                            break
                        brackets.append(line[b_start + 1 : b_end])
                        start = b_end + 1
                    if brackets:
                        info.name = brackets[-1]  # last bracket = model name
                else:
                    parts = line.split(":")
                    info.name = parts[-1].strip()

    # --- Detect kernel driver (amdgpu vs radeon) ---
    drm_path = Path("/sys/class/drm")
    for card in drm_path.glob("card*"):
        driver_link = card / "device" / "driver"
        if driver_link.exists():
            try:
                driver_name = driver_link.resolve().name
                if "amdgpu" in driver_name:
                    info.driver = DriverType.AMDGPU
                elif "radeon" in driver_name:
                    info.driver = DriverType.RADEON
            except OSError:
                pass

    # Check if amdgpu switch is configured but needs reboot
    if info.driver == DriverType.RADEON:
        # Check GRUB (Ubuntu/Debian)
        grub_cfg = Path("/etc/default/grub")
        if grub_cfg.exists() and "amdgpu.si_support=1" in grub_cfg.read_text():
            info.amdgpu_reboot_needed = True
        # Check systemd-boot / kernelstub (Pop!_OS)
        try:
            kernelstub_out = subprocess.check_output(
                ["kernelstub", "-p"], stderr=subprocess.DEVNULL, timeout=5
            ).decode()
            if "amdgpu.si_support=1" in kernelstub_out:
                info.amdgpu_reboot_needed = True
        except Exception:
            pass
        # Check kernel cmdline directly (already booted with params?)
        try:
            cmdline = Path("/proc/cmdline").read_text()
            if "amdgpu.si_support=1" in cmdline:
                info.amdgpu_reboot_needed = True
        except Exception:
            pass

    # --- VRAM via sysfs (Linux) ---
    for card in drm_path.glob("card*"):
        vram_path = card / "device" / "mem_info_vram_total"
        if vram_path.exists():
            try:
                info.vram_mb = int(vram_path.read_text().strip()) // (1024 * 1024)
            except (ValueError, OSError):
                pass

    # If VRAM unknown, use common value for R7 240
    if info.vram_mb == 0 and "R7 240" in info.name:
        info.vram_mb = 2048

    # --- OpenCL (rusticl-first approach) ---
    # Try with rusticl explicitly enabled for radeonsi
    rusticl_env = {**os.environ, "RUSTICL_ENABLE": "radeonsi"}
    try:
        clinfo_out = subprocess.check_output(
            ["clinfo"], stderr=subprocess.DEVNULL, timeout=15, env=rusticl_env
        ).decode()
    except Exception:
        clinfo_out = _run(["clinfo"])

    if "Number of devices" in clinfo_out:
        for line in clinfo_out.splitlines():
            if "Number of devices" in line and "Platform" not in line:
                try:
                    count = int(line.split(":")[-1].strip())
                    if count > 0:
                        info.opencl_available = True
                        info.rusticl_supported = "rusticl" in clinfo_out.lower() or "mesa" in clinfo_out.lower()
                except ValueError:
                    pass

    # --- Vulkan ---
    vulkaninfo = _run(["vulkaninfo", "--summary"])
    if "GPU" in vulkaninfo:
        for line in vulkaninfo.splitlines():
            if "deviceType" in line and "CPU" not in line:
                info.vulkan_available = True
                break
    # Also check Vulkan via file existence (RADV on amdgpu)
    if not info.vulkan_available:
        radv_icd = Path("/usr/share/vulkan/icd.d/radeon_icd.x86_64.json")
        radv_lib = Path("/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so")
        if radv_icd.exists() or radv_lib.exists():
            info.vulkan_available = True

    # Fallback: try to use clinfo device name
    if not info.name or info.name == "unknown":
        for line in clinfo_out.splitlines():
            if "Board name" in line or "Device Name" in line:
                info.name = line.split(":", 1)[1].strip()
                break

    return info


def select_backend(gpu: GPUInfo, cpu: CPUInfo) -> tuple[Backend, int]:
    """
    Select optimal backend and estimate max model size in MB.

    Strategy:
    - If GPU has Vulkan (RADV on amdgpu): use Vulkan
    - If GPU has OpenCL (Rusticl): use OpenCL
    - Otherwise: pure CPU, using 75% of available RAM
    """
    if gpu.vulkan_available:
        # Vulkan via RADV — works on GCN 1.0 with amdgpu driver
        vram = gpu.vram_mb if gpu.vram_mb > 0 else 2048
        max_model = min(vram - 128, 2048)
        return Backend.VULKAN, max_model
    elif gpu.opencl_available and gpu.vram_mb >= 512:
        max_model = min(gpu.vram_mb - 128, 2048)
        return Backend.OPENCL, max_model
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
    """Pretty-print the hardware profile with actionable guidance."""
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()
    table = Table(title="r7-engine Hardware Profile")
    table.add_column("Component", style="cyan")
    table.add_column("Detail", style="green")

    table.add_row("CPU", f"{profile.cpu.model} ({profile.cpu.cores} cores)")
    table.add_row("RAM", f"{profile.cpu.ram_gb} GB")
    table.add_row("GPU", f"{profile.gpu.name} ({profile.gpu.vendor})")
    table.add_row("VRAM", f"{profile.gpu.vram_mb} MB" if profile.gpu.vram_mb else "unknown")

    # Driver info
    driver_str = profile.gpu.driver.value
    if profile.gpu.driver == DriverType.RADEON:
        if profile.gpu.amdgpu_reboot_needed:
            driver_str += " [yellow](amdgpu configured — REBOOT needed)[/yellow]"
        else:
            driver_str += " [red](switch to amdgpu recommended)[/red]"
    table.add_row("Driver", driver_str)

    # Vulkan permission check
    vulkan_str = "✓ available" if profile.gpu.vulkan_available else "✗ not available"
    if profile.gpu.vulkan_available and profile.gpu.driver == DriverType.AMDGPU:
        render_ok = os.access("/dev/dri/renderD128", os.R_OK) if Path("/dev/dri/renderD128").exists() else False
        if not render_ok:
            vulkan_str += " [yellow](run: sudo usermod -aG render,video \$USER, then re-login)[/yellow]"
    table.add_row("Vulkan", vulkan_str)

    table.add_row("OpenCL", "✓ available" if profile.gpu.opencl_available else "✗ not available")
    table.add_row("Backend", f"[bold]{profile.recommended_backend.value}[/bold]")
    table.add_row("Max Model", f"{profile.max_model_size_mb} MB")

    console.print(table)

    # Show actionable next steps
    if profile.gpu.driver == DriverType.RADEON and not profile.gpu.amdgpu_reboot_needed:
        console.print(Panel(
            "[bold yellow]GPU driver is 'radeon' — OpenCL/Vulkan won't work.[/bold yellow]\n\n"
            "Run on the server to enable GPU compute:\n"
            "  [cyan]sudo bash scripts/install_llama.sh[/cyan]\n\n"
            "This will:\n"
            "  1. Add [bold]radeon.si_support=0 amdgpu.si_support=1[/bold] to GRUB\n"
            "  2. Install Mesa Rusticl for OpenCL\n"
            "  3. Reboot (required for driver switch)\n"
            "  4. Build llama.cpp with OpenCL",
            title="⚠ Action Required",
            border_style="yellow",
        ))
    elif profile.gpu.amdgpu_reboot_needed:
        console.print(Panel(
            "[bold yellow]Driver switch configured but reboot needed![/bold yellow]\n\n"
            "Run: [cyan]sudo reboot[/cyan]\n"
            "After reboot, re-run: [cyan]r7-engine detect[/cyan]",
            title="⚠ Reboot Required",
            border_style="yellow",
        ))
    elif profile.gpu.driver == DriverType.AMDGPU and not profile.gpu.opencl_available:
        if not profile.gpu.vulkan_available:
            console.print(Panel(
                "[bold yellow]amdgpu active but no OpenCL or Vulkan device found.[/bold yellow]\n\n"
                "Enable Rusticl:\n"
                "  [cyan]export RUSTICL_ENABLE=radeonsi[/cyan]\n"
                "  [cyan]clinfo[/cyan]  # should show GPU device\n\n"
                "Make permanent:\n"
                "  [cyan]echo 'export RUSTICL_ENABLE=radeonsi' >> ~/.bashrc[/cyan]",
                title="⚠ Enable Rusticl",
                border_style="yellow",
            ))
        else:
            console.print(Panel(
                "[bold green]GPU ready via Vulkan (RADV)![/bold green]\n\n"
                "OpenCL (Rusticl) not available, but Vulkan works.\n"
                "Build llama.cpp with Vulkan: [cyan]r7-engine build --backend vulkan[/cyan]\n"
                "Run with GPU offload: [cyan]r7-engine run MODEL --gpu-layers 5[/cyan]",
                title="✓ GPU Ready",
                border_style="green",
            ))