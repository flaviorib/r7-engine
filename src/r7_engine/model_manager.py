"""
Model management: download, cache, and list optimized LLMs for r7-engine.

Models are GGUF-quantized and stored in ~/.cache/r7-engine/models/.
Recommended models for low-VRAM GPUs (Q2_K to Q4_K_S quantizations).
"""

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

CACHE_DIR = Path.home() / ".cache" / "r7-engine" / "models"

# Models curated for R7 240-class hardware (0.5B - 1.1B params, Q2_K - Q4_K_S)
PRESET_MODELS = {
    "qwen2.5-0.5b": {
        "name": "Qwen2.5-0.5B-Instruct",
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "size_mb": 352,
        "description": "Melhor custo-benefício: 0.5B params, Q4_K_M, cabe em ~350MB VRAM",
        "recommended": True,
    },
    "qwen2.5-0.5b-q2": {
        "name": "Qwen2.5-0.5B-Instruct Q2_K",
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q2_k.gguf",
        "size_mb": 216,
        "description": "Minimo absoluto: Q2_K, ~216MB, qualidade reduzida",
        "recommended": False,
    },
    "tinyllama-1.1b": {
        "name": "TinyLlama-1.1B-Chat",
        "url": "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        "size_mb": 669,
        "description": "1.1B params, Q4_K_M, ~670MB — melhor qualidade que 0.5B",
        "recommended": True,
    },
    "smollm2-360m": {
        "name": "SmolLM2-360M-Instruct",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q4_k_m.gguf",
        "size_mb": 220,
        "description": "360M params, Q4_K_M, ~220MB — ultra-rápido",
        "recommended": False,
    },
    "lfm3-1.7b": {
        "name": "LFM3-1.7B (Liquid AI)",
        "url": "https://huggingface.co/bartowski/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q4_K_M.gguf",
        "size_mb": 1045,
        "description": "1.7B params Liquid AI, Q4_K_M, ~1GB — modelo thinking de última geração",
        "recommended": True,
    },
}


@dataclass
class ModelInfo:
    key: str
    name: str
    path: Path
    size_mb: int
    downloaded: bool


def ensure_cache_dir() -> Path:
    """Ensure model cache directory exists."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def list_available() -> dict[str, ModelInfo]:
    """List all known models and their download status."""
    ensure_cache_dir()
    models = {}
    for key, info in PRESET_MODELS.items():
        filename = info["url"].split("/")[-1]
        path = CACHE_DIR / filename
        models[key] = ModelInfo(
            key=key,
            name=info["name"],
            path=path,
            size_mb=info["size_mb"],
            downloaded=path.exists(),
        )
    return models


def download_model(key: str, force: bool = False) -> Optional[Path]:
    """Download a model by its preset key. Returns path or None on failure."""
    if key not in PRESET_MODELS:
        print(f"Model '{key}' not found. Available: {', '.join(PRESET_MODELS)}")
        return None

    info = PRESET_MODELS[key]
    filename = info["url"].split("/")[-1]
    dest = ensure_cache_dir() / filename

    if dest.exists() and not force:
        print(f"Model already cached: {dest}")
        return dest

    print(f"Downloading {info['name']} ({info['size_mb']} MB)...")
    print(f"URL: {info['url']}")

    try:
        response = requests.get(info["url"], stream=True, timeout=300)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))

        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=filename
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))

        # Basic integrity check: file size
        actual_size = dest.stat().st_size // (1024 * 1024)
        if abs(actual_size - info["size_mb"]) > 50:
            print(f"Warning: expected ~{info['size_mb']}MB, got {actual_size}MB")

        print(f"Downloaded: {dest}")
        return dest

    except requests.RequestException as e:
        print(f"Download failed: {e}")
        if dest.exists():
            dest.unlink()
        return None


def find_llama_cpp() -> Optional[Path]:
    """Find llama.cpp CLI binary on the system."""
    # Check common paths
    candidates = [
        Path("/usr/local/bin/llama-cli"),
        Path("/usr/bin/llama-cli"),
        Path.home() / ".local" / "bin" / "llama-cli",
        Path.home() / ".cache" / "r7-engine" / "llama.cpp" / "build" / "bin" / "llama-cli",
        Path("llama.cpp/build/bin/llama-cli"),
    ]

    # Also check PATH
    which = shutil.which("llama-cli")
    if which:
        candidates.insert(0, Path(which))

    for path in candidates:
        if path.exists() and os.access(path, os.X_OK):
            return path

    return None


def build_llama_cpp(backend: str = "opencl") -> Optional[Path]:
    """Build llama.cpp with support for the specified backend."""
    build_dir = Path.home() / ".cache" / "r7-engine" / "llama.cpp"

    if not (build_dir / "CMakeLists.txt").exists():
        print("Cloning llama.cpp...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git", str(build_dir)],
            check=True,
        )

    build_path = build_dir / "build"
    build_path.mkdir(exist_ok=True)

    cmake_args = ["cmake", "-B", str(build_path), "-S", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]

    if backend == "opencl":
        cmake_args.append("-DGGML_OPENCL=ON")
    elif backend == "vulkan":
        cmake_args.append("-DGGML_VULKAN=ON")

    print(f"Building llama.cpp with {backend} backend...")
    subprocess.run(cmake_args, check=True, cwd=str(build_dir))
    subprocess.run(
        ["cmake", "--build", str(build_path), "--config", "Release", "-j", str(os.cpu_count() or 4)],
        check=True,
        cwd=str(build_dir),
    )

    binary = build_path / "bin" / "llama-cli"
    if binary.exists():
        return binary
    return None