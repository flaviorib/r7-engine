"""
LLM inference engine wrapping llama.cpp for r7-engine.

Handles: subprocess management, token streaming, context caching,
and optimal layer offloading for low-VRAM GPUs.
"""

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Optional

from .backend import Backend, HardwareProfile
from .model_manager import find_llama_cpp, build_llama_cpp


@dataclass
class InferenceConfig:
    """Configuration for a single inference session."""

    model_path: Path
    backend: Backend = Backend.CPU
    n_ctx: int = 2048  # context window
    n_threads: int = 0  # 0 = auto (all cores)
    n_gpu_layers: int = 0  # layers to offload to GPU
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    batch_size: int = 256
    gpu_layers_max: int = 0  # max layers that fit in VRAM (auto-computed)


def estimate_gpu_layers(model_path: Path, vram_mb: int) -> int:
    """
    Estimate how many layers can be offloaded to GPU.

    Rough heuristic: each layer of a 0.5B model is ~8MB in Q4,
    1.1B model ~12MB, etc. Reserve 128MB for KV cache.
    """
    model_size = model_path.stat().st_size // (1024 * 1024)
    available = max(0, vram_mb - 128)  # reserve for KV cache

    # Rough estimate: total params / layers ≈ params per layer
    # 0.5B ≈ 24 layers, 1.1B ≈ 22 layers
    if model_size < 300:
        layers = 24  # SmolLM2/Qwen2.5-0.5B
    elif model_size < 800:
        layers = 22  # TinyLlama 1.1B
    else:
        layers = 28  # conservative

    layer_size_mb = model_size / layers
    offload = min(layers, int(available / layer_size_mb))

    return max(0, offload)


class InferenceEngine:
    """Manages llama.cpp subprocess for LLM inference."""

    def __init__(self, profile: HardwareProfile):
        self.profile = profile
        self._llama_binary: Optional[Path] = None
        self._process: Optional[subprocess.Popen] = None

    @property
    def llama_binary(self) -> Path:
        """Get or build the llama.cpp binary."""
        if self._llama_binary:
            return self._llama_binary

        self._llama_binary = find_llama_cpp()
        if not self._llama_binary:
            backend = self.profile.recommended_backend.value
            print(f"llama.cpp not found. Building with {backend} backend...")
            self._llama_binary = build_llama_cpp(backend)

        if not self._llama_binary or not self._llama_binary.exists():
            raise RuntimeError(
                "llama.cpp binary not found. Install it:\n"
                "  git clone https://github.com/ggerganov/llama.cpp\n"
                "  cd llama.cpp && mkdir build && cd build\n"
                "  cmake .. -DGGML_OPENCL=ON && make -j"
            )

        return self._llama_binary

    def build_args(self, config: InferenceConfig, prompt: str, interactive: bool = False) -> list[str]:
        """Build the llama-cli argument list."""
        args = [
            str(self.llama_binary),
            "-m", str(config.model_path),
            "-c", str(config.n_ctx),
            "--temp", str(config.temperature),
            "--top-p", str(config.top_p),
            "--top-k", str(config.top_k),
            "--repeat-penalty", str(config.repeat_penalty),
            "-b", str(config.batch_size),
        ]

        # Threads
        if config.n_threads > 0:
            args.extend(["-t", str(config.n_threads)])
        else:
            args.extend(["-t", str(self.profile.cpu.cores)])

        # GPU layer offloading
        gpu_layers = config.n_gpu_layers if config.n_gpu_layers > 0 else 0
        if config.backend in (Backend.OPENCL, Backend.VULKAN) and self.profile.gpu.vram_mb > 0:
            if gpu_layers == 0:
                gpu_layers = estimate_gpu_layers(config.model_path, self.profile.gpu.vram_mb)
            args.extend(["-ngl", str(gpu_layers)])

        # Prompt
        if interactive:
            args.extend(["-p", prompt, "--interactive", "--color"])
        else:
            args.extend(["-p", prompt])

        return args

    def generate(
        self,
        model_path: Path,
        prompt: str,
        config: Optional[InferenceConfig] = None,
        stream: bool = True,
    ) -> Generator[str, None, None]:
        """
        Generate text from a prompt, yielding tokens as they arrive.

        Args:
            model_path: Path to GGUF model file.
            prompt: Input prompt text.
            config: Inference configuration (uses defaults if None).
            stream: If True, yield tokens as they arrive.

        Yields:
            Generated text chunks.
        """
        if config is None:
            config = InferenceConfig(
                model_path=model_path,
                backend=self.profile.recommended_backend,
                n_threads=self.profile.cpu.cores,
            )

        args = self.build_args(config, prompt, interactive=False)

        try:
            self._process = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

            for line in self._process.stdout:
                # Only yield the actual response text, skip noise
                stripped = line.strip()
                if not stripped:
                    continue
                # Skip status lines, prompt echo, banner artifacts
                if stripped.startswith("[") or stripped.startswith(">"):
                    continue
                if "\b" in line or "\r" in line:
                    continue
                if any(skip in stripped for skip in [
                    "Exiting...", "Loading model...",
                    "available commands:", "build      :", "model      :",
                    "ftype      :", "modalities :", "/exit", "/regen",
                    "/clear", "/read", "/glob",
                ]):
                    continue
                # Skip banner ascii art (▄, █, ▀ chars)
                if "▄" in stripped or "█" in stripped or "▀" in stripped:
                    continue
                # Skip echoed prompt (contains <|im_start|> or <|im_end|>)
                if "<|im_start|>" in stripped or "<|im_end|>" in stripped:
                    continue
                if stream:
                    yield line
                else:
                    pass  # collect at end

            self._process.wait(timeout=300)

        except subprocess.TimeoutExpired:
            self._process.kill()
            yield "\n[timeout]"
        except KeyboardInterrupt:
            if self._process:
                self._process.send_signal(signal.SIGINT)
            yield "\n[cancelled]"
        finally:
            self._process = None

    def chat(
        self,
        model_path: Path,
        system_prompt: str = "",
        config: Optional[InferenceConfig] = None,
    ):
        """
        Interactive chat session with the model.
        """
        if config is None:
            config = InferenceConfig(
                model_path=model_path,
                backend=self.profile.recommended_backend,
                n_threads=self.profile.cpu.cores,
            )

        prompt = system_prompt if system_prompt else "You are a helpful assistant."
        args = self.build_args(config, prompt, interactive=True)

        print(f"\n{'='*60}")
        print(f"r7-engine chat | Model: {model_path.name}")
        print(f"Backend: {config.backend.value} | Threads: {config.n_threads or self.profile.cpu.cores}")
        print(f"GPU layers: {config.n_gpu_layers} | Context: {config.n_ctx}")
        print(f"{'='*60}\n")
        print("Type /exit to quit, /clear to reset context.\n")

        try:
            self._process = subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

            for line in self._process.stdout:
                print(line, end="", flush=True)

            self._process.wait()

        except KeyboardInterrupt:
            if self._process:
                self._process.send_signal(signal.SIGINT)
            print("\n[cancelled]")
        finally:
            self._process = None

    def cleanup(self):
        """Kill the running process if any."""
        if self._process:
            self._process.kill()
            self._process = None

    def __del__(self):
        self.cleanup()