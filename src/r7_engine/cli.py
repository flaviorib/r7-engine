"""
CLI interface for r7-engine.
"""

import argparse
import sys
from pathlib import Path

from .backend import detect, print_profile
from .inference import InferenceEngine, InferenceConfig
from .model_manager import (
    download_model,
    list_available,
    build_llama_cpp,
    find_llama_cpp,
    CACHE_DIR,
)


def cmd_detect(args):
    """Detect and display hardware capabilities."""
    profile = detect()
    print_profile(profile)
    return profile


def cmd_list(args):
    """List available models."""
    models = list_available()
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="Available Models for r7-engine")
    table.add_column("Key", style="cyan")
    table.add_column("Model", style="green")
    table.add_column("Size", justify="right")
    table.add_column("Status")
    table.add_column("Notes")

    for key, info in models.items():
        status = "[green]✓ cached[/green]" if info.downloaded else "[yellow]◌ not downloaded[/yellow]"
        rec = "★ recommended" if key in [
            k for k, v in __import__("r7_engine.model_manager", fromlist=["PRESET_MODELS"]).PRESET_MODELS.items()
            if v.get("recommended")
        ] else ""
        table.add_row(key, info.name, f"{info.size_mb} MB", status, rec)

    console.print(table)
    console.print(f"\nCache: {CACHE_DIR}")


def cmd_download(args):
    """Download a model."""
    path = download_model(args.model)
    if path:
        print(f"Ready: {path}")


def cmd_run(args):
    """Run inference with a model."""
    profile = detect()

    # Ensure the model path
    if Path(args.model).exists():
        model_path = Path(args.model)
    else:
        # Try as preset key
        path = download_model(args.model)
        if not path:
            print(f"Error: model '{args.model}' not found locally or in presets.")
            print("Use 'r7-engine list' to see available models.")
            return 1
        model_path = path

    # Build config
    config = InferenceConfig(
        model_path=model_path,
        backend=profile.recommended_backend,
        n_ctx=args.context,
        n_threads=args.threads,
        n_gpu_layers=args.gpu_layers,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    engine = InferenceEngine(profile)

    try:
        if args.interactive:
            engine.chat(model_path, system_prompt=args.system, config=config)
        else:
            if not args.prompt:
                print("Error: --prompt required for non-interactive mode.")
                return 1
            for token in engine.generate(model_path, args.prompt, config=config):
                print(token, end="", flush=True)
            print()
    finally:
        engine.cleanup()
    return 0


def cmd_build(args):
    """Build llama.cpp with a specific backend."""
    backend = args.backend or "opencl"
    binary = build_llama_cpp(backend)
    if binary:
        print(f"llama.cpp built: {binary}")
    else:
        print("Build failed.")
        return 1
    return 0


def cmd_benchmark(args):
    """Benchmark inference speed on the detected hardware."""
    profile = detect()
    print_profile(profile)

    # Download a small model for benchmarking
    model_path = download_model("smollm2-360m")
    if not model_path:
        return 1

    config = InferenceConfig(
        model_path=model_path,
        backend=profile.recommended_backend,
        n_ctx=512,
        n_threads=profile.cpu.cores,
    )

    engine = InferenceEngine(profile)

    prompt = "Explain what is machine learning in one sentence."
    print(f"\nPrompt: {prompt}")
    print("Benchmarking...\n")

    import time
    start = time.time()
    token_count = 0

    for token in engine.generate(model_path, prompt, config=config):
        print(token, end="", flush=True)
        token_count += 1

    elapsed = time.time() - start
    engine.cleanup()

    print(f"\n\n--- Results ---")
    print(f"Model: {model_path.name}")
    print(f"Backend: {config.backend.value}")
    print(f"Threads: {config.n_threads}")
    print(f"Context: {config.n_ctx}")
    print(f"Tokens: ~{token_count}")
    print(f"Time: {elapsed:.1f}s")
    if token_count > 0:
        print(f"Speed: {token_count / elapsed:.1f} tok/s")
    return 0


def main():
    parser = argparse.ArgumentParser(
        prog="r7-engine",
        description="LLM inference engine otimizado para GPUs AMD de baixo custo",
    )
    parser.add_argument("--version", action="version", version="r7-engine 0.1.0")

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # detect
    parser_detect = subparsers.add_parser("detect", help="Detect hardware capabilities")
    parser_detect.set_defaults(func=cmd_detect)

    # list
    parser_list = subparsers.add_parser("list", help="List available models")
    parser_list.set_defaults(func=cmd_list)

    # download
    parser_download = subparsers.add_parser("download", help="Download a model")
    parser_download.add_argument("model", help="Model preset key or URL")
    parser_download.add_argument("--force", action="store_true", help="Force re-download")
    parser_download.set_defaults(func=cmd_download)

    # run
    parser_run = subparsers.add_parser("run", help="Run inference with a model")
    parser_run.add_argument("model", help="Model preset key or path to GGUF file")
    parser_run.add_argument("--prompt", "-p", help="Input prompt")
    parser_run.add_argument("--system", "-s", default="You are a helpful assistant.", help="System prompt")
    parser_run.add_argument("--interactive", "-i", action="store_true", help="Interactive chat mode")
    parser_run.add_argument("--context", "-c", type=int, default=2048, help="Context window size")
    parser_run.add_argument("--threads", "-t", type=int, default=0, help="CPU threads (0=auto)")
    parser_run.add_argument("--gpu-layers", "-ngl", type=int, default=0, help="Layers to offload to GPU (0=auto)")
    parser_run.add_argument("--temperature", type=float, default=0.7, help="Temperature")
    parser_run.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling")
    parser_run.set_defaults(func=cmd_run)

    # build
    parser_build = subparsers.add_parser("build", help="Build llama.cpp backend")
    parser_build.add_argument("--backend", choices=["opencl", "vulkan", "cpu"], default="opencl")
    parser_build.set_defaults(func=cmd_build)

    # benchmark
    parser_bench = subparsers.add_parser("benchmark", help="Benchmark inference speed")
    parser_bench.set_defaults(func=cmd_benchmark)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return 0

    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())