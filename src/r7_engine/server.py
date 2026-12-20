"""
Optional REST API server for r7-engine.

Provides an OpenAI-compatible /v1/chat/completions endpoint
for integration with tools that expect the OpenAI API format.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .backend import detect, HardwareProfile
from .inference import InferenceEngine, InferenceConfig
from .model_manager import download_model, list_available, CACHE_DIR

app = FastAPI(
    title="r7-engine API",
    description="Local LLM inference optimized for low-end AMD GPUs",
    version="0.1.0",
)

# Serve frontend static files
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
if (STATIC_DIR / "index.html").exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# CORS — allow any origin for local/LAN use
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

profile: HardwareProfile = None  # set on startup
engine: InferenceEngine = None


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "local"
    messages: list[Message]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=8192)
    stream: bool = False


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "r7-engine"


def _find_model(name: str) -> Optional[Path]:
    """Resolve a model name to a file path."""
    # Direct path
    path = Path(name)
    if path.exists():
        return path

    # Preset key
    models = list_available()
    if name in models:
        info = models[name]
        if info.downloaded:
            return info.path
        # Auto-download
        return download_model(name)

    # Try cached by filename
    guess = CACHE_DIR / f"{name}.gguf"
    if guess.exists():
        return guess

    # Try partial match in cache
    for f in CACHE_DIR.glob("*.gguf"):
        if name in f.stem:
            return f

    return None


@app.on_event("startup")
async def startup():
    global profile, engine
    profile = detect()
    engine = InferenceEngine(profile)
    print(f"r7-engine API started")
    print(f"  CPU: {profile.cpu.model} ({profile.cpu.cores} cores)")
    print(f"  GPU: {profile.gpu.name} ({profile.gpu.vendor})")
    print(f"  Backend: {profile.recommended_backend.value}")
    print(f"  Cache: {CACHE_DIR}")


@app.on_event("shutdown")
async def shutdown():
    if engine:
        engine.cleanup()


@app.get("/")
async def root():
    """Serve the chat frontend."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "r7-engine API. Frontend not found. Use /v1/chat/completions"}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "backend": profile.recommended_backend.value,
        "gpu": profile.gpu.name,
        "cpu": profile.cpu.model,
        "cores": profile.cpu.cores,
        "ram_gb": profile.cpu.ram_gb,
    }


@app.get("/v1/models")
async def list_models():
    models_data = list_available()
    return {
        "object": "list",
        "data": [
            {
                "id": key,
                "object": "model",
                "owned_by": "r7-engine",
                "size_mb": info.size_mb,
                "cached": info.downloaded,
            }
            for key, info in models_data.items()
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    # Find model
    model_path = _find_model(req.model)
    if not model_path:
        available = ", ".join(list_available().keys())
        raise HTTPException(
            status_code=404,
            detail=f"Model '{req.model}' not found. Available: {available}. Use 'r7-engine download <model>' first.",
        )

    # Build prompt from messages using ChatML format
    # LFM3 needs <|startoftext|> prefix, Qwen doesn't
    is_lfm = "lfm" in req.model.lower()
    prompt_parts = []
    if is_lfm:
        prompt_parts.append("<|startoftext|>")
    for msg in req.messages:
        role = msg.role
        if role == "system":
            prompt_parts.append(f"<|im_start|>system\n{msg.content}<|im_end|>")
        elif role == "user":
            prompt_parts.append(f"<|im_start|>user\n{msg.content}<|im_end|>")
        elif role == "assistant":
            prompt_parts.append(f"<|im_start|>assistant\n{msg.content}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")
    prompt = "\n".join(prompt_parts)

    config = InferenceConfig(
        model_path=model_path,
        backend=profile.recommended_backend,
        n_ctx=req.max_tokens,
        n_threads=profile.cpu.cores,
        temperature=req.temperature,
    )

    if req.stream:
        async def stream_generator():
            for token in engine.generate(model_path, prompt, config=config, stream=True):
                chunk = json.dumps({
                    "id": "r7-chat",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": req.model,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": token},
                        "finish_reason": None,
                    }],
                })
                yield f"data: {chunk}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    else:
        output = []
        for token in engine.generate(model_path, prompt, config=config, stream=True):
            output.append(token)

        return {
            "id": "r7-chat",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(output).strip(),
                },
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": len(prompt.split()),
                "completion_tokens": len("".join(output).split()),
                "total_tokens": len(prompt.split()) + len("".join(output).split()),
            },
        }


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")