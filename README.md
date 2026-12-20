# r7-engine

**Inference engine otimizado para rodar LLMs em GPUs AMD de baixo custo (GCN 1.0+)**

Foco: Radeon R7 240/340, Radeon 520 e similares — GPUs antigas com 1-2 GB VRAM,
sem suporte a ROCm, usando **amdgpu + Mesa Rusticl + llama.cpp/OpenCL**.

## Como destravar a GPU (GCN 1.0)

GPUs GCN 1.0 usam o driver `radeon` por padrão, que **não expõe OpenCL nem Vulkan**.
A solução é dupla:

| Passo | O que faz | Como |
|-------|-----------|------|
| 1. Trocar driver | `radeon` → `amdgpu` (experimental) | Kernel param: `radeon.si_support=0 amdgpu.si_support=1` |
| 2. OpenCL | Mesa Rusticl (OpenCL 3.0 via Rust) | `RUSTICL_ENABLE=radeonsi` |
| 3. Vulkan | RADV (disponível com amdgpu) | Automático após step 1 |

**Script automatizado:** `sudo bash scripts/install_llama.sh` (faz tudo + build do llama.cpp)

## Hardware Alvo

| Servidor | labadmin@192.168.100.24 |
|----------|-------------------------|
| **GPU** | AMD Radeon R7 240/340 (Oland PRO, GCN 1.0) |
| **VRAM** | 2 GB GDDR5 |
| **Compute Units** | 5 CUs (320 stream processors) |
| **FP32** | 0.45 TFLOPS |
| **Bandwidth** | 73.6 GB/s |
| **CPU** | Intel Xeon E5-2650 v4 (24 cores @ 2.20 GHz) |
| **RAM** | 15 GB |

## Estratégia

1. **Destravar GPU** — trocar driver radeon → amdgpu + Rusticl
2. **GPU-first com fallback CPU** — offload de camadas pra GPU, resto na CPU 24-core
3. **Modelos ultra-quantizados** — Q2_K a Q4_K_S, 0.5B a 1.1B parâmetros
4. **Zero desperdício de VRAM** — KV cache mínimo, sem mmap

## Instalação

```bash
# 1. Clone
git clone https://github.com/flaviorib/r7-engine.git
cd r7-engine

# 2. Instale (Python 3.10+)
pip install -e .

# 3. Detecte o hardware
r7-engine detect

# 4. Baixe um modelo
r7-engine download qwen2.5-0.5b

# 5. Execute
r7-engine run qwen2.5-0.5b --prompt "Explain quantum computing"
```

## Uso

### CLI

```bash
# Detectar hardware
r7-engine detect

# Listar modelos disponíveis
r7-engine list

# Baixar modelo
r7-engine download qwen2.5-0.5b      # Qwen2.5-0.5B Q4_K_M (~352 MB)
r7-engine download tinyllama-1.1b    # TinyLlama 1.1B Q4_K_M (~669 MB)
r7-engine download smollm2-360m      # SmolLM2 360M Q4_K_M (~220 MB)

# Inferência rápida
r7-engine run qwen2.5-0.5b --prompt "Hello, who are you?"

# Chat interativo
r7-engine run qwen2.5-0.5b --interactive

# Benchmark
r7-engine benchmark
```

### Servidor REST + Chat Web (OpenAI-compatible)

```bash
r7-server
# API em http://localhost:8080
# Frontend em http://localhost:8080/

# Teste API
curl http://localhost:8080/v1/models
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-0.5b","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

O frontend web tem:
- Chat interface com streaming de tokens
- Seletor de modelo, temperatura, contexto
- Status da GPU em tempo real (backend, VRAM)
- Tema dark responsivo

## Modelos Recomendados

| Modelo | Quantização | Tamanho | VRAM Mínima |
|--------|------------|---------|-------------|
| SmolLM2-360M | Q4_K_M | ~220 MB | 350 MB |
| Qwen2.5-0.5B | Q2_K | ~216 MB | 350 MB |
| Qwen2.5-0.5B | Q4_K_M | ~352 MB | 512 MB |
| TinyLlama-1.1B | Q4_K_M | ~669 MB | 896 MB |

## Estrutura

```
r7-engine/
├── src/r7_engine/
│   ├── __init__.py
│   ├── cli.py            # CLI (detect, list, download, run, benchmark)
│   ├── backend.py         # Detecção de hardware + seleção de backend
│   ├── inference.py       # Engine de inferência (wrapper llama.cpp)
│   ├── model_manager.py   # Download e cache de modelos GGUF
│   └── server.py          # API REST (OpenAI-compatible)
├── scripts/
│   └── install_llama.sh   # Build do llama.cpp com OpenCL
├── config/
│   └── presets.yaml       # Presets de modelos
├── pyproject.toml
└── README.md
```

## Build Manual do llama.cpp

Se o build automático falhar:

```bash
# No servidor (labadmin@192.168.100.24)
sudo apt install -y cmake build-essential ocl-icd-opencl-dev

git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp && mkdir build && cd build
cmake .. -DGGML_OPENCL=ON -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Copiar binário
sudo cp bin/llama-cli /usr/local/bin/
```

## Licença

MIT