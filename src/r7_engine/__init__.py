"""r7-engine: Inference engine otimizado para LLMs em hardware AMD de baixo custo.

Foco em GPUs GCN 1.0+ (Radeon R7 240/340, Radeon 520) usando:
- llama.cpp como backend principal com OpenCL
- Fallback para CPU multi-thread (Xeon E5-2650 v4 24-core)
- Modelos quantizados Q2_K a Q4_K_S (Qwen2.5-0.5B, TinyLlama, SmolLM2)
"""

__version__ = "0.1.0"