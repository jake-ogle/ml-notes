# Understanding Attention, KV Cache, Prefill/Decode & LLM Infrastructure

A hands-on series of 4 interactive Jupyter notebooks built with Python, PyTorch, and `uv` that take you from the core math of scaled dot-product attention all the way to modern LLM serving systems (vLLM / SGLang / TensorRT-LLM concepts) and multi-GPU scaling.

## Quick Start

1. **Install dependencies with `uv`:**
   ```bash
   uv sync
   ```

2. **Launch JupyterLab:**
   ```bash
   uv run jupyter lab
   ```

3. Open the notebooks in order inside `notebooks/`.

## Learning Path

| # | Notebook | What You'll Build & Learn |
|---|----------|---------------------------|
| 1 | [01_attention_mechanism.ipynb](notebooks/01_attention_mechanism.ipynb) | Soft dictionary lookup intuition, scaled dot-product attention & why $1/\sqrt{d_k}$ prevents softmax saturation, causal masking, Multi-Head Attention (MHA) from scratch, Rotary Position Embeddings (RoPE) intuition, and Grouped-Query Attention (GQA). |
| 2 | [02_kv_cache.ipynb](notebooks/02_kv_cache.ipynb) | Why naive autoregressive decoding wastes $O(T^2)$–$O(T^3)$ compute, implementing a KV-cached Transformer in PyTorch, verifying exact numerical equivalence, timing benchmarks, KV cache memory math for 8B–405B models, and compression techniques (GQA, MLA, sliding window, FP8/INT8). |
| 3 | [03_prefill_and_decode.ipynb](notebooks/03_prefill_and_decode.ipynb) | Prefill (compute-bound, TTFT) vs Decode (memory-bandwidth-bound, ITL/TPOT), Arithmetic Intensity & the Hardware Roofline Model (A100/H100), live GEMM vs GEMV PyTorch benchmarks, long-context KV bandwidth bottlenecks, and latency-vs-throughput SLO curves. |
| 4 | [04_llm_infrastructure.ipynb](notebooks/04_llm_infrastructure.ipynb) | Discrete-event simulator for Static vs Continuous Batching, a working PagedAttention block manager, Prefix Caching / RadixAttention, Chunked Prefill vs Prefill-Decode Disaggregation, and multi-GPU parallelism (TP, PP, DP, EP) sizing calculators. |

## Re-running All Notebooks Headlessly

To execute every notebook from top to bottom and verify all cells:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```
