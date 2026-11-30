# LLM Inference Engineering: Interactive Jupyter Notebooks

A hands-on, 8-notebook series built with Python, PyTorch, and `uv` that takes you from the core math of scaled dot-product attention all the way to GPU memory-hierarchy kernels, quantization, speculative decoding, Mixture-of-Experts serving, and production benchmarking.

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
| 5 | [05_flash_attention_and_gpu_memory.ipynb](notebooks/05_flash_attention_and_gpu_memory.ipynb) | GPU memory hierarchy (HBM vs SRAM), Online Softmax, Tiled FlashAttention from scratch (verified numerically exact with HBM byte accounting), FlashDecoding (Split-KV) for low-batch decode SM occupancy, and Kernel Fusion (RMSNorm + Residual + SwiGLU). |
| 6 | [06_quantization_for_inference.ipynb](notebooks/06_quantization_for_inference.ipynb) | Symmetric per-tensor vs per-channel vs per-group (`group_size=128`) quantization, the LLM activation outlier problem, implementing SmoothQuant & AWQ scaling from scratch, and the H100 Roofline crossover between W4A16 (INT4) and W8A8 (FP8 Tensor Cores). |
| 7 | [07_speculative_decoding_and_sampling.ipynb](notebooks/07_speculative_decoding_and_sampling.ipynb) | Lossless Speculative Decoding with a 200k-sample empirical proof of exact rejection sampling, speedup curves vs acceptance rate $\alpha$ & batch size, drafter taxonomy (EAGLE, MTP, N-gram), sampling algorithms (Temperature, Top-K, Top-P, Min-P), and FSM bitmask constrained JSON decoding. |
| 8 | [08_moe_inference_and_benchmarking.ipynb](notebooks/08_moe_inference_and_benchmarking.ipynb) | Sparse Top-K MoE layer in PyTorch, MoE batch dilution & router load imbalance / EP stragglers, Poisson-arrival queueing collapse ("hockey-stick" latency curve), SLO Goodput, and $/1M token unit economics. |

## Re-running All Notebooks Headlessly

To execute every notebook from top to bottom and verify all cells:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```
